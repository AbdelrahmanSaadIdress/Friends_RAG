import json
import logging
import re
from typing import List, Optional

from sqlalchemy.sql import text as sql_text

from ..RetrievedDocument import RetrievedDocument
from ..VectorDBEnums import (DistanceMethodEnums, PgVectorIndexTypeEnums,
                             PgVectorTableSchemeEnums as T)
from ..VectorDBInterface import VectorDBInterface

logger = logging.getLogger("videorag.vectordb.pgvector")

_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

# distance -> (index operator class, query operator, score expression)
#   <=>  cosine distance         score = 1 - distance
#   <#>  negative inner product  score = -(distance)   (higher = more similar)
_DISTANCE = {
    DistanceMethodEnums.COSINE.value: ("vector_cosine_ops", "<=>", "1 - ({v} <=> {q})"),
    DistanceMethodEnums.DOT.value: ("vector_ip_ops", "<#>", "-({v} <#> {q})"),
}
_VEC = "CAST(CAST(:vector AS text) AS vector)"     # asyncpg needs the text hop


def _vector_literal(vector) -> str:
    return "[" + ",".join(str(float(v)) for v in vector) + "]"


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str) if value is not None else "{}"


class PgVectorProvider(VectorDBInterface):
    """Standalone pgvector provider (one table per collection, no foreign keys).

    `session_factory` is an SQLAlchemy `async_sessionmaker` / `sessionmaker(class_=AsyncSession)`.
    """

    def __init__(self, session_factory, distance_method: str = "cosine",
                 index_method: str = "hnsw", index_threshold: int = 100):
        self.session_factory = session_factory
        self.index_threshold = index_threshold or 100

        method = (distance_method or "cosine").lower()
        if method not in _DISTANCE:
            raise ValueError(f"Unsupported distance method for pgvector: {distance_method!r}")
        self.index_ops, self.operator, self._score_tpl = _DISTANCE[method]

        index_type = (index_method or PgVectorIndexTypeEnums.HNSW.value).lower()
        if index_type not in {e.value for e in PgVectorIndexTypeEnums}:
            raise ValueError(f"Unsupported pgvector index method: {index_method!r}")
        self.index_type = index_type

    @staticmethod
    def _name(collection_name: str) -> str:
        """Names are interpolated into SQL, so validate them in one place."""
        if not _NAME_RE.match(collection_name or ""):
            raise ValueError(
                f"Invalid collection name {collection_name!r}: use lowercase letters, "
                "digits and underscores (max 63 chars)")
        return collection_name

    @staticmethod
    def _index_name(name: str) -> str:
        return f"{name}_vector_idx"

    # ── lifecycle ──

    async def connect(self) -> None:
        async with self.session_factory() as session:
            try:
                await session.execute(sql_text("CREATE EXTENSION IF NOT EXISTS vector"))
                await session.commit()
            except Exception as e:
                await session.rollback()
                logger.warning("Could not enable the vector extension: %s", e)

    async def disconnect(self) -> None:
        pass

    # ── collections ──

    async def is_collection_existed(self, collection_name: str) -> bool:
        async with self.session_factory() as session:
            result = await session.execute(
                sql_text("SELECT EXISTS (SELECT 1 FROM pg_tables "
                         "WHERE schemaname = current_schema() AND tablename = :n)"),
                {"n": collection_name})
            return bool(result.scalar_one())

    async def list_all_collections(self) -> List[str]:
        async with self.session_factory() as session:
            result = await session.execute(sql_text(
                "SELECT c.relname FROM pg_class c "
                "JOIN pg_attribute a ON a.attrelid = c.oid "
                "WHERE c.relkind = 'r' AND c.relnamespace = current_schema()::regnamespace "
                f"AND a.attname = '{T.VECTOR.value}' AND NOT a.attisdropped"))
            return list(result.scalars().all())

    async def get_collection_info(self, collection_name: str) -> Optional[dict]:
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            return None
        async with self.session_factory() as session:
            count = (await session.execute(sql_text(f"SELECT COUNT(*) FROM {name}"))).scalar_one()
        return {"name": name, "record_count": count}

    async def delete_collection(self, collection_name: str) -> bool:
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            return False
        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(sql_text(f"DROP TABLE IF EXISTS {name}"))
        return True

    async def create_collection(self, collection_name: str, embedding_size: int,
                                do_reset: bool = False) -> bool:
        name = self._name(collection_name)
        if do_reset:
            await self.delete_collection(name)
        if await self.is_collection_existed(name):
            return True

        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(sql_text(
                    f"CREATE TABLE {name} ("
                    f"{T.ID.value} bigserial PRIMARY KEY, "
                    f"{T.CHUNK_ID.value} text NOT NULL UNIQUE, "
                    f"{T.TEXT.value} text, "
                    f"{T.VECTOR.value} vector({int(embedding_size)}), "
                    f"{T.METADATA.value} jsonb DEFAULT '{{}}'"
                    f")"))
        logger.info("Collection '%s' created (size=%d)", name, embedding_size)
        return True

    # ── index ──

    async def create_vector_index(self, collection_name: str) -> bool:
        """Build the ANN index once the table holds enough rows to benefit."""
        name = self._name(collection_name)
        async with self.session_factory() as session:
            async with session.begin():
                exists = (await session.execute(
                    sql_text("SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() "
                             "AND tablename = :t AND indexname = :i"),
                    {"t": name, "i": self._index_name(name)})).scalar_one_or_none()
                if exists:
                    return False
                count = (await session.execute(sql_text(f"SELECT COUNT(*) FROM {name}"))).scalar_one()
                if count < self.index_threshold:
                    return False
                await session.execute(sql_text(
                    f"CREATE INDEX IF NOT EXISTS {self._index_name(name)} ON {name} "
                    f"USING {self.index_type} ({T.VECTOR.value} {self.index_ops})"))
        logger.info("Vector index created for %s", name)
        return True

    # ── writes ──

    @staticmethod
    def _upsert_sql(name: str):
        return sql_text(
            f"INSERT INTO {name} ({T.CHUNK_ID.value}, {T.TEXT.value}, "
            f"{T.VECTOR.value}, {T.METADATA.value}) "
            f"VALUES (:chunk_id, :text, {_VEC}, CAST(:metadata AS jsonb)) "
            f"ON CONFLICT ({T.CHUNK_ID.value}) DO UPDATE SET "
            f"{T.TEXT.value} = EXCLUDED.{T.TEXT.value}, "
            f"{T.VECTOR.value} = EXCLUDED.{T.VECTOR.value}, "
            f"{T.METADATA.value} = EXCLUDED.{T.METADATA.value}")

    async def insert_one(self, collection_name: str, chunk_id: str, text: str,
                         vector: list, metadata: Optional[dict] = None) -> bool:
        return await self.insert_many(
            collection_name, [chunk_id], [text], [vector], [metadata], batch_size=1)

    async def insert_many(self, collection_name: str, chunk_ids: list, texts: list,
                          vectors: list, metadata: Optional[list] = None,
                          batch_size: int = 50) -> bool:
        name = self._name(collection_name)
        n = len(texts)
        metadata = metadata if metadata is not None else [None] * n
        if not (len(chunk_ids) == len(vectors) == len(metadata) == n):
            logger.error("chunk_ids / texts / vectors / metadata lengths differ")
            return False
        if not await self.is_collection_existed(name):
            logger.error("Cannot insert into missing collection: %s", name)
            return False

        stmt = self._upsert_sql(name)
        try:
            async with self.session_factory() as session:
                async with session.begin():
                    for i in range(0, n, batch_size):
                        rows = [
                            {"chunk_id": str(c), "text": t,
                             "vector": _vector_literal(v), "metadata": _json(m)}
                            for c, t, v, m in zip(chunk_ids[i:i + batch_size],
                                                  texts[i:i + batch_size],
                                                  vectors[i:i + batch_size],
                                                  metadata[i:i + batch_size])
                        ]
                        await session.execute(stmt, rows)
        except Exception:
            logger.exception("pgvector upsert failed")
            return False

        await self.create_vector_index(name)
        return True

    async def delete_by_chunk_ids(self, collection_name: str, chunk_ids: list) -> int:
        name = self._name(collection_name)
        if not chunk_ids or not await self.is_collection_existed(name):
            return 0
        async with self.session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    sql_text(f"DELETE FROM {name} WHERE {T.CHUNK_ID.value} = ANY(:ids)"),
                    {"ids": [str(c) for c in chunk_ids]})
        return result.rowcount

    # ── search ──

    async def search_by_vector(self, collection_name: str, vector: list, limit: int = 5,
                               score_threshold: Optional[float] = None
                               ) -> List[RetrievedDocument]:
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            logger.warning("Collection '%s' does not exist", name)
            return []

        params = {"vector": _vector_literal(vector), "limit": int(limit)}
        where = ""
        if score_threshold is not None:
            where = "WHERE score >= :threshold"
            params["threshold"] = float(score_threshold)

        v = T.VECTOR.value
        stmt = sql_text(f"""
            SELECT * FROM (
                SELECT {T.CHUNK_ID.value} AS chunk_id, {T.TEXT.value} AS text,
                       {T.METADATA.value} AS metadata,
                       {self._score_tpl.format(v=v, q=_VEC)} AS score
                FROM {name}
                ORDER BY {v} {self.operator} {_VEC}
                LIMIT :limit
            ) AS ranked
            {where}
            ORDER BY score DESC
        """)
        async with self.session_factory() as session:
            rows = (await session.execute(stmt, params)).fetchall()

        return [RetrievedDocument(text=r.text, score=float(r.score),
                                  metadata=r.metadata or {}, chunk_id=r.chunk_id)
                for r in rows]
