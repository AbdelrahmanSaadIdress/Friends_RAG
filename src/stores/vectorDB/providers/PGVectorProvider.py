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
