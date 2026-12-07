import logging
import uuid
from typing import List, Optional

from qdrant_client import AsyncQdrantClient, models

from ..RetrievedDocument import RetrievedDocument
from ..VectorDBEnums import DistanceMethodEnums
from ..VectorDBInterface import VectorDBInterface

logger = logging.getLogger("videorag.vectordb.qdrant")

_NAMESPACE = uuid.UUID("6f1c1d0e-5b8e-4a55-9d0a-2f0f5a7b9c11")


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be uint or UUID. A UUID derived from the chunk id keeps
    upserts idempotent: re-ingesting an episode overwrites its points."""
    return str(uuid.uuid5(_NAMESPACE, str(chunk_id)))


class QdrantDBProvider(VectorDBInterface):
    """Qdrant over AsyncQdrantClient.

    - server mode: pass `url` (+ `api_key`)
    - local mode:  no `url`, data lives in `db_path` (single process); use
                   db_path=":memory:" for tests
    """

    def __init__(self, db_path: str, distance_method: str = "cosine",
                 url: Optional[str] = None, api_key: Optional[str] = None):
        self.db_path = db_path
        self.url = url
        self.api_key = api_key
        self.client: Optional[AsyncQdrantClient] = None

        method = (distance_method or "").lower()
        if method == DistanceMethodEnums.COSINE.value:
            self.distance = models.Distance.COSINE
        elif method == DistanceMethodEnums.DOT.value:
            self.distance = models.Distance.DOT
        else:
            raise ValueError(f"Unsupported distance method for Qdrant: {distance_method!r}")

    def _require_client(self) -> AsyncQdrantClient:
        if self.client is None:
            raise RuntimeError("QdrantDBProvider is not connected. Call connect() first.")
        return self.client

    # ── lifecycle ──

    async def connect(self) -> None:
        if self.url:
            self.client = AsyncQdrantClient(url=self.url, api_key=self.api_key)
            await self.client.get_collections()          # fail fast
            logger.info("Connected to Qdrant server at %s", self.url)
        elif self.db_path == ":memory:":
            self.client = AsyncQdrantClient(location=":memory:")
        else:
            self.client = AsyncQdrantClient(path=self.db_path)
            logger.info("Connected to local Qdrant at %s", self.db_path)

    async def disconnect(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None

    # ── collections ──

    async def is_collection_existed(self, collection_name: str) -> bool:
        return await self._require_client().collection_exists(collection_name=collection_name)

    async def list_all_collections(self) -> List[str]:
        response = await self._require_client().get_collections()
        return [c.name for c in response.collections]

    async def get_collection_info(self, collection_name: str) -> Optional[dict]:
        if not await self.is_collection_existed(collection_name):
            return None
        info = await self._require_client().get_collection(collection_name=collection_name)
        return {
            "name": collection_name,
            "record_count": info.points_count,
            "status": str(info.status),
        }

    async def delete_collection(self, collection_name: str) -> bool:
        if not await self.is_collection_existed(collection_name):
            return False
        await self._require_client().delete_collection(collection_name=collection_name)
        return True

    async def create_collection(self, collection_name: str, embedding_size: int,
                                do_reset: bool = False) -> bool:
        if do_reset:
            await self.delete_collection(collection_name)
        if not await self.is_collection_existed(collection_name):
            await self._require_client().create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=embedding_size, distance=self.distance),
            )
            logger.info("Collection '%s' created (size=%d)", collection_name, embedding_size)
        return True

    # ── writes ──

    @staticmethod
    def _point(chunk_id, text, vector, metadata) -> models.PointStruct:
        return models.PointStruct(
            id=point_id(chunk_id),
            vector=vector,
            payload={"chunk_id": str(chunk_id), "text": text, "metadata": metadata or {}},
        )

    async def insert_one(self, collection_name: str, chunk_id: str, text: str,
                         vector: list, metadata: Optional[dict] = None) -> bool:
        return await self.insert_many(
            collection_name, [chunk_id], [text], [vector], [metadata], batch_size=1)

    async def insert_many(self, collection_name: str, chunk_ids: list, texts: list,
                          vectors: list, metadata: Optional[list] = None,
                          batch_size: int = 50) -> bool:
        n = len(texts)
        metadata = metadata if metadata is not None else [None] * n
        if not (len(chunk_ids) == len(vectors) == len(metadata) == n):
            logger.error("chunk_ids / texts / vectors / metadata lengths differ")
            return False
        if not await self.is_collection_existed(collection_name):
            logger.error("Cannot insert into missing collection: %s", collection_name)
            return False

        points = [self._point(c, t, v, m)
                  for c, t, v, m in zip(chunk_ids, texts, vectors, metadata)]
        client = self._require_client()
        try:
            for i in range(0, len(points), batch_size):
                await client.upsert(collection_name=collection_name,
                                    points=points[i:i + batch_size], wait=True)
        except Exception:
            logger.exception("Qdrant upsert failed")
            return False
        return True

    async def delete_by_chunk_ids(self, collection_name: str, chunk_ids: list) -> int:
        if not chunk_ids or not await self.is_collection_existed(collection_name):
            return 0
        await self._require_client().delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=[point_id(c) for c in chunk_ids]),
            wait=True,
        )
        return len(chunk_ids)

    # ── search ──

    async def search_by_vector(self, collection_name: str, vector: list, limit: int = 5,
                               score_threshold: Optional[float] = None
                               ) -> List[RetrievedDocument]:
        if not await self.is_collection_existed(collection_name):
            logger.warning("Collection '%s' does not exist", collection_name)
            return []

        response = await self._require_client().query_points(
            collection_name=collection_name, query=vector, limit=limit,
            score_threshold=score_threshold, with_payload=True,
        )
        return [
            RetrievedDocument(
                text=(p.payload or {}).get("text", ""),
                score=p.score,
                metadata=(p.payload or {}).get("metadata") or {},
                chunk_id=(p.payload or {}).get("chunk_id"),
            )
            for p in response.points
        ]
