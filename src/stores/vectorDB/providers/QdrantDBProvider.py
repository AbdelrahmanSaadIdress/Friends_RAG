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