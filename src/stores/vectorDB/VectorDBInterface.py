from abc import ABC, abstractmethod
from typing import List, Optional

from .RetrievedDocument import RetrievedDocument


class VectorDBInterface(ABC):
    """Every provider implements the same ASYNC contract.

    Records are keyed by a string `chunk_id` (e.g. "S01E01/chunk_00003"), so
    inserting the same chunk twice updates it instead of duplicating it.
    """

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def disconnect(self) -> None: ...

    @abstractmethod
    async def is_collection_existed(self, collection_name: str) -> bool: ...

    @abstractmethod
    async def list_all_collections(self) -> List[str]: ...

    @abstractmethod
    async def get_collection_info(self, collection_name: str) -> Optional[dict]:
        """Info about the collection, or None if it does not exist."""

    @abstractmethod
    async def delete_collection(self, collection_name: str) -> bool:
        """True if a collection was deleted."""

    @abstractmethod
    async def create_collection(self, collection_name: str, embedding_size: int,
                                do_reset: bool = False) -> bool:
        """True if the collection exists afterwards."""

    @abstractmethod
    async def insert_one(self, collection_name: str, chunk_id: str, text: str,
                         vector: list, metadata: Optional[dict] = None) -> bool: ...

    @abstractmethod
    async def insert_many(self, collection_name: str, chunk_ids: list, texts: list,
                          vectors: list, metadata: Optional[list] = None,
                          batch_size: int = 50) -> bool: ...

    @abstractmethod
    async def delete_by_chunk_ids(self, collection_name: str, chunk_ids: list) -> int: ...

    @abstractmethod
    async def search_by_vector(self, collection_name: str, vector: list, limit: int = 5,
                               score_threshold: Optional[float] = None
                               ) -> List[RetrievedDocument]:
        """Best matches, most similar first. [] when nothing matches."""
