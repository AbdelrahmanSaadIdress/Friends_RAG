from abc import ABC, abstractmethod
from typing import Any, Optional


class GraphDBInterface(ABC):
    """Knowledge-graph store fed with LangChain `GraphDocument`s
    (e.g. from LLMGraphTransformer)."""

    @abstractmethod
    def add_graph_documents(self, graph_documents: list, include_source: bool = True) -> None: ...

    @abstractmethod
    def query(self, query: str, params: Optional[dict] = None) -> list: ...

    @abstractmethod
    def refresh_schema(self) -> None: ...

    @abstractmethod
    def verify_connection(self) -> bool: ...

    @abstractmethod
    def get_schema(self) -> str: ...

    @abstractmethod
    def get_structure_schema(self) -> Any: ...

    @abstractmethod
    def close(self) -> None: ...
