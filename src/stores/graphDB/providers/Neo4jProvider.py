import logging
from typing import Any, Optional

from langchain_neo4j import Neo4jGraph

from ..GraphDBInterface import GraphDBInterface

logger = logging.getLogger("videorag.graphdb.neo4j")


class Neo4jProvider(GraphDBInterface):
    """Neo4j through LangChain's Neo4jGraph (your Neo4jClient, behind the interface)."""

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self.uri = uri
        self.username = user
        self.password = password
        self.database = database

        try:
            self.graph = Neo4jGraph(url=uri, username=user, password=password,
                                    database=database)
        except Exception as e:
            raise ConnectionError(f"Could not connect to Neo4j at {uri}. Error: {e}") from e
        logger.info("Connected to Neo4j at %s (database=%s)", uri, database)

    def add_graph_documents(self, graph_documents: list, include_source: bool = True) -> None:
        self.graph.add_graph_documents(graph_documents, include_source=include_source)

    def query(self, query: str, params: Optional[dict] = None) -> list:
        return self.graph.query(query, params or {})

    def refresh_schema(self) -> None:
        self.graph.refresh_schema()

    def verify_connection(self) -> bool:
        try:
            self.graph.query("RETURN 1")
            return True
        except Exception:
            return False

    def get_schema(self) -> str:
        return self.graph.schema

    def get_structure_schema(self) -> Any:
        return self.graph.structured_schema

    def close(self) -> None:
        driver = getattr(self.graph, "_driver", None)
        if driver is not None:
            driver.close()
