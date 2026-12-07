"""Neo4j graph store tests.

Unit tests replace LangChain's Neo4jGraph with a fake, so no Neo4j server is
needed. The live test runs only when NEO4J_PASSWORD is set (plus optionally
NEO4J_URI / NEO4J_USER / NEO4J_DATABASE).
"""
import os

import pytest

from helpers import Settings
from stores.graphdb.GraphDBInterface import GraphDBInterface
from stores.graphdb.GraphDBProviderFactory import GraphDBProviderFactory
import stores.graphdb.providers.Neo4jProvider as neo4j_module
from stores.graphdb.providers.Neo4jProvider import Neo4jProvider


class FakeDriver:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeGraph:
    instances = []
    fail_on_init = False
    fail_on_query = False

    def __init__(self, url=None, username=None, password=None, database=None, **kw):
        if FakeGraph.fail_on_init:
            raise OSError("connection refused")
        self.init_args = dict(url=url, username=username, password=password, database=database)
        self.schema = "Node properties:\nScene {id: INTEGER}"
        self.structured_schema = {"node_props": {"Scene": [{"property": "id", "type": "INTEGER"}]}}
        self._driver = FakeDriver()
        self.queries, self.added, self.refreshed = [], [], 0
        FakeGraph.instances.append(self)

    def add_graph_documents(self, docs, include_source=False):
        self.added.append((docs, include_source))

    def query(self, query, params=None):
        if FakeGraph.fail_on_query:
            raise RuntimeError("unreachable")
        self.queries.append((query, params))
        return [{"1": 1}]

    def refresh_schema(self):
        self.refreshed += 1


@pytest.fixture(autouse=True)
def fake_neo4j(monkeypatch):
    FakeGraph.instances, FakeGraph.fail_on_init, FakeGraph.fail_on_query = [], False, False
    monkeypatch.setattr(neo4j_module, "Neo4jGraph", FakeGraph)


def make(**kw):
    args = dict(uri="bolt://localhost:7687", user="neo4j", password="secret", database="friends")
    args.update(kw)
    return Neo4jProvider(**args)


# ───────────────────────────── provider ─────────────────────────────

def test_provider_implements_the_interface():
    assert isinstance(make(), GraphDBInterface)


def test_connection_arguments_are_passed_to_langchain():
    make()
    assert FakeGraph.instances[0].init_args == {
        "url": "bolt://localhost:7687", "username": "neo4j",
        "password": "secret", "database": "friends"}


def test_connection_failure_is_wrapped_with_the_uri():
    FakeGraph.fail_on_init = True
    with pytest.raises(ConnectionError, match="bolt://localhost:7687"):
        make()


def test_add_graph_documents_defaults_to_including_the_source():
    p = make()
    docs = ["doc1", "doc2"]
    p.add_graph_documents(docs)
    p.add_graph_documents(docs, include_source=False)
    assert p.graph.added == [(docs, True), (docs, False)]


def test_query_forwards_params_and_defaults_to_empty():
    p = make()
    assert p.query("MATCH (n) RETURN n LIMIT $n", {"n": 3}) == [{"1": 1}]
    p.query("RETURN 1")
    assert p.graph.queries == [("MATCH (n) RETURN n LIMIT $n", {"n": 3}), ("RETURN 1", {})]


def test_refresh_schema_and_schema_getters():
    p = make()
    p.refresh_schema()
    assert p.graph.refreshed == 1
    assert "Scene" in p.get_schema()
    assert p.get_structure_schema()["node_props"]["Scene"][0]["property"] == "id"


def test_verify_connection_true_then_false():
    p = make()
    assert p.verify_connection() is True
    FakeGraph.fail_on_query = True
    assert p.verify_connection() is False                 # never raises


def test_close_closes_the_driver():
    p = make()
    driver = p.graph._driver
    p.close()
    assert driver.closed is True


def test_close_tolerates_a_graph_without_a_driver():
    p = make()
    del p.graph._driver
    p.close()                                             # must not raise


# ───────────────────────────── factory ─────────────────────────────

def test_factory_requires_a_password():
    with pytest.raises(ValueError, match="NEO4J_PASSWORD"):
        GraphDBProviderFactory(Settings(NEO4J_PASSWORD="")).create()


def test_factory_builds_a_provider_from_settings():
    s = Settings(NEO4J_URI="bolt://db:7687", NEO4J_USER="u", NEO4J_PASSWORD="p",
                 NEO4J_DATABASE="friends")
    provider = GraphDBProviderFactory(s).create("neo4j")
    assert isinstance(provider, Neo4jProvider)
    assert FakeGraph.instances[0].init_args == {
        "url": "bolt://db:7687", "username": "u", "password": "p", "database": "friends"}


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unsupported"):
        GraphDBProviderFactory(Settings(NEO4J_PASSWORD="p")).create("TIGERGRAPH")


# ───────────────────────────── live (optional) ─────────────────────────────

@pytest.mark.skipif(not os.getenv("NEO4J_PASSWORD"), reason="set NEO4J_PASSWORD to run against a real Neo4j")
def test_live_connection_and_query(monkeypatch):
    from langchain_neo4j import Neo4jGraph
    monkeypatch.setattr(neo4j_module, "Neo4jGraph", Neo4jGraph)       # undo the fake

    settings = Settings(NEO4J_URI=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                        NEO4J_USER=os.getenv("NEO4J_USER", "neo4j"),
                        NEO4J_PASSWORD=os.environ["NEO4J_PASSWORD"],
                        NEO4J_DATABASE=os.getenv("NEO4J_DATABASE", "neo4j"))
    provider = GraphDBProviderFactory(settings).create()
    try:
        assert provider.verify_connection() is True
        assert provider.query("RETURN $x AS x", {"x": 42}) == [{"x": 42}]
        assert isinstance(provider.get_schema(), str)
    finally:
        provider.close()
