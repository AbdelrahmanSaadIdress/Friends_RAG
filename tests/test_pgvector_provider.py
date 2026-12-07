"""PGVector provider tests.

Unit tests use a fake async session that records the SQL and parameters the
provider sends, so no Postgres is needed. They check what we send, not how
Postgres answers.

The last test runs against a real Postgres + pgvector and is skipped unless
PGVECTOR_TEST_URL is set, e.g.
    PGVECTOR_TEST_URL=postgresql+asyncpg://user:pass@localhost:5432/db pytest tests/test_pgvector_provider.py
"""
import asyncio
import os

import pytest

from helpers import Settings
from stores.vectordb.providers.PGVectorProvider import PgVectorProvider
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory

COLLECTION = "video_chunks"


def run(coro):
    return asyncio.run(coro)


# ───────────────────────────── fakes ─────────────────────────────

class FakeResult:
    def __init__(self, scalar=None, rows=None, rowcount=0):
        self._scalar, self._rows, self.rowcount = scalar, rows or [], rowcount

    def scalar_one(self):
        return self._scalar

    def scalar_one_or_none(self):
        return self._scalar

    def scalars(self):
        return self

    def all(self):
        return self._rows

    def fetchall(self):
        return self._rows


class _Tx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, db):
        self.db = db

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def begin(self):
        return _Tx()

    async def execute(self, stmt, params=None):
        sql = " ".join(str(stmt).split())
        self.db.calls.append((sql, params))
        return self.db.responder(sql, params)

    async def commit(self):
        pass

    async def rollback(self):
        pass


class FakeDB:
    """Callable like a session factory; records every statement."""

    def __init__(self, responder=None):
        self.calls = []
        self.responder = responder or (lambda sql, params: FakeResult())

    def __call__(self):
        return FakeSession(self)

    def sql(self, needle):
        return [(s, p) for s, p in self.calls if needle in s]


def responder(exists=True, count=0, index_exists=False, rows=None, rowcount=0):
    def _r(sql, params):
        if "FROM pg_tables" in sql:
            return FakeResult(scalar=exists)
        if "FROM pg_indexes" in sql:
            return FakeResult(scalar=1 if index_exists else None)
        if "COUNT(*)" in sql:
            return FakeResult(scalar=count)
        if sql.startswith("SELECT * FROM ("):
            return FakeResult(rows=rows)
        if sql.startswith("DELETE"):
            return FakeResult(rowcount=rowcount)
        return FakeResult()
    return _r


def make(db, **kw):
    return PgVectorProvider(session_factory=db, **kw)


# ───────────────────────────── construction ─────────────────────────────

def test_unknown_distance_is_rejected():
    with pytest.raises(ValueError):
        make(FakeDB(), distance_method="euclid")


def test_unknown_index_method_is_rejected():
    with pytest.raises(ValueError):
        make(FakeDB(), index_method="btree")


@pytest.mark.parametrize("bad", ["Bad-Name", "x; DROP TABLE users", "1abc", "", "a" * 64, "Caps"])
def test_collection_names_are_validated_before_touching_sql(bad):
    db = FakeDB(responder())
    provider = make(db)
    with pytest.raises(ValueError):
        run(provider.create_collection(bad, 3))
    with pytest.raises(ValueError):
        run(provider.search_by_vector(bad, [1, 0, 0]))
    assert db.calls == []          # nothing reached the database


# ───────────────────────────── collections ─────────────────────────────

def test_create_collection_builds_the_expected_table():
    db = FakeDB(responder(exists=False))
    assert run(make(db).create_collection(COLLECTION, 384)) is True

    (sql, _), = db.sql("CREATE TABLE")
    assert f"CREATE TABLE {COLLECTION}" in sql
    assert "chunk_id text NOT NULL UNIQUE" in sql
    assert "vector vector(384)" in sql
    assert "metadata jsonb" in sql
    assert "REFERENCES" not in sql           # standalone: no foreign key to another table


def test_create_collection_is_a_noop_when_it_exists():
    db = FakeDB(responder(exists=True))
    assert run(make(db).create_collection(COLLECTION, 384)) is True
    assert db.sql("CREATE TABLE") == []


def test_create_collection_with_reset_drops_first():
    db = FakeDB(responder(exists=True))
    run(make(db).create_collection(COLLECTION, 384, do_reset=True))
    assert len(db.sql("DROP TABLE")) == 1


def test_delete_collection():
    db = FakeDB(responder(exists=True))
    assert run(make(db).delete_collection(COLLECTION)) is True
    assert db.sql("DROP TABLE IF EXISTS video_chunks")

    db = FakeDB(responder(exists=False))
    assert run(make(db).delete_collection(COLLECTION)) is False
    assert db.sql("DROP TABLE") == []


def test_get_collection_info():
    assert run(make(FakeDB(responder(exists=False))).get_collection_info(COLLECTION)) is None
    info = run(make(FakeDB(responder(exists=True, count=7))).get_collection_info(COLLECTION))
    assert info == {"name": COLLECTION, "record_count": 7}


# ───────────────────────────── inserts ─────────────────────────────

def test_insert_many_upserts_with_serialised_parameters():
    db = FakeDB(responder(exists=True))
    ok = run(make(db).insert_many(
        COLLECTION,
        chunk_ids=["ep1/1", "ep1/2"],
        texts=["a", "b"],
        vectors=[[1, 0, 0], [0, 0.5, 0]],
        metadata=[{"episode": "ép1"}, None],
    ))
    assert ok is True

    (sql, rows), = db.sql("INSERT INTO")
    assert "ON CONFLICT (chunk_id) DO UPDATE" in sql          # idempotent re-ingest
    assert rows[0] == {"chunk_id": "ep1/1", "text": "a",
                       "vector": "[1.0,0.0,0.0]", "metadata": '{"episode": "ép1"}'}
    assert rows[1]["vector"] == "[0.0,0.5,0.0]"
    assert rows[1]["metadata"] == "{}"                         # None -> empty object


def test_insert_many_respects_batch_size():
    db = FakeDB(responder(exists=True))
    run(make(db).insert_many(COLLECTION, [f"c{i}" for i in range(5)], ["t"] * 5,
                             [[1, 0, 0]] * 5, batch_size=2))
    sizes = [len(rows) for _, rows in db.sql("INSERT INTO")]
    assert sizes == [2, 2, 1]


def test_insert_one_delegates_to_insert_many():
    db = FakeDB(responder(exists=True))
    assert run(make(db).insert_one(COLLECTION, "ep1/1", "a", [1, 0, 0], {"k": 1})) is True
    (_, rows), = db.sql("INSERT INTO")
    assert rows == [{"chunk_id": "ep1/1", "text": "a",
                     "vector": "[1.0,0.0,0.0]", "metadata": '{"k": 1}'}]


def test_insert_rejects_mismatched_lengths_and_missing_collection():
    db = FakeDB(responder(exists=True))
    assert run(make(db).insert_many(COLLECTION, ["x"], ["a", "b"], [[1, 0, 0]])) is False
    assert db.sql("INSERT INTO") == []

    db = FakeDB(responder(exists=False))
    assert run(make(db).insert_many(COLLECTION, ["x"], ["a"], [[1, 0, 0]])) is False
    assert db.sql("INSERT INTO") == []


def test_insert_returns_false_when_the_database_errors():
    def boom(sql, params):
        if sql.startswith("INSERT"):
            raise RuntimeError("connection lost")
        return responder(exists=True)(sql, params)

    assert run(make(FakeDB(boom)).insert_many(COLLECTION, ["x"], ["a"], [[1, 0, 0]])) is False


# ───────────────────────────── index ─────────────────────────────

def test_index_is_skipped_below_the_threshold():
    db = FakeDB(responder(exists=True, count=10))
    assert run(make(db, index_threshold=100).create_vector_index(COLLECTION)) is False
    assert db.sql("CREATE INDEX") == []


def test_index_is_created_once_the_table_is_big_enough():
    db = FakeDB(responder(exists=True, count=150))
    assert run(make(db, index_threshold=100, index_method="hnsw").create_vector_index(COLLECTION)) is True
    (sql, _), = db.sql("CREATE INDEX")
    assert "USING hnsw (vector vector_cosine_ops)" in sql
    assert "video_chunks_vector_idx" in sql


def test_index_uses_the_configured_method_and_operator_class():
    db = FakeDB(responder(exists=True, count=500))
    run(make(db, distance_method="dot", index_method="ivfflat").create_vector_index(COLLECTION))
    (sql, _), = db.sql("CREATE INDEX")
    assert "USING ivfflat (vector vector_ip_ops)" in sql


def test_index_is_not_rebuilt_when_it_exists():
    db = FakeDB(responder(exists=True, count=500, index_exists=True))
    assert run(make(db).create_vector_index(COLLECTION)) is False
    assert db.sql("CREATE INDEX") == []


# ───────────────────────────── search ─────────────────────────────

class Row:
    def __init__(self, chunk_id, text, metadata, score):
        self.chunk_id, self.text, self.metadata, self.score = chunk_id, text, metadata, score


def test_search_maps_rows_to_retrieved_documents():
    rows = [Row("ep1/1", "a", {"episode": "ep1"}, 0.93), Row("ep1/2", "b", None, 0.5)]
    db = FakeDB(responder(exists=True, rows=rows))
    hits = run(make(db).search_by_vector(COLLECTION, [1, 0, 0], limit=2))

    assert [(h.chunk_id, h.text, h.score) for h in hits] == [("ep1/1", "a", 0.93), ("ep1/2", "b", 0.5)]
    assert hits[0].metadata == {"episode": "ep1"}
    assert hits[1].metadata == {}                              # NULL -> {}

    (sql, params), = db.sql("SELECT * FROM (")
    assert params == {"vector": "[1.0,0.0,0.0]", "limit": 2}
    assert "<=>" in sql and "1 - (vector <=>" in sql           # cosine similarity score
    assert "WHERE score" not in sql                            # no threshold given


def test_search_dot_product_uses_the_inner_product_operator():
    db = FakeDB(responder(exists=True, rows=[]))
    run(make(db, distance_method="dot").search_by_vector(COLLECTION, [1, 0, 0]))
    (sql, _), = db.sql("SELECT * FROM (")
    assert "<#>" in sql and "<=>" not in sql


def test_search_adds_the_score_threshold():
    db = FakeDB(responder(exists=True, rows=[]))
    run(make(db).search_by_vector(COLLECTION, [1, 0, 0], score_threshold=0.8))
    (sql, params), = db.sql("SELECT * FROM (")
    assert "WHERE score >= :threshold" in sql
    assert params["threshold"] == 0.8


def test_search_on_a_missing_collection_returns_empty():
    db = FakeDB(responder(exists=False))
    assert run(make(db).search_by_vector(COLLECTION, [1, 0, 0])) == []
    assert db.sql("SELECT * FROM (") == []


# ───────────────────────────── deletes ─────────────────────────────

def test_delete_by_chunk_ids():
    db = FakeDB(responder(exists=True, rowcount=2))
    assert run(make(db).delete_by_chunk_ids(COLLECTION, ["ep1/1", 7])) == 2
    (sql, params), = db.sql("DELETE FROM")
    assert "chunk_id = ANY(:ids)" in sql
    assert params == {"ids": ["ep1/1", "7"]}                   # ids are always strings


def test_delete_by_chunk_ids_with_nothing_to_do():
    db = FakeDB(responder(exists=True))
    assert run(make(db).delete_by_chunk_ids(COLLECTION, [])) == 0
    assert db.calls == []


# ───────────────────────────── lifecycle / factory ─────────────────────────────

def test_connect_enables_the_extension_and_survives_failure():
    db = FakeDB()
    run(make(db).connect())
    assert db.sql("CREATE EXTENSION IF NOT EXISTS vector")

    def boom(sql, params):
        raise RuntimeError("permission denied")

    run(make(FakeDB(boom)).connect())          # logged, not raised


def test_factory_requires_a_postgres_password():
    with pytest.raises(ValueError, match="POSTGRES_PASSWORD"):
        VectorDBProviderFactory(Settings(VECTOR_DB_BACKEND="PGVECTOR")).create()


def test_factory_builds_a_provider_from_settings():
    settings = Settings(VECTOR_DB_BACKEND="PGVECTOR", POSTGRES_USER="u", POSTGRES_PASSWORD="p",
                        POSTGRES_DB="d", VECTOR_DB_DISTANCE_METHOD="dot",
                        VECTOR_DB_INDEX_METHOD="ivfflat", VECTOR_DB_PGVEC_INDEX_THRESHOLD=5)
    provider = VectorDBProviderFactory(settings).create()      # builds an engine, does not connect
    assert isinstance(provider, PgVectorProvider)
    assert provider.operator == "<#>" and provider.index_type == "ivfflat"
    assert provider.index_threshold == 5


def test_factory_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unsupported"):
        VectorDBProviderFactory(Settings()).create("MILVUS")


# ───────────────────────────── live (optional) ─────────────────────────────

@pytest.mark.skipif(not os.getenv("PGVECTOR_TEST_URL"),
                    reason="set PGVECTOR_TEST_URL to run against a real Postgres + pgvector")
def test_live_roundtrip():
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker

    async def go():
        engine = create_async_engine(os.environ["PGVECTOR_TEST_URL"])
        provider = PgVectorProvider(sessionmaker(engine, class_=AsyncSession, expire_on_commit=False),
                                    index_threshold=2)
        name = "pgvector_test_tmp"
        await provider.connect()
        try:
            await provider.delete_collection(name)
            assert await provider.create_collection(name, 3)
            assert await provider.insert_many(
                name, ["a/1", "a/2", "b/1"], ["x", "y", "z"],
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [{"e": "a"}, {"e": "a"}, {"e": "b"}])
            assert (await provider.get_collection_info(name))["record_count"] == 3

            hits = await provider.search_by_vector(name, [1, 0, 0], limit=2)
            assert hits[0].chunk_id == "a/1" and hits[0].metadata == {"e": "a"}
            assert hits[0].score > hits[1].score

            await provider.insert_one(name, "a/1", "updated", [1, 0, 0])      # upsert
            assert (await provider.get_collection_info(name))["record_count"] == 3
            assert (await provider.search_by_vector(name, [1, 0, 0], limit=1))[0].text == "updated"

            assert await provider.delete_by_chunk_ids(name, ["b/1"]) == 1
            assert name in await provider.list_all_collections()
        finally:
            await provider.delete_collection(name)
            await engine.dispose()

    run(go())
