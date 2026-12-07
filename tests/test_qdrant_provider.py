import asyncio

import pytest

from src.stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.helpers import Settings

COLLECTION = "t"


def run(coro):
    return asyncio.run(coro)


def make_db():
    return VectorDBProviderFactory(
        Settings(VECTOR_DB_BACKEND="QDRANT", VECTOR_DB_PATH=":memory:", VECTOR_DB_URL="")
    ).create()


async def _seeded():
    db = make_db()
    await db.connect()
    await db.create_collection(COLLECTION, 3)
    await db.insert_many(
        COLLECTION,
        chunk_ids=["ep1/1", "ep1/2", "ep2/1"],
        texts=["a", "b", "c"],
        vectors=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        metadata=[{"episode": "ep1"}, {"episode": "ep1"}, {"episode": "ep2"}],
    )
    return db


def test_search_returns_closest_first_with_payload():
    async def go():
        db = await _seeded()
        hits = await db.search_by_vector(COLLECTION, [1, 0, 0], limit=2)
        await db.disconnect()
        return hits

    hits = run(go())
    assert [h.chunk_id for h in hits] == ["ep1/1", "ep1/2"] or hits[0].chunk_id == "ep1/1"
    assert hits[0].text == "a" and hits[0].metadata == {"episode": "ep1"}
    assert hits[0].score >= hits[1].score


def test_score_threshold_filters_weak_matches():
    async def go():
        db = await _seeded()
        hits = await db.search_by_vector(COLLECTION, [1, 0, 0], limit=3, score_threshold=0.9)
        await db.disconnect()
        return hits

    assert [h.chunk_id for h in run(go())] == ["ep1/1"]


def test_same_chunk_id_is_updated_not_duplicated():
    async def go():
        db = await _seeded()
        await db.insert_one(COLLECTION, "ep1/1", "new text", [1, 0, 0])
        info = await db.get_collection_info(COLLECTION)
        top = (await db.search_by_vector(COLLECTION, [1, 0, 0], limit=1))[0]
        await db.disconnect()
        return info, top

    info, top = run(go())
    assert info["record_count"] == 3
    assert top.text == "new text"


def test_delete_by_chunk_ids():
    async def go():
        db = await _seeded()
        deleted = await db.delete_by_chunk_ids(COLLECTION, ["ep2/1"])
        info = await db.get_collection_info(COLLECTION)
        await db.disconnect()
        return deleted, info

    deleted, info = run(go())
    assert deleted == 1 and info["record_count"] == 2


def test_missing_collection_behaviour():
    async def go():
        db = make_db()
        await db.connect()
        out = (await db.search_by_vector("nope", [1, 0, 0]),
            await db.get_collection_info("nope"),
            await db.delete_collection("nope"))
        await db.disconnect()
        return out

    assert run(go()) == ([], None, False)


def test_mismatched_lengths_are_rejected():
    async def go():
        db = await _seeded()
        ok = await db.insert_many(COLLECTION, ["x"], ["a", "b"], [[1, 0, 0]])
        await db.disconnect()
        return ok

    assert run(go()) is False


def test_calls_before_connect_raise():
    db = make_db()
    with pytest.raises(RuntimeError):
        run(db.list_all_collections())


def test_unknown_distance_is_rejected():
    with pytest.raises(ValueError):
        VectorDBProviderFactory(
            Settings(VECTOR_DB_BACKEND="QDRANT", VECTOR_DB_DISTANCE_METHOD="euclid")
        ).create()