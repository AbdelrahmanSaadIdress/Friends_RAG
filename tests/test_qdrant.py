"""Manual smoke test of the Qdrant provider against whatever your .env points to
(local folder or server). Uses fake vectors, so no API keys are needed.
It works in its own throw-away collection and deletes it at the end.

Run from `src/`:

    python -m tests.test_qdrant
    python -m tests.test_qdrant --path :memory:          # no files, nothing persisted
    python -m tests.test_qdrant --url http://localhost:6333
"""
import argparse
import asyncio
import sys

from dotenv import load_dotenv

load_dotenv()

from src.helpers import get_settings                                    # noqa: E402
from src.stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory  # noqa: E402

COLLECTION = "qdrant_smoke_test"
DIM = 4

# four chunks pointing in clearly different directions
CHUNKS = [
    ("S01E01/chunk_00001", "Ross tells Rachel about his day",  [1.0, 0.0, 0.0, 0.0], {"episode": "S01E01"}),
    ("S01E01/chunk_00002", "Monica cleans the apartment",      [0.0, 1.0, 0.0, 0.0], {"episode": "S01E01"}),
    ("S01E02/chunk_00001", "Chandler jokes with Joey",         [0.0, 0.0, 1.0, 0.0], {"episode": "S01E02"}),
    ("S01E02/chunk_00002", "Phoebe sings at Central Perk",     [0.0, 0.0, 0.0, 1.0], {"episode": "S01E02"}),
]


def check(condition: bool, label: str) -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {label}")
    if not condition:
        raise AssertionError(label)


async def run(settings) -> None:
    print(f"Backend: QDRANT | url={settings.VECTOR_DB_URL or '-'} | path={settings.VECTOR_DB_PATH}")
    db = VectorDBProviderFactory(settings).create("QDRANT")
    await db.connect()
    try:
        await db.delete_collection(COLLECTION)                      # clean start

        check(await db.create_collection(COLLECTION, DIM), "create collection")
        check(await db.is_collection_existed(COLLECTION), "collection exists")
        check(COLLECTION in await db.list_all_collections(), "collection is listed")

        ids, texts, vecs, metas = map(list, zip(*CHUNKS))
        check(await db.insert_many(COLLECTION, ids, texts, vecs, metas), "insert_many (4 chunks)")
        info = await db.get_collection_info(COLLECTION)
        check(info["record_count"] == 4, f"record_count == 4 (got {info['record_count']})")

        hits = await db.search_by_vector(COLLECTION, [1.0, 0.0, 0.0, 0.0], limit=2)
        check(len(hits) == 2, "search returns 2 hits")
        check(hits[0].chunk_id == "S01E01/chunk_00001", f"best hit is the closest chunk ({hits[0].chunk_id})")
        check(hits[0].text == CHUNKS[0][1] and hits[0].metadata == {"episode": "S01E01"},
            "text and metadata round-trip")
        check(hits[0].score >= hits[1].score, "results are ordered best first")

        strict = await db.search_by_vector(COLLECTION, [1.0, 0.0, 0.0, 0.0], limit=4,
                                        score_threshold=0.9)
        check([h.chunk_id for h in strict] == ["S01E01/chunk_00001"], "score_threshold filters weak hits")

        await db.insert_one(COLLECTION, "S01E01/chunk_00001", "updated text", [1.0, 0.0, 0.0, 0.0])
        info = await db.get_collection_info(COLLECTION)
        top = (await db.search_by_vector(COLLECTION, [1.0, 0.0, 0.0, 0.0], limit=1))[0]
        check(info["record_count"] == 4 and top.text == "updated text",
            "re-inserting a chunk_id updates it (no duplicate)")

        check(await db.delete_by_chunk_ids(COLLECTION, ["S01E02/chunk_00001"]) == 1, "delete_by_chunk_ids")
        info = await db.get_collection_info(COLLECTION)
        check(info["record_count"] == 3, "record_count == 3 after delete")

        check(await db.search_by_vector("does_not_exist", [1.0, 0.0, 0.0, 0.0]) == [],
            "search on a missing collection returns []")
    finally:
        await db.delete_collection(COLLECTION)                      # always clean up
        await db.disconnect()


def main() -> int:
    p = argparse.ArgumentParser(description="Qdrant provider smoke test")
    p.add_argument("--url", help="Qdrant server URL (overrides VECTOR_DB_URL)")
    p.add_argument("--path", help="Local Qdrant folder or ':memory:' (overrides VECTOR_DB_PATH)")
    args = p.parse_args()

    overrides = {"VECTOR_DB_BACKEND": "QDRANT"}
    if args.url:
        overrides["VECTOR_DB_URL"] = args.url
    if args.path:
        overrides["VECTOR_DB_PATH"] = args.path
        overrides["VECTOR_DB_URL"] = ""
    settings = get_settings().model_copy(update=overrides)

    try:
        asyncio.run(run(settings))
    except Exception as e:
        print(f"\nQdrant test FAILED: {type(e).__name__}: {e}")
        return 1
    print("\nAll Qdrant checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())