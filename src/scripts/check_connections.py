"""Smoke-test every configured backend (replaces the Neo4jClient `__main__` block).

Run from `src/`:

    python -m scripts.check_connections              # all
    python -m scripts.check_connections llm vectordb # some
"""
import asyncio
import sys

from dotenv import load_dotenv

load_dotenv()

from helpers import get_settings                                       # noqa: E402
from utils.logging_setup import setup_logging                          # noqa: E402

CHECKS = ("llm", "vectordb", "graphdb")


def check_llm(settings, log) -> None:
    from stores.llm.LLMProviderFactory import LLMProviderFactory
    factory = LLMProviderFactory(settings)

    generator = factory.create_generation()
    reply = generator.generate_text("Reply with the single word: ok", max_output_tokens=16)
    log.info("LLM generation [%s/%s]: %r", settings.GENERATION_BACKEND,
             settings.GENERATION_MODEL_ID, reply)

    embedder = factory.create_embedding()
    vector = embedder.embed_text("hello world")
    log.info("LLM embedding  [%s/%s]: dim=%d", settings.EMBEDDING_BACKEND,
             settings.EMBEDDING_MODEL_ID, len(vector))
    if len(vector) != settings.EMBEDDING_MODEL_SIZE:
        raise ValueError(f"EMBEDDING_MODEL_SIZE={settings.EMBEDDING_MODEL_SIZE} but the "
                         f"model returns {len(vector)} dimensions")


async def _check_vectordb(settings, log) -> None:
    from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
    db = VectorDBProviderFactory(settings).create()
    await db.connect()
    try:
        log.info("Vector DB [%s]: collections=%s", settings.VECTOR_DB_BACKEND,
                 await db.list_all_collections())
    finally:
        await db.disconnect()


def check_vectordb(settings, log) -> None:
    asyncio.run(_check_vectordb(settings, log))


def check_graphdb(settings, log) -> None:
    from stores.graphdb.GraphDBProviderFactory import GraphDBProviderFactory
    graph = GraphDBProviderFactory(settings).create()
    try:
        if not graph.verify_connection():
            raise ConnectionError("Neo4j did not answer 'RETURN 1'")
        log.info("Neo4j: connection verified")
        log.info("Neo4j schema:\n%s", graph.get_schema())
    finally:
        graph.close()


def main(argv=None) -> int:
    names = list(argv if argv is not None else sys.argv[1:]) or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(f"Unknown check(s): {unknown}. Choose from {CHECKS}")
        return 2

    settings = get_settings()
    log = setup_logging(settings.LOG_LEVEL, None)
    runners = {"llm": check_llm, "vectordb": check_vectordb, "graphdb": check_graphdb}

    failed = 0
    for name in names:
        try:
            runners[name](settings, log)
            log.info("✓ %s OK", name)
        except Exception as e:
            failed += 1
            log.error("✗ %s FAILED: %s", name, e)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
