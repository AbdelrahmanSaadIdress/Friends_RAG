import asyncio
import hashlib
import logging
import threading
from typing import List, Optional

from stores.llm.LLMEnums import DocumentTypeEnum

logger = logging.getLogger("videorag.index")


def build_chunk_id(text: str, metadata: Optional[dict]) -> str:
    """Deterministic id, so re-running the indexer overwrites instead of duplicating.

    Built from the *position* of the text (episode, type, group, chunk, piece),
    never from its content: LLM summaries differ on every run, so a content hash
    would create a new record each time.
    Example: "1x01 - The One .../caption/g0/c3/p0"
    """
    m = metadata or {}
    parts = []
    if m.get("video_name") is not None:
        parts.append(str(m["video_name"]))
    if m.get("type") is not None:
        parts.append(str(m["type"]))
    positional = False
    for key, prefix in (("group_index", "g"), ("chunk_index", "c"), ("chunk_id", "p")):
        if m.get(key) is not None:
            parts.append(f"{prefix}{m[key]}")
            positional = True
    if not positional:                       # nothing to tell two texts apart: fall back to content
        parts.append("h" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16])
    return "/".join(parts)


class VectorIndexController:
    """Embeds texts and upserts them into the vector DB, behind one synchronous call:

        indexer.index_chunks(texts, metadatas=[...])

    The vector DB providers are async. This class runs them on one private event
    loop (in a background thread) so synchronous code, scripts and notebooks can
    use them without managing loops, and the DB client always sees the same loop.
    """

    def __init__(self, vector_db, embedder, collection_name: str, embedding_size: int):
        self.vector_db = vector_db
        self.embedder = embedder
        self.collection_name = collection_name
        self.embedding_size = embedding_size

        self._ready = False
        self._closed = False
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever,
                                        name="vector-index-loop", daemon=True)
        self._thread.start()

    @classmethod
    def from_settings(cls, settings) -> "VectorIndexController":
        from stores.llm.LLMProviderFactory import LLMProviderFactory
        from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory

        return cls(
            vector_db=VectorDBProviderFactory(settings).create(),
            embedder=LLMProviderFactory(settings).create_embedding(),
            collection_name=getattr(settings, "VECTOR_DB_COLLECTION", "video_chunks"),
            embedding_size=settings.EMBEDDING_MODEL_SIZE,
        )

    # ── async plumbing ──

    def _run(self, coro):
        if self._closed:
            coro.close()
            raise RuntimeError("VectorIndexController is closed")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    async def _ensure_ready(self) -> None:
        if not self._ready:
            await self.vector_db.connect()
            await self.vector_db.create_collection(self.collection_name, self.embedding_size)
            self._ready = True

    async def _upsert(self, ids, texts, vectors, metadatas) -> bool:
        await self._ensure_ready()
        return await self.vector_db.insert_many(
            self.collection_name, chunk_ids=ids, texts=texts,
            vectors=vectors, metadata=metadatas)

    # ── public API ──

    def index_chunks(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> int:
        """Embed `texts` and upsert them with their metadata. Returns how many were stored.

        Blank texts are skipped. Raises instead of failing silently: a lost batch
        would otherwise only show up later as missing answers.
        """
        print("first"*20)
        metadatas = metadatas if metadatas is not None else [None] * len(texts)
        if len(metadatas) != len(texts):
            raise ValueError(f"texts ({len(texts)}) and metadatas ({len(metadatas)}) differ in length")
        print("//////////////////\\\\\\\\\\\\\\"*50)
        items = [(t, m) for t, m in zip(texts, metadatas) if t and t.strip()]
        if len(items) < len(texts):
            logger.info("Skipping %d blank text(s)", len(texts) - len(items))
        if not items:
            return 0

        kept_texts = [t for t, _ in items]
        kept_metas = [dict(m or {}) for _, m in items]
        ids = [build_chunk_id(t, m) for t, m in items]

        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"Duplicate chunk ids in one batch (one would overwrite the other): "
                             f"{duplicates[:3]}")

        vectors = self.embedder.embed_texts(kept_texts, DocumentTypeEnum.DOCUMENT.value)

        print(vectors)
        print("//////////////////\\\\\\\\\\\\\\"*50)

        if len(vectors) != len(kept_texts):
            raise RuntimeError(f"Embedder returned {len(vectors)} vectors for {len(kept_texts)} texts")
        if len(vectors[0]) != self.embedding_size:
            raise ValueError(
                f"Embedding model returns {len(vectors[0])} dimensions but EMBEDDING_MODEL_SIZE="
                f"{self.embedding_size}. Fix the setting (and recreate the collection if it exists).")

        if not self._run(self._upsert(ids, kept_texts, vectors, kept_metas)):
            raise RuntimeError(
                f"Vector DB rejected the upsert into '{self.collection_name}' "
                "(see the log above; a common cause is a collection created with another vector size)")
        logger.info("Indexed %d chunk(s) into '%s'", len(ids), self.collection_name)
        return len(ids)

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._ready:
                self._run(self.vector_db.disconnect())
        finally:
            self._closed = True
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
            if not self._thread.is_alive():
                self._loop.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False