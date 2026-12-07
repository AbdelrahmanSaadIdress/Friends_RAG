import os
from pathlib import Path

from .VectorDBEnums import VectorDBEnums

_SRC_DIR = Path(__file__).resolve().parents[2]


def _resolve(path: str) -> str:
    """':memory:' and absolute paths are kept; relative ones resolve against src/."""
    if not path or path == ":memory:" or os.path.isabs(path):
        return path
    return str(_SRC_DIR / path)


class VectorDBProviderFactory:
    def __init__(self, config):
        self.config = config

    def create(self, provider_name: str = None):
        name = (provider_name or self.config.VECTOR_DB_BACKEND or "").upper()
        c = self.config

        if name == VectorDBEnums.QDRANT.value:
            from .providers.QdrantDBProvider import QdrantDBProvider
            return QdrantDBProvider(
                db_path=_resolve(c.VECTOR_DB_PATH),
                distance_method=c.VECTOR_DB_DISTANCE_METHOD,
                url=c.VECTOR_DB_URL or None,
                api_key=c.VECTOR_DB_API_KEY or None,
            )

        if name == VectorDBEnums.PGVECTOR.value:
            if not c.POSTGRES_PASSWORD:
                raise ValueError("POSTGRES_PASSWORD is not set")
            from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
            from sqlalchemy.orm import sessionmaker
            from .providers.PGVectorProvider import PgVectorProvider

            url = (f"postgresql+asyncpg://{c.POSTGRES_USER}:{c.POSTGRES_PASSWORD}"
                   f"@{c.POSTGRES_HOST}:{c.POSTGRES_PORT}/{c.POSTGRES_DB}")
            engine = create_async_engine(url)
            session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
            return PgVectorProvider(
                session_factory=session_factory,
                distance_method=c.VECTOR_DB_DISTANCE_METHOD,
                index_method=c.VECTOR_DB_INDEX_METHOD,
                index_threshold=c.VECTOR_DB_PGVEC_INDEX_THRESHOLD,
            )

        raise ValueError(f"Unsupported vector database provider: {provider_name!r}")
