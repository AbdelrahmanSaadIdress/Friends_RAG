
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file="src/.env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Application ──
    APP_NAME: str = "video-rag"
    APP_VERSION: str = "0.1"

    # ── Paths ──
    VIDEOS_DIR: str = "data/videos"
    OUTPUT_DIR: str = "data/episodes_splitted"
    META_DIR: str = "data/meta"

    # ── Ingestion ──
    CHUNK_DURATION: int = 60
    REENCODE_CHUNKS: bool = False
    FFMPEG_BIN: str = "ffmpeg"
    FFPROBE_BIN: str = "ffprobe"
    SKIP_EXISTING: bool = True
    VIDEO_EXTENSIONS: str = ".mp4"

    # ── Transcription ──
    TRANSCRIPTION_BACKEND: str = "FASTER_WHISPER"
    WHISPER_MODEL: str = "base"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    WHISPER_BEAM_SIZE: int = 5

    # ── Vision-Language Model ──
    VLM_BACKEND: str = "QWEN_VLLM"
    VLM_MODEL_ID: str = "Qwen/Qwen3-VL-4B-Instruct"
    VLM_DTYPE: str = "half"
    VLM_MAX_MODEL_LEN: int = 10000
    VLM_GPU_MEMORY_UTILIZATION: float = 0.90
    VLM_ENFORCE_EAGER: bool = True
    VLM_ENABLE_PREFIX_CACHING: bool = True
    VLM_SEED: int = 0
    VLM_TEMPERATURE: float = 0.2
    VLM_TOP_P: float = 0.95
    VLM_TOP_K: int = 50
    VLM_MAX_TOKENS: int = 1200
    VLM_VIDEO_FPS: float = 1.0
    VLM_VIDEO_FRAME_SIZE: int = 448

    # ── Runtime ──
    VLLM_DISABLE_MULTIPROCESSING: bool = True
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "video_processing.log"

    # ── Prompt Templates ──
    TEMPLATE_LANGUAGE: str = "en"
    TEMPLATE_DEFAULT_LANGUAGE: str = "en"

    # ── LangSmith ──
    LANGSMITH_API_KEY: Optional[str] = None
    LANGSMITH_TRACING: bool = True
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGSMITH_PROJECT: str = "Friends_RAG"

    # ── LLM / Embedding Backends ──
    GENERATION_BACKEND: str = "COHERE"
    EMBEDDING_BACKEND: str = "COHERE"
    EMBEDDING_BATCH_SIZE: int = 10


    # ── Evaluation LLM ──
    EVAL_LLM_MODEL_ID: str = "command-a-vision-07-2025"
    EVAL_LLM_API_KEY: Optional[str] = None
    EVAL_LLM_API_URL: Optional[str] = None
    EVAL_MAX_QUESTIONS: int = 50
    EVAL_MIN_CHUNK_CHARS: int = 300
    EVAL_CONCURRENCY: int = 4

    # ── API Credentials ──
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_API_URL: str = "https://openrouter.ai/api/v1"
    COHERE_API_KEY: Optional[str] = None

    # ── Generation / Embedding Models ──
    GENERATION_MODEL_ID: str = "command-a-vision-07-2025"
    EMBEDDING_MODEL_ID: str = "embed-english-light-v3.0"
    EMBEDDING_MODEL_SIZE: int = 384

    # ── Generation Parameters ──
    INPUT_DAFAULT_MAX_CHARACTERS: int = 20000
    GENERATION_DAFAULT_MAX_TOKENS: int = 20000
    GENERATION_DAFAULT_TEMPERATURE: float = 0.1

    # ── PostgreSQL ──
    POSTGRES_PASSWORD: str = "PASSWORD"
    POSTGRES_USER: str = "USR"
    POSTGRES_DB: str = "minirag"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    # ── Vector Database ──
    VECTOR_DB_BACKEND_LITERAL: list[str] = ["QDRANT", "PGVECTOR"]
    VECTOR_DB_BACKEND: str = "QDRANT"
    VECTOR_DB_COLLECTION: str ="video_chunks"
    VECTOR_DB_URL: str = "http://localhost:6333"
    VECTOR_DB_API_KEY: Optional[str] = None
    VECTOR_DB_PATH: str = "embeddings"
    VECTOR_DB_DISTANCE_METHOD: str = "cosine"

    VECTOR_DB_INDEX_METHOD_LITERAL: list[str] = ["hnsw", "ivfflat"]
    VECTOR_DB_INDEX_METHOD: str = "hnsw"
    VECTOR_DB_PGVEC_INDEX_THRESHOLD: int = 100

    # ── graph database ──
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = ""
    NEO4J_DATABASE: str = "neo4j"


    # ── Properties ──
    @property
    def video_extensions(self) -> tuple:
        return tuple(
            e.strip().lower()
            for e in self.VIDEO_EXTENSIONS.split(",")
            if e.strip()
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
