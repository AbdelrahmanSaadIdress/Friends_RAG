from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "video-rag"
    APP_VERSION: str = "0.1"

    # ── paths (absolute, or relative to src/) ──
    VIDEOS_DIR: str = "data/videos"
    OUTPUT_DIR: str = "data/episodes_splitted"
    META_DIR: str = "data/meta"            # character reference images: "<Name>.png"

    # ── ingestion ──
    CHUNK_DURATION: int = 60                 # seconds
    REENCODE_CHUNKS: bool = False            # False = fast stream copy (cuts on keyframes)
    FFMPEG_BIN: str = "ffmpeg"
    FFPROBE_BIN: str = "ffprobe"
    SKIP_EXISTING: bool = True               # resume: skip work that is already on disk
    VIDEO_EXTENSIONS: str = ".mp4"           # comma separated

    # ── transcription ──
    TRANSCRIPTION_BACKEND: str = "FASTER_WHISPER"
    WHISPER_MODEL: str = "base"
    WHISPER_DEVICE: str = "cpu"              # cpu | cuda
    WHISPER_COMPUTE_TYPE: str = "int8"       # int8 | float16 | ...
    WHISPER_BEAM_SIZE: int = 5

    # ── vision-language model ──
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
    VLM_VIDEO_FRAME_SIZE: int = 448          # frames are resized to NxN

    # ── runtime ──
    VLLM_DISABLE_MULTIPROCESSING: bool = True  # errors surface in the main process
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "video_processing.log"

    # ── prompt templates ──
    TEMPLATE_LANGUAGE: str = "en"
    TEMPLATE_DEFAULT_LANGUAGE: str = "en"

    @property
    def video_extensions(self) -> tuple:
        return tuple(e.strip().lower() for e in self.VIDEO_EXTENSIONS.split(",") if e.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
