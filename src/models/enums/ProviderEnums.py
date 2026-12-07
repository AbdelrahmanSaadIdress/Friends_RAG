from enum import Enum


class TranscriptionEnums(Enum):
    FASTER_WHISPER = "FASTER_WHISPER"


class VLMEnums(Enum):
    QWEN_VLLM = "QWEN_VLLM"


class StageEnums(Enum):
    SPLIT = "split"
    TRANSCRIBE = "transcribe"
    CAPTION = "caption"
