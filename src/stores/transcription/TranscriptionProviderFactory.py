from models.enums import TranscriptionEnums
from .providers import FasterWhisperProvider


class TranscriptionProviderFactory:
    def __init__(self, config):
        self.config = config

    def create(self, provider_name: str = None):
        name = (provider_name or self.config.TRANSCRIPTION_BACKEND).upper()
        if name == TranscriptionEnums.FASTER_WHISPER.value:
            return FasterWhisperProvider(
                model_name=self.config.WHISPER_MODEL,
                device=self.config.WHISPER_DEVICE,
                compute_type=self.config.WHISPER_COMPUTE_TYPE,
                beam_size=self.config.WHISPER_BEAM_SIZE,
            )
        raise ValueError(f"Unsupported transcription backend: {name}")
