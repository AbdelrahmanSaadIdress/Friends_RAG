import logging

from models.schemas import SubtitleSegment, TranscriptionResult
from ..TranscriptionInterface import TranscriptionInterface

logger = logging.getLogger("videorag.transcription")


class FasterWhisperProvider(TranscriptionInterface):
    def __init__(self, model_name: str = "base", device: str = "cpu",
                 compute_type: str = "int8", beam_size: int = 5):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel   # lazy: heavy import

        logger.info("Loading Whisper '%s' (device=%s, compute_type=%s)",
                    self.model_name, self.device, self.compute_type)
        self._model = WhisperModel(
            self.model_name, device=self.device, compute_type=self.compute_type
        )

    def transcribe(self, media_path: str) -> TranscriptionResult:
        self.load()
        logger.info("Transcribing: %s", media_path)
        segments, info = self._model.transcribe(media_path, beam_size=self.beam_size)

        out = []
        for seg in segments:                       # lazy generator
            text = seg.text.strip()
            if not text:
                continue
            out.append(SubtitleSegment(start=seg.start, end=seg.end, text=text))
            if len(out) % 100 == 0:
                logger.info("Transcribed %d segments...", len(out))

        logger.info("Transcription done: %d segments, language=%s", len(out), info.language)
        return TranscriptionResult(segments=out, language=info.language)
