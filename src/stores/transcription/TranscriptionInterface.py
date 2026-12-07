from abc import ABC, abstractmethod

from models.schemas import TranscriptionResult


class TranscriptionInterface(ABC):
    """Speech-to-text contract. Providers load their model lazily."""

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def transcribe(self, media_path: str) -> TranscriptionResult:
        ...
