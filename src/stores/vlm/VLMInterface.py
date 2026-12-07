from abc import ABC, abstractmethod


class VLMInterface(ABC):
    """Vision-language model contract. `messages` use the chat format with
    text / image / video content parts."""

    model_id: str = ""

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def generate(self, messages: list) -> str:
        ...

    def close(self) -> None:
        """Free GPU memory (optional)."""
