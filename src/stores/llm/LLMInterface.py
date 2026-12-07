from abc import ABC, abstractmethod
from typing import List, Optional


class LLMInterface(ABC):
    """Text generation + embeddings behind one provider-agnostic contract."""

    @abstractmethod
    def set_generation_model(self, model_id: str) -> None: ...

    @abstractmethod
    def set_embedding_model(self, model_id: str, embedding_size: int) -> None: ...

    @abstractmethod
    def generate_text(self, message: str, chat_history: Optional[list] = None,
                      max_output_tokens: Optional[int] = None,
                      temperature: Optional[float] = None) -> str: ...

    @abstractmethod
    async def agenerate_text(self, message: str, chat_history: Optional[list] = None,
                             max_output_tokens: Optional[int] = None,
                             temperature: Optional[float] = None) -> str: ...

    @abstractmethod
    def embed_text(self, text: str, document_type: Optional[str] = None) -> List[float]: ...

    @abstractmethod
    def embed_texts(self, texts: List[str],
                    document_type: Optional[str] = None) -> List[List[float]]: ...

    @abstractmethod
    async def aembed_texts(self, texts: List[str],
                           document_type: Optional[str] = None) -> List[List[float]]: ...

    @abstractmethod
    def construct_prompt(self, message: str, role: str) -> dict: ...
