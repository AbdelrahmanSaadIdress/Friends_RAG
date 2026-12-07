import logging
from abc import abstractmethod
from typing import List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..LLMEnums import DocumentTypeEnum, RoleEnums
from ..LLMInterface import LLMInterface

logger = logging.getLogger("videorag.llm")

_MESSAGE_CLASSES = {
    RoleEnums.SYSTEM.value: SystemMessage,
    RoleEnums.USER.value: HumanMessage,
    RoleEnums.ASSISTANT.value: AIMessage,
}


class LangChainProvider(LLMInterface):
    """Shared behaviour for providers built on LangChain chat / embedding models.

    Subclasses only say how to build the two LangChain objects.
    """

    def __init__(self, default_generation_max_output_tokens: Optional[int] = None,
                default_generation_temperature: Optional[float] = None,
                embedding_batch_size: int = 32):
        self.default_generation_max_output_tokens = default_generation_max_output_tokens or 512
        self.default_generation_temperature = (
            0.1 if default_generation_temperature is None else default_generation_temperature)
        self.embedding_batch_size = max(1, embedding_batch_size or 32)

        self.generation_model_id: Optional[str] = None
        self.embedding_model_id: Optional[str] = None
        self.embedding_size: Optional[int] = None

        self._chat_cache: dict = {}
        self._embeddings = None

    # ── provider hooks ──

    @abstractmethod
    def _build_chat(self, model_id: str, temperature: float, max_tokens: int):
        """Return a LangChain BaseChatModel."""

    @abstractmethod
    def _build_embeddings(self, model_id: str):
        """Return a LangChain Embeddings object."""

    # ── configuration ──

    def set_generation_model(self, model_id: str) -> None:
        self.generation_model_id = model_id
        self._chat_cache.clear()

    def set_embedding_model(self, model_id: str, embedding_size: int) -> None:
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size
        self._embeddings = None

    # ── generation ──

    def construct_prompt(self, message: str, role: str) -> dict:
        return {"role": role, "content": message}

    def _chat_model(self, temperature: Optional[float], max_tokens: Optional[int]):
        if not self.generation_model_id:
            raise RuntimeError(f"{type(self).__name__}: generation model is not set "
                            "(call set_generation_model)")
        temperature = self.default_generation_temperature if temperature is None else temperature
        max_tokens = max_tokens or self.default_generation_max_output_tokens
        key = (self.generation_model_id, temperature, max_tokens)
        if key not in self._chat_cache:
            self._chat_cache[key] = self._build_chat(*key)
        return self._chat_cache[key]

    @staticmethod
    def _to_messages(message: str, chat_history: Optional[list]) -> list:
        """Convert chat history + the new user message into LangChain messages.
        The caller's list is never modified.
        """
        messages = []

        for turn in chat_history or []:
            role = turn.get("role")
            content = turn.get("content", "")

            message_class = _MESSAGE_CLASSES.get(role)

            if message_class is None:
                logger.warning("Unknown message role '%s'. Skipping turn.", role)
                continue

            messages.append(message_class(content=content))

        # Append the new user message
        messages.append(HumanMessage(content=message))

        return messages