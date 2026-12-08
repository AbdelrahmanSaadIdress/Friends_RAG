from typing import Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .LangChainProvider import LangChainProvider


class OpenAIProvider(LangChainProvider):
    """langchain-openai. `api_url` also targets OpenAI-compatible servers
    (OpenRouter, vLLM, Ollama, ...)."""

    def __init__(self, api_key: str, api_url: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.api_key = api_key
        self.api_url = api_url or None

    def _build_chat(self, model_id: str, temperature: float, max_tokens: int):
        self.client = ChatOpenAI(model=model_id, api_key=self.api_key, base_url=self.api_url,
                          temperature=temperature, max_tokens=max_tokens)
        return self.client

    def _build_embeddings(self, model_id: str):
        return OpenAIEmbeddings(
            model=model_id, api_key=self.api_key, base_url=self.api_url,
            # the token-length pre-check only understands OpenAI's own models
            check_embedding_ctx_length=self.api_url is None,
        )
