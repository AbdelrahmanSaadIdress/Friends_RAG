from langchain_cohere import ChatCohere, CohereEmbeddings

from .LangChainProvider import LangChainProvider

COHERE_MAX_OUTPUT_TOKENS = 8192


class CohereProvider(LangChainProvider):
    """langchain-cohere. CohereEmbeddings picks the right `input_type`
    (search_document / search_query) from embed_documents / embed_query."""

    def __init__(self, api_key: str, **kwargs):
        super().__init__(**kwargs)
        self.api_key = api_key

    def _build_chat(self, model_id: str, temperature: float, max_tokens: int):
        self.client = ChatCohere(model=model_id, cohere_api_key=self.api_key,
                          temperature=temperature)
        # ChatCohere has no `max_tokens` field (a constructor value is silently
        # dropped), so the limit must be bound onto each request instead.
        return self.client.bind(max_tokens=min(int(max_tokens), COHERE_MAX_OUTPUT_TOKENS))

    def _build_embeddings(self, model_id: str):
        return CohereEmbeddings(model=model_id, cohere_api_key=self.api_key)
