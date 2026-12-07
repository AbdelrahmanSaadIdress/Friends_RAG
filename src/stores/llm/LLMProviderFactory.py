from .LLMEnums import LLMEnums


class LLMProviderFactory:
    """Builds a provider for one role. Generation and embeddings can use different
    backends (e.g. OpenAI chat + Cohere embeddings): call create() once per backend."""

    def __init__(self, config):
        self.config = config

    def create(self, provider_name: str):
        name = (provider_name or "").upper()
        c = self.config
        common = dict(
            default_generation_max_output_tokens=c.GENERATION_DEFAULT_MAX_TOKENS,
            default_generation_temperature=c.GENERATION_DEFAULT_TEMPERATURE,
            embedding_batch_size=c.EMBEDDING_BATCH_SIZE,
        )

        if name == LLMEnums.OPENAI.value:
            if not c.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not set")
            from .providers.OpenAIProvider import OpenAIProvider
            return OpenAIProvider(api_key=c.OPENAI_API_KEY, api_url=c.OPENAI_API_URL, **common)

        if name == LLMEnums.COHERE.value:
            if not c.COHERE_API_KEY:
                raise ValueError("COHERE_API_KEY is not set")
            from .providers.CohereProvider import CohereProvider
            return CohereProvider(api_key=c.COHERE_API_KEY, **common)

        raise ValueError(f"Unsupported LLM provider: {provider_name!r}")

    def create_generation(self):
        provider = self.create(self.config.GENERATION_BACKEND)
        provider.set_generation_model(self.config.GENERATION_MODEL_ID)
        return provider

    def create_embedding(self):
        provider = self.create(self.config.EMBEDDING_BACKEND)
        provider.set_embedding_model(self.config.EMBEDDING_MODEL_ID,
                                     self.config.EMBEDDING_MODEL_SIZE)
        return provider
