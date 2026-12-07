from models.enums import VLMEnums
from .providers import QwenVLLMProvider


class VLMProviderFactory:
    def __init__(self, config):
        self.config = config

    def create(self, provider_name: str = None):
        name = (provider_name or self.config.VLM_BACKEND).upper()
        c = self.config
        if name == VLMEnums.QWEN_VLLM.value:
            return QwenVLLMProvider(
                model_id=c.VLM_MODEL_ID,
                dtype=c.VLM_DTYPE,
                max_model_len=c.VLM_MAX_MODEL_LEN,
                gpu_memory_utilization=c.VLM_GPU_MEMORY_UTILIZATION,
                enforce_eager=c.VLM_ENFORCE_EAGER,
                enable_prefix_caching=c.VLM_ENABLE_PREFIX_CACHING,
                seed=c.VLM_SEED,
                temperature=c.VLM_TEMPERATURE,
                top_p=c.VLM_TOP_P,
                top_k=c.VLM_TOP_K,
                max_tokens=c.VLM_MAX_TOKENS,
            )
        raise ValueError(f"Unsupported VLM backend: {name}")
