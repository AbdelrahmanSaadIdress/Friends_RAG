import gc
import logging

from ..VLMInterface import VLMInterface

logger = logging.getLogger("videorag.vlm")


class QwenVLLMProvider(VLMInterface):
    """Qwen3-VL served in-process through vLLM."""

    def __init__(self, model_id: str, dtype: str = "half", max_model_len: int = 10000,
                 gpu_memory_utilization: float = 0.90, enforce_eager: bool = True,
                 enable_prefix_caching: bool = True, seed: int = 0,
                 temperature: float = 0.2, top_p: float = 0.95, top_k: int = 50,
                 max_tokens: int = 1200):
        self.model_id = model_id
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.enforce_eager = enforce_eager
        self.enable_prefix_caching = enable_prefix_caching
        self.seed = seed
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens

        self._processor = None
        self._llm = None
        self._sampling_params = None

    def load(self) -> None:
        if self._llm is not None:
            return
        # lazy imports: keep the rest of the project importable without a GPU stack
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        logger.info("Loading VLM: %s", self.model_id)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._llm = LLM(
            model=self.model_id,
            dtype=self.dtype,
            max_model_len=self.max_model_len,
            enforce_eager=self.enforce_eager,
            enable_prefix_caching=self.enable_prefix_caching,
            gpu_memory_utilization=self.gpu_memory_utilization,
            seed=self.seed,
        )
        self._sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            top_k=self.top_k,
        )

    def _prepare_inputs(self, messages: list) -> dict:
        """Build the vLLM input dict for Qwen3-VL."""
        from qwen_vl_utils import process_vision_info

        prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            image_patch_size=self._processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=True,
        )

        mm_data = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs

        return {
            "prompt": prompt,
            "multi_modal_data": mm_data,
            "mm_processor_kwargs": video_kwargs,
        }

    def generate(self, messages: list) -> str:
        self.load()
        inputs = self._prepare_inputs(messages)
        outputs = self._llm.generate(
            inputs, sampling_params=self._sampling_params, use_tqdm=False
        )
        return outputs[0].outputs[0].text.strip()

    def close(self) -> None:
        self._llm = None
        self._processor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
