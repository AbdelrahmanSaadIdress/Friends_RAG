import os


def configure_runtime(settings) -> None:
    """Environment tweaks that must be applied before vLLM / PyAV are used.

    - VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps vLLM in-process so errors are visible.
    - HF_HUB_ENABLE_HF_TRANSFER=0 avoids failures when hf_transfer is not installed.
    - PyAV patch: some PyAV versions reject the `metadata_errors` kwarg that
      qwen-vl-utils passes to av.open.
    """
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    if settings.VLLM_DISABLE_MULTIPROCESSING:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    _patch_av_open()


def _patch_av_open() -> None:
    try:
        import av
    except ImportError:
        return
    if getattr(av.open, "_videorag_patched", False):
        return

    original_open = av.open

    def patched_open(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return original_open(*args, **kwargs)

    patched_open._videorag_patched = True
    av.open = patched_open
