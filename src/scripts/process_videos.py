"""CLI entry point: replaces the notebook cells.

Run from the `src/` directory:

    python -m scripts.process_videos --videos-dir /data/episodes --stages split transcribe
    python -m scripts.process_videos --stages caption --limit 2
"""
import argparse
import sys

from dotenv import load_dotenv

load_dotenv()

from helpers import get_settings                                  # noqa: E402
from utils.logging_setup import setup_logging                     # noqa: E402
from utils.runtime import configure_runtime                       # noqa: E402
from models.enums import StageEnums                               # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Video ingestion: split, transcribe, caption.")
    p.add_argument("--videos-dir", help="Folder with source videos (overrides VIDEOS_DIR)")
    p.add_argument("--output-dir", help="Where chunks and captions are written (overrides OUTPUT_DIR)")
    p.add_argument("--meta-dir", help="Character reference images (overrides META_DIR)")
    p.add_argument("--chunk-duration", type=int, help="Chunk length in seconds")
    p.add_argument("--stages", nargs="+", choices=[s.value for s in StageEnums],
                   default=[s.value for s in StageEnums],
                   help="Stages to run (default: all)")
    p.add_argument("--limit", type=int, help="Process only the first N videos")
    p.add_argument("--no-skip-existing", action="store_true",
                   help="Recompute everything, ignoring results already on disk")
    p.add_argument("--log-level", help="DEBUG | INFO | WARNING")
    return p.parse_args(argv)


def build_settings(args):
    overrides = {}
    if args.videos_dir:
        overrides["VIDEOS_DIR"] = args.videos_dir
    if args.output_dir:
        overrides["OUTPUT_DIR"] = args.output_dir
    if args.meta_dir:
        overrides["META_DIR"] = args.meta_dir
    if args.chunk_duration:
        overrides["CHUNK_DURATION"] = args.chunk_duration
    if args.no_skip_existing:
        overrides["SKIP_EXISTING"] = False
    if args.log_level:
        overrides["LOG_LEVEL"] = args.log_level
    return get_settings().model_copy(update=overrides)


def main(argv=None) -> int:
    args = parse_args(argv)
    settings = build_settings(args)
    logger = setup_logging(settings.LOG_LEVEL, settings.LOG_FILE)
    configure_runtime(settings)

    # heavy imports happen after the runtime environment is configured
    from controllers import (VideoController, SubtitleController,
                             CaptionController, PipelineController)
    from stores.transcription.TranscriptionProviderFactory import TranscriptionProviderFactory
    from stores.vlm.VLMProviderFactory import VLMProviderFactory
    from stores.vlm.templates import TemplateParser

    stages = set(args.stages)
    video_controller = VideoController(settings)
    videos = video_controller.discover_videos()
    if args.limit:
        videos = videos[: args.limit]
    logger.info("Found %d videos | stages=%s", len(videos), sorted(stages))

    transcriber = None
    if StageEnums.TRANSCRIBE.value in stages:
        transcriber = TranscriptionProviderFactory(settings).create()

    caption_controller, vlm_client = None, None
    if StageEnums.CAPTION.value in stages:
        vlm_client = VLMProviderFactory(settings).create()
        template_parser = TemplateParser(settings.TEMPLATE_LANGUAGE,
                                         settings.TEMPLATE_DEFAULT_LANGUAGE)
        caption_controller = CaptionController(vlm_client, template_parser, settings)

    pipeline = PipelineController(
        video_controller=video_controller,
        subtitle_controller=SubtitleController(settings),
        transcriber=transcriber,
        caption_controller=caption_controller,
        settings=settings,
    )

    try:
        summaries = pipeline.run(videos, stages)
    finally:
        if vlm_client is not None:
            vlm_client.close()

    failed = sum(s.failed for s in summaries)
    logger.info("=" * 70)
    for s in summaries:
        logger.info("%-40s chunks=%-4d captioned=%-4d skipped=%-4d failed=%d",
                    s.episode, s.chunks, s.captioned, s.skipped, s.failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
