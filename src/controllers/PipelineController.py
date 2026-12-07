import json
import logging
import os
from typing import Iterable, List, Optional, Set

from models.enums import StageEnums
from models.schemas import ChunkCaption, EpisodeSummary
from .BaseController import BaseController
from .CaptionController import CaptionController
from .SubtitleController import SubtitleController
from .VideoController import VideoController

logger = logging.getLogger("videorag.pipeline")

ALL_STAGES = tuple(s.value for s in StageEnums)


class PipelineController(BaseController):
    """Orchestrates split -> transcribe -> caption for each episode.

    Every step is resumable: with SKIP_EXISTING on, work already on disk is reused.
    A failing chunk is logged and counted; it does not abort the episode.
    """

    def __init__(self, video_controller: VideoController,
                 subtitle_controller: SubtitleController,
                 transcriber=None,
                 caption_controller: Optional[CaptionController] = None,
                 settings=None):
        super().__init__(settings)
        self.video_controller = video_controller
        self.subtitle_controller = subtitle_controller
        self.transcriber = transcriber
        self.caption_controller = caption_controller

    @staticmethod
    def episode_name(video_path: str) -> str:
        return os.path.splitext(os.path.basename(video_path))[0]

    def run(self, video_paths: Iterable[str],
            stages: Iterable[str] = ALL_STAGES) -> List[EpisodeSummary]:
        stages = set(stages)
        video_paths = list(video_paths)
        if not video_paths:
            logger.warning("No videos to process.")
            return []

        summaries = []
        for n, path in enumerate(video_paths, start=1):
            logger.info("=" * 70)
            logger.info("[EPISODE %d/%d] %s", n, len(video_paths), os.path.basename(path))
            try:
                summaries.append(self.process_episode(path, stages))
            except Exception:
                logger.exception("Episode failed: %s", path)
                summaries.append(EpisodeSummary(episode=self.episode_name(path), failed=1))
        return summaries

    def process_episode(self, video_path: str, stages: Set[str]) -> EpisodeSummary:
        episode = self.episode_name(video_path)
        episode_dir = os.path.join(self.output_root, episode)
        os.makedirs(episode_dir, exist_ok=True)

        duration = self.video_controller.probe_duration(video_path)
        chunks = self.video_controller.plan_chunks(episode_dir, duration)
        logger.info("Duration %.1fs -> %d chunks", duration, len(chunks))
        summary = EpisodeSummary(episode=episode, chunks=len(chunks))

        if StageEnums.SPLIT.value in stages:
            self.video_controller.split_episode(video_path, chunks)

        if StageEnums.TRANSCRIBE.value in stages:
            transcript = self._ensure_transcript(video_path, episode_dir)
            summary.language = transcript.language
            self.subtitle_controller.write_chunk_subtitles(chunks, transcript.segments)

        if StageEnums.CAPTION.value in stages:
            self._caption_chunks(episode, episode_dir, chunks, summary)

        logger.info("[EPISODE] %s | captioned=%d skipped=%d failed=%d",
                    episode, summary.captioned, summary.skipped, summary.failed)
        return summary

    def _ensure_transcript(self, video_path: str, episode_dir: str):
        sc = self.subtitle_controller
        if self.app_settings.SKIP_EXISTING:
            cached = sc.load_transcript(episode_dir)
            if cached is not None:
                logger.info("[TRANSCRIBE] using cached transcript")
                return cached
        if self.transcriber is None:
            raise RuntimeError("Transcription stage requested but no transcriber configured")
        result = self.transcriber.transcribe(video_path)
        sc.save_transcript(episode_dir, result)
        return result

    def _caption_chunks(self, episode, episode_dir, chunks, summary: EpisodeSummary) -> None:
        cc = self.caption_controller
        if cc is None:
            raise RuntimeError("Caption stage requested but no caption controller configured")

        captions: List[ChunkCaption] = []
        for chunk in chunks:
            try:
                existing = cc.load(chunk) if self.app_settings.SKIP_EXISTING else None
                if existing is not None:
                    captions.append(existing)
                    summary.skipped += 1
                    continue

                segments = self.subtitle_controller.read_chunk_subtitles(chunk)
                if segments is None:
                    raise FileNotFoundError(
                        f"{chunk.subtitles_path} missing: run the 'transcribe' stage first")
                if not os.path.exists(chunk.video_path):
                    raise FileNotFoundError(
                        f"{chunk.video_path} missing: run the 'split' stage first")

                text = self.subtitle_controller.to_text(segments)
                logger.info("[CAPTION] %s chunk %d/%d", episode, chunk.index, len(chunks))
                caption = cc.caption_chunk(chunk, episode, text)
                cc.save(chunk, caption)
                captions.append(caption)
                summary.captioned += 1
            except Exception:
                logger.exception("Captioning failed for %s %s", episode, chunk.name)
                summary.failed += 1

        aggregate = {c.chunk_name: c.to_dict() for c in captions}
        with open(os.path.join(episode_dir, "all_captions.json"), "w", encoding="utf-8") as f:
            json.dump(aggregate, f, ensure_ascii=False, indent=4)
