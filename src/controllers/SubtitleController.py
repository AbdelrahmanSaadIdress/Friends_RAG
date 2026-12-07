import json
import logging
import os
from typing import List, Optional

from models.schemas import SubtitleSegment, TranscriptionResult, VideoChunk
from utils.text import normalize_whitespace
from .BaseController import BaseController

logger = logging.getLogger("videorag.subtitles")


class SubtitleController(BaseController):
    """Aligns a full-episode transcript to chunks and persists the results."""

    @staticmethod
    def align(segments: List[SubtitleSegment], start: float, end: float) -> List[SubtitleSegment]:
        """Segments that overlap [start, end)."""
        return [s for s in segments if s.start < end and s.end > start]

    @staticmethod
    def to_text(segments: List[SubtitleSegment]) -> str:
        return normalize_whitespace(" ".join(s.text for s in segments))

    # ── per-chunk subtitles ──

    def write_chunk_subtitles(self, chunks: List[VideoChunk],
                              segments: List[SubtitleSegment]) -> None:
        for chunk in chunks:
            matched = self.align(segments, chunk.start, chunk.end)
            os.makedirs(chunk.folder, exist_ok=True)
            payload = {
                "subtitles_with_timestamps": [s.to_dict() for s in matched],
                "subtitles_without_timestamps": [s.text for s in matched],
            }
            with open(chunk.subtitles_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info("[SUBTITLES] wrote subtitles for %d chunks", len(chunks))

    def read_chunk_subtitles(self, chunk: VideoChunk) -> Optional[List[SubtitleSegment]]:
        if not os.path.exists(chunk.subtitles_path):
            return None
        with open(chunk.subtitles_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [SubtitleSegment.from_dict(s) for s in data["subtitles_with_timestamps"]]

    # ── full-episode transcript cache ──

    @staticmethod
    def transcript_path(episode_dir: str) -> str:
        return os.path.join(episode_dir, "transcript.json")

    def save_transcript(self, episode_dir: str, result: TranscriptionResult) -> None:
        with open(self.transcript_path(episode_dir), "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    def load_transcript(self, episode_dir: str) -> Optional[TranscriptionResult]:
        path = self.transcript_path(episode_dir)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return TranscriptionResult.from_dict(json.load(f))
