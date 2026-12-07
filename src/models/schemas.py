import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class SubtitleSegment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SubtitleSegment":
        return cls(start=float(d["start"]), end=float(d["end"]), text=d["text"])


@dataclass
class TranscriptionResult:
    segments: List[SubtitleSegment] = field(default_factory=list)
    language: Optional[str] = None

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    def to_dict(self) -> dict:
        return {"language": self.language, "segments": [s.to_dict() for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict) -> "TranscriptionResult":
        return cls(
            segments=[SubtitleSegment.from_dict(s) for s in d.get("segments", [])],
            language=d.get("language"),
        )


@dataclass
class VideoChunk:
    index: int                # 1-based
    start: float              # seconds
    end: float
    folder: str

    @property
    def name(self) -> str:
        return f"chunk_{self.index:05d}"

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def video_path(self) -> str:
        return os.path.join(self.folder, f"{self.index:05d}.mp4")

    @property
    def subtitles_path(self) -> str:
        return os.path.join(self.folder, "subtitles.json")

    @property
    def caption_path(self) -> str:
        return os.path.join(self.folder, "caption.json")

    @property
    def structured_caption_path(self) -> str:
        return os.path.join(self.folder, "structured_caption.txt")


@dataclass
class ChunkCaption:
    episode: str
    chunk_name: str
    chunk_index: int
    start: float
    end: float
    video_path: str
    subtitles: str
    caption: str
    model_id: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkCaption":
        return cls(**d)


@dataclass
class EpisodeSummary:
    episode: str
    chunks: int = 0
    captioned: int = 0
    skipped: int = 0
    failed: int = 0
    language: Optional[str] = None
