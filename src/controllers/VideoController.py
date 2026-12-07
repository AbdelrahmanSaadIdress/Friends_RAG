import logging
import math
import os
import subprocess
from typing import List, Optional

from models.schemas import VideoChunk
from .BaseController import BaseController

logger = logging.getLogger("videorag.video")


class VideoController(BaseController):
    """Discovery, probing and splitting of video files (FFmpeg based)."""

    def discover_videos(self, root: Optional[str] = None) -> List[str]:
        root = os.path.abspath(root or self.videos_root)
        output_root = self.output_root
        extensions = self.app_settings.video_extensions

        found = []
        for dirpath, dirnames, filenames in os.walk(root):
            # never descend into the output directory (it may live inside root)
            dirnames[:] = [d for d in dirnames
                           if os.path.abspath(os.path.join(dirpath, d)) != output_root]
            for name in filenames:
                if name.lower().endswith(extensions):
                    found.append(os.path.join(dirpath, name))
        return sorted(found)

    def probe_duration(self, video_path: str) -> float:
        cmd = [
            self.app_settings.FFPROBE_BIN, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", video_path,
        ]
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError as e:
            raise RuntimeError("ffprobe not found: install FFmpeg") from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ffprobe failed for {video_path}: {e.stderr.strip()}") from e
        return float(result.stdout.strip())

    def plan_chunks(self, episode_dir: str, total_duration: float) -> List[VideoChunk]:
        size = self.app_settings.CHUNK_DURATION
        if size <= 0:
            raise ValueError("CHUNK_DURATION must be greater than 0")

        count = math.ceil(total_duration / size)
        chunks = []
        for i in range(count):
            index = i + 1
            chunks.append(VideoChunk(
                index=index,
                start=float(i * size),
                end=float(min((i + 1) * size, total_duration)),
                folder=os.path.join(episode_dir, f"chunk_{index:05d}"),
            ))
        return chunks

    def split_episode(self, video_path: str, chunks: List[VideoChunk]) -> int:
        """Cut `video_path` into `chunks`. Returns how many clips were created
        (already existing clips are skipped when SKIP_EXISTING is on)."""
        created = 0
        for chunk in chunks:
            os.makedirs(chunk.folder, exist_ok=True)
            if (self.app_settings.SKIP_EXISTING
                    and os.path.exists(chunk.video_path)
                    and os.path.getsize(chunk.video_path) > 0):
                continue

            logger.info("[SPLIT] chunk %d/%d | %.2fs -> %.2fs",
                        chunk.index, len(chunks), chunk.start, chunk.end)
            self._cut(video_path, chunk)
            created += 1

        logger.info("[SPLIT] done: %d created, %d total", created, len(chunks))
        return created

    def _cut(self, video_path: str, chunk: VideoChunk) -> None:
        tmp_path = os.path.join(chunk.folder, f"{chunk.index:05d}.part.mp4")   # atomic write
        cmd = [
            self.app_settings.FFMPEG_BIN, "-y", "-loglevel", "error",
            "-ss", f"{chunk.start:.3f}", "-i", video_path,
            "-t", f"{chunk.duration:.3f}",
        ]
        if self.app_settings.REENCODE_CHUNKS:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac"]
        else:
            cmd += ["-c", "copy", "-avoid_negative_ts", "1"]
        cmd.append(tmp_path)

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError as e:
            raise RuntimeError("ffmpeg not found: install FFmpeg") from e
        except subprocess.CalledProcessError as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise RuntimeError(f"FFmpeg failed for chunk {chunk.index}: {e.stderr.strip()}") from e

        os.replace(tmp_path, chunk.video_path)
