import json
import logging
import os
from typing import List, Optional, Tuple

from models.schemas import ChunkCaption, VideoChunk
from .BaseController import BaseController

logger = logging.getLogger("videorag.caption")

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


class CaptionController(BaseController):
    """Builds the VLM prompt for a chunk, runs the model, persists the result."""

    def __init__(self, vlm_client, template_parser, settings=None):
        super().__init__(settings)
        self.vlm_client = vlm_client
        self.template_parser = template_parser
        self.characters: List[Tuple[str, str]] = self._load_characters()

    # ── character references ──

    def _load_characters(self) -> List[Tuple[str, str]]:
        meta_dir = self.resolve_path(self.app_settings.META_DIR)
        if not os.path.isdir(meta_dir):
            raise FileNotFoundError(f"META_DIR does not exist: {meta_dir}")

        files = sorted(f for f in os.listdir(meta_dir) if f.lower().endswith(IMAGE_EXTENSIONS))
        if not files:
            raise ValueError(f"No character reference images found in {meta_dir}")

        characters = [(os.path.splitext(f)[0], os.path.join(meta_dir, f)) for f in files]
        logger.info("Loaded %d character references: %s",
                    len(characters), ", ".join(n for n, _ in characters))
        return characters

    # ── prompt ──

    def build_messages(self, chunk: VideoChunk, episode: str, subtitles_text: str) -> list:
        tp = self.template_parser
        s = self.app_settings
        content = [{"type": "text", "text": tp.get("caption", "reference_header")}]

        for i, (name, path) in enumerate(self.characters, start=1):
            content.append({"type": "image", "image": path})
            content.append({
                "type": "text",
                "text": tp.get("caption", "reference_item", {"index": i, "name": name}),
            })

        content.append({"type": "text",
                        "text": tp.get("caption", "video_header", {"episode": episode})})
        content.append({
            "type": "video",
            "video": chunk.video_path,
            "fps": s.VLM_VIDEO_FPS,
            "resized_height": s.VLM_VIDEO_FRAME_SIZE,
            "resized_width": s.VLM_VIDEO_FRAME_SIZE,
        })
        content.append({
            "type": "text",
            "text": tp.get("caption", "instructions_prompt", {
                "subtitles": subtitles_text,
                "num_characters": len(self.characters),
                "character_names": ", ".join(n for n, _ in self.characters),
            }),
        })
        return [{"role": "user", "content": content}]

    # ── inference + persistence ──

    def caption_chunk(self, chunk: VideoChunk, episode: str, subtitles_text: str) -> ChunkCaption:
        messages = self.build_messages(chunk, episode, subtitles_text)
        text = self.vlm_client.generate(messages)
        if not text:
            raise RuntimeError(f"Empty caption generated for {chunk.name}")
        return ChunkCaption(
            episode=episode,
            chunk_name=chunk.name,
            chunk_index=chunk.index,
            start=chunk.start,
            end=chunk.end,
            video_path=chunk.video_path,
            subtitles=subtitles_text,
            caption=text,
            model_id=self.vlm_client.model_id,
        )

    def save(self, chunk: VideoChunk, caption: ChunkCaption) -> None:
        with open(chunk.caption_path, "w", encoding="utf-8") as f:
            json.dump(caption.to_dict(), f, indent=2, ensure_ascii=False)

        # human-readable version (same layout as the original notebook output)
        with open(chunk.structured_caption_path, "w", encoding="utf-8") as f:
            f.write(f"Episode: {caption.episode}\n")
            f.write(f"Subtitles: {caption.subtitles}\n\n\n")
            f.write(caption.caption)

    def load(self, chunk: VideoChunk) -> Optional[ChunkCaption]:
        if not os.path.exists(chunk.caption_path):
            return None
        with open(chunk.caption_path, "r", encoding="utf-8") as f:
            return ChunkCaption.from_dict(json.load(f))
