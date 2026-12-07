import os
from typing import Optional

from helpers import Settings, get_settings


class BaseController:
    def __init__(self, settings: Optional[Settings] = None):
        self.app_settings: Settings = settings or get_settings()
        # src/ directory
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def resolve_path(self, path: str) -> str:
        """Absolute paths are kept; relative ones are resolved against src/."""
        path = os.path.expanduser(path)
        return os.path.abspath(path if os.path.isabs(path) else os.path.join(self.base_dir, path))

    @property
    def output_root(self) -> str:
        return self.resolve_path(self.app_settings.OUTPUT_DIR)

    @property
    def videos_root(self) -> str:
        return self.resolve_path(self.app_settings.VIDEOS_DIR)
