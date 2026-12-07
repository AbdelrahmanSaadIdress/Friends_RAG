import importlib
from typing import Optional


class TemplateParser:
    """Loads `string.Template` objects from stores/vlm/templates/locales/<lang>/<group>.py."""

    PACKAGE = "stores.vlm.templates.locales"

    def __init__(self, language: Optional[str] = None, default_language: str = "en"):
        self.default_language = default_language
        self.language = language or default_language

    def _load_module(self, group: str):
        try:
            return importlib.import_module(f"{self.PACKAGE}.{self.language}.{group}")
        except ModuleNotFoundError:
            return importlib.import_module(f"{self.PACKAGE}.{self.default_language}.{group}")

    def get(self, group: str, key: str, vars: Optional[dict] = None) -> str:
        template = getattr(self._load_module(group), key)
        return template.substitute(vars or {})
