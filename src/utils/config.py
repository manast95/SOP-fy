"""Load and expose the project config from config.yaml + .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_ROOT = Path(__file__).resolve().parents[2]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


class Config:
    """Thin wrapper around config.yaml with convenience accessors."""

    def __init__(self, config_path: Path | None = None) -> None:
        path = config_path or (_ROOT / "config.yaml")
        self._cfg: dict[str, Any] = _load_yaml(path)

    # ── raw access ──────────────────────────────────────────────────────────
    def get(self, *keys: str, default: Any = None) -> Any:
        node = self._cfg
        for k in keys:
            if not isinstance(node, dict):
                return default
            node = node.get(k, default)
        return node

    # ── convenience properties ───────────────────────────────────────────────
    @property
    def corpus_dir(self) -> Path:
        return _ROOT / self.get("corpus_dir", default="data/corpus")

    @property
    def persist_dir(self) -> Path:
        return _ROOT / self.get("persist_dir", default="chroma_db")

    @property
    def embeddings(self) -> dict[str, Any]:
        return self.get("embeddings") or {}

    @property
    def chunking(self) -> dict[str, Any]:
        return self.get("chunking") or {}

    @property
    def retrieval(self) -> dict[str, Any]:
        return self.get("retrieval") or {}

    @property
    def llm(self) -> dict[str, Any]:
        return self.get("llm") or {}

    @property
    def eval(self) -> dict[str, Any]:
        return self.get("eval") or {}

    # ── API keys (from env) ──────────────────────────────────────────────────
    @property
    def anthropic_api_key(self) -> str | None:
        return os.getenv("ANTHROPIC_API_KEY")

    @property
    def openai_api_key(self) -> str | None:
        return os.getenv("OPENAI_API_KEY")

    @property
    def ollama_base_url(self) -> str:
        return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


# Module-level singleton — import this everywhere.
cfg = Config()
