#!/usr/bin/env python3
"""Pre-download HuggingFace models into the local cache.

Useful on corporate networks (e.g. Zscaler TLS inspection) where the first
on-demand download is slow or flaky.  Honours HF_HUB_DISABLE_SSL_VERIFY=1
from .env via the same bypass the app uses.

Usage:
    python scripts/download_models.py                 # embedder + reranker
    python scripts/download_models.py BAAI/bge-reranker-base
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.embeddings import _maybe_disable_hf_ssl
from src.utils.config import cfg
from src.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MODELS = [
    cfg.embeddings.get("model", "BAAI/bge-small-en-v1.5"),
    cfg.retrieval.get("reranker_model", "BAAI/bge-reranker-base"),
]


def main() -> None:
    _maybe_disable_hf_ssl()  # apply Zscaler/SSL bypass if configured in .env
    from huggingface_hub import snapshot_download

    models = sys.argv[1:] or DEFAULT_MODELS
    for repo_id in models:
        logger.info("Downloading %s …", repo_id)
        path = snapshot_download(repo_id=repo_id)
        logger.info("✓ %s → %s", repo_id, path)

    print(f"\n✓ Cached {len(models)} model(s) into ~/.cache/huggingface/hub")


if __name__ == "__main__":
    main()
