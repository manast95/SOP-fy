#!/usr/bin/env python3
"""Build (or rebuild) the Chroma vector index from data/corpus/."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest.chunker import chunk_documents
from src.ingest.index import build_index
from src.ingest.loader import load_corpus
from src.rag.embeddings import get_embedder
from src.utils.config import cfg
from src.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    logger.info("=== SOP-fy index builder ===")

    docs = load_corpus(cfg.corpus_dir)
    sources = {d.metadata["source"] for d in docs}
    logger.info("Loaded %d sections from %d SOP files.", len(docs), len(sources))

    chunks = chunk_documents(
        docs,
        chunk_size=cfg.chunking.get("chunk_size", 700),
        overlap=cfg.chunking.get("chunk_overlap", 100),
        strategy=cfg.chunking.get("strategy", "recursive"),
    )

    embedder = get_embedder(cfg.embeddings)

    build_index(chunks, embedder, cfg.persist_dir)

    print(f"\n✓  Index built: {len(chunks)} chunks from {len(sources)} SOP files.")
    print(f"   Vector store: {cfg.persist_dir}")


if __name__ == "__main__":
    main()
