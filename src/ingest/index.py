"""Embed chunks and persist to the Chroma vector store."""

from __future__ import annotations

from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.utils.logging import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "sop_corpus"
# Cosine distance is correct for normalized BGE vectors; it maps to a [0,1]
# relevance scale that the guardrail threshold (min_similarity) is calibrated for.
_COLLECTION_METADATA = {"hnsw:space": "cosine"}


def build_index(
    chunks: list[Document],
    embedder: Embeddings,
    persist_dir: Path,
) -> Chroma:
    """Embed chunks and write them to the Chroma vector store.

    Always deletes any existing collection first so the index stays in
    sync with the current corpus state.

    Args:
        chunks: Chunk documents from chunk_documents().
        embedder: Embedding model (local or API); must match what retrieve() uses.
        persist_dir: Directory where Chroma persists its SQLite + embedding data.

    Returns:
        The populated Chroma vectorstore (useful for immediate querying in tests).
    """
    persist_dir = Path(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    # Drop existing collection so metric + content are always fresh.
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info("Dropped existing collection '%s'.", COLLECTION_NAME)
    except Exception:
        pass

    logger.info(
        "Embedding %d chunks → Chroma collection '%s' at %s",
        len(chunks),
        COLLECTION_NAME,
        persist_dir,
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        persist_directory=str(persist_dir),
        collection_name=COLLECTION_NAME,
        collection_metadata=_COLLECTION_METADATA,
    )

    logger.info("✓ Index built: %d chunks stored.", len(chunks))
    return vectorstore


def load_index(embedder: Embeddings, persist_dir: Path) -> Chroma:
    """Load an existing Chroma index from disk.

    Args:
        embedder: Must be the same model used at build_index() time.
        persist_dir: Directory containing the persisted Chroma data.

    Returns:
        The Chroma vectorstore ready for similarity search.
    """
    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embedder,
        collection_name=COLLECTION_NAME,
        collection_metadata=_COLLECTION_METADATA,
    )
