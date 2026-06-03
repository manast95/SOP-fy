"""Split documents into overlapping chunks for embedding."""

from __future__ import annotations

from typing import Literal

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.logging import get_logger

logger = get_logger(__name__)

ChunkStrategy = Literal["fixed", "recursive", "semantic"]

# Separators tried in order by RecursiveCharacterTextSplitter.
# Heading markers first so splits prefer section boundaries.
_RECURSIVE_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", " ", ""]


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 700,
    overlap: int = 100,
    strategy: ChunkStrategy = "recursive",
) -> list[Document]:
    """Split documents into fixed-size overlapping chunks.

    Each chunk inherits parent metadata and gains a unique 'chunk_id'.

    Args:
        docs: Section Documents from load_corpus().
        chunk_size: Target character size per chunk.
        overlap: Overlap in characters between consecutive chunks.
        strategy: 'recursive' (default) respects markdown structure;
                  'fixed' uses plain character splits;
                  'semantic' falls back to recursive (stretch goal).

    Returns:
        List of chunk Documents with metadata: {source, section, chunk_id}.
    """
    if strategy == "fixed":
        separators = ["\n\n", "\n", " ", ""]
    else:
        # 'recursive' and 'semantic' both use structure-aware separators
        separators = _RECURSIVE_SEPARATORS

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=separators,
        length_function=len,
    )

    chunks = splitter.split_documents(docs)

    # Per-source chunk counter so chunk_id reflects position within its file.
    per_source_count: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        idx = per_source_count.get(source, 0)
        chunk.metadata["chunk_id"] = f"{source}__chunk{idx:03d}"
        per_source_count[source] = idx + 1

    logger.info(
        "Chunked %d docs → %d chunks (size=%d, overlap=%d, strategy=%s)",
        len(docs),
        len(chunks),
        chunk_size,
        overlap,
        strategy,
    )
    return chunks
