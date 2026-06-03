"""Tests for src/ingest/chunker.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from src.ingest.chunker import chunk_documents


def _make_doc(text: str, source: str = "test.md", section: str = "Test") -> Document:
    return Document(page_content=text, metadata={"source": source, "section": section})


def test_chunks_non_empty() -> None:
    """Splitting a long document must produce at least one chunk."""
    docs = [_make_doc("The quick brown fox. " * 200)]
    chunks = chunk_documents(docs, chunk_size=300, overlap=50)
    assert len(chunks) > 0


def test_multiple_chunks_produced() -> None:
    """A document longer than chunk_size must be split into multiple chunks."""
    docs = [_make_doc("word " * 500)]  # ~2500 chars
    chunks = chunk_documents(docs, chunk_size=300, overlap=50)
    assert len(chunks) > 1


def test_metadata_source_preserved() -> None:
    """Every chunk must carry the source filename from its parent doc."""
    docs = [_make_doc("word " * 500, source="07_str_filing_procedure.md")]
    chunks = chunk_documents(docs, chunk_size=300, overlap=50)
    for chunk in chunks:
        assert chunk.metadata.get("source") == "07_str_filing_procedure.md"


def test_metadata_section_preserved() -> None:
    """Every chunk must carry the section label from its parent doc."""
    docs = [_make_doc("word " * 500, section="Filing Timeline")]
    chunks = chunk_documents(docs, chunk_size=300, overlap=50)
    for chunk in chunks:
        assert chunk.metadata.get("section") == "Filing Timeline"


def test_chunk_id_assigned() -> None:
    """Every chunk must have a unique chunk_id in its metadata."""
    docs = [_make_doc("word " * 500)]
    chunks = chunk_documents(docs, chunk_size=300, overlap=50)
    ids = [c.metadata.get("chunk_id") for c in chunks]
    assert all(ids), "chunk_id missing from some chunks"
    assert len(set(ids)) == len(ids), "duplicate chunk_ids found"


def test_overlap_produces_shared_content() -> None:
    """With non-zero overlap, consecutive chunks should share some text."""
    long_text = " ".join(f"token{i}" for i in range(400))
    docs = [_make_doc(long_text)]
    chunks = chunk_documents(docs, chunk_size=200, overlap=60)
    if len(chunks) < 2:
        pytest.skip("Not enough chunks to test overlap")
    # Tail of chunk[0] should appear somewhere in chunk[1]
    tail = chunks[0].page_content[-40:]
    assert tail in chunks[1].page_content, "Expected overlapping text not found in next chunk"
