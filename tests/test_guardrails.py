"""Unit tests for the scope guardrail — pure logic, no model required."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from src.rag.guardrails import is_out_of_scope, lexical_overlap


def _chunk(text: str, score: float) -> tuple[Document, float]:
    return (Document(page_content=text, metadata={"source": "x.md"}), score)


# ── lexical_overlap ─────────────────────────────────────────────────────────

def test_lexical_overlap_full_match() -> None:
    chunks = [_chunk("The CTR threshold is ten lakh rupees.", 0.8)]
    assert lexical_overlap("What is the CTR threshold?", chunks) == 1.0


def test_lexical_overlap_no_match() -> None:
    chunks = [_chunk("The CTR threshold is ten lakh rupees.", 0.8)]
    # 'stock' and 'price' appear nowhere in the chunk text.
    assert lexical_overlap("What is the stock price?", chunks) == 0.0


def test_lexical_overlap_empty_query_returns_one() -> None:
    # A query with only stopwords has nothing to refuse on lexical grounds.
    chunks = [_chunk("anything", 0.8)]
    assert lexical_overlap("what is the", chunks) == 1.0


# ── is_out_of_scope ───────────────────────────────────────────────────────────

def test_guardrail_passes_in_scope() -> None:
    chunks = [_chunk("The CTR threshold is ten lakh rupees within 24 hours.", 0.79)]
    assert not is_out_of_scope(
        chunks, min_score=0.30, query="What is the CTR threshold?", min_lexical=0.5
    )


def test_guardrail_refuses_low_lexical_overlap() -> None:
    # High semantic score but zero shared vocabulary → refuse.
    chunks = [_chunk("The CTR threshold is ten lakh rupees.", 0.78)]
    assert is_out_of_scope(
        chunks, min_score=0.30, query="Who is the CEO?", min_lexical=0.5
    )


def test_guardrail_refuses_below_semantic_floor() -> None:
    chunks = [_chunk("Totally unrelated text.", 0.10)]
    assert is_out_of_scope(chunks, min_score=0.30, query="anything here", min_lexical=0.5)


def test_guardrail_refuses_empty_retrieval() -> None:
    assert is_out_of_scope([], min_score=0.30, query="anything")
