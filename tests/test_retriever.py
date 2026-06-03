"""Integration tests for src/rag/retriever.py — requires a built index."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_PERSIST_DIR = Path(__file__).resolve().parents[1] / "chroma_db"


def _needs_index():
    if not _PERSIST_DIR.exists() or not any(_PERSIST_DIR.iterdir()):
        pytest.skip("Index not built — run `make index` first.")


def _load_components():
    from src.ingest.index import load_index
    from src.rag.embeddings import get_embedder
    from src.utils.config import cfg

    embedder = get_embedder(cfg.embeddings)
    vectorstore = load_index(embedder, _PERSIST_DIR)
    return vectorstore


def test_retriever_returns_results():
    """retrieve() returns at least 1 result for an in-scope question."""
    _needs_index()
    from src.rag.retriever import retrieve

    vs = _load_components()
    results = retrieve("What is the CTR threshold?", vs, k=3)
    assert len(results) > 0


def test_retriever_respects_k():
    """retrieve() returns at most k results."""
    _needs_index()
    from src.rag.retriever import retrieve

    vs = _load_components()
    results = retrieve("What is the CTR threshold?", vs, k=3)
    assert len(results) <= 3


def test_retriever_scores_are_floats_in_range():
    """Every result must have a float similarity score in [0, 1]."""
    _needs_index()
    from src.rag.retriever import retrieve

    vs = _load_components()
    results = retrieve("What is the STR filing deadline?", vs, k=4)
    for _, score in results:
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0, f"Score out of range: {score}"


def test_retriever_in_scope_question_passes_guardrail():
    """A known in-scope question should score above the guardrail threshold."""
    _needs_index()
    from src.rag.guardrails import is_out_of_scope
    from src.rag.retriever import retrieve

    vs = _load_components()
    results = retrieve("What is the CTR threshold?", vs, k=6)
    assert not is_out_of_scope(results, min_score=0.30), (
        f"Expected in-scope but guardrail triggered. Top score: {results[0][1]:.3f}"
    )


def test_retriever_in_scope_scores_higher_than_out_of_scope():
    """In-scope questions should retrieve more relevant chunks than out-of-scope ones.

    The guardrail (min_similarity=0.30) catches completely unrelated queries.
    Financially-adjacent out-of-scope questions (e.g. stock price) score higher
    due to domain overlap and are handled by the LLM's grounding instruction —
    not by the guardrail.  This test checks the discriminative signal is present.
    """
    _needs_index()
    from src.rag.retriever import retrieve

    vs = _load_components()
    in_scope = retrieve("What is the CTR threshold?", vs, k=6)
    out_of_scope = retrieve("What is the current stock price of Acme Pay?", vs, k=6)

    assert in_scope[0][1] > out_of_scope[0][1], (
        f"In-scope top score ({in_scope[0][1]:.3f}) should exceed "
        f"out-of-scope top score ({out_of_scope[0][1]:.3f})"
    )
