"""Guardrail integration tests: out-of-scope → refusal, in-scope → answered.

Require a built index (`make index`).  In local mode no API key is needed;
for generative providers the test skips if no key is configured.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REFUSAL_STRING = "That isn't covered in the current SOPs."

OUT_OF_SCOPE_QUESTIONS = [
    "What is the current stock price of Acme Pay?",
    "What is the employee leave policy?",
    "How do I reset my IT password?",
    "What is the marketing strategy?",
    "Who is the CEO of Acme Pay?",
]

# In-scope questions that must be ANSWERED (regression guard against false refusals).
IN_SCOPE_QUESTIONS = [
    "What is the CTR threshold?",
    "How many days to file an STR?",
    "When is Enhanced Due Diligence required?",
    "What defines a beneficial owner?",
    "Who can execute an account freeze?",
]

_PERSIST_DIR = Path(__file__).resolve().parents[1] / "chroma_db"


def _skip_if_not_ready() -> None:
    if not _PERSIST_DIR.exists() or not any(_PERSIST_DIR.iterdir()):
        pytest.skip("Index not built — run `make index` first.")
    # Local (extractive QA) mode needs no API key.
    # For generative providers, check that at least one key is present.
    from src.utils.config import cfg
    provider = cfg.llm.get("provider", "local")
    if provider != "local":
        has_key = bool(
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if not has_key:
            pytest.skip(f"No API key set for provider '{provider}'.")


@pytest.mark.parametrize("question", OUT_OF_SCOPE_QUESTIONS)
def test_out_of_scope_returns_refusal(question: str) -> None:
    """Every out-of-scope question must produce exactly REFUSAL_STRING."""
    _skip_if_not_ready()

    from src.rag.chain import answer

    result = answer(question)
    assert result.answer.strip() == REFUSAL_STRING, (
        f"Expected refusal for: {question!r}\n"
        f"Got: {result.answer!r}"
    )


@pytest.mark.parametrize("question", OUT_OF_SCOPE_QUESTIONS)
def test_out_of_scope_returns_no_citations(question: str) -> None:
    """A refusal answer must carry no citations."""
    _skip_if_not_ready()

    from src.rag.chain import answer

    result = answer(question)
    if result.answer.strip() == REFUSAL_STRING:
        assert result.citations == [], (
            f"Refusal for {question!r} should have empty citations, got {result.citations}"
        )


@pytest.mark.parametrize("question", IN_SCOPE_QUESTIONS)
def test_in_scope_is_answered(question: str) -> None:
    """In-scope questions must be answered, not refused (false-refusal guard)."""
    _skip_if_not_ready()

    from src.rag.chain import answer

    result = answer(question)
    assert result.answer.strip() != REFUSAL_STRING, (
        f"In-scope question wrongly refused: {question!r}"
    )
    assert result.citations, f"Answered question must have a citation: {question!r}"
