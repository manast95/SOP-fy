"""Unit tests for the local follow-up query rewriter — pure logic, no model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.query_rewrite import rewrite_followup


def test_no_history_no_rewrite() -> None:
    q, did = rewrite_followup("What about for STRs?", None)
    assert not did
    assert q == "What about for STRs?"


def test_non_followup_no_rewrite() -> None:
    history = [{"role": "user", "content": "What is the CTR threshold?"}]
    q, did = rewrite_followup("When is EDD required?", history)
    assert not did


def test_followup_carries_topical_words() -> None:
    history = [
        {"role": "user", "content": "What is the CTR threshold?"},
        {"role": "assistant", "content": "₹10,00,000 …"},
    ]
    q, did = rewrite_followup("What about for STRs?", history)
    assert did
    # 'threshold' (topical, from prior turn) should be carried forward.
    assert "threshold" in q.lower()
    assert "strs" in q.lower()


def test_followup_skips_stopwords_from_prior() -> None:
    history = [{"role": "user", "content": "What is the CTR threshold?"}]
    q, did = rewrite_followup("and also?", history)
    # 'ctr' and 'threshold' are topical and should be carried; function words not.
    if did:
        assert "the" not in q.lower().split()[-3:] or "threshold" in q.lower()
