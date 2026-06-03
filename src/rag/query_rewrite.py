"""Local, LLM-free follow-up query rewriting.

Generative pipelines rewrite follow-ups with the LLM.  In fully-local mode there
is no LLM, so we use a lightweight heuristic: carry the topical content words of
the most recent user turn into the follow-up question.  This lets a terse
follow-up like "what about for STRs?" inherit the subject ("threshold") from the
previous turn so retrieval lands on the right chunk.

It is deliberately simple and transparent — no model, no latency — and only
fires for questions detected as follow-ups (see guardrails.is_followup_question).
"""

from __future__ import annotations

import re

from src.rag.guardrails import is_followup_question
from src.utils.logging import get_logger

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")

# Words that carry no topical signal — never carried forward.
_NON_TOPICAL = frozenset(
    "what is are the a an how when where who which do does can could would should "
    "i we you it of for to in on at within must many long often than and or but "
    "with as by be been being whats acme pay get got give me my our about also "
    "same similar if these those this that there here".split()
)


def _topical_words(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for w in _WORD_RE.findall(text.lower()):
        if w in _NON_TOPICAL or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out


def rewrite_followup(
    question: str,
    chat_history: list[dict[str, str]] | None,
) -> tuple[str, bool]:
    """Return (effective_query, was_rewritten).

    If `question` looks like a follow-up and there is a prior user turn, append
    the prior turn's topical words that are not already present in the question.
    Otherwise return the question unchanged.
    """
    if not chat_history or not is_followup_question(question):
        return question, False

    # Most recent prior *user* turn.
    prev_user = next(
        (m["content"] for m in reversed(chat_history) if m.get("role") == "user"),
        None,
    )
    if not prev_user:
        return question, False

    have = set(_WORD_RE.findall(question.lower()))
    carry = [w for w in _topical_words(prev_user) if w not in have]
    if not carry:
        return question, False

    rewritten = f"{question} {' '.join(carry)}"
    logger.info("Local follow-up rewrite: %r → %r", question, rewritten)
    return rewritten, True
