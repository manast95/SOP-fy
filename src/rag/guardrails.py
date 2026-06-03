"""Out-of-scope detection — decide refusal before answering when retrieval is weak.

Two complementary signals:
  1. Semantic floor  — top chunk cosine similarity must clear `min_score`
                       (catches total-garbage queries).
  2. Lexical overlap — the query's content words must appear in the retrieved
                       chunks above `min_lexical`.  This is the decisive signal:
                       out-of-scope queries (stock price, CEO, password) use
                       vocabulary absent from the AML corpus, while in-scope
                       queries share domain terms (CTR, STR, EDD, structuring…).

Why two signals: BGE-small produces a narrow cosine range, so in-scope (≈0.67–0.86)
and out-of-scope (≈0.50–0.75) bands OVERLAP — a single similarity threshold cannot
separate them without a high false-refusal rate.  Lexical overlap breaks the tie.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Common interrogative / function words carry no topical signal — exclude them
# so lexical overlap reflects domain vocabulary, not sentence scaffolding.
_STOPWORDS = frozenset(
    "what is are the a an how when where who which do does can could would should "
    "i we you it of for to in on at within must many long often than and or but "
    "with as by be been being whats acme pay get got give me my our".split()
)

# Follow-up markers: short questions starting with these are likely follow-ups
# that benefit from query rewriting (generative providers only).
_FOLLOWUP_PREFIXES = (
    "what about",
    "and ",
    "also ",
    "how about",
    "same for",
    "similar to",
    "what if",
    "and what",
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _content_words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower())) - _STOPWORDS


def lexical_overlap(query: str, retrieved: list[tuple[Document, float]]) -> float:
    """Fraction of the query's content words that appear in the retrieved chunks.

    Returns 1.0 when the query has no content words (nothing to refuse on
    lexical grounds — let the semantic floor decide).
    """
    q_words = _content_words(query)
    if not q_words:
        return 1.0
    chunk_text = " ".join(doc.page_content.lower() for doc, _ in retrieved)
    chunk_words = set(_WORD_RE.findall(chunk_text))
    return len(q_words & chunk_words) / len(q_words)


def is_out_of_scope(
    retrieved: list[tuple[Document, float]],
    min_score: float = 0.30,
    min_chunks: int = 1,
    query: str | None = None,
    min_lexical: float = 0.5,
) -> bool:
    """Return True if the corpus does not cover the question.

    Checks (in order):
      1. Fewer than `min_chunks` results returned.
      2. Best cosine similarity below `min_score` (garbage-query floor).
      3. Lexical overlap below `min_lexical` (only if `query` is provided).

    Args:
        retrieved: (Document, cosine_similarity) pairs, highest first.
        min_score: Semantic floor — minimum top cosine similarity.
        min_chunks: Minimum chunks needed to ground an answer.
        query: The (effective) query string; enables the lexical-overlap gate.
        min_lexical: Minimum fraction of query content words found in chunks.

    Returns:
        True → force the refusal path (safer than a confident wrong answer).
    """
    if len(retrieved) < min_chunks:
        logger.debug("Guardrail: too few chunks (%d < %d)", len(retrieved), min_chunks)
        return True

    # Use the MAX cosine across results — hybrid fusion / reranking may reorder
    # the list, so the highest-cosine chunk is not necessarily at index 0.
    best_score = max(score for _, score in retrieved)
    if best_score < min_score:
        logger.debug("Guardrail: max cosine %.3f < floor %.3f", best_score, min_score)
        return True

    if query is not None and min_lexical > 0:
        lex = lexical_overlap(query, retrieved)
        if lex < min_lexical:
            logger.debug("Guardrail: lexical overlap %.2f < %.2f", lex, min_lexical)
            return True

    return False


def is_followup_question(question: str) -> bool:
    """Heuristic: does this question look like a follow-up that needs rewriting?"""
    q = question.strip().lower()
    return any(q.startswith(prefix) for prefix in _FOLLOWUP_PREFIXES)
