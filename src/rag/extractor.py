"""Chunk-based answer extraction — no LLM, no QA model, fully local.

The retriever already found the right chunk (Recall@6 = 1.000).  The answer
IS in that chunk.  Rather than trying to extract a single sentence (which
fails because BGE similarity finds semantically-adjacent text, not facts),
we return the top-scoring chunk's content directly, trimmed to a readable
length.

Refusal: if the top chunk's cosine similarity is below confidence_threshold,
we conclude the corpus does not cover the question.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings   # kept for API compatibility

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Characters to keep from the top chunk (≈ 3-4 sentences of SOP text).
_MAX_CONTENT_LEN = 600


_STOPWORDS = frozenset(
    "what is are the a an how when where who which do does i we you it "
    "in on at to for of with and or but".split()
)


def _clean(text: str) -> str:
    """Strip markdown bold/italic markers and normalise whitespace."""
    text = re.sub(r"\*{1,3}(.*?)\*{1,3}", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def best_matching_sentence(query: str, chunk_text: str, embedder) -> str | None:
    """Return the sentence in `chunk_text` most similar to `query`.

    Used for span highlighting (sentence-window view): the answer stays at the
    chunk/FAQ level for completeness, while the UI can bold the single most
    relevant sentence so the analyst sees exactly why the chunk matched.
    """
    import numpy as np

    sentences = [
        s.strip()
        for s in re.split(r"\n+|(?<=[.!?])\s+", chunk_text)
        if len(s.strip()) >= 20
    ]
    if not sentences:
        return None

    q = np.asarray(embedder.embed_query(query), dtype=np.float32)
    embs = np.asarray(embedder.embed_documents(sentences), dtype=np.float32)
    sims = embs @ q  # normalised → cosine
    return sentences[int(np.argmax(sims))]


def _normalize(word: str) -> str:
    """Crude singular form so 'STRs'/'STR', 'thresholds'/'threshold' match."""
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def _norm_words(text: str) -> set[str]:
    return {_normalize(w) for w in text.split()} - {_normalize(s) for s in _STOPWORDS}


def _extract_faq_answer(content: str, question: str) -> str | None:
    """For FAQ-style chunks (Q: … A: …), return the best matching answer only.

    Uses (plural-normalized) keyword overlap between the input question and each
    FAQ question to pick the right Q/A pair, then returns only the answer text.
    """
    # Matches  Q: <question text>  A: <answer text>  (inline or newline-separated)
    pairs = re.findall(
        r"Q:\s*(.+?)\s+A:\s*(.+?)(?=\s+Q:|\Z)",
        content,
        re.DOTALL,
    )
    if not pairs:
        return None

    q_words = _norm_words(question)

    best_answer: str | None = None
    best_score = 0

    for faq_q, faq_a in pairs:
        score = len(q_words & _norm_words(faq_q))
        if score > best_score:
            best_score = score
            best_answer = faq_a.strip()

    return best_answer if best_score > 0 else None


def extract_answer(
    question: str,
    retrieved: list[tuple[Document, float]],
    embedder: Embeddings,          # kept for API compatibility — not used
    confidence_threshold: float = 0.75,
) -> tuple[str, float, list[str]]:
    """Return the top retrieved chunk's content as the answer.

    The chunk-level cosine similarity (already computed by Chroma) is used
    as the confidence signal — it is well-calibrated and avoids the sentence-
    level keyword-matching problem of sentence extraction.

    Args:
        question: The analyst's question (unused here — retrieval already done).
        retrieved: (Document, chunk_cosine_score) pairs, highest score first.
        embedder: Not used; kept so call-sites need no changes.
        confidence_threshold: Minimum chunk score to return an answer.

    Returns:
        Tuple of (answer_text, best_score, citations).
    """
    from src.rag.prompts import REFUSAL_STRING

    if not retrieved:
        return REFUSAL_STRING, 0.0, []

    top_doc, top_score = retrieved[0]

    logger.debug(
        "Top chunk score=%.3f  source=%s",
        top_score,
        top_doc.metadata.get("source", ""),
    )

    if top_score < confidence_threshold:
        return REFUSAL_STRING, top_score, []

    raw = top_doc.page_content
    content = _clean(raw)

    # For FAQ chunks, extract just the answer for this specific question.
    faq_answer = _extract_faq_answer(content, question)
    if faq_answer:
        content = _clean(faq_answer)
    elif len(content) > _MAX_CONTENT_LEN:
        # Non-FAQ chunk: trim at a sentence boundary where possible.
        trimmed = content[:_MAX_CONTENT_LEN]
        last_stop = max(trimmed.rfind(". "), trimmed.rfind(".\n"))
        content = (trimmed[: last_stop + 1] if last_stop > 200 else trimmed) + " …"

    source = top_doc.metadata.get("source", "")
    section = top_doc.metadata.get("section", "")
    citation = f'{source} ▸ "{section}"'

    return f"{content}\n[source: {citation}]", top_score, [citation]
