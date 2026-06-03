"""End-to-end RAG chain: question → grounded answer + citations.

Supports two generation modes selected by config.yaml llm.provider:
  local    — extractive QA (HuggingFace, no API key, zero hallucination)
  gemini / claude / openai / ollama — generative LLM (requires API key)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AnswerResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved: list[tuple[Document, float]] = field(default_factory=list)
    rewritten_query: str | None = None
    qa_score: float | None = None   # set for local provider; None for generative
    matched_span: str | None = None  # best-matching sentence in the top chunk (for UI highlight)


# ── Lazy singletons — components are expensive to load ───────────────────────

_embedder = None
_vectorstore: Chroma | None = None
_llm = None          # generative only


def _get_components():
    global _embedder, _vectorstore, _llm

    if _embedder is None:
        from src.ingest.index import load_index
        from src.rag.embeddings import get_embedder
        from src.utils.config import cfg

        logger.info("Initialising RAG pipeline components (first call)…")
        _embedder = get_embedder(cfg.embeddings)
        _vectorstore = load_index(_embedder, cfg.persist_dir)

        if cfg.llm.get("provider", "local") != "local":
            from src.rag.llm import get_llm
            _llm = get_llm(cfg.llm)

    return _embedder, _vectorstore, _llm


# ── Public API ────────────────────────────────────────────────────────────────

def answer(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    *,
    k_override: int | None = None,
    threshold_override: float | None = None,
) -> AnswerResult:
    """Run the full RAG pipeline for one conversational turn.

    Local (extractive) path:
      1. Retrieve top-k chunks.
      2. Scope guardrail (semantic floor + lexical overlap) → refuse if out of scope.
      3. Return the top chunk's content (verbatim, zero hallucination) + citation.

    Generative path (non-local provider):
      1. Optionally rewrite follow-up query via LLM.
      2. Retrieve top-k chunks.
      3. Scope guardrail → refuse if out of scope.
      4. Build grounding prompt → LLM → parse answer + citations.

    Args:
        question: The analyst's natural-language question.
        chat_history: Prior turns as [{role, content}] dicts (None = first turn).
        k_override: Override the configured retrieval depth (UI slider).
        threshold_override: Override the semantic floor `min_similarity` (UI slider).

    Returns:
        AnswerResult with answer text, citation list, and raw retrieved chunks.
    """
    from src.utils.config import cfg
    from src.rag.guardrails import is_out_of_scope, is_followup_question
    from src.rag.prompts import REFUSAL_STRING
    from src.rag.retriever import retrieve

    _, vectorstore, llm = _get_components()

    provider = cfg.llm.get("provider", "local")
    retrieval_cfg = cfg.retrieval
    llm_cfg = cfg.llm

    effective_query = question
    rewritten: str | None = None

    # ── Query rewrite for follow-ups ──────────────────────────────────────────
    if provider == "local":
        # LLM-free heuristic rewrite (carry topical words from the prior turn).
        from src.rag.query_rewrite import rewrite_followup

        new_query, did = rewrite_followup(question, chat_history)
        if did:
            effective_query, rewritten = new_query, new_query
    elif chat_history and is_followup_question(question):
        from src.rag.prompts import REWRITE_SYSTEM, rewrite_query_prompt
        try:
            rewritten = llm.generate(
                REWRITE_SYSTEM,
                [{"role": "user", "content": rewrite_query_prompt(question, chat_history)}],
            ).strip()
            effective_query = rewritten
            logger.info("Rewrote follow-up: %r → %r", question, effective_query)
        except Exception as exc:
            logger.warning("Query rewrite failed (%s), using original.", exc)

    # ── Retrieve (hybrid dense + BM25, optional rerank) ────────────────────────
    k = k_override if k_override is not None else retrieval_cfg.get("k", 6)
    retrieved = retrieve(
        effective_query,
        vectorstore,
        k=k,
        rerank=retrieval_cfg.get("rerank", False),
        reranker_model=retrieval_cfg.get("reranker_model", "BAAI/bge-reranker-base"),
        top_n=retrieval_cfg.get("rerank_top_n", k),
        candidates=retrieval_cfg.get("candidates", 10),
        embedder=_embedder,
        use_bm25=retrieval_cfg.get("hybrid", True),
    )

    # ── Scope guardrail (semantic floor + lexical overlap) ─────────────────────
    min_score = (
        threshold_override
        if threshold_override is not None
        else retrieval_cfg.get("min_similarity", 0.30)
    )
    if is_out_of_scope(
        retrieved,
        min_score=min_score,
        query=effective_query,
        min_lexical=retrieval_cfg.get("min_lexical_overlap", 0.5),
    ):
        logger.info("Scope guardrail triggered → refusal.")
        return AnswerResult(
            answer=REFUSAL_STRING, citations=[], retrieved=retrieved,
            rewritten_query=rewritten,
        )

    # ── Generate / Extract ────────────────────────────────────────────────────
    if provider == "local":
        from src.rag.extractor import best_matching_sentence, extract_answer

        # The guardrail already decided scope; the extractor just formats the
        # top chunk.  Pass the same floor so it never double-refuses an in-scope item.
        answer_text, qa_score, citations = extract_answer(
            question,
            retrieved,
            embedder=_embedder,
            confidence_threshold=min_score,
        )
        # Sentence-window highlight: the single most relevant sentence in the top chunk.
        span = None
        if retrieved:
            span = best_matching_sentence(
                effective_query, retrieved[0][0].page_content, _embedder
            )
        return AnswerResult(
            answer=answer_text,
            citations=citations,
            retrieved=retrieved,
            rewritten_query=rewritten,
            qa_score=qa_score,
            matched_span=span,
        )

    else:
        from src.rag.prompts import (
            build_system_prompt, extract_citations, format_context,
        )

        context = format_context(retrieved)
        system_prompt = build_system_prompt(context)
        history = chat_history or []
        messages = history + [{"role": "user", "content": question}]
        answer_text = llm.generate(system_prompt, messages)

        citations = (
            [] if answer_text.strip() == REFUSAL_STRING
            else extract_citations(retrieved)
        )
        return AnswerResult(
            answer=answer_text, citations=citations, retrieved=retrieved,
            rewritten_query=rewritten,
        )


def reset_pipeline() -> None:
    """Force re-initialisation of cached components (e.g. after index rebuild)."""
    global _embedder, _vectorstore, _llm
    from src.rag.retriever import reset_retriever_cache

    _embedder = _vectorstore = _llm = None
    reset_retriever_cache()
