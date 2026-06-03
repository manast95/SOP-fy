"""Hybrid retrieval over the Chroma store: dense + BM25 fusion, optional rerank.

Design notes
------------
* The retriever loads all chunk texts **and their stored embeddings** from Chroma
  once, then serves queries in memory.  Because the embeddings were normalised at
  index time, cosine similarity is a simple dot product.
* Three ranking signals, composable via config:
    - dense   : cosine similarity (semantic)
    - bm25    : lexical term overlap (keyword)
    - rerank  : cross-encoder relevance (most accurate, slowest)
  dense + bm25 are fused with Reciprocal Rank Fusion (RRF).
* **Every returned tuple is `(Document, cosine_similarity)`** regardless of which
  ranking produced the order.  This keeps the cosine score available for the
  guardrail and the UI, no matter how the documents were ordered.
"""

from __future__ import annotations

from collections import defaultdict
import re

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.utils.logging import get_logger

logger = get_logger(__name__)

_RRF_K = 60  # Reciprocal Rank Fusion damping constant (standard default).
_WORD_RE = re.compile(r"[a-z0-9]+")

# Cache CrossEncoder instances by model name so toggling rerank in the UI
# (which rebuilds the HybridRetriever) does not reload the ~1GB model each time.
_RERANKER_CACHE: dict = {}


def _get_reranker(model_name: str):
    if model_name not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder

        logger.info("Loading cross-encoder reranker: %s", model_name)
        _RERANKER_CACHE[model_name] = CrossEncoder(model_name)
    return _RERANKER_CACHE[model_name]


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _rrf(rankings: list[list[int]], k: int = _RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: combine several ranked index lists into one."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] += 1.0 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


class HybridRetriever:
    """In-memory hybrid retriever backed by a Chroma collection."""

    def __init__(
        self,
        vectorstore: Chroma,
        embedder: Embeddings,
        *,
        use_bm25: bool = True,
        use_rerank: bool = False,
        reranker_model: str = "BAAI/bge-reranker-base",
    ) -> None:
        self.embedder = embedder
        self.use_bm25 = use_bm25
        self.use_rerank = use_rerank
        self.reranker_model = reranker_model

        data = vectorstore.get(include=["embeddings", "documents", "metadatas"])
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        embeddings = data.get("embeddings")

        self.docs: list[Document] = [
            Document(page_content=txt, metadata=meta or {})
            for txt, meta in zip(documents, metadatas)
        ]
        self.embeddings = np.asarray(embeddings, dtype=np.float32) if len(documents) else np.zeros((0, 1))

        if self.use_bm25 and self.docs:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([_tokenize(d.page_content) for d in self.docs])
        else:
            self._bm25 = None

        logger.info(
            "HybridRetriever ready: %d chunks (bm25=%s, rerank=%s)",
            len(self.docs), self.use_bm25, self.use_rerank,
        )

    # ── public API ────────────────────────────────────────────────────────────
    def retrieve(
        self,
        query: str,
        k: int = 6,
        candidates: int = 10,
        rerank_top_n: int = 6,
    ) -> list[tuple[Document, float]]:
        """Return up to `k` (Document, cosine_similarity) pairs.

        Pipeline: dense + BM25 → RRF fuse → take `candidates` → optional rerank
        → top `k` (or `rerank_top_n` when reranking).
        """
        if not self.docs:
            return []

        q_emb = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        cosine = self.embeddings @ q_emb  # normalised vectors → dot == cosine

        dense_rank = list(np.argsort(-cosine))

        if self._bm25 is not None:
            bm25_scores = self._bm25.get_scores(_tokenize(query))
            bm25_rank = list(np.argsort(-bm25_scores))
            fused = _rrf([dense_rank, bm25_rank])
        else:
            fused = dense_rank

        pool_size = max(candidates, k)
        pool = fused[:pool_size]
        results: list[tuple[Document, float]] = [
            (self.docs[i], float(cosine[i])) for i in pool
        ]

        if self.use_rerank and results:
            results = self._rerank(query, results, rerank_top_n)
        else:
            results = results[:k]

        logger.debug(
            "Retrieved %d chunks for %r (top cosine=%.3f)",
            len(results), query[:60], max((s for _, s in results), default=0.0),
        )
        return results

    # ── reranking ─────────────────────────────────────────────────────────────
    def _rerank(
        self,
        query: str,
        candidates: list[tuple[Document, float]],
        top_n: int,
    ) -> list[tuple[Document, float]]:
        """Reorder candidates by cross-encoder score; preserve cosine in the tuple."""
        reranker = _get_reranker(self.reranker_model)
        pairs = [(query, doc.page_content) for doc, _ in candidates]
        ce_scores = reranker.predict(pairs)
        order = np.argsort(-np.asarray(ce_scores))
        return [candidates[i] for i in order[:top_n]]


def retrieve(
    query: str,
    vectorstore: Chroma,
    k: int = 6,
    rerank: bool = False,
    reranker_model: str = "BAAI/bge-reranker-base",
    top_n: int = 6,
    *,
    candidates: int = 10,
    embedder: Embeddings | None = None,
    use_bm25: bool = True,
) -> list[tuple[Document, float]]:
    """Backward-compatible functional wrapper around HybridRetriever.

    Builds (and caches) a HybridRetriever for the given vectorstore.  Existing
    call sites that pass only (query, vectorstore, k) keep working.
    """
    retriever = _get_cached_retriever(
        vectorstore, embedder, use_bm25=use_bm25,
        use_rerank=rerank, reranker_model=reranker_model,
    )
    return retriever.retrieve(query, k=k, candidates=candidates, rerank_top_n=top_n)


# ── module-level cache so BM25/embeddings load once per vectorstore ──────────
_cached_retriever: HybridRetriever | None = None
_cached_key: tuple | None = None


def _get_cached_retriever(
    vectorstore: Chroma,
    embedder: Embeddings | None,
    *,
    use_bm25: bool,
    use_rerank: bool,
    reranker_model: str,
) -> HybridRetriever:
    global _cached_retriever, _cached_key

    if embedder is None:
        embedder = vectorstore._embedding_function  # type: ignore[attr-defined]

    key = (id(vectorstore), use_bm25, use_rerank, reranker_model)
    if _cached_retriever is None or _cached_key != key:
        _cached_retriever = HybridRetriever(
            vectorstore, embedder,
            use_bm25=use_bm25, use_rerank=use_rerank, reranker_model=reranker_model,
        )
        _cached_key = key
    return _cached_retriever


def reset_retriever_cache() -> None:
    """Clear the cached retriever (call after rebuilding the index)."""
    global _cached_retriever, _cached_key
    _cached_retriever = None
    _cached_key = None
