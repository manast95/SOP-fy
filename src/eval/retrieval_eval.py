"""Retrieval evaluation — recall@k, MRR, per-file recall, and a threshold sweep."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalMetrics:
    recall_at_k: float
    mrr: float
    k: int
    n_items: int
    misses: list[dict] = field(default_factory=list)
    per_file_recall: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class SweepPoint:
    threshold: float
    in_scope_answer_rate: float
    refusal_accuracy: float


def _load_gold(gold_path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in gold_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _shared_components():
    """Reuse the chain's cached embedder + vectorstore to avoid reloading models."""
    from src.rag.chain import _get_components

    _, vectorstore, _ = _get_components()
    return vectorstore


def run_retrieval_eval(gold_path: Path, k: int = 6) -> RetrievalMetrics:
    """Compute recall@k, MRR, and per-file recall over in-scope gold items."""
    from src.rag.retriever import retrieve

    gold = _load_gold(gold_path)
    in_scope = [g for g in gold if g.get("expected_sources")]
    logger.info("Retrieval eval: %d in-scope items @ k=%d", len(in_scope), k)

    vectorstore = _shared_components()

    hits = 0
    reciprocal_ranks: list[float] = []
    misses: list[dict] = []
    per_file: dict[str, list[int]] = {}  # file -> [hits, total]

    for item in in_scope:
        results = retrieve(item["question"], vectorstore, k=k)
        retrieved_sources = [doc.metadata.get("source", "") for doc, _ in results]
        expected = set(item["expected_sources"])

        hit = any(s in expected for s in retrieved_sources)
        hits += int(hit)

        for f in expected:
            per_file.setdefault(f, [0, 0])
            per_file[f][1] += 1
            if f in retrieved_sources:
                per_file[f][0] += 1

        rank = next(
            (i for i, s in enumerate(retrieved_sources, 1) if s in expected), None
        )
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        if not hit:
            misses.append(
                {
                    "id": item.get("id", "?"),
                    "question": item["question"],
                    "expected": list(expected),
                    "retrieved": retrieved_sources,
                    "top_score": max((s for _, s in results), default=0.0),
                }
            )

    recall = hits / len(in_scope) if in_scope else 0.0
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0

    logger.info("Recall@%d=%.3f  MRR=%.3f  misses=%d/%d",
                k, recall, mrr, len(misses), len(in_scope))

    return RetrievalMetrics(
        recall_at_k=recall, mrr=mrr, k=k, n_items=len(in_scope), misses=misses,
        per_file_recall={f: (h, t) for f, (h, t) in per_file.items()},
    )


def run_threshold_sweep(
    gold_path: Path,
    k: int = 6,
    min_similarity: float = 0.30,
    thresholds: list[float] | None = None,
) -> list[SweepPoint]:
    """Sweep the lexical-overlap threshold and report the precision/recall curve.

    Retrieval is done once per question; the guardrail is then evaluated at each
    threshold in pure Python — cheap, and it exposes the in-scope-recall vs
    out-of-scope-refusal trade-off that motivates the chosen operating point.
    """
    from src.rag.guardrails import lexical_overlap
    from src.rag.retriever import retrieve

    if thresholds is None:
        thresholds = [round(0.1 * i, 1) for i in range(0, 11)]

    gold = _load_gold(gold_path)
    in_scope = [g for g in gold if g.get("expected_sources")]
    out_scope = [g for g in gold if not g.get("expected_sources")]

    vectorstore = _shared_components()

    def _measure(item: dict) -> tuple[float, float]:
        results = retrieve(item["question"], vectorstore, k=k)
        max_cos = max((s for _, s in results), default=0.0)
        lex = lexical_overlap(item["question"], results)
        return max_cos, lex

    in_measures = [_measure(i) for i in in_scope]
    out_measures = [_measure(i) for i in out_scope]

    points: list[SweepPoint] = []
    for th in thresholds:
        def refused(max_cos: float, lex: float) -> bool:
            return max_cos < min_similarity or lex < th

        ans = sum(0 if refused(c, l) else 1 for c, l in in_measures)
        ref = sum(1 if refused(c, l) else 0 for c, l in out_measures)
        points.append(
            SweepPoint(
                threshold=th,
                in_scope_answer_rate=ans / len(in_measures) if in_measures else 0.0,
                refusal_accuracy=ref / len(out_measures) if out_measures else 0.0,
            )
        )

    return points
