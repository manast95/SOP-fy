"""Generation quality metrics + refusal accuracy — fully LLM-free.

Uses ROUGE-1/2/L and exact-match to measure answer quality against the
gold ideal answers.  No API key, no network calls.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RagasMetrics:
    rouge1: Optional[float]
    rouge2: Optional[float]
    rougeL: Optional[float]
    exact_match: Optional[float]
    refusal_accuracy: float          # out-of-scope correctly refused (precision of refusal)
    in_scope_answer_rate: float      # in-scope correctly answered (recall — catches false refusals)
    n_in_scope_total: int
    n_in_scope_answered: int
    n_in_scope_evaluated: int        # subset scored with ROUGE
    n_out_of_scope: int
    false_refusals: list = field(default_factory=list)  # in-scope items wrongly refused
    ragas_error: Optional[str] = None


# ── helpers ──────────────────────────────────────────────────────────────────

def _load_gold(gold_path: Path) -> list[dict]:
    return [
        json.loads(l)
        for l in gold_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _strip_citation(answer: str) -> str:
    """Remove inline [source: …] tag from extractive answers for fair scoring."""
    if "[source:" in answer:
        answer = answer.split("[source:")[0]
    return answer.strip().strip('"').strip("'")


def _run_refusal_eval(items: list[dict]) -> tuple[float, list[dict]]:
    """Run chain on out-of-scope items; check for exact refusal string."""
    from src.rag.chain import answer
    from src.rag.prompts import REFUSAL_STRING

    results: list[dict] = []
    correct = 0
    for item in items:
        logger.info("Refusal check [%s]: %r", item.get("id"), item["question"][:60])
        res = answer(item["question"])
        ok = res.answer.strip() == REFUSAL_STRING
        correct += int(ok)
        results.append(
            {"id": item.get("id"), "question": item["question"],
             "answer": res.answer, "correct": ok}
        )

    acc = correct / len(items) if items else 1.0
    logger.info("Refusal accuracy: %d/%d = %.1f%%", correct, len(items), acc * 100)
    return acc, results


def _run_in_scope(in_scope: list[dict]) -> tuple[list[dict], list[dict]]:
    """Run the chain on ALL in-scope items.

    Returns (answered_samples, false_refusals).  A false refusal is an in-scope
    item the chain wrongly refused — the metric the old eval was blind to.
    """
    from src.rag.chain import answer
    from src.rag.prompts import REFUSAL_STRING

    answered: list[dict] = []
    false_refusals: list[dict] = []

    for item in in_scope:
        logger.info("In-scope [%s]: %r", item.get("id"), item["question"][:60])
        res = answer(item["question"])
        if res.answer.strip() == REFUSAL_STRING:
            top = res.retrieved[0][1] if res.retrieved else 0.0
            logger.warning("FALSE REFUSAL on in-scope item %s (top=%.3f)", item.get("id"), top)
            false_refusals.append(
                {"id": item.get("id"), "question": item["question"], "top_score": top}
            )
            continue
        answered.append(
            {
                "id": item.get("id"),
                "question": item["question"],
                "answer": res.answer,
                "ground_truth": item["ideal_answer"],
                "qa_score": res.qa_score,
            }
        )

    return answered, false_refusals


def _compute_rouge_metrics(samples: list[dict]) -> dict[str, float]:
    """Compute ROUGE-1/2/L and exact-match against gold ideal answers."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )

    r1, r2, rL, em = [], [], [], []

    for s in samples:
        pred = _strip_citation(s["answer"])
        ref = s["ground_truth"]

        scores = scorer.score(ref, pred)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rL.append(scores["rougeL"].fmeasure)
        em.append(1.0 if pred.lower() in ref.lower() or ref.lower() in pred.lower() else 0.0)

    n = len(samples)
    return {
        "rouge1": sum(r1) / n,
        "rouge2": sum(r2) / n,
        "rougeL": sum(rL) / n,
        "exact_match": sum(em) / n,
    }


# ── public entry point ────────────────────────────────────────────────────────

def run_ragas_eval(
    gold_path: Path,
    max_in_scope_samples: int = 10,
) -> RagasMetrics:
    """Run generation quality + refusal accuracy evaluation (LLM-free).

    Args:
        gold_path: Path to data/eval/gold_qa.jsonl.
        max_in_scope_samples: Number of in-scope items to score with ROUGE.

    Returns:
        RagasMetrics dataclass with ROUGE scores and refusal accuracy.
    """
    gold = _load_gold(gold_path)
    in_scope = [g for g in gold if g.get("expected_sources")]
    out_of_scope = [g for g in gold if not g.get("expected_sources")]

    # Refusal accuracy: out-of-scope items correctly refused.
    refusal_accuracy, _ = _run_refusal_eval(out_of_scope)

    # In-scope answer rate: in-scope items correctly answered (NOT refused).
    # This catches false refusals — the failure the old eval could not see.
    answered, false_refusals = _run_in_scope(in_scope)
    answer_rate = len(answered) / len(in_scope) if in_scope else 0.0
    logger.info(
        "In-scope answer rate: %d/%d = %.1f%%  (false refusals=%d)",
        len(answered), len(in_scope), answer_rate * 100, len(false_refusals),
    )

    # ROUGE over a deterministic sample of the answered items.
    random.seed(42)
    sample = random.sample(answered, min(max_in_scope_samples, len(answered)))
    scores: dict[str, float] | None = None
    error: str | None = None
    try:
        if sample:
            scores = _compute_rouge_metrics(sample)
            logger.info(
                "ROUGE — R1=%.3f  R2=%.3f  RL=%.3f  EM=%.3f",
                scores["rouge1"], scores["rouge2"],
                scores["rougeL"], scores["exact_match"],
            )
    except Exception as exc:
        error = str(exc)
        logger.error("ROUGE eval failed: %s", exc)

    return RagasMetrics(
        rouge1=scores["rouge1"] if scores else None,
        rouge2=scores["rouge2"] if scores else None,
        rougeL=scores["rougeL"] if scores else None,
        exact_match=scores["exact_match"] if scores else None,
        refusal_accuracy=refusal_accuracy,
        in_scope_answer_rate=answer_rate,
        n_in_scope_total=len(in_scope),
        n_in_scope_answered=len(answered),
        n_in_scope_evaluated=len(sample),
        n_out_of_scope=len(out_of_scope),
        false_refusals=false_refusals,
        ragas_error=error,
    )
