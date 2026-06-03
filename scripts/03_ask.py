#!/usr/bin/env python3
"""CLI: ask one question and print the grounded answer with citations.

Usage:
    python scripts/03_ask.py "What is the CTR threshold?"
    python scripts/03_ask.py  # interactive prompt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.chain import answer
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _ask(question: str) -> None:
    print(f"\nQ: {question}")
    print("─" * 60)

    result = answer(question)

    print(f"\nA: {result.answer}")

    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(f"  • {c}")

    if result.rewritten_query:
        print(f"\n[Query rewritten to: {result.rewritten_query!r}]")

    top_score = result.retrieved[0][1] if result.retrieved else 0.0
    print(f"\n[Top retrieval score: {top_score:.3f}  |  chunks used: {len(result.retrieved)}]")


def main() -> None:
    if len(sys.argv) > 1:
        _ask(" ".join(sys.argv[1:]))
    else:
        print("SOP-fy — AML SOP Assistant (type 'quit' to exit)")
        while True:
            try:
                q = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("quit", "exit", "q"):
                break
            if q:
                _ask(q)


if __name__ == "__main__":
    main()
