"""OPTIONAL stub — the corpus is pre-built. Not on the critical path.

Run only if you want to regenerate or extend the synthetic SOP files.
Existing files are NEVER overwritten unless --force is passed.
"""

from __future__ import annotations

from pathlib import Path


def generate_corpus(
    titles_outline: list[tuple[str, str]],
    out_dir: Path,
    llm: object,
    *,
    force: bool = False,
) -> None:
    """Draft each (title, outline) pair as a synthetic SOP .md file.

    Args:
        titles_outline: list of (filename_stem, outline_text) tuples.
        out_dir: destination directory (data/corpus/).
        llm: callable that accepts a prompt and returns generated text.
        force: if False (default), skip files that already exist.
    """
    raise NotImplementedError(
        "Corpus generation is off the critical path — use the pre-built files in data/corpus/."
    )
