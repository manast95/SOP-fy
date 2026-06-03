"""Load Markdown SOP files and attach per-section metadata."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Matches the HTML comment banner on the first line of every SOP file.
_BANNER_RE = re.compile(r"<!--.*?-->", re.DOTALL)

_HEADERS_TO_SPLIT = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Read every .md in corpus_dir; return section-level Documents.

    Each Document carries metadata:
        source  — filename (e.g. '07_str_filing_procedure.md')
        section — the most specific heading text for the section
        h1/h2/h3 — raw heading values for richer citation display

    The SYNTHETIC banner comment is stripped from embedded text;
    provenance is preserved via the 'source' metadata field.

    Args:
        corpus_dir: Path to the directory containing SOP .md files.

    Returns:
        List of LangChain Document objects, one per heading-delimited section.
    """
    # strip_headers=True keeps headers only in metadata, not in page_content.
    # This avoids header-only chunks that share the document title with every
    # query about "Acme Pay" and artificially inflate similarity scores.
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT,
        strip_headers=True,
    )

    docs: list[Document] = []
    # 00_README.md is corpus metadata (lists absent topics by name), not a SOP.
    # Indexing it would make out-of-scope queries match their own keywords.
    md_files = [f for f in sorted(corpus_dir.glob("*.md")) if f.name != "00_README.md"]

    for md_file in md_files:
        raw = md_file.read_text(encoding="utf-8")
        clean = _BANNER_RE.sub("", raw).strip()

        sections = splitter.split_text(clean)

        for section in sections:
            # Skip sections whose body is just whitespace (header-only segments).
            if len(section.page_content.strip()) < 30:
                continue
            h1 = section.metadata.get("h1", "")
            h2 = section.metadata.get("h2", "")
            h3 = section.metadata.get("h3", "")
            # Use the most specific heading as the human-readable section label.
            section_label = h3 or h2 or h1 or md_file.stem

            docs.append(
                Document(
                    page_content=section.page_content,
                    metadata={
                        "source": md_file.name,
                        "section": section_label,
                        "h1": h1,
                        "h2": h2,
                        "h3": h3,
                    },
                )
            )

    logger.info(
        "Loaded %d sections from %d files in %s",
        len(docs),
        len(md_files),
        corpus_dir,
    )
    return docs
