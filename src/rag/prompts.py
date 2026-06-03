"""System prompt and message templates for the SOP assistant.

The REFUSAL_STRING constant must match exactly the string used in gold_qa.jsonl.
"""

from __future__ import annotations

from langchain_core.documents import Document

# Must match gold_qa.jsonl ideal answers for out-of-scope items exactly.
REFUSAL_STRING = "That isn't covered in the current SOPs."

_SYSTEM_TEMPLATE = """\
You are an AML SOP assistant. Answer ONLY using the provided SOP excerpts.
- Cite the source file and section for every claim, like \
[source: 07_str_filing_procedure.md ▸ "Filing Timeline"].
- If the answer is not in the excerpts, say: "{refusal}". \
Do NOT use outside knowledge or guess.
- Be concise and procedural. Preserve exact thresholds/numbers from the SOPs.

EXCERPTS:
{{context}}""".format(
    refusal=REFUSAL_STRING
)

_REWRITE_SYSTEM = (
    "You rewrite follow-up questions into concise standalone questions. "
    "Output ONLY the rewritten question — no explanation."
)


def build_system_prompt(context: str) -> str:
    """Return the filled system prompt with retrieved context injected."""
    return _SYSTEM_TEMPLATE.replace("{context}", context)


def format_context(retrieved: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks into the EXCERPTS block for the system prompt."""
    parts: list[str] = []
    for doc, score in retrieved:
        source = doc.metadata.get("source", "unknown")
        section = doc.metadata.get("section", "")
        label = f'{source} ▸ "{section}"'
        parts.append(f"[Source: {label} | score={score:.3f}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def extract_citations(retrieved: list[tuple[Document, float]]) -> list[str]:
    """Return unique 'source ▸ section' strings from the retrieved chunks."""
    seen: set[str] = set()
    citations: list[str] = []
    for doc, _ in retrieved:
        source = doc.metadata.get("source", "")
        section = doc.metadata.get("section", "")
        citation = f'{source} ▸ "{section}"'
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return citations


def rewrite_query_prompt(question: str, history: list[dict[str, str]]) -> str:
    """Build the user message for a standalone-query rewrite."""
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in history[-4:]
    )
    return (
        f"Conversation so far:\n{history_text}\n\n"
        f"Follow-up question: {question}\n\n"
        "Rewrite as a standalone question:"
    )


REWRITE_SYSTEM = _REWRITE_SYSTEM
