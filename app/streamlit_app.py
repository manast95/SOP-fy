"""SOP-fy — AML SOP Assistant · Streamlit chat UI.

Run:  streamlit run app/streamlit_app.py   (or: make app)
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

st.set_page_config(
    page_title="SOP-fy — AML SOP Assistant",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading models…")
def _load_pipeline():
    from src.rag.chain import _get_components
    _get_components()
    return True


def _rebuild_index(chunk_size: int, overlap: int) -> str:
    from src.ingest.chunker import chunk_documents
    from src.ingest.index import build_index
    from src.ingest.loader import load_corpus
    from src.rag.chain import reset_pipeline
    from src.rag.embeddings import get_embedder
    from src.utils.config import cfg

    docs = load_corpus(cfg.corpus_dir)
    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)
    build_index(chunks, get_embedder(cfg.embeddings), cfg.persist_dir)
    reset_pipeline()
    _load_pipeline.clear()
    return f"Rebuilt: {len(chunks)} chunks from {len(docs)} sections."


def _highlight(text: str, span: str | None) -> str:
    """Bold the matched sentence within a chunk for the context viewer."""
    text = text.replace("\n", " ").strip()
    if span:
        span = span.strip()
        if span and span in text:
            text = text.replace(span, f"**:orange[{span}]**")
    return text


def _render_assistant(msg: dict) -> None:
    """Render an assistant turn: answer + matched span + citations + context."""
    st.markdown(msg["content"])

    span = msg.get("matched_span")
    citations = msg.get("citations", [])
    retrieved = msg.get("retrieved", [])
    qa_score = msg.get("qa_score")

    if span and msg["content"].strip() != REFUSAL_STRING:
        st.info(f"🔍 Most relevant sentence: _{span}_")

    if citations:
        with st.expander(f"Sources ({len(citations)})"):
            for c in citations:
                st.markdown(f"- `{c}`")

    if retrieved:
        with st.expander(
            f"Retrieved context — {len(retrieved)} chunks "
            f"(top cosine: {max(s for _, s in retrieved):.3f})"
        ):
            for i, (doc, score) in enumerate(retrieved, 1):
                src = doc.metadata.get("source", "")
                sec = doc.metadata.get("section", "")
                st.markdown(
                    f"**Chunk {i}** · cosine `{score:.3f}` · `{src} ▸ {sec}`"
                )
                # Highlight the matched span only in the top-ranked chunk.
                body = _highlight(doc.page_content, span if i == 1 else None)
                st.markdown(f"> {body[:600]}")
                if i < len(retrieved):
                    st.divider()

    if qa_score is not None:
        st.caption(f"Top chunk cosine: {qa_score:.3f}")


# ── Session state ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

REFUSAL_STRING = "That isn't covered in the current SOPs."

# ── Sidebar ───────────────────────────────────────────────────────────────
from src.utils.config import cfg  # noqa: E402

with st.sidebar:
    st.title("SOP-fy")
    st.caption("AML SOP Assistant — Acme Pay corpus")
    st.markdown("> **Synthetic corpus only.** No real/confidential data.")
    st.divider()

    st.subheader("Retrieval")
    k_val = st.slider("Chunks retrieved (k)", 2, 12, 6)
    threshold_val = st.slider(
        "Semantic floor (min cosine)", 0.0, 0.6, 0.30, 0.01,
        help="Top cosine below this → refusal. The lexical-overlap gate (0.5) does the rest.",
    )
    hybrid_on = st.checkbox(
        "Hybrid (dense + BM25)", value=cfg.retrieval.get("hybrid", True),
        help="Fuse semantic and keyword retrieval via Reciprocal Rank Fusion.",
    )
    rerank_on = st.checkbox(
        "Cross-encoder rerank", value=cfg.retrieval.get("rerank", False),
        help="Most accurate ordering; downloads a ~1GB model and adds CPU latency.",
    )
    # Push UI toggles into the live config (retrieval dict is mutable).
    cfg.retrieval["hybrid"] = hybrid_on
    cfg.retrieval["rerank"] = rerank_on

    st.divider()
    st.subheader("Index")
    with st.expander("Rebuild index"):
        chunk_size = st.number_input("Chunk size (chars)", value=700, step=50)
        overlap = st.number_input("Overlap (chars)", value=100, step=10)
        if st.button("Rebuild", use_container_width=True):
            with st.spinner("Rebuilding…"):
                st.success(_rebuild_index(int(chunk_size), int(overlap)))

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.caption("**Mode:** Fully local · zero API calls")
    st.caption("**Embedder:** `BAAI/bge-small-en-v1.5`")
    st.caption("**Retrieval:** hybrid dense + BM25 (RRF)")
    st.caption("**Corpus:** 15 synthetic Acme Pay SOPs")


# ── Main ──────────────────────────────────────────────────────────────────
st.title("SOP-fy — AML SOP Assistant")
st.caption(
    "Ask about the Acme Pay AML SOPs. Answers are grounded in the corpus — "
    "no outside knowledge, honest refusal when uncovered."
)

with st.spinner("Loading models…"):
    _load_pipeline()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_assistant(msg)
        else:
            st.markdown(msg["content"])


if prompt := st.chat_input("Ask about the Acme Pay SOPs…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching SOPs…"):
            from src.rag.chain import answer as _answer
            result = _answer(
                prompt,
                st.session_state.chat_history,
                k_override=k_val,
                threshold_override=threshold_val,
            )
        rendered = {
            "role": "assistant",
            "content": result.answer,
            "citations": result.citations,
            "retrieved": result.retrieved,
            "qa_score": result.qa_score,
            "matched_span": result.matched_span,
        }
        _render_assistant(rendered)

    st.session_state.messages.append(rendered)
    st.session_state.chat_history.extend(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": result.answer},
        ]
    )
