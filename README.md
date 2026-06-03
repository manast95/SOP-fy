# SOP-fy — AML SOP Assistant (RAG Chatbot)

A Retrieval-Augmented Generation chatbot that answers compliance-analyst questions
**grounded strictly in a corpus of AML Standard Operating Procedures**, with honest
refusal when a question isn't covered, and a real retrieval + guardrail evaluation.

> **Synthetic data by design.** Built on a fictional "Acme Pay" AML SOP corpus — no
> real or confidential data is used. The system is corpus-agnostic: drop an authorized
> corpus into `data/corpus/` and re-index, no code changes. See
> [`SPEC.md` §2](SPEC.md#2-data-a-synthetic-corpus-by-design) for the data-governance rationale.

## Highlights

- **Fully local & offline** — `bge-small-en-v1.5` embeddings + Chroma + extractive
  answering. **No API keys, no LLM calls, zero hallucination** (answers are verbatim
  SOP text). An LLM provider (Claude / OpenAI / Gemini / Ollama) is abstracted behind
  config if you want generative answers.
- **Hybrid retrieval** — dense (cosine) + BM25 (lexical) fused with Reciprocal Rank
  Fusion; optional `bge-reranker` cross-encoder.
- **Two-signal guardrail** — semantic floor + lexical-overlap gate. BGE-small's cosine
  bands for in/out-of-scope *overlap*, so a single similarity threshold can't separate
  them — the lexical gate is the decisive signal.
- **Honest evaluation** — recall@k, MRR, per-file recall, in-scope answer rate **and**
  out-of-scope refusal accuracy, plus a guardrail threshold sweep. See
  [`reports/eval_report.md`](reports/eval_report.md).
- **Interfaces** — Streamlit chat UI (citations + retrieved-context viewer + span
  highlight) and a FastAPI `/chat` endpoint.

## Quick start

```bash
make setup                       # install deps
cp .env.example .env             # (optional) only needed for generative LLM providers
make index                       # build the Chroma vector index
make ask Q="What is the CTR threshold?"   # or: python scripts/03_ask.py "..."
make app                         # Streamlit chat UI
make eval                        # write reports/eval_report.md
make test                        # pytest
make api                         # FastAPI on :8000  (docs at /docs)
```

> **Corporate TLS proxy (e.g. Zscaler)?** If HuggingFace model downloads fail with SSL
> errors, set `HF_HUB_DISABLE_SSL_VERIFY=1` in `.env` (see `.env.example`).

## How it works

```
data/corpus/*.md ─► load (strip banner, split on headings)
                 ─► chunk (recursive, 700/100) ─► embed (bge-small) ─► Chroma

query ─► hybrid retrieve (dense ⊕ BM25 via RRF) ─► [optional rerank]
      ─► guardrail (semantic floor + lexical overlap) ──► refuse if out of scope
      ─► extract top chunk (FAQ-aware) + cite + highlight best sentence
```

Full design — components, the two-signal guardrail, and evaluation methodology — is in
[`SPEC.md`](SPEC.md).

## Evaluation (current)

| Metric | Score |
|---|---|
| Recall@6 | 1.000 |
| MRR | 0.86 |
| In-scope answer rate | 1.000 (27/27) |
| Out-of-scope refusal accuracy | 0.80 (4/5) |

The one out-of-scope leak ("vacation days for **AML analysts**") genuinely shares corpus
vocabulary — reported honestly rather than overfit. Full breakdown + threshold sweep in
[`reports/eval_report.md`](reports/eval_report.md).

## Configuration

All knobs live in [`config.yaml`](config.yaml): embeddings, chunking, retrieval
(`k`, `hybrid`, `rerank`, `min_similarity`, `min_lexical_overlap`), and the LLM provider.
Secrets live in a git-ignored `.env` loaded via `python-dotenv`.

## Stack

Python 3.11+ · LangChain · Chroma · `bge-small-en-v1.5` · rank-bm25 · `bge-reranker`
(optional) · RAGAS/ROUGE eval · Streamlit · FastAPI · pytest

## Limitations & production notes

- Extractive answers are faithful but verbatim — a generative provider gives more fluent
  synthesis (toggle in `config.yaml`).
- Local follow-up rewriting is heuristic; contrastive follow-ups ("what about for X?")
  are best handled by a generative rewriter.
- Production would add: auth, request logging/monitoring, prompt governance, human
  review of refusals, and a persistent session store (the API uses in-memory sessions).
