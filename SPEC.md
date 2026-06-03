# SOP-fy — Technical Specification

A Retrieval-Augmented Generation (RAG) assistant that answers questions over a corpus
of Anti-Money-Laundering (AML) Standard Operating Procedures, with grounded citations,
an honest-refusal guardrail, and a first-class retrieval/guardrail evaluation.

---

## 1. Goal

An analyst asks a natural-language question ("What's the threshold for filing a CTR?",
"How do we escalate a structuring alert?") and gets a **correct, grounded, cited** answer
drawn only from the SOP corpus — or a clear *"not covered in the SOPs"* when the corpus
lacks the answer.

**Core requirements**

1. **Grounded** — every answer is verbatim SOP text with a source + section citation;
   no invented procedures.
2. **Honest refusal** — out-of-scope questions are refused, not guessed. For a compliance
   tool, a confident wrong answer is worse than "I don't know."
3. **Evaluated** — real retrieval and guardrail metrics, not vibes.
4. **Corpus-agnostic** — `data/corpus/` is the only ingestion point; swap the corpus and
   re-index with no code changes.

**Non-goals:** a general chatbot; fine-tuning an LLM; production auth / multi-tenancy.

---

## 2. Data: a synthetic corpus by design

The system runs on a **synthetic, fictional "Acme Pay" AML Operations Manual** (15 SOP
documents + a README) plus a 32-item gold evaluation set. Using synthetic data is a
deliberate data-governance choice: real compliance SOPs are confidential, and a portfolio
project must never route confidential or NDA-covered material through embeddings/LLM APIs
or a public repository. The architecture is identical regardless of corpus.

```
data/
├── corpus/             # 15 SOP .md files + 00_README.md  (ONLY ingestion point)
├── eval/gold_qa.jsonl  # 32 items: 27 in-scope + 5 out-of-scope refusals
└── INGESTION_NOTE.md
```

Every threshold/number in the gold answers matches the corpus verbatim (₹10,00,000 CTR
limit, 7-day STR timeline, TM-03's ₹8,00,000–₹9,99,999 structuring band, 85 sanctions
match score, 5-year retention, etc.). This self-consistency is what makes the evaluation
trustworthy. `00_README.md` is corpus metadata and is **excluded from indexing** so that
out-of-scope queries cannot match the list of deliberately-absent topics.

---

## 3. Architecture

```
INDEXING (offline, once per corpus change)
  data/corpus/*.md
    ─► loader   (strip synthetic banner, split on headings, attach {source, section})
    ─► chunker  (recursive, ~700 chars, 100 overlap)
    ─► embedder (BAAI/bge-small-en-v1.5, normalized, CPU)
    ─► Chroma   (cosine space, persisted to chroma_db/)

QUERY TIME (per turn)
  question
    ─► (local) follow-up query rewrite using chat history
    ─► hybrid retrieve:  dense cosine  ⊕  BM25 lexical   (Reciprocal Rank Fusion)
    ─► (optional) bge-reranker cross-encoder re-ordering
    ─► guardrail:  semantic floor  AND  lexical-overlap gate
         │                                   │
         ▼ (in scope)                        ▼ (out of scope)
    extract top chunk (FAQ-aware) +     "That isn't covered in the current SOPs."
    cite source ▸ section + highlight
    the best-matching sentence
```

---

## 4. Components

| Module | Responsibility |
|---|---|
| `src/ingest/loader.py` | Load `.md`, strip the synthetic banner, split on headings, attach `{source, section}`. Excludes `00_README.md`. |
| `src/ingest/chunker.py` | Recursive, config-driven chunking; per-source `chunk_id`. |
| `src/ingest/index.py` | Embed + persist to Chroma (cosine space). |
| `src/rag/embeddings.py` | Embedder factory (local `bge` / OpenAI). Optional HF-Hub SSL bypass for corporate TLS proxies. |
| `src/rag/retriever.py` | `HybridRetriever`: dense ⊕ BM25 via RRF, optional cross-encoder rerank. Always returns `(Document, cosine)`. |
| `src/rag/guardrails.py` | Out-of-scope detection: semantic floor + lexical-overlap gate. |
| `src/rag/query_rewrite.py` | LLM-free follow-up rewriting (carry topical words forward). |
| `src/rag/extractor.py` | Chunk-level extraction (FAQ-aware), best-matching-sentence highlight. |
| `src/rag/llm.py` | Provider abstraction (Claude / OpenAI / Gemini / Ollama) for the generative mode. |
| `src/rag/prompts.py` | System prompt + the exact refusal string. |
| `src/rag/chain.py` | End-to-end `answer()` → `{answer, citations, retrieved, matched_span}`. |
| `src/eval/retrieval_eval.py` | recall@k, MRR, per-file recall, guardrail threshold sweep. |
| `src/eval/ragas_eval.py` | ROUGE generation quality, refusal accuracy, **in-scope answer rate** (false-refusal detection). |
| `app/streamlit_app.py` | Chat UI: citations, retrieved-context viewer, span highlight, settings sidebar. |
| `api/main.py` | FastAPI `/chat` with per-session memory. |

---

## 5. The guardrail (why two signals)

`bge-small` produces a narrow cosine range, so the similarity bands for in-scope
(~0.67–0.86) and out-of-scope (~0.50–0.75) questions **overlap** — a single similarity
threshold cannot separate them without a high false-refusal rate. The guardrail therefore
combines:

1. **Semantic floor** — top cosine must clear `min_similarity` (0.30); catches garbage.
2. **Lexical-overlap gate** — the query's content words must appear in the retrieved
   chunks above `min_lexical_overlap` (0.5). This is the decisive signal: out-of-scope
   queries (stock price, CEO, password) use vocabulary absent from the corpus.

The operating point (0.5) is chosen from a published **threshold sweep** (see the eval
report) that exposes the in-scope-recall vs out-of-scope-refusal trade-off.

---

## 6. Evaluation methodology

- **Retrieval:** recall@k, MRR, per-file recall — "did the right chunk get retrieved?"
  (the most common silent RAG failure).
- **Guardrail (both directions):** out-of-scope **refusal accuracy** *and* in-scope
  **answer rate**. Measuring only the former hides false refusals — the silent failure.
- **Generation:** ROUGE-1/2/L + exact-match against the gold ideal answers.
- **Failure analysis:** retrieval misses and false refusals are listed, not just averages.

`make eval` writes [`reports/eval_report.md`](reports/eval_report.md).

---

## 7. Configuration (`config.yaml`)

All knobs are config-driven: embeddings provider/model, chunking strategy/size/overlap,
retrieval (`k`, `candidates`, `hybrid`, `rerank`, `min_similarity`, `min_lexical_overlap`),
and the LLM provider. API keys live in a git-ignored `.env` loaded via `python-dotenv`.

---

## 8. Stack

Python 3.11+ · LangChain · Chroma · `BAAI/bge-small-en-v1.5` · `rank-bm25` ·
`BAAI/bge-reranker-base` (optional) · ROUGE/RAGAS eval · Streamlit · FastAPI · pytest.
