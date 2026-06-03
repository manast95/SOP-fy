# How to plug this into Project 2 (SOP Assistant)

This `data/` folder is ready to drop straight into your `sop-assistant/` project root.

```
sop-assistant/
└── data/
    ├── corpus/        <-- 15 synthetic SOP files + README (the ONLY ingestion point)
    ├── eval/
    │   └── gold_qa.jsonl   <-- 32 eval items (27 in-scope + 5 out-of-scope refusals)
    └── INGESTION_NOTE.md   <-- this file
```

## What changes in the build plan
Because the corpus is already written, you can **SKIP Phase 1** (corpus generation) of the
Project 2 spec. Tell Claude Code:

> "The synthetic corpus already exists in data/corpus/ and the gold eval set in
> data/eval/gold_qa.jsonl. Skip Phase 1 (corpus generation). Start at Phase 2 (ingestion +
> index): load every .md in data/corpus/, chunk on headings, embed, and persist to Chroma."

Then continue with Phases 3–6 exactly as written in the Project 2 SPEC.

## Build the index
After implementing ingestion (Phase 2):
```
make index          # or: python scripts/02_build_index.py
```

## Run the evaluation (Phase 4)
```
python scripts/04_run_eval.py
```
This uses `data/eval/gold_qa.jsonl` to measure retrieval (recall@k, MRR) and generation
(faithfulness, answer relevance) — and to confirm the 5 out-of-scope questions correctly
trigger the "not covered in the SOPs" refusal.

## Ground-truth integrity (already verified)
- Every `expected_sources` entry points to a real file in `corpus/`.
- Every threshold/number in the gold answers matches the corpus exactly (self-consistent).
- 5 deliberately out-of-scope questions (stock price, leave, password reset, marketing, CEO)
  test the refusal guardrail — there is intentionally no corpus content on these.
