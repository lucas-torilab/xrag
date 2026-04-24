# RAG Pipeline Benchmarks

Maintained table of all eval runs against our internal document corpus.
Append new rows — do not edit old ones. Best score per metric in **bold**.

Source of truth: `experiments/eval/experiments.jsonl` (one line per run).
Per-run artifacts under `experiments/eval/<config-stem>-YYYYMMDD-HHMM/`.

---

## Phase 1 targets (MVP gate)

| Metric | Target |
|---|---|
| Recall@10 | >= 0.80 |
| MRR@10 | >= 0.60 |
| Faithfulness | >= 0.85 |
| Answer Relevancy | >= 0.80 |
| Latency p95 (retrieval) | < 1000ms |

## Phase 2 targets (production)

| Metric | Target |
|---|---|
| Recall@10 | >= 0.90 |
| MRR@10 | >= 0.75 |
| Faithfulness | >= 0.95 |
| Answer Relevancy | >= 0.90 |
| Latency p95 (retrieval) | < 1000ms |

---

## IR document (AVATAR / Neksai) — 40 LLM-generated questions

Dataset: `data/artifacts/ir_document/eval-llm/testset.jsonl` (40 Qs across 5 categories).
Embedding: `text-embedding-3-small` for all rows.

| # | Config | Chunker | Retriever | top_k | LLM | Recall@10 | MRR@10 | fa | ar | cp | ret_p95 | e2e_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TBD | | | | | | | | | | | | |

> Columns: **fa** = faithfulness, **ar** = answer_relevancy, **cp** = context_precision

### Per-category breakdown (best config)

| Category | N | faith | ans_rel | recall | MRR@10 |
|---|---|---|---|---|---|
| TBD | | | | | |

---

## FinanceBench — AMD_2022_10K (7 questions)

Human-crafted questions. Primary metric: `answer_relevancy`.

| # | Config | Chunker | Retriever | top_k | fa | ar | cp | Misses |
|---|---|---|---|---|---|---|---|---|
| 01 | [baseline](../experiments/financebench-amd-section_table-gpt4.1mini-2026-04-15/) | section_table | simple | 5 | 0.93 | 0.26 | 0.26 | 5/7 |
| 02 | [simple k=20](../experiments/financebench-amd-section_table-gpt4.1mini-2026-04-15/) | section_table | simple | 20 | 0.93 | **0.63** | 0.28 | 2/7 |
| 03 | [hybrid k=5](../experiments/financebench-amd-hybrid-gpt4.1mini-2026-04-15/) | section_table | hybrid | 5 | 0.92 | 0.60 | **0.39** | 1/7 |

---

## Key findings (to be updated after each run batch)

| Finding | Evidence |
|---|---|
| TBD | |

## How to run a benchmark

```bash
# One config
scripts/eval/ir_hybrid_k5.sh

# All IR variants
scripts/eval/run_all.sh
```

## Latency expectations (after warmup fix)

Retriever warmup now pre-pays the cold-start cost (~4s) on the main thread
before dispatching concurrent workers. Per-query latency is consistent.

| Phase | p50 | p95 |
|---|---|---|
| Retrieval | ~300ms | <600ms |
| Generation | ~1000ms | <2500ms |
| E2E | ~1300ms | <3000ms |
