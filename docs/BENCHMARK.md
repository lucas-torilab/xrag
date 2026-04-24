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

| # | Config | Chunker | Retriever | top_k | LLM | Recall@10 | fa | ar | cp | ret_p95 | e2e_p95 | Artifacts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01 | rag-ir-baseline | section_table | simple | 5 | gpt-4.1-mini | 0.889 | 0.95 | 0.81 | 0.78 | 4217ms | 5431ms | [20260424-0657](../experiments/eval/rag-ir-baseline-20260424-0657/) |
| 02 | rag-ir-baseline-ragflow | ragflow | simple | 5 | gpt-4.1-mini | n/a* | 0.87 | 0.81 | **0.81** | 4290ms† | 6019ms† | [20260424-0705](../experiments/eval/rag-ir-baseline-ragflow-20260424-0705/) |
| 03 | rag-ir | section_table | simple | 20 | gpt-4.1-mini | **1.000** | 0.94 | **0.86** | 0.62 | **431ms** | 3723ms | [20260424-0712](../experiments/eval/rag-ir-20260424-0712/) |
| 04 | rag-ir-hybrid | section_table | hybrid | 5 | gpt-4.1-mini | 0.889 | 0.91 | 0.79 | 0.76 | 450ms | **2940ms** | [20260424-0724](../experiments/eval/rag-ir-hybrid-20260424-0724/) |
| 05 | rag-avatar-eval | section_table | hybrid | 10 | gpt-4o | **1.000** | 0.94 | **0.84** | 0.79 | 4849ms | 5835ms | [20260424-0637](../experiments/eval/rag-avatar-eval-20260424-0637/) |

\* ragflow's retrieval_recall is not comparable — the testset's `evidence_chunk_ids` reference section_table chunk IDs. RAGAS scores are the valid comparison metric for chunker variants.

† rows 01 and 02 ran before the `SimpleRetriever.warmup()` patch; their p95 latency includes the ~4s LangChain OpenAIEmbeddings lazy-init cold-start. Subsequent runs (row 03+) show the warmed baseline.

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
