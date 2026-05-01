# Finding — `table_summary` Ablation on pj-doc

A controlled A/B of the new `table_summary` enricher (and the cohere
reranker) against the Step 4 baseline. Pj-doc only, 39-question
testset. Result: **`table_summary` did not help; the cohere reranker
did not help; the hybrid retrieval stack did all the heavy lifting.**

Companion to:

- [`docs/BENCHMARK-chunk.md`](../BENCHMARK-chunk.md) — the row-by-row
  numbers and per-run artifact pointers.
- [`docs/indexing/3-layers.md`](3-layers.md) — Layer 1 (Vector) /
  Layer 2 (Metadata) / Layer 3 (Chunk Design) framing.
- [`docs/sub-plans/multi-doc-rag-mvp-plan.md`](../sub-plans/multi-doc-rag-mvp-plan.md) —
  Step 4 follow-up section.

---

## 1. What was tested

Four configurations against the same chunks (pj-doc, `section_table`)
and same testset (39 questions, AVATAR-only).

| # | Enrichment | Retrieval | Reranker | Notes |
|---|---|---|---|---|
| 01 | none | simple (vector-only) | n/a | Step 4 baseline |
| 04 | `[table_summary, auto_keywords, auto_questions]` | hybrid | cohere ON | full MVP 3 + summary |
| 04b | `[table_summary, auto_keywords, auto_questions]` | hybrid | OFF | rerank-off variant |
| 05 | `[auto_keywords, auto_questions]` (no summary) | hybrid | OFF | **clean A/B against 04b** |

All on `gpt-4.1-nano` for enrichment + generation, `text-embedding-3-small`
for embeddings, `dedup_family: true` in hybrid retrieval. Generator,
chunker, embedding model identical across all rows.

## 2. Results

### Quality

| # | element_mrr_at_10 | num_match | substring_match | top_k_redundancy |
|---|---:|---:|---:|---:|
| 01 baseline | 0.833 | 0.852 | 0.718 | 0.431 |
| 04 summary + rerank | 0.889 | 0.926 | 0.769 | **0.285** |
| 04b summary, no rerank | 0.887 | 0.926 | 0.795 | 0.290 |
| 05 **no summary**, no rerank | 0.884 | **0.963** | 0.795 | 0.295 |

`element_hit` and `element_recall` were 1.000 across all rows — every
question's gold table was retrievable. The signal is in MRR / num_match
/ substring.

### Latency

| # | Retrieval p95 | E2E p95 |
|---|---:|---:|
| 01 baseline (simple) | **437ms** | **1689ms** |
| 04 summary + rerank | 4300ms | 5313ms |
| 04b summary, no rerank | 649ms | 2032ms |
| 05 no summary, no rerank | **450ms** | **1785ms** |

## 3. The three findings

### Finding A — `table_summary` did not help on this testset

Clean A/B at the new default stack (rerank off):

| | 04b (summary ON) | 05 (summary OFF) | Δ |
|---|---:|---:|---:|
| element_mrr_at_10 | 0.887 | 0.884 | −0.003 |
| **num_match** | 0.926 | **0.963** | **−0.037** |
| substring_match | 0.795 | 0.795 | 0.000 |

`table_summary` *regressed* `num_match` by ~3.7 points (≈ 1.4 of 39
questions flipped from hit to miss on the answer-extraction step) and
moved nothing else. The earlier row 04-vs-01 win that looked like a
summary lift was actually the retrieval stack change underneath.

### Finding B — cohere reranker did not help on this testset

Same pair, rerank on/off (rows 04 vs 04b):

| | 04 (rerank ON) | 04b (rerank OFF) | Δ |
|---|---:|---:|---:|
| element_mrr_at_10 | 0.889 | 0.887 | +0.002 |
| num_match | 0.926 | 0.926 | 0.000 |
| substring_match | 0.769 | 0.795 | **−0.026** |
| **Retrieval p95** | 4300ms | 649ms | **+3651ms** |

Cohere rerank-v3.5 added **+3.65s of retrieval p95 latency** for
zero-to-negative quality movement. Disabled in `rag-ir-mvp3-table-summary.yml`
under task #14; remains available as `enable: true` for promotion runs
on bigger / more adversarial testsets.

### Finding C — hybrid retrieval was the lever doing all the work

Comparing the simple-retrieval baseline (row 01) against the cheapest
shipping stack (row 05 — hybrid + dedup + auto_keywords + auto_questions,
no summary, no rerank):

| | 01 baseline (simple) | 05 (hybrid + auto_kw + auto_q) | Δ |
|---|---:|---:|---:|
| element_mrr_at_10 | 0.833 | 0.884 | **+0.051** |
| **num_match** | 0.852 | **0.963** | **+0.111** |
| substring_match | 0.718 | 0.795 | **+0.077** |
| top_k_redundancy | 0.431 | 0.295 | −0.136 (better) |
| Retrieval p95 | 437ms | 450ms | +13ms |

**+11.1 percentage-points on `num_match` for ~13ms of added latency.**
This is the real win in the Step 4 follow-up. BM25 over `chunk.content`
(which has the raw cell text including row labels and numbers) does
the cell-level lookup that vector-only embedding misses. Combined with
`auto_questions` (HyQE) for natural-language anchoring and
`dedup_family` to cut top-k duplication, the hybrid stack is doing the
job the table_summary was supposed to do — at no extra LLM cost per
ingest.

## 4. Why `table_summary` backfired (mechanism)

Two things conspire:

1. **Summaries hallucinated specific numbers** when reading the
   currently-noisy `table_html` (10+ pad columns, split currency cells,
   repeated multi-row headers). Inspection caught:
   - `chunk:56`: "hundreds of millions of units" vs. actual $8,810
     (2023) / $438,533 (2024).
   - `chunk:129`: "total lease payments of $672.2 million" vs. actual
     ~$672K — three orders of magnitude off.
   - `chunk:170`: "yen" labels on USD figures.
   - `chunk:21`: "$0.01 par value" vs. actual $0.00001 (post-subdivision).
2. **Option B drops raw cells from the embed text for tables** — the
   summary becomes the dominant signal in the table-chunk vector. When
   the summary's numbers are wrong, the embedding lands in the wrong
   neighborhood, retrieval ranks the wrong table at the top, and the
   LLM (which still reads accurate HTML at prompt time) extracts a
   correct number from the *wrong* table.

`auto_questions` (HyQE) doesn't have this failure mode because the
generated questions don't have to commit to specific magnitudes —
they're query-shaped (`"What was Project Dawn's cash position 2024?"`),
so embedding similarity is governed by concept overlap rather than by
the LLM's ability to read messy table cells correctly.

## 5. New recommended default stack

For the inner-loop iteration on this corpus:

```yaml
enrichment:
  pipeline:
    - auto_keywords
    - auto_questions
  options:
    auto_keywords:  { model: gpt-4.1-nano, temperature: 0.2, topn: 3 }
    auto_questions: { model: gpt-4.1-nano, temperature: 0.2, topn: 3 }

retrieval:
  provider: hybrid
  options:
    top_k: 10
    bm25_candidates: 50
    vector_candidates: 50
    rrf_k: 60
    dedup_family: true
  reranker:
    enable: false        # available; disabled by default
    provider: cohere
    options:
      model: rerank-v3.5
      candidates: 30
      top_k: 10
```

Shipped as [`configs/rag-ir-mvp3-no-summary.yml`](../../configs/rag-ir-mvp3-no-summary.yml).

## 6. What's still on the table

These don't change the conclusion above, but they may flip it on
re-eval:

- **TODO #13 — improve HTML→markdown converter.** Current markdown
  has 10+ pad columns, split currency cells, repeated multi-row
  headers. Cleaning this up (and using the cleaned markdown as
  `table_summary`'s input instead of HTML) should reduce numeric
  hallucinations. Re-test `table_summary` after that lands.
- **Testset bias.** The current testset was generated against
  `section_table` chunks WITHOUT enrichment. It may have a structural
  bias toward the original chunks that masks enrichment value. Step 2
  (`testset_v1.jsonl`) will produce a less-biased testset.
- **Different corpora.** Promotion-grade benchmarks (FinanceBench, a
  future cross-doc testset) may show the reranker and/or
  `table_summary` earning their keep where the 39-question pj-doc
  testset doesn't. Treat the disable as a *default*, not a deletion.

## 7. Run artifacts

| # | Run dir | Config |
|---|---|---|
| 01 baseline | [rag-dev-section-table-20260425-0735](../../experiments/eval/rag-dev-section-table-20260425-0735/) | [`rag-dev-section-table.yml`](../../configs/rag-dev-section-table.yml) |
| 04 summary + rerank | [rag-ir-mvp3-table-summary-20260425-0920](../../experiments/eval/rag-ir-mvp3-table-summary-20260425-0920/) | [`rag-ir-mvp3-table-summary.yml`](../../configs/rag-ir-mvp3-table-summary.yml) (rerank later disabled) |
| 04b summary, no rerank | [rag-ir-mvp3-table-summary-norerank-20260425-1313](../../experiments/eval/rag-ir-mvp3-table-summary-norerank-20260425-1313/) | (deleted standalone — same as 04 with `reranker.enable: false`) |
| 05 no summary, no rerank | [rag-ir-mvp3-no-summary-20260425-1606](../../experiments/eval/rag-ir-mvp3-no-summary-20260425-1606/) | [`rag-ir-mvp3-no-summary.yml`](../../configs/rag-ir-mvp3-no-summary.yml) |

## 8. Conventions used in this finding

- **Deterministic-only eval** (no `--full-eval`). RAGAS metrics not
  reported. Per CLAUDE.md "Two run modes" discipline, deterministic-
  only rows are valid history; only promotion runs need RAGAS.
- **`element_*` metrics** (`element_hit`, `element_recall`,
  `element_mrr_at_10`) over the chunker-bias-prone `retrieval_*`
  metrics, since the testset's `evidence_chunk_ids` reference the old
  `avatar_comments_doc:chunk:N` ID scheme but the freshly-chunked
  chunks have `pj-doc:chunk:N`. Element IDs are stable across
  chunkers / re-runs because they come from the parser, so element-
  level metrics compare fairly. See `_compute_deterministic_metrics`
  in `xrag/pipelines/eval_run.py` for the implementation.
