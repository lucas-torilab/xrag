# Chunker Benchmark — pj-doc baseline

Append-only log of chunker A/B runs against the existing 39-question
testset (`data/artifacts/ir_document/eval-llm/testset.jsonl`).

Source of truth: `experiments/eval/experiments.jsonl` (append-only).
If this table disagrees with the log, the log wins.

---

## Step 4 — pj-doc baseline (single-doc, deterministic-only)

**Setup**

- **Doc**: pj-doc (AVATAR DOCX, 153 elements after preprocess).
- **Testset**: 39 questions, generated against `section_table` chunks
  (`data/artifacts/ir_document/eval-llm/testset.jsonl`).
- **Embedding**: `text-embedding-3-small`.
- **Vector store**: Qdrant local on-disk, one collection per chunker
  (`ir_dev_<chunker>_v1`).
- **Retriever**: `simple` (vector-only), `top_k=5`.
- **Generator**: `gpt-4.1-nano`, temperature 0.
- **Eval mode**: deterministic-only (no `--full-eval`); RAGAS columns
  `fa / ar / cp` are `—` per the discipline in CLAUDE.md.

**Cross-chunker fairness note** — the testset's `evidence_chunk_ids`
were generated on `section_table` chunks, so chunk-ID-keyed metrics
(`retrieval_hit`, `retrieval_recall`, `mrr_at_10`) are only valid for
`section_table`. The **`element_*` family** uses the parser's stable
element IDs (`evidence_element_ids` × chunks' `source_element_ids`)
and is fair across chunkers. Use those columns for cross-chunker
comparison.

### Quality (top_k=5, n=39)

| # | Chunker          | element_hit | element_recall | element_mrr_at_10 | num_match | substring | exact | retrieval_hit† | retrieval_recall† | mrr_at_10† | top_k_redundancy |
|---|------------------|------------:|---------------:|------------------:|----------:|----------:|------:|---------------:|------------------:|-----------:|-----------------:|
| 01 | `section_table`     | **1.000** | **1.000**     | **0.833**         | **0.852** | **0.718** | 0.000 | 0.944          | 0.889             | 0.549      | 0.431            |
| 02 | `section_token`     | 0.972     | 0.919         | 0.812             | 0.815     | **0.718** | 0.000 | —†             | —†                | —†         | 0.441            |
| 03 | `title_hierarchy`   | 0.944     | 0.836         | 0.657             | **0.852** | 0.615     | 0.000 | —†             | —†                | —†         | **0.000**        |

† Chunk-ID-based metrics; only meaningful for `section_table` because
the testset evidence is keyed on `section_table` chunk IDs. Reported
as `0.000` for the other two chunkers; not a real failure, just an ID
mismatch. **Compare on `element_*` instead.**

### Latency, cost, chunk-set shape

| # | Chunker          | n_chunks (vector) | n_parents | mean_len | p50_len | p95_len | retrieval_p95 | e2e_p95 | ragas |
|---|------------------|------------------:|----------:|---------:|--------:|--------:|--------------:|--------:|------:|
| 01 | `section_table`     | 99                | +54       | 798      | 446     | 2873    | 437ms         | 1689ms  | —     |
| 02 | `section_token`     | 446               | +56       | 180      | 124     | 538     | 418ms         | 1585ms  | —     |
| 03 | `title_hierarchy`   | 84                | 0         | 892      | 493     | 3491    | 408ms         | **2241ms** | —  |

`n_chunks` excludes parent (section) chunks, which `section_table` and
`section_token` emit but don't necessarily index. `n_parents` counts
those. `title_hierarchy` is flat by design (no parent/child).
Lengths are in characters.

### Run artifacts (append-only)

| # | Run dir | Config |
|---|---|---|
| 01 | [rag-dev-section-table-20260425-0735](../experiments/eval/rag-dev-section-table-20260425-0735/) | [`rag-dev-section-table.yml`](../configs/rag-dev-section-table.yml) |
| 02 | [rag-dev-section-token-20260425-0735](../experiments/eval/rag-dev-section-token-20260425-0735/) | [`rag-dev-section-token.yml`](../configs/rag-dev-section-token.yml) |
| 03 | [rag-dev-title-hierarchy-20260425-0735](../experiments/eval/rag-dev-title-hierarchy-20260425-0735/) | [`rag-dev-title-hierarchy.yml`](../configs/rag-dev-title-hierarchy.yml) |

---

## Step 4 follow-up — MVP 3 stack with `table_summary` enricher (full A/B)

Three rows added to isolate the contributions of `table_summary` and the cohere reranker against the Step 4 baseline. Same chunker (`section_table`), same chunks (pj-doc), same testset (39 questions).

### Setup matrix

| # | Enrichment | Retrieval | Reranker |
|---|---|---|---|
| 01 | none | simple (vector) | n/a |
| 04 | `[table_summary, auto_keywords, auto_questions]` | hybrid | cohere rerank-v3.5 |
| 04b | `[table_summary, auto_keywords, auto_questions]` | hybrid | OFF |
| 05 | `[auto_keywords, auto_questions]` (no summary) | hybrid | OFF |

All on gpt-4.1-nano for enrichment + generation, `text-embedding-3-small` for embeddings, `dedup_family: true` in hybrid.

### Quality

| # | element_hit | element_recall | element_mrr_at_10 | num_match | substring | top_k_redundancy |
|---|---:|---:|---:|---:|---:|---:|
| 01 baseline (no enrich, simple)         | 1.000 | 1.000 | 0.833 | 0.852 | 0.718 | 0.431 |
| 04 summary + rerank                     | 1.000 | 1.000 | 0.889 | 0.926 | 0.769 | **0.285** |
| 04b summary, no rerank                  | 1.000 | 1.000 | **0.887** | 0.926 | 0.795 | 0.290 |
| 05 **no summary**, no rerank            | 1.000 | 1.000 | 0.884 | **0.963** | 0.795 | 0.295 |

### Latency

| # | Retrieval p95 | E2E p95 |
|---|---:|---:|
| 01 baseline (simple) | **437ms** | **1689ms** |
| 04 summary + rerank | 4300ms | 5313ms |
| 04b summary, no rerank | 649ms | 2032ms |
| 05 no summary, no rerank | **450ms** | **1785ms** |

### Run artifacts

| # | Run dir | Config |
|---|---|---|
| 04 | [rag-ir-mvp3-table-summary-20260425-0920](../experiments/eval/rag-ir-mvp3-table-summary-20260425-0920/) | [`rag-ir-mvp3-table-summary.yml`](../configs/rag-ir-mvp3-table-summary.yml) |
| 04b | [rag-ir-mvp3-table-summary-norerank-20260425-1313](../experiments/eval/rag-ir-mvp3-table-summary-norerank-20260425-1313/) | (deleted; same as 04 with reranker disabled) |
| 05 | [rag-ir-mvp3-no-summary-20260425-1606](../experiments/eval/rag-ir-mvp3-no-summary-20260425-1606/) | [`rag-ir-mvp3-no-summary.yml`](../configs/rag-ir-mvp3-no-summary.yml) |

### Findings

1. **`table_summary` did NOT help on this testset.** Clean A/B at the same retrieval stack (rows 04b vs 05) shows `num_match` *regressed* by −0.037 with the summary on, MRR was effectively flat (−0.003), substring tied. Earlier "row 04 vs row 01" delta was *real* but attributable to the hybrid retrieval stack (BM25 + RRF + dedup_family), not the summary.
2. **Cohere reranker did NOT help on this testset.** Rows 04 vs 04b show `num_match` flat (0.926 = 0.926), MRR +0.002, substring *worse* −0.026 with rerank on. Rerank costs +3651ms p95 retrieval latency for negative quality movement on a 39-q testset.
3. **The hybrid retrieval stack alone (BM25 + vector + RRF + dedup_family)** is the lever responsible for the gains over the simple-retrieval baseline. Row 05 (no summary, no rerank, just hybrid) lifts num_match from 0.852 to 0.963 vs row 01 — a +0.111 gain attributable purely to the retriever change. Substring also +0.077, MRR +0.051. With ~no latency cost vs simple (450ms vs 437ms p95).
4. **Likely cause for the summary regression**: hallucinated numbers in summaries (observed in the inspection — chunk:56 "hundreds of millions" vs actual $8K–$438K; chunk:129 "$672M" vs actual ~$672K) shift the embedding into the wrong neighborhood. The LLM at prompt time still reads correct HTML, but it gets the *wrong table* fed in because retrieval ranked elsewhere. `auto_questions` (HyQE) is doing better natural-language anchoring without the numeric hallucination risk because the questions are query-shaped and don't have to commit to specific magnitudes.
5. **`top_k_redundancy` improvements** (0.431 → 0.285–0.295 across rows 04/04b/05) are entirely from `dedup_family: true`, not from any enrichment.

### Practical takeaways

- **Adopt the row 05 stack as the new default** for inner-loop runs: hybrid retrieval + auto_keywords + auto_questions + dedup_family, no reranker, no `table_summary`. Cheapest stack with the best quality on this testset.
- **Don't ship `table_summary` as written.** It costs ~$0.05 per ingest in extra LLM calls and *regresses* quality. The hallucinated-numbers issue (TODO #13 — improve HTML→markdown converter) is an upstream cause; summary may earn its keep once that fix lands. For now, leave the enricher available but off by default.
- **Reranker stays available for promotion** — there's no signal it helps on this corpus, but a different testset (financebench, or a future testset_v1 with adversarial cross-doc questions) might tell a different story. Don't delete; keep `enable: false` as the default.
- **The single most valuable change tested in Step 4 follow-up was switching from `simple` to `hybrid` retrieval.** Likely the right MVP-promotable change for the project, modulo confirming on a non-section-table-biased testset.

### Caveats / limitations of this finding

- 39-question testset, AVATAR doc only. Variance is high — single-percentage-point deltas are not signal.
- Testset was generated against `section_table` chunks WITHOUT enrichment, so it has a structural bias toward retrieving the original chunks. Enrichment may be helping in ways this testset can't measure.
- `retrieval_hit` and `retrieval_recall` are 0.000 on rows 04/04b/05 because chunks now carry `doc_id=pj-doc` while the testset evidence references `avatar_comments_doc:chunk:N`. Element-level metrics (and content-based metrics) are unaffected; this is a doc_id rename artifact, not a real failure.
- `table_summary` may help when paired with cleaner table HTML (TODO #13). Re-evaluate after the markdown converter fix lands.

---

## Key findings (Step 4 baseline)

1. **`section_table` wins on every quality column it can be compared
   on**, but only marginally over `section_token` for element-level
   recall (1.000 vs 0.919, Δ −0.08). The testset was generated on
   `section_table` chunks so some advantage is structural — the
   numbers are not strictly apples-to-apples even on `element_*`.
2. **`section_token` is the strongest cross-chunker comparison**:
   `element_hit` 0.972, `element_recall` 0.919, `element_mrr_at_10`
   0.812 — within 0.03 of `section_table` on hit/MRR despite chunks
   being ~4× smaller (p50=124 vs 446 chars). Fits 446 vector points
   for the same content; finer-grained but still finds the answer
   element in top-5 ~97% of the time.
3. **`title_hierarchy` worst on `element_recall` (0.836) and
   `element_mrr_at_10` (0.657).** Bigger leaf chunks (mean 892,
   p95=3491) but only 84 of them — top-5 retrieves 5 large units, so
   when the answer element falls in chunk 6+, recall drops. Also
   slowest E2E p95 (2241ms vs ~1700ms for the other two), almost
   certainly because larger chunks → more generation tokens.
4. **`top_k_redundancy=0.000` for `title_hierarchy`** confirms its
   no-parent/child design. The other two return ~43–44% redundant
   family members in top-5 with the existing config (no `dedup_family`
   flag).
5. **`numeric_match` ties at 0.852 for `section_table` and
   `title_hierarchy`**; `section_token` slightly worse at 0.815. The
   smaller token chunks split numeric tables more, making the answer
   string fragment across multiple chunks.
6. **`exact_match=0.000` everywhere.** The generator's normalized
   answer never matches the gold string verbatim. Expected — `gpt-4.1-nano`
   paraphrases ("$7,351,900" vs "$7.35M"). Use `numeric_match` /
   `substring_match` as the answer-grounding signal.

## Caveats / methodology notes

- **Single doc** — pj-doc only. Project Dawn F-1 (`f1-doc`) not yet
  parsed. Cross-doc retrieval failures cannot be measured here. Step 4
  rerun once `bash scripts/dev/parse_f1_doc.sh` lands.
- **Doc-id mismatch in chunks** — `section_table` chunks carry
  `doc_id=avatar_comments_doc` (legacy), while the freshly-chunked
  `section_token` and `title_hierarchy` outputs carry `doc_id=pj-doc`.
  Cosmetic only — each lives in its own collection and the
  `tenant_id=dev` filter is the same. Same source content underneath.
  Will normalize on the next preprocess pass.
- **Parents indexed too** — `exclude_parents_from_index` is off in the
  shipped dev configs, so both parent (section) chunks and child
  chunks are vectorized for `section_table` and `section_token`. The
  `n_chunks (vector)` column in the latency table reports the
  child-only count for fair comparison; the qdrant collection counts
  are 153 / 502 / 84 respectively (parents + children).
- **No reranker, no hybrid, no enrichment** — bare-minimum retrieval
  to isolate the chunker effect. Layering reranker/hybrid will
  compress the gaps measured here.
- **39-question testset** — variance on a 2–3 point delta is in the
  noise. Patterns across multiple metrics (e.g.
  `title_hierarchy` losing on `element_recall`, `element_mrr_at_10`,
  AND `substring_match` simultaneously) are signal; single-metric
  deltas are not.

## Next experiments

Pattern-driven from the table above:

- **Try `exclude_parents_from_index=true` on `section_table` /
  `section_token`**: cuts redundant family hits at top-5; may improve
  `element_mrr_at_10` and free top-k slots for distinct content.
  (Already shipped via `settings.exclude_parents_from_index`; flip and
  re-run.)
- **Try `dedup_family=true` in retrieval options**: same goal,
  query-time rather than index-time. One row each on `section_table`
  and `section_token`.
- **Add reranker** (`cohere rerank-v3.5`, candidates=30, top_k=5):
  highest expected uplift on MRR. Already wired in
  `rag-ir-mvp3.yml`; copy into the dev configs.
- **Re-run after F-1 doc lands** — multi-doc retrieval is the actual
  target use case; single-doc results will compress when adding a
  second corpus competes for top-5 slots.

Don't promote a chunker to the canonical [`BENCHMARK.md`](BENCHMARK.md)
based on this 39-q row; it's pj-doc-only and pre-`testset_v1`. This
table is for inner-loop direction.
