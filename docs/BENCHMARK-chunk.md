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
