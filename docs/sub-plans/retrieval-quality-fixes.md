# Retrieval Quality Fixes — systemic issues surfaced by MVP 2 LangSmith traces

## Summary

Two LangSmith traces from the MVP 2 (`rag-ir-mvp2`) run against the IR
document surfaced three systemic retrieval problems that exist
independently of the reranker direction in
[`indexing-mvp3-plan.md`](indexing-mvp3-plan.md). They show up on simple
single-lookup questions where the answer *is* in the corpus — so they
hurt Recall@3/5, ranking confidence, and MRR@10, not just tail cases.

Both traces ran with revision `a180292-dirty` (commit `a180292`, MVP 2
defaults: `gpt-4.1-nano` generator, 3 RAGAS metrics, `gpt-4o-mini` judge).

| Trace | Query | Expected | Answer | Primary source rank |
|---|---|---|---|---|
| 1 | "total rent expenditure for FY 2023" | US$298,754 | ✅ correct | **1** (lucky) |
| 2 | "total cash by December 31, 2024" | US$7,351,900 | ✅ correct | **8** (balance sheet chunk 12) |

Answers are correct, but the ranking reveals three problems that will
bite harder as we drop to smaller top-k, introduce reranking, or move
to a harder testset.

## Issues observed

### I1 — Parent/child duplication wastes ~30–40% of top-k

`exclude_parents_from_index` defaults to `False` (`xrag/config/settings.py:107`)
and no `rag-ir-*.yml` overrides it. Every `section` chunk gets indexed
alongside its `text`/`table` children, so top-10 reliably contains
duplicate pairs:

- Trace 1: pairs **108+107** (ROU & Lease), **105+106+103** (Property),
  **113+112** (Long-term Receivables), **86+88** (Concentration) → **6 of
  10 slots** are duplicates or near-duplicates.
- Trace 2: pairs **85+84**, **106+103+105**, **87+86** → **6 of 10
  slots** again.

The setting's docstring claims "parents are 1500-char content summaries
worth keeping", but the traces show section chunks are *verbatim
concatenations of their children's content*, sometimes with
self-duplication (see I3 below). They are not summaries.

### I2 — Canonical tables rank below tangential mentions

The balance sheet (chunk 12) is the authoritative source for every
line-item question on this document: cash, AR, digital assets,
liabilities, equity. In Trace 2, it lands at **rank 8**, below:

- Rank 1–2: a concentration-of-risks credit-risk *note* that quotes
  the cash figure incidentally.
- Rank 3–5: depreciation (chunk 106), property table (105), lease
  assets (108).
- Rank 6: the independent auditor's opinion boilerplate (chunk 6) — pure
  noise for any financial-figure question.
- Rank 7: section header for Property & Equipment (103).

Two compounding causes:

1. **Chunk 12's `heading_path` is wrong.** It reads
   `["(Stated in U.S. Dollars (\"US$\"))"]` — a footer currency caption
   that the `section_table` chunker mistook for a heading. The actual
   heading is "Consolidated Balance Sheets". The mis-captured heading
   contributes nothing to BM25 or embedding signal for a "cash" query.

2. **Long tables are BM25-penalised and embedding-diluted.** Chunk 12
   has ~40 rows covering 4 line-item categories. BM25's length
   normalisation penalises long docs; the dense embedding captures a
   diffuse "financial statement" topic vector rather than a specific
   "cash" signal. The answer row ("Cash | $4,431,280 | $7,351,900") is
   one of dozens.

Today the generator gets the right answer because a *different* chunk
(85, the credit-risk note) also mentions the figure. On any question
where only the balance sheet contains the answer, Recall@3 / Recall@5
will silently degrade.

### I3 — Section chunks self-duplicate their children's content

Chunk 107 (a `section` type for "7. ROU Assets and Lease Liabilities")
has the paragraphs "Operating lease commitments — The Company's maturity
analysis…" and "Supplemental disclosure related to operating
leases…" appearing **twice each, back-to-back** in its `page_content`.

Same pattern in chunk 86 (Concentration cont.) — the
"five largest suppliers accounted…" paragraph repeats verbatim.

This inflates the section body size, amplifies duplicate-content
embeddings, and wastes token budget when the section chunk is actually
served (e.g. for parent expansion). It's a chunker-assembly bug, not a
retrieval-time issue — but retrieval amplifies it.

## Score compression — symptom, not a fix target

All 20 retrieved chunks across both traces score in `0.026–0.033` — a
7 percentage-point spread driven by RRF at `rrf_k=60`. This is a
*symptom* of I1 + I2: when half of top-k is duplicated and the
canonical source ranks 8, the observed score distribution is
necessarily flat. We do not propose an RRF tuning pass here — fix the
upstream causes first, then re-measure.

## Fixes in priority order

Each fix is independently shippable and independently measurable on
the 100-Q testset.

### F1 — Enable `exclude_parents_from_index` in active configs

- **Touch points.** `configs/rag-ir-mvp2.yml`, `rag-ir-mvp1.yml`,
  `rag-ir-mvp3.yml` (when it lands), `rag-financebench.yml`.
- **Change.** Add `settings: { exclude_parents_from_index: true }` or
  wire it through an eval-level override. (Today the only way to flip
  it is via env var — that's fine for A/B but not for config
  provenance.) Alternatively update the default in
  `xrag/config/settings.py:107` once the A/B validates.
- **Expected effect.** Frees ~30–40% of top-k slots for novel content.
  On the two sampled queries that means 3–4 new distinct sections land
  in top-10 instead of duplicates.
- **Risk.** Loses parent context for cases where the section header
  itself carries meaning (rare on this document — section headings are
  numbered and generic like "6. PROPERTY AND EQUIPMENT, NET").
- **How we measure.** Re-run `ir_mvp2.sh` and `ir_mvp2_100.sh`; compare
  Recall@5 and MRR@10 deltas. Store as a benchmark row.

### F2 — Fix the `section_table` chunker heading-detection bug

- **Touch points.** `xrag/core/chunker/section_table.py` — the heading
  assignment pass that populates `heading_path`.
- **Bug.** The italicised/styled caption `(Stated in U.S. Dollars
  ("US$"))` is being treated as a heading. The balance sheet and income
  statement both live under such captions, and both end up with
  non-descriptive `heading_path`s.
- **Fix.** Prefer the nearest preceding heading element (H1/H2) over
  italicised captions. A minimal rule is: require the heading candidate
  to be styled as a title/heading level in the parser output
  (`category == "Title"` in Unstructured), and fall back only if no
  titled ancestor is present within N elements.
- **Expected effect.** Chunk 12 gains `heading_path: ["Consolidated
  Balance Sheets"]`. This improves ranking on every line-item question
  for this document (cash, AR, liabilities, revenue, etc.) — we have
  ~15 such questions in the 100-Q testset.
- **Risk.** Changes retroactive chunk IDs? No — chunk IDs are content-
  derived, not heading-derived. But the re-indexed document will need a
  fresh collection to avoid mixing old-heading vs new-heading chunks.
- **How we measure.** Manually inspect chunk 12's heading before/after
  in `chunks.json`; re-run 100-Q benchmark; spot-check the balance-sheet
  questions' top-3 before vs after.

### F3 — Fix section-body self-duplication in `section_table` chunker

- **Touch points.** `xrag/core/chunker/section_table.py` — the
  section-body assembly that concatenates children's content.
- **Bug.** Some paragraphs are emitted twice in the section body. Chunks
  107 and 86 are confirmed; likely affects every multi-paragraph
  section.
- **Fix.** De-dup at section-assembly time: track already-emitted
  paragraph hashes (or simple text identity) while walking children.
- **Expected effect.** Section chunks shrink by ~20–40% in character
  count; cleaner parent context when expanded at query time (needed for
  MVP 3 Gap 1).
- **How we measure.** Add a unit test in
  `tests/unit/test_chunker_section_table.py` asserting no duplicate
  paragraph in section bodies for a fixture with repeated content.
  Re-measure section chunk mean size before/after on the IR corpus.

### F4 — Split long financial tables into row-group sub-chunks

- **Touch points.** `xrag/core/chunker/section_table.py` — table-chunk
  emitter.
- **Change.** When a table has ≥ N rows (start with N=15) and has a
  clear category grouping (subtotal rows or blank-row separators, like
  the balance sheet's "Current assets / Non-current assets / Current
  liabilities / Non-current liabilities / Equity"), emit one sub-chunk
  per group. Also keep the full table as a parent for context
  expansion. The balance sheet splits into 4–5 sub-chunks of ~10 rows
  each.
- **Expected effect.** BM25 and embedding get focused per-group
  signal: the "cash" query hits a ~10-row "Current assets" chunk that
  mentions "Cash" prominently, instead of a ~40-row chunk where "Cash"
  is one line of forty.
- **Risk.** Over-splitting small tables. Guard on row count + presence
  of subtotal/blank-row markers.
- **How we measure.** Line-item-question retrieval rank (manual
  spot-check on trace 2's "cash" query) + full 100-Q benchmark.

### F5 — Post-retrieval dedup by `parent_chunk_id` / `child_chunk_ids`

- **Touch points.** `xrag/core/retrieval/hybrid.py` (or a new
  post-processing layer in `xrag/pipelines/helpers.py`).
- **Change.** After RRF, walk top-(top_k × 2) and drop a chunk if its
  `parent_chunk_id` or any of its `child_chunk_ids` already appeared at
  a higher rank. Truncate back to `top_k`.
- **Expected effect.** Complements F1 rather than duplicating it: F1
  removes parents from the *index*; F5 catches any residual
  parent/child near-duplication (same content chunked at different
  granularities, overlapping windows, etc.). Cheap — pure Python list
  walk.
- **Risk.** None meaningful if we retrieve `top_k × 2` candidates before
  filtering. Cost is O(top_k) per query.
- **How we measure.** Unit test the dedup logic on a synthetic
  parent/child list; re-run benchmarks.

## Non-goals / relationship to MVP 3

- **Not a reranker.** The MVP 3 plan ([`indexing-mvp3-plan.md`](indexing-mvp3-plan.md))
  already prescribes a Cohere reranker as Gap 0a. A reranker would hide
  I1 and I2 (push the right chunk to rank 1) but does not fix the
  underlying wasted index slots or the chunker heading bug. **Fix F1–F3
  *before* enabling the reranker** — otherwise reranker cost is paid on
  a retrieval candidate set that is 30–40% redundant.
- **Not parent expansion.** MVP 3 Gap 1 is about *serving* parent
  context at query time after narrower leaf retrieval. F1 is about not
  letting the parent compete with its children for retrieval slots.
  Complementary.
- **Not BM25 tuning.** Tempting to lower `rrf_k` for keyword-heavy
  queries, but score compression is a symptom of I1 + I2. Measure after
  F1–F4; tune RRF only if the symptom persists.
- **Not a re-index of production collections.** F2, F3, F4 all require
  re-running `chunk prepare` + `indexing` for any affected document.
  Scope the first pass to the IR corpus (`avatar_comments_doc`) where
  we have benchmarks; FinanceBench can follow.

## Targets

Evaluated against the current MVP 2 100-Q baseline (row 09 in
`docs/BENCHMARK.md`): `recall=0.973, fa=0.956, ar=0.824`.

| Fix | Metric targeted | Expected delta | Confidence |
|---|---|---|---|
| F1 (exclude parents) | MRR@10 | +0.10 to +0.15 | high — trace evidence is unambiguous |
| F2 (heading bug) | Recall@5 on line-item Qs | +0.10 on that slice | medium — needs per-category breakdown |
| F3 (section dup) | Parent-expansion quality (MVP 3 Gap 1) | no top-k impact alone | medium — indirect win |
| F4 (table split) | Recall@3 on balance-sheet Qs | +0.15 on that slice | medium — depends on grouping heuristic |
| F5 (post-retrieval dedup) | Top-k novel-content count | +1–3 novel chunks | high — trivially correct |

Together F1 + F2 + F4 should also move Answer Relevancy — the Ph2 gap
noted in MVP 3 — because the generator currently sees heavily redundant
context. No single quality-metric number to commit to until we re-run.

## Rollout order

1. **F1** first (config-only, instant A/B on 100-Q).
2. **F2** — chunker fix. Re-index, re-benchmark.
3. **F3** — chunker fix, bundle with F2 re-index if within a day.
4. **F4** — bigger chunker change; do after F1–F3 land so we can isolate
   its contribution.
5. **F5** — retrieval-layer change, can land in parallel with F2/F3.

Each step produces one benchmark row. Append to `docs/BENCHMARK.md` per
the discipline in `CLAUDE.md:31`.
