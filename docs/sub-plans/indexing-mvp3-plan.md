# MVP 3 — Close the Phase-2 AnsRel Gap + Layer-3 Gaps Left by MVP 2

## Summary

MVP 2 ([`ragflow-indexing-mvp2-plan.md`](ragflow-indexing-mvp2-plan.md)) aligns
our indexing pipeline with RAGFlow's patterns: skip parents at index,
`question_kwd`-driven embeds, rich metadata alias fields.

On the 100-Q testset (`docs/BENCHMARK.md`), MVP 2 and MVP 1 are a statistical
tie on every quality metric (Faith 0.956, AnsRel 0.828, Recall 0.973, all Δ
within ±0.016). The RAGFlow-infra changes did **not** regress quality, but
they did not lift Phase-2 targets either. Phase-2 Faith (≥ 0.95) is already
met; **Answer Relevancy is the only remaining Phase-2 miss** (0.828 vs 0.90,
−0.07).

MVP 3 reprioritises around that reality:

A. **Gap A — Chunker foundations (prerequisite).** Two concrete chunker
   bugs are confirmed from MVP 2 LangSmith traces (heading mis-detection,
   section-body self-duplication), and the right chunker for this
   corpus is **not yet decided**. Gaps 0–3 all stack on whatever chunker
   wins — pick it first, then stack. Detail in
   [`retrieval-quality-fixes.md`](retrieval-quality-fixes.md).
0. **Gap 0 — Enable what we already built.** Reranker, enrichment stack,
   parent exclusion flag, post-retrieval dedup. All ship already; none are
   turned on in the default MVP configs. Cheapest AnsRel + MRR@10 lift
   available.
1. **Gap 1 — Query-time parent expansion.** MVP 2 skips parents at index
   but has no expansion path. "Small-to-big" is half-built.
2. **Gap 2 — Span metadata + vector-store hygiene.** Blocks span-grounded
   eval and safe embedding-model migrations. Narrow scope: PDF sources.
3. **Gap 3 — LLM-generated document-global contextual summaries**
   (Anthropic-style). Target CP (not Faith — Faith already passes).

MVP 3 is additive. Gap A gates everything downstream; Gaps 0–3 are
independently shippable and independently measurable on top of the Gap A
chunker winner.

## Targets — rebased to measured 100-Q baseline

Baseline below is the best of {MVP 1 100Q, MVP 2 100Q} — they tie.

| Metric | Baseline (100Q) | Phase-2 target | MVP 3 goal | How the gaps get there |
|---|---|---|---|---|
| Faithfulness | 0.956 | ≥ 0.95 ✅ | ≥ 0.95 (no regression) | Gap 0 reranker + Gap 3 summaries (margin cushion) |
| Answer Relevancy | 0.828 | ≥ 0.90 ❌ | **≥ 0.90** | Gap 0 reranker (biggest lever) + Gap 1 parent expansion |
| Context Precision | *not yet measured* | ≥ 0.85 | measured + ≥ 0.85 | Gap 0 (re-run with CP in summary) + Gap 3 summaries |
| Recall@10 | 0.973 | ≥ 0.90 ✅ | ≥ 0.97 (no regression) | — |
| Retrieval p95 | 501 ms | < 1000 ms ✅ | < 1000 ms (no regression) | — |
| E2E p95 | 6.3 s (MVP 1) | — | < 10 s | Reranker adds 200–500 ms; stay under |
| `table_lookup` MRR@10 | ≈ 0.55 | — | ≥ 0.75 | Gap 0 reranker directly |
| Span-F1 (new) | n/a | — | measurable on PDF sources | Gap 2a |

**The AnsRel gap (−0.07) is the only remaining Phase-2 miss**, and the
combination of Gap 0 (reranker) + Gap 1 (parent expansion) is the plan
for it. Gap 3's job is to close CP once it's re-enabled in eval output.

## Gap A — Chunker foundations (prerequisite)

### Why first

Two LangSmith traces against the MVP 2 config surfaced issues that sit
upstream of any retrieval or generation change (detail:
[`retrieval-quality-fixes.md`](retrieval-quality-fixes.md)):

1. **Heading mis-detection.** Chunk 12 (the consolidated balance sheet,
   canonical source for every line-item question) has
   `heading_path: ["(Stated in U.S. Dollars (\"US$\"))"]` — a caption
   scraped as a heading. That kills BM25/vector relevance for every
   balance-sheet query on this document.
2. **Section-body self-duplication.** Section-level parent chunks
   double-emit lead-in paragraphs that precede tables (chunk 107, 86).
   The parent's content is a concatenation bug, not a summary.

And one open question: **we do not know which chunker is right for this
corpus.** Three live in `src/core/chunker/`: `section_table` (current
default, buggy), `section_token`, `title_hierarchy`. RAGFlow-port chunks
exist as a reference point. No apples-to-apples benchmark comparing them
on the IR corpus has been run. MVP 2 settled on `section_table` by
default, not by evidence.

Running Gap 0–3 ablations on top of a chunker we haven't vetted means
their deltas conflate chunker issues with the thing under test.

### A1 — Fix the three concrete chunker bugs

Full spec in [`retrieval-quality-fixes.md`](retrieval-quality-fixes.md)
F2, F3, F4. Summary:

- **F2.** `src/core/chunker/section_table.py`: prefer Unstructured
  `Title`-category elements over italicised captions when assigning
  `heading_path`. Fallback chain: nearest preceding `Title` → nearest
  `Header` → `"Document"`.
- **F3.** Same file: `update_section_context()` and the table-chunk
  `pre_text` path both append the same paragraph to the section body.
  Dedup at assembly time by tracking emitted paragraph hashes or skip
  the second append when the `pre_text` was already captured by
  `flush_text_group()`.
- **F4.** Split long financial tables by row-group. When a table has
  ≥ 15 rows and contains category markers (subtotal rows, blank-row
  separators — the balance sheet has 4), emit one sub-chunk per group.
  Keep the full table as a parent for expansion.

Re-chunk the IR doc and FinanceBench AMD 10-K into fresh `chunks.json`
artefacts. Collection: `avatar_comments_doc_mvp3_<chunker>`.

### A2 — Chunker ablation on 100-Q testset

Compare four candidates on the 100-Q testset with **MVP 2 stack
otherwise identical** (hybrid retrieval top_k=10, `gpt-4.1-nano`
generator, no reranker, no enrichment, CP enabled in eval):

| Label | Chunker | Notes |
|---|---|---|
| A2.baseline | `section_table` as-is (MVP 2) | Today's default; carries bugs |
| A2.fixed | `section_table` + F2 + F3 + F4 | Same strategy, fixed |
| A2.token | `section_token` | Fixed-size token windows within a section |
| A2.hierarchy | `title_hierarchy` | Hierarchical heading-driven splits |

Existing per-chunker configs are at `configs/chunkers/{section-table,
section-token,title-hierarchy}.yml`; derive 4 MVP3-level configs
(`rag-ir-mvp3-chunk-{baseline,fixed,token,hierarchy}.yml`) that share
everything except `chunker.provider` + collection name. `ragflow` chunker
is **not** in the ablation — the reference port is not apples-to-apples
(different tokenizer, different table handling), re-add if A2 is a wash.

Append 4 rows to `docs/BENCHMARK.md` in a new "Chunker ablation" table.
Report full scores: Faith, AnsRel, CP, Recall@10, MRR@10,
`retrieval_hit`, `first_evidence_rank` p50/p95, `top_k_redundancy`,
per-category breakdown on table_lookup + direct_lookup.

### Decision rule

Pick the chunker that wins on a **composite gate**. These are the
three rank-aware metrics added in `eval_run.py` to surface the issues
that `retrieval_hit` hides ([`retrieval-quality-fixes.md`](retrieval-quality-fixes.md)):

- `deterministic.mrr_at_10` — primary rank signal.
- `deterministic.first_evidence_rank.p95` — tail exposure. Backfill
  against MVP 1 + MVP 2 100-Q runs shows p95 = 7 today, max = 10 — 5%
  of questions have evidence buried deep in top-k.
- `deterministic.top_k_redundancy` — fraction of top-k burned on
  parent/child family duplicates. Trace-level inspection showed 0.4–0.6
  on the MVP 2 config; lower is better.

1. **Recall@10 ≥ 0.97** — non-negotiable; lower means evidence is gone.
2. **Faithfulness ≥ 0.93** — generator-facing guardrail.
3. **MRR@10** as primary tiebreaker — "right chunk at rank 1", what we
   care about pre-reranker. Target: ≥ 0.75 (current 0.71 on 100-Q).
4. **`first_evidence_rank.p95` ≤ 5** — no tail burial.
5. **`top_k_redundancy` ≤ 0.2** — at most 2 of 10 slots redundant.
6. Within ±0.01 on MRR@10, tiebreak on `table_lookup` recall — this
   document is table-heavy and table_lookup is the hardest category.

If no candidate clearly wins, **keep A2.fixed** (section_table with
bugs fixed) as the conservative choice and promote a chunker-redesign
item to the backlog — do not block MVP 3 on infinite bake-off.

### Gap A gate

Winner chunker is decided; MVP 3's baseline is re-pinned to that
chunker's 100-Q row. Gaps 0–3 stack on it. Expected outcome if
A2.fixed or better wins: +0.02–0.05 AnsRel from the heading bug fix
alone (hypothesised from balance-sheet question behaviour in trace 2).

### Cost

- Re-indexing 4 collections: one-off ~15 min of embedding calls each
  for the IR doc.
- Benchmark: 4 × 100-Q runs ≈ 4 × 10 min = ~40 min wall clock.
- Total Gap A effort: ~1 day (bug fixes + runs + writeup).

## Gap 0 — Enable the subsystems we already ship

### Current state

- **Reranker code exists** (`src/core/reranker/cohere.py`,
  `bedrock_cohere.py`) but no `rag-ir-*.yml` sets `retrieval.reranker`.
  MRR@10 ≈ 0.55 with Recall@10 = 0.97 is the textbook "evidence is in top-k
  but not rank 1" pattern — the reranker's designed target.
- **Enrichment stack ships** (`table_context`, `auto_keywords`,
  `auto_questions`). MVP 2 config has no `enrichment:` block, so the
  RAGFlow-style code paths (`question_kwd` embed replacement,
  `important_kwd` BM25 boost) are effectively dead — their consumers
  exist but their producers never run.
- **`exclude_parents_from_index`** defaults to `False` in settings, and
  `rag-ir-mvp2.yml` does not override. One of MVP 2's headline
  behaviours (RAGFlow's `available_int=0` pattern) is off in production.

### Change

Gap 0 has no new code. It's a config + benchmark campaign to bring
MVP 3 into a state that actually uses what's built:

**0a. Enable Cohere reranker in `configs/rag-ir-mvp3.yml`.**
```yaml
retrieval:
  provider: hybrid
  options:
    top_k: 20           # retrieve more, rerank down
    bm25_candidates: 50
    vector_candidates: 50
    rrf_k: 60
  reranker:
    provider: cohere    # or aws_bedrock_cohere
    options:
      model: rerank-v3.5
      top_k: 10         # final top_k after rerank
```

**0b. Enable full enrichment pipeline.**
```yaml
enrichment:
  pipeline:
    - table_context
    - auto_keywords
    - auto_questions
  options:
    table_context:
      table_context_size: 64
    auto_keywords:
      model: gpt-4.1-mini
      topn: 3
    auto_questions:
      model: gpt-4.1-mini
      topn: 3
```

**0c. Set `exclude_parents_from_index: true` explicitly in
`settings`/`.env`** for the MVP 3 run (or per-config once supported).

**0d. Add post-retrieval dedup by parent/child IDs.** Complements 0c:
0c removes parents from the *index*; 0d catches any residual
parent/child near-duplication that slips through (overlapping windows,
sibling leaves quoting the same figure — trace 2 chunk 85 quoting the
balance sheet). Detail in
[`retrieval-quality-fixes.md`](retrieval-quality-fixes.md) F5.

- New: `src/core/retrieval/dedup.py::dedup_by_family(hits, top_k)` —
  walk top-(top_k × 2), drop a chunk if its `parent_chunk_id` or any
  of its `child_chunk_ids` already appeared at higher rank, truncate
  back to `top_k`.
- Wire into `src/pipelines/helpers.py::run_retrieval` after RRF,
  before reranker (rerank on a non-redundant candidate set).
- Config: `retrieval.options.dedup_family: true` (default false in
  code; `true` in `rag-ir-mvp3.yml`).

### Measurement plan

Baseline is the **MVP 2 100-Q row already in `docs/BENCHMARK.md`**
(generator `gpt-4.1-nano`, CP absent from that summary; accepted — no
re-run). Generator stays `gpt-4.1-nano` throughout MVP 3; no mini vs
nano A/B.

Run four MVP 3 ablations on the **100-Q testset** with CP enabled in
the eval block, stacked on **Gap A's chunker winner**, and add rows
to `docs/BENCHMARK.md`:

| Row | Config | Purpose |
|---|---|---|
| a | Gap A winner + reranker only | Isolate the reranker's AnsRel + MRR@10 contribution. First run to report CP. |
| b | row a + enrichment (`table_context`, `auto_keywords`, `auto_questions`) | Stacked baseline for Gaps 1–3 |
| c | row b + `exclude_parents=true` | Validate parent-skip doesn't regress |
| d | row c + `dedup_family=true` (0d) | Validate post-retrieval dedup doesn't regress |

Pass gate for Gap 0: **row b AnsRel ≥ 0.88** (progress toward 0.90) and
**CP ≥ 0.80**. If `exclude_parents=true` (row c) regresses either, keep
it off in MVP 3 proper.

### Cost

- Reranker: ~200 ms added per query (Cohere rerank-v3.5).
- Enrichment: index-time only; `auto_keywords` + `auto_questions` cost
  ~$0.02/1K chunks at `gpt-4.1-mini` (judge/enricher model — separate
  from the `gpt-4.1-nano` generator).

## Gap 1 — Query-time parent expansion

### Current state

`grep -n "parent\|child_chunk" src/core/retrieval src/core/reranker
src/pipelines/rag_query.py` → 0 hits. Retrievers return raw vector-store
records. When `exclude_parents_from_index=True`, the LLM sees only the
child chunk; the parent text lives in `chunks.json` and is never consulted.

### Change

Add a pluggable post-retrieval stage: `context_expansion`.

```text
retrieve → (rerank) → context_expansion → generation
```

### Design

- New file: `src/core/retrieval/parent_expansion.py`
- Interface:
  ```python
  def expand_to_parent(
      hits: list[dict[str, Any]],
      chunks_path: Path,
      mode: Literal["replace", "merge", "dedupe"] = "merge",
  ) -> list[dict[str, Any]]:
      """Resolve `parent_chunk_id` of each hit against chunks.json.

      - replace: hit's `content` is swapped for parent `content`
      - merge:   hit keeps score + child content; adds `parent_content`
                 field for the generator to concatenate
      - dedupe:  if two hits share a parent, keep the highest-scored and
                 drop siblings (avoids burning top_k on the same section)
      """
  ```
- Wire into:
  - `src/pipelines/rag_query.py` — call after retrieval, before generation
  - `src/core/generation/openai.py::_chunks_to_documents` — when
    `parent_content` present, render it as the document body
- Config:
  ```yaml
  retrieval:
    provider: hybrid
    options: { top_k: 10 }
    context_expansion:
      mode: merge   # replace | merge | dedupe | off
  ```
  `RetrievalConfig` in `src/config/models.py` gains an optional
  `context_expansion: ProviderConfig | None` field.
- Loading `chunks.json` inline per-query is fine for MVP 3 (artifact is
  ~MB-scale). Cache the parent index on first call.

### Gate

Baseline = Gap 0 row b (reranker + enrichment). Gap 1 passes when:
- AnsRel up by ≥ **0.03** (from the reranker-enabled baseline) with no
  Recall@10 regression.
- Combined Gap 0 + Gap 1 AnsRel ≥ **0.90** on 100-Q (closes Phase-2).

If Gap 1 alone only contributes ≤ 0.01 AnsRel on top of the reranker,
the reranker is doing the work — keep expansion off in the shipping
config to avoid the extra context-window cost.

### Risk

- Top-k budget trade-off: `dedupe` mode reduces effective recall if a
  section spans multiple distinct queries. Default to `merge` and measure.
- Chunks.json dependence in query path breaks pure-index deployments
  (multi-doc corpora load N× `chunks.json`). For MVP 3 scope this is
  fine (IR is single-doc). When we move to FinanceBench-scale corpora,
  promote `child_chunk_ids` into the vector-store payload — defer to
  backlog item B9 ([`indexing-backlog.md`](indexing-backlog.md)).

## Gap 2 — Span metadata + vector-store hygiene

### Current state

- Chunkers do not emit `char_start` / `char_end`. Only `source_element_ids`
  survives, which points to parsed elements but not to the source byte
  range.
- `section_token.py:271,312` emits `token_count` on children, but Chroma's
  whitelist (`chroma.py:127-150`) drops it. Noop field.
- `embedding_model` is never recorded. Silent drift when the embedding
  config changes.

### Change

**2a. Span offsets — PDF sources only.**

> **Scope note.** Unstructured's **DOCX** path does not emit reliable
> `char_offset`. The IR corpus is DOCX, so Gap 2a is a no-op for IR.
> This gap only pays off for PDF-sourced corpora (e.g. FinanceBench
> 10-Ks). Ship the plumbing, but don't expect IR benchmark movement
> from Gap 2a.

- `src/core/chunker/section_table.py` + `section_token.py`: when the source
  normalized element has a `char_offset` hint, accumulate `char_start` /
  `char_end` per chunk. Where offsets aren't available upstream (DOCX
  path through Unstructured), emit `char_start=None` and add a one-time
  log warning per indexing run.
- `src/core/parser/unstructured.py` + parser preprocess: propagate
  `char_offset` from Unstructured's `metadata` into normalized elements.
- Whitelist in `chroma.py`: add `char_start`, `char_end`.
- **Alternative for DOCX (optional, future):** post-hoc span-computation
  from the joined element text. Deferred; not required for MVP 3 gate.

**2b. Token count + embedding model.**
- `section_table.py`: start emitting `token_count` (whitespace words, same
  rule as `section_token.py`).
- `indexing.py`: stamp `embedding_model` on every chunk *after*
  enrichment, *before* vector store write:
  ```python
  model_tag = embedding_config.options.get("model", embedding_config.provider)
  for chunk in chunks_for_vector:
      chunk["embedding_model"] = model_tag
  ```
- Whitelist in `chroma.py`: add `token_count`, `embedding_model`.
- **Alternative: collection-level tag.** Per-chunk stamping is wasteful
  for uniform collections. Qdrant `collection_info.payload_schema` and
  Chroma `collection.metadata` support collection-level metadata.
  Consider this if storage becomes a concern — for MVP 3 scale, the
  per-chunk approach is simpler and lets us drift-check without a
  separate code path.

**2c. Child-side persistence of `child_chunk_ids`.**
- Decision: **defer**. Persisting a list of IDs on the parent is cheap, but
  parents are excluded from the vector store. Rewire only if/when we move
  context expansion off `chunks.json` (not in MVP 3).

### Verification

- `tests/unit/test_chunker_section_table.py` — asserts spans populated
  when parser metadata provides offsets; graceful `None` otherwise.
- `tests/unit/test_vector_store.py` — Chroma preserves `char_start`,
  `char_end`, `token_count`, `embedding_model`.
- `tests/unit/test_indexing_pipeline.py` — `embedding_model` stamped on
  all chunks post-run.

## Gap 3 — LLM-generated contextual summaries (Anthropic-style)

### Why this gap, now

With Faith already at 0.956 (Phase-2 cleared), the original "hallucination
on thin chunks" justification is weaker. **Gap 3 now targets CP**: situate
each chunk so that retrieval pulls less noise around a weak anchor.
CP is only readable once the Gap 0 eval re-runs include it. Gate on CP
movement, not Faith.

### Current state

Our enrichment ladder is `table_context` (deterministic, neighbour-local)
+ `auto_questions` (HyQE replace). Neither adds *document-global* context.
A chunk like "The deal closed at $4.2B" stays anchor-free.

### Change

New enricher: `contextual_summary`.

```text
src/core/enrichment/contextual_summary.py
```

Contract: for each non-parent chunk, prompt an LLM with `(full_doc_text,
chunk_text)` to produce a ≤50-token situating sentence and write it to
`chunk["contextual_summary"]`. Prompt-cache the `full_doc_text` prefix
across all chunks of the same doc (one full-doc read per indexing run).

Integration:
- `_build_embed_text` in `indexing.py` grows a new branch:
  ```python
  if chunk.get("question_kwd"):
      return "\n".join(chunk["question_kwd"])
  summary = chunk.get("contextual_summary")
  body = chunk.get("content_with_weight") or chunk.get("content", "")
  return f"{summary}\n\n{body}" if summary else body
  ```
  `question_kwd` still wins when present (RAGFlow policy). When absent,
  summary-prefix is the new default.
- Hybrid BM25 tokenization picks up the summary too (it's in the embed
  text): update `_tokenize_for_bm25` if needed.

Config:
```yaml
enrichment:
  pipeline:
    - contextual_summary
    - table_context
    # auto_questions stays opt-in
  options:
    contextual_summary:
      model: gpt-4.1-mini
      max_tokens: 80
      temperature: 0.1
```

### Cost envelope

- Reference: Anthropic reports ~$1.02 per million document tokens with
  prompt caching.
- Our IR corpus: ~1 doc, ~45K chunked content; trivial.
- FinanceBench 10-Ks: ~50 docs × ~300K chars ≈ ~15M tokens / ~$15 one-off.

### Caching

Reuse the existing enrichment cache pattern
(`src/core/enrichment/common.py::load_cache`) — same API as
`auto_keywords` / `auto_questions`. Key by
`(doc_id, chunk_id, chunk_content_hash, model, max_tokens)` so only
changed chunks re-run.

### Asymmetry note

`contextual_summary` prefixes the **chunk** embedding. Queries still
embed raw. If eval shows the query-side is the weaker half of the
semantic gap, the natural pair is HyDE
([backlog B3](indexing-backlog.md)) — promote it only if this
asymmetry is the dominant remaining failure mode.

### Gate

Baseline = Gap 0 row b. Gap 3 passes when:
- **Context Precision** up by ≥ **0.02** on 100-Q.
- Faithfulness no worse than baseline (≥ −0.005).
- Recall@10 no worse than baseline.

Justify Gap 3 cost on CP, not Faith.

### Risk

- Summary drift: if the LLM invents a detail not in the doc, the embedding
  gets poisoned. Mitigate by keeping summaries short (≤50 tokens) and
  anchor-focused ("This excerpt from [doc] describes …").
- Only acts on chunks without `question_kwd` (RAGFlow policy keeps
  question-replace winning). If `auto_questions` is enabled from Gap 0b,
  Gap 3 only fires on chunks where question generation produced no
  output. Measure the actual chunk-coverage before declaring a gate.

## Files to modify

| Gap | File | Change |
|---|---|---|
| A1 | `src/core/chunker/section_table.py` | F2 heading-detection fix, F3 section-body dedup, F4 long-table row-group split |
| A1 | `tests/unit/test_chunker_section_table.py` | assertions for F2 (heading path correct on caption-adjacent headings), F3 (no duplicate paragraph in parent body), F4 (long tables split) |
| A2 | `configs/rag-ir-mvp3-chunk-{baseline,fixed,token,hierarchy}.yml` (new, 4 files) | Per-chunker ablation configs, identical otherwise |
| A2 | `scripts/eval/ir_mvp3_chunker_ablation.sh` (new) | Runs all 4 in sequence on 100-Q; emits a single comparison table to stdout |
| 0a | `configs/rag-ir-mvp2-rerank.yml` (new) | MVP 2 + reranker only (ablation row a); uses Gap A winner chunker |
| 0a | `scripts/eval/ir_mvp2_rerank.sh` (new) | runner for row a (100-Q testset, CP in eval) |
| 0b | `configs/rag-ir-mvp3.yml` (new) | row b: reranker + `enrichment:` block with `table_context`, `auto_keywords`, `auto_questions` |
| 0b | `scripts/eval/ir_mvp3.sh` (new) | runner for row b (and row c via env flip) |
| 0c | `.env` / CI | export `EXCLUDE_PARENTS_FROM_INDEX=true` for row c (or plumb per-config override) |
| 0d | `src/core/retrieval/dedup.py` (new) | `dedup_by_family` implementation |
| 0d | `src/pipelines/helpers.py` | call `dedup_by_family` in `run_retrieval` when `retrieval.options.dedup_family` is set |
| 0d | `src/config/models.py` | add `dedup_family: bool = False` to `RetrievalConfig.options` typing if we tighten it |
| 0d | `tests/unit/test_retrieval.py` | parent/child-family dedup correctness |
| 1 | `src/core/retrieval/parent_expansion.py` (new) | `expand_to_parent` |
| 1 | `src/config/models.py` | `RetrievalConfig.context_expansion` |
| 1 | `src/pipelines/rag_query.py` | call expansion between retrieve + generate |
| 1 | `src/core/generation/openai.py` | render `parent_content` when present |
| 2a | `src/core/chunker/section_table.py` + `section_token.py` | emit spans (PDF path) |
| 2a | `src/core/parser/unstructured.py` + preprocess | propagate `char_offset` |
| 2b | `src/pipelines/indexing.py` | stamp `embedding_model` |
| 2a+b | `src/core/vector_store/chroma.py` | whitelist `char_start`/`end`, `token_count`, `embedding_model` |
| 3 | `src/core/enrichment/contextual_summary.py` (new) | enricher (reuse `common.load_cache`) |
| 3 | `src/core/enrichment/factory.py` | register new step |
| 3 | `src/pipelines/indexing.py` | consume `contextual_summary` in `_build_embed_text` |
| 3 | `configs/enrichment/contextual-summary.yml` (new) | single-step config |

## Execution order

Fastest-signal first. Gap A is the hard prerequisite — without it, Gap 0
ablations run on a chunker we haven't vetted and inherit the two
confirmed bugs. Gap 0 is the prerequisite for Gaps 1–3.

Generator is `gpt-4.1-nano` throughout. No baseline re-run — the MVP 2
100-Q row in `docs/BENCHMARK.md` is the starting point for Gap A; Gap A's
winner becomes the baseline for Gap 0.

1. **Gap A — chunker foundations (day 0).**
   - A1: fix F2, F3, F4 in `section_table`. `make lint && make
     unit-test` after each.
   - A2: 4-way chunker ablation on 100-Q. Append rows to
     `docs/BENCHMARK.md`.
   - **Gate:** pick winner by the composite rule above. Re-pin MVP 3
     baseline to its 100-Q row.
2. **Gap 0 — config campaign (day 1).**
   - 0a: Gap A winner + reranker → row a.
   - 0b: row a + full enrichment → row b.
   - 0c: row b + `exclude_parents=true` → row c.
   - 0d: row c + `dedup_family=true` → row d.
   - **Gate:** row b reaches AnsRel ≥ 0.88 with CP ≥ 0.80. Row c/d
     must not regress Recall@10 by > 0.01.
3. **Gap 2b** (hygiene: `embedding_model` + `token_count` whitelist).
   Minutes.
4. **Gap 1** (parent expansion). One-to-two days. Stack on Gap 0 row d
   (or b, whichever was the winning config) as the baseline.
5. **Gap 2a** (char spans — PDF path only). ~1 day; blocked on
   parser-preprocess work. Skip for IR eval, land for FinanceBench.
6. **Gap 3** (contextual_summary). ~1 day to implement; only justify
   if Gap 0 row b's CP leaves a visible gap to 0.85.

Measure after each:

```bash
make lint && make unit-test
uv run python -m src.cli indexing --input data/artifacts/ir_document/chunked/chunks.json --config configs/rag-ir-mvp3.yml
scripts/eval/ir_mvp3.sh   # 100-Q testset with CP in eval block
```

Add a row per ablation to `docs/BENCHMARK.md` so each lever's
contribution is isolated.

## Pass/fail gate (rebased)

Per-gap (each stacks on the previous):

- **Gap A (chunker foundations):** Composite winner chosen by rule
  above; winner's 100-Q row: Recall@10 ≥ 0.97, Faith ≥ 0.93, no
  regression vs current MVP 2 on any metric by > 0.02.
- **Gap 0 (config + ablations):** AnsRel ≥ 0.88 on 100-Q, CP measured
  and ≥ 0.80, Faith ≥ 0.95, Recall ≥ 0.97.
- **Gap 1 (parent expansion) stacked on Gap 0:** AnsRel ≥ 0.90 (closes
  Phase-2) OR Gap 1 contributes ≥ 0.03 AnsRel on top of Gap 0 (whichever
  comes first).
- **Gap 2 (hygiene):** `embedding_model` persisted and readable; no
  quality change expected.
- **Gap 3 (contextual summaries) stacked on Gap 0+1:** CP ≥ 0.85
  (closes Phase-2 CP) AND Faith ≥ 0.95.
- **Combined:** all Phase-2 targets met simultaneously on 100-Q:
  Faith ≥ 0.95, AnsRel ≥ 0.90, CP ≥ 0.85, Recall ≥ 0.90,
  retrieval p95 < 1000 ms.

If a gap underperforms its gate, diagnose via per-question breakdown
before layering the next gap in. Per-category breakdown is required —
aggregate targets can mask a multi_hop drag (row 03's multi_hop
faith=0.72 was hidden in a 0.94 aggregate).

## Out of scope

- Late chunking / ColBERT / HyDE / multi-hop decomposer / agentic
  routing — in [`indexing-backlog.md`](indexing-backlog.md); promote
  only on trigger.
- Auto-merging retrieval, temporal ranking, structured domain fields,
  embedding-model versioning guard — [`indexing-backlog.md`](indexing-backlog.md)
  items B6–B9 (trigger-promoted).
- Promoting `child_chunk_ids` into vector-store payload (removes
  `chunks.json` read-path dependence) — deferred pending multi-doc
  corpus work.
- Full LegalBench-RAG span-F1 integration — Gap 2a emits the data; the
  eval harness changes are a separate plan.
- DOCX post-hoc span computation — noted as future option; Gap 2a
  scopes to PDF only.
