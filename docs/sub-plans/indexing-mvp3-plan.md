# MVP 3 — Close the 3-Layer Gaps Left by MVP 2

## Summary

MVP 2 ([`ragflow-indexing-mvp2-plan.md`](ragflow-indexing-mvp2-plan.md)) aligns
our indexing pipeline with RAGFlow's patterns: skip parents at index, heading
prepend, `question_kwd`-driven embeds, rich metadata alias fields. That closes
the RAGFlow gap.

This plan goes further in the three areas where a code-level audit against the
[3-layer framework](../indexing.md) shows we still have an implementation
hole — none of them RAGFlow-native:

1. **Layer 3 — close the retrieval side of parent-child.** MVP 2 skips parents
   at index but has no query-time parent expansion. The "small-to-big"
   pattern is half-built; the payoff is never realised.
2. **Layer 2 — add span metadata + vector-store hygiene fields.** Blocks
   span-grounded eval and model-migration safety.
3. **Layer 1 — LLM-generated document-global contextual summaries**
   (Anthropic-style). Complements MVP 2's `question_kwd` replace; targets
   a different failure mode (anaphoric / missing-context chunks).

MVP 3 is additive. Each gap is independently shippable and independently
measurable.

## Target

**MVP 3 vs MVP 2 (once MVP 2 lands):**

| Metric | MVP 2 goal | MVP 3 goal | Why |
|---|---|---|---|
| Faithfulness | ≥ 0.95 | ≥ 0.96 (no regression) | Contextual summary reduces hallucination on thin chunks |
| Answer Relevancy | ≥ 0.90 | ≥ 0.92 | Parent expansion gives LLM enough context to answer fully |
| Context Precision | ≥ 0.85 | ≥ 0.88 | Contextual summary tightens what retrieval pulls |
| `table_lookup` MRR@10 | ≥ 0.70 | ≥ 0.75 | Same |
| Span-F1 (new metric) | — | measurable | Requires char_start/char_end; new dataset row |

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

### Risk

- Top-k budget trade-off: `dedupe` mode reduces effective recall if a
  section spans multiple distinct queries. Default to `merge` and measure.
- Chunks.json dependence in query path breaks pure-index deployments.
  Longer term: promote `child_chunk_ids` into the vector-store payload and
  skip the chunks.json read. Deferred — call out in tests.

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

**2a. Span offsets.**
- `src/core/chunker/section_table.py` + `section_token.py`: when the source
  normalized element has a `char_offset` hint, accumulate `char_start` /
  `char_end` per chunk. Where offsets aren't available upstream (DOCX
  path through Unstructured), emit `char_start=None`.
- `src/core/parser/unstructured.py` + parser preprocess: propagate
  `char_offset` from Unstructured's `metadata` into normalized elements.
- Whitelist in `chroma.py`: add `char_start`, `char_end`.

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

### Risk

- Summary drift: if the LLM invents a detail not in the doc, the embedding
  gets poisoned. Mitigate by keeping summaries short (≤50 tokens) and
  anchor-focused ("This excerpt from [doc] describes …").
- Cache miss on re-embed: cache by `(doc_id, chunk_id, chunk_content_hash)`
  so only changed chunks re-run.

## Files to modify

| Gap | File | Change |
|---|---|---|
| 1 | `src/core/retrieval/parent_expansion.py` (new) | `expand_to_parent` |
| 1 | `src/config/models.py` | `RetrievalConfig.context_expansion` |
| 1 | `src/pipelines/rag_query.py` | call expansion between retrieve + generate |
| 1 | `src/core/generation/openai.py` | render `parent_content` when present |
| 2a | `src/core/chunker/section_table.py` + `section_token.py` | emit spans |
| 2a | `src/core/parser/unstructured.py` + preprocess | propagate `char_offset` |
| 2b | `src/pipelines/indexing.py` | stamp `embedding_model` |
| 2a+b | `src/core/vector_store/chroma.py` | whitelist `char_start`/`end`, `token_count`, `embedding_model` |
| 3 | `src/core/enrichment/contextual_summary.py` (new) | enricher |
| 3 | `src/core/enrichment/factory.py` | register new step |
| 3 | `src/pipelines/indexing.py` | consume `contextual_summary` in `_build_embed_text` |
| 3 | `configs/enrichment/contextual-summary.yml` (new) | single-step config |
| 3 | `configs/rag-ir-mvp3.yml` (new) | mvp2 base + contextual_summary + parent expansion |
| 3 | `scripts/eval/ir_mvp3.sh` (new) | runner |

## Execution order

Each gap is independent; ship smallest first for fastest signal.

1. **Gap 2b** (embedding_model + token_count whitelist). Minutes. Pure hygiene.
2. **Gap 1** (parent expansion). One-to-two days. Biggest expected answer-relevancy lift.
3. **Gap 2a** (char spans). ~1 day — depends on parser-preprocess coverage.
4. **Gap 3** (contextual_summary). ~1 day to implement, cost-gated on eval runs.

Measure after each:

```bash
make lint && make unit-test
uv run python -m src.cli indexing --input data/artifacts/ir_document/chunked/chunks.json --config configs/rag-ir-mvp3.yml
scripts/eval/ir_mvp3.sh
```

Compare to MVP 2 row in `docs/BENCHMARK.md`; add MVP 3 rows (one per gap,
then a combined row) to isolate each lever's contribution.

## Pass/fail gate

- Gap 1 alone: AnsRel up by ≥ 0.02 with no Recall@10 regression.
- Gap 3 alone: Faithfulness up by ≥ 0.01 AND ContextPrecision up by ≥ 0.02.
- Combined: Phase 2 targets met (Faith ≥ 0.95, AnsRel ≥ 0.90, Recall ≥ 0.90)
  *and* retrieval p95 < 1000ms.

If a gap underperforms its gate, diagnose via per-question breakdown before
layering the next gap in.

## Out of scope

- Late chunking / ColBERT (Layer 1-C/D) — requires a different embedding
  stack; revisit only if MVP 3 still misses Phase 2 targets.
- Auto-merging retrieval (dynamic, non-pre-defined aggregation) — the
  `dedupe` mode of `expand_to_parent` covers 80% of the benefit.
- Promoting `child_chunk_ids` into vector-store payload (removes
  `chunks.json` read-path dependence) — deferred pending evidence that
  chunks.json reads are a bottleneck.
- Full LegalBench-RAG span-F1 integration — span emission lands in MVP 3;
  the eval harness changes are a separate plan.
