# Indexing Backlog

Items pulled out of active planning because they require **new infrastructure
beyond our current stack** (new embedding model, new index structure, a
per-query LLM call in the hot retrieval path) or because simpler wins in
[`indexing-mvp3-plan.md`](indexing-mvp3-plan.md) are expected to cover
most of the same gap first.

Each item has a **trigger condition**. Promote an item back into an active
plan only when its trigger is measurably firing in benchmark output — do
not schedule speculatively.

---

## B1 — Multi-vector / ColBERT late interaction  *(was L1.a)*

**Trigger.** After MVP 3 + any promoted backlog items, Recall@10 < 0.90 on a query sub-slice
where BM25 *alone* beats hybrid (rare entities, defined terms, chemical
names, out-of-vocabulary tokens).

**Sketch.** Parallel multi-vector index (Qdrant native multi-vector, or
[`ragatouille`](https://github.com/bclavie/ragatouille) PLAID-backed
ColBERT v2). Retrieval runs dense + BM25 + ColBERT → N-way RRF fuses them.

**New dependencies.**
- `xrag/core/vector_store/qdrant_multivec.py` or `xrag/core/colbert_index/*`.
- `xrag/core/embedding/colbert.py` wrapping `ragatouille.RAGPretrainedModel`.
- `xrag/core/retrieval/hybrid.py` extended from 2-way to N-way RRF.

**Cost.** ~3–5× storage vs single-vector. Indexing ~300 ms/chunk CPU,
~30 ms GPU. Query adds 50–150 ms per ColBERT pass. Enable Qdrant int8
`ScalarQuantization` to offset storage.

**Risk.** Spiky MaxSim memory during index build. Validate on the
largest single doc (FinanceBench 10-K) before corpus-wide rollout.

---

## B2 — Late chunking (Jina / BGE-M3 style)  *(was L1.b)*

**Trigger.** After MVP 3 contextual summaries (Gap 3), ContextPrecision
< 0.85 on chunks that are short and anaphora-heavy ("the company",
"this filing", "as discussed above").

**Sketch.** Swap OpenAI embedding for a locally-served long-context
encoder (`jinaai/jina-embeddings-v3`, `BAAI/bge-m3`,
`nomic-embed-text-v1.5`). Run the whole document through the encoder,
chunk on token boundaries, mean-pool per chunk.

**New dependencies.**
- `xrag/core/embedding/late_chunking.py`.
- Running model server (`text-embeddings-inference`) or in-process
  PyTorch. Introduces a GPU dependency.
- Chunkers must emit `token_start` / `token_end` spans; the embedding
  provider does the pooling.

**Cost.** Trade OpenAI embedding spend for GPU-hours. FinanceBench-scale
corpus (~15M tokens) runs in an A10 afternoon.

**Risk.** Hosted-embedding deployments stop being a drop-in option.
Keep OpenAI as a config-switchable fallback.

---

## B3 — HyDE (Hypothetical Document Embeddings) for queries  *(was L1.c)*

**Trigger.** Question–chunk semantic gap visible: MRR@10 rises when
`auto_questions` enrichment ran (chunks embed as questions) but Recall@10
doesn't — the query side is the asymmetric piece.

**Sketch.** Before retrieval, prompt an LLM with the user query to
generate a short hypothetical answer; embed the answer (alone or
concatenated with the query) and retrieve.

**New dependencies.**
- `xrag/core/retrieval/hyde.py` as a wrapper around
  `SimpleRetriever` / `HybridRetriever`.
- `RetrievalConfig.hyde` config block.
- Query-hash cache to amortise across eval repeats.

**Cost.** +1 LLM call per query (~$0.00005 with `gpt-4.1-mini`). Adds
~300–600 ms latency uncached.

**Risk.** Hallucinated hypotheticals pull retrieval into wrong
neighbourhoods. Low temperature + keep the original query in the embed
text.

---

## B4 — Multi-hop retrieval (decomposer)  *(was L3.b)*

**Trigger.** Eval dataset has multi-hop questions where the answer
requires chunks from two disjoint sections, and RAGAS `multi_hop_*`
metrics stay flat even with Phase-3 auto-merging.

**Sketch.** New pipeline `xrag/pipelines/multi_hop_query.py` — a small
LLM decomposes the query into sub-questions; retrieve N per sub-question;
dedupe by chunk_id; union passed to generation.

**New dependencies.**
- New pipeline module.
- `xrag/core/retrieval/decomposer.py`.
- Cheap "is this multi-hop?" classifier to gate the cost; fall through to
  base retriever when false.

**Cost.** +1 LLM call per query; N× retrieval calls. Only acceptable
when the p95 budget is explicitly relaxed (e.g. batch / eval runs, not
live query).

**Risk.** Decomposer over-splits simple queries. Gate carefully.

---

## B5 — Agentic retrieval routing  *(was L3.c)*

**Trigger.** Multiple corpora with materially different characteristics
(e.g. text-heavy 10-K + table-heavy data room) under one deployment,
and a single retrieval config can't serve both well.

**Sketch.** Router LLM inspects the query and picks a named retrieval
profile per question.

**New dependencies.**
- `xrag/core/retrieval/router.py`.
- Config block listing named retrieval profiles.

**Status.** Deferred. Will not promote until multi-corpus deployment is
a real requirement. No design detail beyond the shape above.

---

## B6 — LLM-extracted structured domain fields

**Trigger.** After MVP 3, retrieval returns plausibly-relevant chunks from
the wrong filing on multi-doc corpora — date-range and company-name
queries land in the wrong document. Symptom visible when Recall@10 stays
< 0.93 on queries whose ground truth is disambiguated by date or entity.

**Sketch.** New enricher `structured_fields` runs an LLM over each chunk
once at index time with a config-driven schema (`effective_date`,
`entities`, `monetary_values`, `regime`, etc.) using Pydantic structured
output. Whitelist resulting fields in `chroma.py::_extract_metadata`,
create payload indexes on Qdrant (`client.create_payload_index`). Extend
`RetrievalConfig` / vector stores to interpret a standard filter DSL
(`field: eq | gte | lte | in`).

**New dependencies.**
- `xrag/core/enrichment/structured_fields.py`.
- Schema versioning: stamp `schema_version` on each chunk; invalidate
  filters on mismatch.
- Filter DSL in `xrag/config/models.py`.

**Cost.** ~$0.02 / 1K chunks at `gpt-4.1-mini`. Cached on re-index.

**Risk.** Schema rot on every domain change forces a full re-index.

---

## B7 — Temporal-aware ranking

**Trigger.** Corpus contains multiple time-indexed versions of the same
content (quarterly filings, contract amendments) and retrieval returns a
stale version when a newer one exists. Requires B6's `effective_date` as
a prerequisite.

**Sketch.** New reranker stage `temporal_boost` applies a time-decay
factor `score = base_score * exp(-lambda * age_in_days)` using
`chunk["effective_date"]` and a `query_date` (default today). Compose
with Cohere / Bedrock rerankers: temporal-decay runs last, right before
generation.

**New dependencies.**
- `xrag/core/retrieval/temporal_boost.py`.
- `SourceConfig.doc_date` for doc-level dates as fallback when B6 didn't
  extract a chunk-level date.

**Cost.** Compute-trivial; mostly plumbing.

**Risk.** Over-penalises older docs when queries actually *want*
historical context. Expose `lambda: 0.0` as pass-through per eval slice.

---

## B8 — Embedding-model schema versioning guard

**Trigger.** Team migrates embedding model (e.g. `text-embedding-3-small`
→ `text-embedding-3-large` or swap to Cohere embeddings) and the
query-side / index-side mismatch goes undetected, producing silently
wrong retrieval.

**Sketch.** Add a startup check in retrieval: when the embedding config
changes, detect the delta by sampling the vector store and refuse to
run unless `--force-mixed-models` is passed.

**New dependencies.**
- `BaseVectorStore.get_embedding_model_tag()` — read one chunk's payload.
- Startup guard in `xrag/pipelines/rag.py` + `eval_run.py`.
- `--allow-model-drift` flag for A/B experiments.

**Cost.** A few hours. Pure hygiene.

**Risk.** False positives on a freshly-indexed collection where the
payload doesn't yet carry the model tag. Gate behind MVP 3 Gap 2b
stamping first.

---

## B9 — Auto-merging retrieval (adjacency-based)

**Trigger.** After MVP 3 Gap 1 `expand_to_parent(mode=merge)` ships,
ContextPrecision drops because parents are too large (1500 chars in
`section_table`) for some queries — ideal context is "child + 1–2
siblings", not "entire section".

**Sketch.** Replace / supplement pre-defined parents with adjacency-based
merging: when two or more top-k hits are from the same section and their
`source_element_ids` are adjacent in the original document, merge into a
single context block covering their span plus a small window.

**New dependencies.**
- `xrag/core/retrieval/auto_merging.py`.
- `RetrievalConfig.context_expansion.mode: auto_merge` option.
- Grid-search `max_gap` / `window_elements` once per corpus.

**Cost.** Pure CPU; slight top_k bump so merger has overlap to work
with.

**Risk.** Under-merge → no benefit; over-merge → parent-sized blocks
again. Only promote if MVP 3 Gap 1 ships and CP is measurably hurt by
whole-section parents.

---

## B10 — Retrieved-context token optimization

**Trigger.** Generator cost or latency becomes the binding constraint,
OR a reranker is added on top of `top_k=10` and the bottom half of the
returned list becomes pure overhead. Concretely: promote when generator
p95 > 4s on the production testset, when input-token spend is called
out as a budget item, or when `top_k_redundancy` (in `eval_results.json`)
sits above ~0.3 on a promotion-grade run.

**Baseline (no work needed yet).** Best run
[`rag-ir-mvp3-all-docs-20260426-1658`](../../experiments/eval/rag-ir-mvp3-all-docs-20260426-1658/)
sends ~11.2k chars / ~2.8k tokens per query into the generator
(top_k=10, avg 1.1k chars/chunk, max 18.8k chars/query). At
`gpt-4.1-nano` prices this is not the cost driver, so the current setting
stands until a trigger fires.

**Sketch.** Reduce per-query payload without regressing Recall@10. Levers
in priority order:
1. **Tune `top_k` down from 10.** With `MRR@10=0.753` the first gold hit
   averages around rank ~1.3 — compute Recall@k for k∈{3,5,7} from the
   1658 run's `per_question.jsonl` (no re-retrieval needed) and ship
   `top_k=5` as the inner-loop default if R@5 ≥ 0.95.
2. **Strengthen `dedup_family` / same-section dedup.** Tied to issue I1
   in [retrieval-quality-fixes.md](retrieval-quality-fixes.md): up to 60 %
   of top-10 slots were parent/child or near-sibling pairs on MVP 2 traces.
3. **Per-chunk char cap at generation time** (`max_context_chars_per_chunk`)
   to bound the worst case without touching retrieval ordering.

**New dependencies.**
- `scripts/eval/recall_at_k_curve.py` — re-score an existing
  `per_question.jsonl` at multiple `k` cutoffs without re-running retrieval.
- Optional `RetrievalConfig.max_context_chars_per_chunk` field.

**Cost.** Plumbing + one re-eval per verification round. No new model spend.

**Risk.** Trimming `top_k` on the headline number can silently drop recall
on a sub-slice (table_lookup, multi_hop). Validate per-category before
shipping the new default.

---

## Promotion workflow

When a trigger fires:

1. Add a row to `docs/BENCHMARK.md` showing the failure slice that
   motivates the promotion.
2. Move the item's section from this file into a new active plan
   (e.g. `indexing-mvp4-plan.md`).
3. Update the navigator in `docs/README.md`.

When a trigger *never* fires, let the item sit here. Backlog items are
low-signal if shipped without their trigger.
