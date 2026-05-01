# Indexing Design: The 3 Layers

This document is the conceptual map of the indexing / ingestion phase. For each
chunk written by `chunk prepare`, `rag-cli indexing` has to decide three
independent questions:

1. **What vector to embed?** — the *semantic representation* of the chunk.
2. **What metadata to store alongside it?** — the *filter / display / eval surface*.
3. **What unit gets its own record?** — the *retrieval granularity* (single, parent-child, multi-vector).

These three layers compose. A change to any one of them can move retrieval
quality independently of the others, and each has a distinct cost profile. This
doc frames the design space and maps each axis to the code and config actually
shipping in this repo.

Related docs:

- [`chunker.md`](chunker.md) — how chunks are produced (feeds Layer 3).
- [`enrichment.md`](enrichment.md) — the current Layer-1 / Layer-2 enrichments.
- [`BENCHMARK.md`](BENCHMARK.md) — measured impact of the choices below.

---

## Layer 1 — The Vector (what gets embedded)

There are four established approaches, ordered from simplest to most
sophisticated. They differ in offline cost, online quality, infrastructure
requirements, and embedding-model compatibility.

### A. Raw chunk text (baseline)

Embed the chunk `content` string as-is. Simple and embedding-model agnostic,
but loses **document-level context** — a chunk saying *"Revenue grew 3%
versus the prior quarter"* has no company, no period, no comparison anchor,
so its embedding lands in a crowded neighbourhood.

**This repo, today.** `rag-cli indexing` with no `enrichment` pipeline is
Layer-1-A. It is the intentional Phase-1 floor.

### B. Contextual embeddings (Anthropic-style)

Before embedding, generate a short natural-language description (~50–100
tokens) that situates the chunk inside its source document, then prepend that
description to the chunk. The LLM call is a one-time ingestion cost
(~$1.02/M tokens with prompt caching). Reported top-20 retrieval failure
reductions: ~35% alone, ~49% with contextual BM25, ~67% combined with
reranking.

This is the **current production SOTA for most teams** — it is
embedding-model-agnostic, works with any vector store, and the same
contextual prefix also lifts BM25.

**This repo's analogue.** Two enrichments in
[`enrichment.md`](enrichment.md) already live in this family:

- `table_context` — prepends `pre_text` / `post_text` from surrounding
  paragraphs to a table chunk. A deterministic, document-local version of
  contextual retrieval (no LLM call).
- `auto_questions` — *HyQE* (hypothetical-question embedding): embed
  questions the chunk would answer, not the chunk itself. A variant on the
  same idea — swap "declarative context" for "query-shaped context."

A true Anthropic-style contextual embedding would be a new enrichment stage
that calls an LLM with `(full_doc, chunk)` and writes a
`contextual_summary` field, which `indexing` would then concatenate onto
`content` before embedding. Not yet implemented.

### C. Late chunking (Jina-style)

Run the full document through the encoder first, then chunk the resulting
token-level embeddings and mean-pool within chunk boundaries. Each chunk's
vector naturally carries whole-document context, with no extra LLM call.
Reported gains: ~10–12% on benchmarks with heavy anaphoric references
("the company", "this filing", "the above").

Trade-offs:

- Requires **token-level access** to the encoder. Hosted embedding APIs
  (OpenAI, Cohere, Voyage) expose only pooled chunk vectors — late chunking
  needs Jina v2/v3, BGE-M3, or a locally-served model.
- Document length is bounded by the encoder's context window; very long
  documents need a sliding window or hierarchical merge.

Not in scope for Phase 1; worth revisiting if we move off the OpenAI
embedding API.

### D. ColBERT / multi-vector late interaction

Instead of one vector per chunk, store **one vector per sub-word token** and
score at query time with MaxSim (max cosine between each query token and
every chunk token). Fine-grained token matching improves recall on
out-of-vocabulary terms and rare entity queries. The cost is a large
storage footprint (one vector per sub-word, not per chunk) and a
specialised index (PLAID, `ragatouille`, or Vespa's tensor search).

Reported strong on entity-heavy domains (legal, scientific). Treat as a
research trade-off, not a default — the storage and retrieval complexity
are real.

### Decision ladder (Phase 1 → Phase 2)

| Stage | Layer-1 choice | Rationale |
|---|---|---|
| Phase 1 floor | A. Raw chunk | Measure the baseline before optimising. |
| Phase 1 practical | A + `table_context` + `auto_questions` | Already implemented; costs a one-time LLM pass. |
| Phase 2 default | B. LLM-generated contextual summary | Highest reported single-lever gain, compatible with current stack. |
| Long-tail / specialised | C or D | Only if B + reranking is still below target. |

---

## Layer 2 — The Metadata (stored alongside the vector)

The metadata surface is where filtering, display, evaluation, and
explainability live. Two tiers:

### Must-have (every project)

| Field | Purpose | In this repo |
|---|---|---|
| `chunk_id` | stable identity | ✅ `{doc_id}:chunk:{n}` |
| `doc_id` | source document | ✅ |
| `content` | raw chunk text | ✅ |
| `chunk_type` | text / table / section | ✅ |
| `page_number` | original-page navigation | ✅ |
| `source_element_ids` | traceability back to parsed elements | ✅ |
| `char_start` / `char_end` | span in source (for eval harness) | ❌ not emitted |
| `token_count` | prompt-budget accounting | ❌ not emitted |

The two missing fields are the main Layer-2 gap today. `char_start` /
`char_end` in particular are required for span-grounded evaluation formats
like LegalBench-RAG.

### Production additions (domain-specific)

| Field | Purpose |
|---|---|
| `heading_path` | nearest section title(s) — already emitted |
| `chunk_strategy` | which chunker produced the chunk — already emitted |
| `parent_chunk_id` / `child_chunk_ids` | Layer-3 links — already emitted |
| `contextual_summary` | Layer-1-B prefix (if/when added) |
| `embedding_model` | tracks the model that produced the vector; critical for migrations |
| `doc_type`, `effective_date`, `jurisdiction`, `parties` | domain filters (legal) |

Metadata is cheap. Under-providing it quietly caps everything you can do
downstream (filtered retrieval, re-embedding at migration time, span-level
eval). Over-providing it costs almost nothing.

---

## Layer 3 — The Chunk Design Pattern (what unit gets its own record)

This is the decision of *what earns a row in the vector store.*

### Single-vector, flat

One record per chunk. Simple, the default for most naive RAG tutorials.
Works, but forces a hard trade-off: small chunks give precise retrieval but
insufficient LLM context; large chunks give good LLM context but muddy
embedding matches.

### Parent-child (small-to-big)

Emit two kinds of records: **small children** (~128–256 tokens) for
retrieval precision, and **large parents** (~1024+ tokens or section-scoped)
for generation context. Embed both, index both. When a child matches,
optionally expand to the parent before handing context to the LLM.

**This repo already does this.** `section_table` and `section_token` both
emit parent `section` chunks with `child_chunk_ids`, plus child `text` /
`table` chunks with `parent_chunk_id`. See
[`chunker.md`](chunker.md#parent-child-chunks).

#### `exclude_parents_from_index`

The follow-up decision is **which records to embed**. The
`exclude_parents_from_index` setting (in `xrag/config/settings.py` → env
var `EXCLUDE_PARENTS_FROM_INDEX`) mirrors RAGFlow's `available_int=0`
pattern: when `True`, parents stay in `chunks.json` but are skipped at
embed-time, so only leaf chunks get vectors and compete in top-k.

**Default: `True`** (since 2026-04-26). The parent-child chunkers we
ship (`section_table`, `section_token`, `title_hierarchy`) all emit
parent chunks whose content is roughly a concat/summary of their
children, so indexing the parent makes it compete with its own leaves
in top-k and wastes a slot on a near-duplicate. Excluding parents at
index time keeps Qdrant lean and lets the leaves rank on their own
merits. Verified on the section_table chunker via the chunk:120/121
sibling-overlap pattern (see `docs/sub-plans/section-table-chunker-review.md`
S1/S2/S6).

**What happens under each setting**

| | `True` (default) | `False` |
|---|---|---|
| Embedded | leaves only (`child_chunk_ids` empty) | all chunks (parents + children) |
| Vector store | parents absent from the store | every chunk gets a vector row |
| `chunks.json` | unchanged | unchanged |
| Embed API calls | N − parent_count | N |
| Retrieval_hit when testset evidence points at a parent | 0.0 (parent missing from store) | 1.0 (parent is findable) |

**When to flip to `False`**

Three concrete scenarios — if **none** apply, leave the default `True`.

| Scenario | Why `False` is the right call |
|---|---|
| Your chunker emits parents that are *content-disjoint* from their children (heading-only stubs, LLM-generated summaries) | The parent isn't a near-duplicate, so indexing it adds genuine signal. Section-level queries can land directly on the parent. |
| Your testset tags parent chunk_ids as gold evidence and you are not regenerating it | With `True`, those golds are unreachable — recall@k goes to 0 for those rows. Either flip to `False` or re-tag the testset to leaf chunks (preferred long-term). |
| Your application has section-level queries (*"summarize the lease policy"*, *"what does Section 5 cover?"*) and you have no separate context-expansion path | A direct parent hit may be more useful than 3 sibling leaves the LLM has to stitch together. |

If you're just doing fact-level Q&A against parent-child chunkers
(`section_table` etc.), the default `True` is correct and you should
not touch this. The flag exists for the cases above.

**Override mechanics:** env var `EXCLUDE_PARENTS_FROM_INDEX=false` flips
the default for the current process. Long-term plan is to move this
into the YAML config so it's per-run and visible in
`experiments/eval/<run>/config.yml` snapshots — see
`docs/sub-plans/ingest-module-plan.md` item 4.

**Decision matrix by scenario**

| Scenario | Recommendation | Why |
|---|---|---|
| Evaluating against an existing testset | **Keep `False`** | Our LLM-generated IR testset references parents as evidence in ~22% of questions (verified on `ir_document/eval-llm/testset.jsonl`). Setting `True` drops recall from 1.000 → 0.778 on this testset not because retrieval got worse, but because the target chunks vanished from the store. Regenerate the testset against leaf-only chunks before flipping the flag. |
| Production retrieval, flat top-k, short queries | **Try `True`** | Removes duplicate parent hits (parent content is already in the concatenated children). Saves ~40–50% of embedding API cost at indexing time. |
| Section-level queries ("what does chapter 3 cover") | **Keep `False`** | Parents are the natural retrieval unit for these; dropping them forces the retriever to reconstruct the section from children. |
| Hierarchical / auto-merging retrieval | **Keep `False`, but store parents separately** | Ideal pattern mirrors RAGFlow exactly: store parents with a "hidden" flag and use them only for post-retrieval context expansion. We don't have the expansion step implemented, so `False` + flat retrieval is the pragmatic stance today. |
| Cost-sensitive reindex of large corpora (SEC 10-Ks, etc.) | **Try `True`** | Halves the bill if your chunker's parents duplicate child content. Measure recall on a representative testset before committing. |

**How to benchmark the flip**

1. Save the current collection (Qdrant: different `collection_name`; Chroma: different `persist_directory`).
2. Re-index the same `chunks.json` with the flag flipped.
3. Run the same testset through `scripts/eval/` and compare in `docs/BENCHMARK.md`.
4. Look specifically at `deterministic.retrieval_recall`, `faithfulness`, and `latency.retrieval_ms.p95` — the first reveals testset compatibility issues, the second reveals whether parent pollution was actually hurting the LLM, and the third reveals corpus-size savings.

### Decoupled search / retrieve (two-stage)

Generalisation of parent-child: retrieve from a *search index* of
semantically pure small units, then dynamically aggregate adjacent units
into a context fragment for the LLM (rather than always jumping to a
pre-defined parent). LlamaIndex calls this "auto-merging retrieval." Not
implemented here; parent-child covers most of the benefit.

### Multi-vector (ColBERT)

Layer-3 equivalent of Layer-1-D: one record per chunk, but the record
holds many vectors. Covered above.

---

## How the three layers stack

Anthropic's measured "contextual retrieval + contextual BM25 + rerank"
result is a concrete example of the three layers composing:

- **Layer 1**: contextual embedding (vector carries doc context).
- **Layer 2**: BM25 index over the same contextual text (rich keyword match).
- **Layer 3**: rerank the top-K union with a cross-encoder (resolve ties with
  query-specific scoring).

Each layer adds an independent lever. Optimising only Layer 1 (better
embeddings) while Layer 2 is starved (no filter fields, no BM25) hits a
ceiling fast. Same for the inverse.

---

## Phase progression for this project

| Phase | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| 1 (current) | Raw chunk + `table_context` + `auto_questions` | `doc_id`, `chunk_type`, `heading_path`, parent/child links | `section_table` parent-child, embed both |
| 2 (proposed) | Add LLM contextual summary (`contextual_summary` enrichment) | Add `char_start`/`char_end`, `token_count`, `embedding_model` | Try `exclude_parents_from_index=True` per-chunker; experiment with auto-merging |
| 3 (research) | Late chunking or ColBERT for specialised corpora | Domain-specific filters (`doc_type`, dates, parties) | Decoupled search/retrieve |

Work one layer at a time and measure with `eval run` against
[`BENCHMARK.md`](BENCHMARK.md). A failing gate is almost always traceable
to one layer being under-invested — the table above is the order to add
investment.
