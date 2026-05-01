# Indexing — MVP 3 Implementation of the 3 Layers

A reference describing **what is actually shipping** in the indexing
pipeline as of MVP 3, mapped onto the three-layer framework defined in
[`docs/indexing.md`](../indexing.md).

`docs/indexing.md` is the design space (the four Layer-1 options, the
two-tier metadata, the three Layer-3 patterns, etc.). **This doc is the
implementation log** — every "what's shipping" claim links to a code or
config path, and every "what's NOT shipping" line names the gap so it's
unambiguous what to build next.

Anchor commit references:

- `f026a3f` — MVP 3 configs + runners (reranker, enrichment, dedup).
- `05b406f` — embedding_model stamp (Gap 2b).
- `06e1275` — post-retrieval family dedup (Gap 0d).
- Step 1 (this branch) — `tenant_id` payload + Qdrant payload indexes.

---

## 0. Pipeline at a glance

The whole indexing call chain (`uv run python -m src.cli indexing`):

```text
chunks.json (from `chunk prepare`)
   │
   ▼
flatten_chunks()                                xrag/pipelines/helpers.py
   │
   ▼
run_enrichment_pipeline(chunks, config)         xrag/core/enrichment/pipeline.py
   │  ├── table_context                         (Layer 1 + Layer 2)
   │  ├── auto_keywords                         (Layer 2)
   │  └── auto_questions                        (Layer 1 swap)
   ▼
exclude_parents_from_index?                     xrag/config/settings.py
   │  yes → chunks_for_vector = leaves only      (Layer 3)
   │  no  → chunks_for_vector = all chunks
   ▼
stamp embedding_model + tenant_id               xrag/pipelines/indexing.py
   │
   ▼
texts = [_build_embed_text(c) for c in chunks]  xrag/pipelines/indexing.py
   │  priority: question_kwd → content_with_weight → content
   ▼
embedding.embed_texts(batch)                    xrag/core/embedding/openai.py
   │  batch size = settings.embed_batch_size
   ▼
vector_store.add_chunks(batch, embeddings)      xrag/core/vector_store/qdrant.py
   │  batch size = settings.store_batch_size
   │  on first call: _ensure_collection() also builds payload indexes
   ▼
qdrant points (vector + payload)
```

The three layers compose at this point:

- **Layer 1** decides *what gets embedded* — output of `_build_embed_text`.
- **Layer 2** decides *what travels with the vector* — every key in the
  chunk dict (after enrichment + stamps) becomes a Qdrant payload field.
- **Layer 3** decides *which records exist at all* — the `exclude_parents_from_index`
  fork plus the per-chunk parent/child links.

---

## 1. Layer 1 — The Vector (what gets embedded)

### 1.1 The selector — `_build_embed_text`

Source: [`xrag/pipelines/indexing.py:35-51`](../../xrag/pipelines/indexing.py).

Three-tier priority:

```python
def _build_embed_text(chunk):
    if chunk.get("question_kwd"):
        return "\n".join(chunk["question_kwd"])
    return chunk.get("content_with_weight") or chunk.get("content", "")
```

| Tier | Field | Set by |
|---|---|---|
| 1 | `question_kwd` | `auto_questions` enricher (LLM-generated questions; HyQE) |
| 2 | `content_with_weight` | `table_context` enricher (or any enricher calling `set_chunk_text`) |
| 3 | `content` | the chunker itself (raw chunk text) |

**Implication**: if `auto_questions` is in the pipeline, **the embedding
no longer represents the chunk's content** — it represents the questions
the chunk would answer. This is the [HyQE
trick](../indexing.md#b-contextual-embeddings-anthropic-style) framed
as "swap declarative for query-shaped context." It's powerful but lossy:
chunks with poor question generations score badly on direct content
matches.

> Heading-prepend was tested and reverted: it diluted short chunks and
> hurt multi-hop faithfulness. The chunker's own `content` already
> includes heading context. See the comment block on
> `_build_embed_text`.

### 1.2 `table_summary` (Layer 1, Option B for tables — opt-in, NOT default)

Source: [`xrag/core/enrichment/table_summary.py`](../../xrag/core/enrichment/table_summary.py).

> **Status (post-ablation):** `table_summary` is **opt-in**, not in
> the default `configs/enrichment/all.yml` recipe. The pj-doc
> ablation in [`table-summary-ablation.md`](table-summary-ablation.md)
> showed it regressed `num_match` by −0.037 on the 39-question
> AVATAR testset, likely because the summarizer hallucinated
> numeric magnitudes from the noisy `table_html`. Re-evaluate after
> TODO #13 (improve HTML→markdown converter) lands.

For every `chunk_type=table` chunk, prompt an LLM (default
`gpt-4.1-nano`, temperature 0) for a **declarative one-paragraph
summary** that anchors the table on:

1. What it shows ("balance sheet", "cash flow statement").
2. Period / fiscal year(s).
3. Entities or major accounts involved.
4. One or two headline totals with units.

Result lands on `chunk["summary_kwd"]` (string) and `chunk["summary_tks"]`
(BM25-tokenized form).

When the enricher is on, the summary is the **primary signal** for
table-chunk embeddings under Option B. `_build_embed_text` for tables
prefers `summary_kwd + question_kwd + heading_path`, leaving raw cells
off the embedding entirely — they reach the LLM only at prompt time
via `table_html` / `table_text_markdown`. When the enricher is off
(default), Option B falls through to `question_kwd + heading_path`
from `auto_questions`, which on the same testset performed *better*
(num_match 0.963 vs 0.926).

Cache key: `(model, temp, target_words, prompt_template, heading,
table_body, pre, post)`. One LLM call per table chunk on cold cache.
~24 calls for AVATAR (~$0.05 with `gpt-4.1-nano`).

The prompt input reads `chunk.pre_text` / `chunk.post_text` directly
from the chunker's output — no separate neighbor walk inside
`table_summary`.

### 1.3 `table_context` (optional refresher — no longer default)

Source: [`xrag/core/enrichment/table_context.py`](../../xrag/core/enrichment/table_context.py).

For every `chunk_type=table` chunk, attach sentence-bounded neighbor
text from sibling chunks (not source elements — chunks). The result
becomes `content_with_weight`, which `_build_embed_text` will use for
the vector.

Logic:

1. Walk neighbors on each side of the table chunk's position in the
   list, collecting non-table text chunks.
2. Stop at the first table, the first non-text element, a different
   `page_number`, or a different `heading_path` — context can't bleed
   across section/page boundaries.
3. Trim each candidate to whole sentences within a token budget
   (`split_sentences` + `count_tokens`); the budget for each side is
   `options.table_context_size` (default 64).
4. Compose `content_with_weight` as:
   ```
   Section: <heading_path joined by " > ">

   Pre-context:
   <pre_text>

   Table:
   <table_text or content>

   Post-context:
   <post_text>
   ```
5. Also **mutates** `chunk.pre_text` / `chunk.post_text` to the joined
   neighbor text. (These were already populated by `section_table` /
   `section_token` at chunk-prepare time, but only with element-level
   neighbors; this step replaces them with chunk-level, sentence-trimmed,
   token-budgeted neighbors.)

**Layer-1 effect under Option B**: `table_context` is no longer in the
default `configs/enrichment/all.yml` pipeline because the chunker
already populates `pre_text` / `post_text` and `table_summary` reads
those directly. `table_context` is still useful standalone (via
`configs/enrichment/table-context.yml`) when you want the sentence-
trimmed, token-budgeted refresh of pre/post — for example when
running `auto_keywords` / `auto_questions` against tables and you want
a cleaner prompt input than the chunker's element-level neighbors.

### 1.4 `auto_questions` (the Layer-1 swap)

Source: [`xrag/core/enrichment/auto_questions.py`](../../xrag/core/enrichment/auto_questions.py).

For every chunk with non-empty content, prompt an OpenAI model
(default `gpt-4.1-mini`, temperature 0.2) to propose `topn=3` questions
the chunk would answer. The result populates:

- `question_kwd` — list of question strings (newline-split).
- `question_tks` — tokenized form for BM25 (`tokenize_text`).

Tier-1 of `_build_embed_text` then routes the embedding to those
questions.

Caching: keyed by `(model, temperature, topn, content)` — re-running
indexing on the same chunks with the same options is free.

**Per-chunk LLM cost** at the default settings:
- 1 call per non-empty chunk (153 calls for AVATAR).
- gpt-4.1-mini ≈ $0.40/M input + $1.60/M output.
- Reorder of magnitude: a few cents per 1000 chunks, dominated by
  output tokens.

Cache lives in `context["auto_questions_cache"]` for the lifetime of
the run; not persisted across runs. Re-running spends fresh budget
unless the wrapper caches at the run level.

### 1.4 What's NOT in Layer 1 yet

- **Anthropic-style contextual summaries.** No enricher calls an LLM
  with `(full_doc, chunk)` to produce a `contextual_summary` field.
  The HyQE swap is a different mechanism with similar intent.
- **Late chunking** (Jina-style mean-pool over token embeddings).
  Requires token-level encoder access, which the OpenAI embedding API
  doesn't expose. Not possible without changing the embedding
  provider.
- **ColBERT / multi-vector.** Would require a different vector store
  (PLAID, Vespa).

---

## 2. Layer 2 — The Metadata (stored alongside the vector)

### 2.1 Chunk-prepare-stamped fields

Every chunk that comes out of `chunk prepare` already carries a rich
schema (see [`docs/chunk_strategy/section_table.md`](../chunk_strategy/section_table.md) §6
for the full per-type list). All of these fields **survive into the
Qdrant payload** because `_build_payload(chunk)` in
[`qdrant.py:167-169`](../../xrag/core/vector_store/qdrant.py) is
literally:

```python
return {key: value for key, value in chunk.items() if value is not None}
```

So the chunker is the source of truth for everything it stamps.

| Field | From | Used by |
|---|---|---|
| `chunk_id` | chunker (`<doc>:chunk:<n>`) | identity, deduplication |
| `doc_id` | chunker | tenant scoping (Step 1 payload index) |
| `chunk_strategy` | chunker | A/B (Step 1 payload index) |
| `chunk_type` | chunker | `tag_kwd`, retrieval boost |
| `heading_path` | chunker | retrieval-time context |
| `content` | chunker | embedding tier-3 |
| `source_element_ids` | chunker | element-level eval (Step 4) |
| `page_number` | chunker | display, slicing |
| `parent_chunk_id`, `child_chunk_ids` | chunker | Layer-3 hierarchy |
| `token_count` | chunker | budget accounting |
| `docnm_kwd`, `tag_kwd`, `doc_type_kwd`, `position_int` | chunker (RAGFlow-compat aliases) | RAGFlow-style retrieval boost |
| `table_html`, `table_text`, `table_text_markdown`, `pre_text`, `post_text` | chunker (table chunks) | display + LLM prompt |

### 2.2 Enrichment-derived fields

| Field | Set by | Layer signal |
|---|---|---|
| `pre_text`, `post_text` | `table_context` (overrides chunker values with sentence-trimmed token-budgeted versions) | retrieval display |
| `content_with_weight` | `table_context` | embedding tier-2 (Layer 1) |
| `important_kwd` | `auto_keywords` (LLM keyword extraction) | BM25 / hybrid retrieval boost |
| `important_tks` | `auto_keywords` (tokenized form) | BM25 |
| `question_kwd` | `auto_questions` | embedding tier-1 (Layer 1) |
| `question_tks` | `auto_questions` (tokenized form) | BM25 over hypothetical questions |

### 2.3 Indexing-stamped fields

Source: [`xrag/pipelines/indexing.py:97-102`](../../xrag/pipelines/indexing.py).

Stamped on every chunk just before embedding, in this order:

```python
model_tag = embedding_config.options.get("model") or embedding_config.provider
for chunk in chunks_for_vector:
    chunk["embedding_model"] = model_tag       # Gap 2b (commit 05b406f)
    chunk["tenant_id"] = tenant_id             # Step 1 (this branch)
```

| Field | Why |
|---|---|
| `embedding_model` | Required to detect index/query model drift; refuses stale vectors at retrieval if intentionally enforced. |
| `tenant_id` | Multi-tenant scoping — every retrieval has to filter on this (see [Step 1](../sub-plans/multi-doc-rag-mvp-plan.md)). |

### 2.4 Qdrant payload indexes

Source: [`xrag/core/vector_store/qdrant.py:140-189`](../../xrag/core/vector_store/qdrant.py).

Created lazily on first `add_chunks` call (when the collection is also
created). Idempotent — re-runs no-op if the index already exists.

| Payload key | Index type | Created by |
|---|---|---|
| `tenant_id` | `KeywordIndexParams(type=keyword, is_tenant=True)` (Qdrant ≥ 1.11; `keyword` fallback otherwise) | `_ensure_payload_indexes` |
| `doc_id` | `keyword` | same |
| `chunk_strategy` | `keyword` | same |
| `embedding_model` | `keyword` | same |

The `tenant_id`-as-tenant index physically co-locates a tenant's points
on disk. It's the multi-tenancy optimization Qdrant explicitly
recommends for the "many small tenants" pattern this repo's RAG
service is targeting.

`_ensure_payload_indexes` warns and falls back to plain `keyword` if
the server is too old to know about the `tenant` flag — so the code
runs against any Qdrant ≥ 1.7.

### 2.5 What's NOT in Layer 2 yet

- **`char_start` / `char_end`** — span coordinates within the source
  document. Required for span-grounded eval formats like LegalBench-RAG.
  Not emitted by any chunker, would need a parser-preprocess pass that
  maps elements to character offsets first. Listed as Gap 2 in
  [`docs/sub-plans/indexing-mvp3-plan.md`](../sub-plans/indexing-mvp3-plan.md).
- **`contextual_summary`** — would land here when a Layer-1-B contextual
  summarizer ships.
- **Domain filters** (`doc_type`, `effective_date`, `jurisdiction`,
  `parties`) — not stamped today; would be parser/preprocess output.

---

## 3. Layer 3 — The Chunk Design Pattern

### 3.1 Parent/child as a chunker output

`section_table` and `section_token` emit two record kinds:

- **Parent** chunks (`chunk_type=section`) with `child_chunk_ids` populated.
- **Child** chunks (`chunk_type=text` or `chunk_type=table`) with
  `parent_chunk_id` populated.

`title_hierarchy` is flat — no parents.

The hierarchy is entirely metadata-driven; there are no separate
collections or indexes for parents vs children. Both kinds live in
the same Qdrant collection and compete in the same top-k unless
filtered.

### 3.2 `exclude_parents_from_index`

Source: [`xrag/config/settings.py:107-126`](../../xrag/config/settings.py).

Single setting (env var `EXCLUDE_PARENTS_FROM_INDEX`) gates whether
parents enter the vector store. Default `False`.

Implementation: [`xrag/pipelines/indexing.py:80-89`](../../xrag/pipelines/indexing.py).

```python
def _is_parent(chunk):
    return isinstance(chunk.get("child_chunk_ids"), list) and len(chunk.get("child_chunk_ids")) > 0

if settings.exclude_parents_from_index:
    chunks_for_vector = [c for c in chunks if not _is_parent(c)]
```

| Setting | Behavior |
|---|---|
| `False` (default) | All chunks (parents + children) are embedded and stored. |
| `True` | Only chunks with empty `child_chunk_ids` are embedded; parents stay in `chunks.json` for downstream reference but are absent from the vector store. |

The decision matrix per chunker is in
[`docs/indexing.md` § Layer 3](../indexing.md#layer-3--the-chunk-design-pattern-what-unit-gets-its-own-record).
TL;DR for MVP 3:

- `section_table`: keep `False` (parents are 1500-char-capped, useful).
- `section_token`: flip `True` (parents are uncapped, dilute embedding).
- `title_hierarchy`: no parents, setting is a no-op.

### 3.3 Family dedup at retrieval (Gap 0d, commit `06e1275`)

Source: [`xrag/core/retrieval/dedup.py`](../../xrag/core/retrieval/dedup.py),
called from [`xrag/pipelines/helpers.py:run_retrieval`](../../xrag/pipelines/helpers.py).

When `retrieval.options.dedup_family=true`, post-retrieval the helper
calls `dedup_by_family(candidates, top_k)` which collapses
parent+child near-duplicates by a stable family key (`family_key`).
Over-fetches by `DEDUP_OVERFETCH=2` so the final top-k still has the
right size after collapses.

This is **orthogonal to** `exclude_parents_from_index`:

- `exclude_parents_from_index=True` removes parents at *index* time
  (cheaper, can't change at query time without re-indexing).
- `dedup_family=true` removes redundancy at *query* time (more
  flexible, can A/B per-query, but pays embedding cost on parents
  that get collapsed away anyway).

MVP 3's default config (`rag-ir-mvp3.yml`) ships with `dedup_family:
true` and leaves `exclude_parents_from_index` at its default `False`.

### 3.4 What's NOT in Layer 3 yet

- **Auto-merging retrieval** (LlamaIndex-style: retrieve from a fine
  index, dynamically reconstruct context from neighboring chunks).
  Listed as Gap 1 in `indexing-mvp3-plan.md`.
- **Decoupled search/retrieve indexes** (separate "search index" of
  small units + "retrieve index" of larger ones).
- **Multi-vector / ColBERT.** Would need a different vector store.

---

## 4. The MVP 3 config, annotated

The shipped reference config:
[`configs/rag-ir-mvp3.yml`](../../configs/rag-ir-mvp3.yml).

```yaml
# ┌─ Pipeline scaffolding (Step 1 added tenant_id support to PipelineConfig)
pipeline:
  name: rag-ir-mvp3
  mode: full
  artifact_dir: data/artifacts

sources: ...

parser: ...                                # produces parsed/

# ┌─ Layer 3: which chunker emits the parent/child structure
chunker:
  provider: section_table                  # parent + char-budgeted children
  options: {}

# ┌─ Layer 1 + 2: enrichment pipeline (3 enrichers)
enrichment:
  pipeline:
    - table_context                        # Layer 1: content_with_weight + Layer 2: pre/post_text
    - auto_keywords                        # Layer 2: important_kwd + important_tks
    - auto_questions                       # Layer 1 swap: question_kwd hijacks the embed text
  options:
    table_context:  { table_context_size: 64 }
    auto_keywords:  { model: gpt-4.1-mini, topn: 3 }
    auto_questions: { model: gpt-4.1-mini, topn: 3 }

# ┌─ Layer 1: which embedding model (stamped onto every chunk as embedding_model)
embedding:
  provider: openai
  options:
    model: text-embedding-3-small

# ┌─ Layer 2 surface: payload indexes built on first add
vector_store:
  provider: qdrant
  options:
    collection_name: avatar_comments_doc_mvp3
    path: data/qdrant_db
    distance: cosine

# ┌─ Layer 3 query-time: family dedup before rerank
retrieval:
  provider: hybrid
  options:
    top_k: 10
    bm25_candidates: 50
    vector_candidates: 50
    rrf_k: 60
    dedup_family: true                     # Gap 0d
  reranker:
    provider: cohere
    options:
      model: rerank-v3.5
      candidates: 30
      top_k: 10

generation: ...

evaluation:
  provider: ragas
  options:
    judge_model: gpt-4o-mini
    metrics: [faithfulness, answer_relevancy, context_precision]
```

Plus, the **fourth Gap 0 lever** that's a settings toggle, not a YAML
field: `EXCLUDE_PARENTS_FROM_INDEX=true bash scripts/eval/ir_mvp3.sh`
flips the Layer-3 index-time gate. See
[`scripts/eval/ir_mvp3.sh`](../../scripts/eval/ir_mvp3.sh) for the
exact incantation.

---

## 5. Cost / efficiency notes

| Phase | Per-chunk cost | Where |
|---|---|---|
| Enrichment — `table_context` | Pure CPU; sentence-tokenize + neighbor walk | local |
| Enrichment — `auto_keywords` | 1 LLM call (gpt-4.1-mini) per non-empty chunk; cached by `(model, temp, topn, content)` | OpenAI |
| Enrichment — `auto_questions` | 1 LLM call per non-empty chunk; cached identically | OpenAI |
| Embedding | 1 vector per included chunk (parents excluded if flag on); batched at `embed_batch_size=100` | OpenAI |
| Storage | 1 Qdrant point per included chunk; batched at `store_batch_size=500` | local Qdrant |

Order-of-magnitude on a 153-chunk DOCX (AVATAR) with `gpt-4.1-mini`
enrichers and `text-embedding-3-small`:

- Enrichment LLM calls (cold cache): ~300 (≈153 × 2 enrichers).
- Embedding API calls: 2 batches.
- Wall-clock from `chunks.json` to fully indexed: ~30 s with cold
  enrichment cache, ~10 s warm.

Once warm, `chunks.json` → indexed runs in ~10 s for AVATAR-class docs.

---

## 6. What's NOT in MVP 3

Mapped to the Gaps in [`docs/sub-plans/indexing-mvp3-plan.md`](../sub-plans/indexing-mvp3-plan.md):

| Gap | What's missing | Layer |
|---|---|---|
| 1 | Query-time **parent expansion** — child hits don't dynamically pull in their parents at retrieval | 3 |
| 2 | **Span metadata** (`char_start`, `char_end`) and a few vector-store hygiene fields | 2 |
| 2b | ✅ `embedding_model` shipped (commit 05b406f) | 2 |
| 3 | **LLM-generated document-global contextual summaries** (Anthropic-style); the closest approximation today is `auto_questions` (HyQE), but that's not the same thing | 1 |
| 0d | ✅ `dedup_family` shipped (commit 06e1275) | 3 |
| Step 1 | ✅ multi-tenant payload + Qdrant payload indexes (this branch) | 2 |

So MVP 3's "3 layers implemented" can be read as:

- **Layer 1** at tier 1+2 (HyQE via `auto_questions`, table-context
  pre/post via `table_context`); tier 3 raw is the fallback.
- **Layer 2** with the chunker's full schema, plus indexing stamps
  (`embedding_model`, `tenant_id`), plus Qdrant payload indexes on the
  tenancy-relevant keys (`tenant_id` as tenant-type, `doc_id` /
  `chunk_strategy` / `embedding_model` as keyword).
- **Layer 3** as parent/child from the chunker, gated index-time by
  `exclude_parents_from_index`, gated query-time by `dedup_family`.

Layer 3 still needs **parent expansion at query time** to be the full
"small-to-big" pattern. Layer 2 still needs **span coordinates** for
span-grounded eval. Layer 1 still needs **LLM-generated contextual
summaries** to match the published Anthropic Contextual Retrieval gain.

---

## 7. References

- Design space (where each layer can go): [`docs/indexing.md`](../indexing.md).
- Chunker layout: [`docs/chunker.md`](../chunker.md), [`docs/chunk_strategy/section_table.md`](../chunk_strategy/section_table.md).
- Enrichment specifics: [`docs/enrichment.md`](../enrichment.md).
- MVP 3 plan and Gap log: [`docs/sub-plans/indexing-mvp3-plan.md`](../sub-plans/indexing-mvp3-plan.md).
- Multi-tenant primitives: [`docs/sub-plans/multi-doc-rag-mvp-plan.md`](../sub-plans/multi-doc-rag-mvp-plan.md), Step 1.
- Code:
  - [`xrag/pipelines/indexing.py`](../../xrag/pipelines/indexing.py)
  - [`xrag/core/enrichment/pipeline.py`](../../xrag/core/enrichment/pipeline.py)
  - [`xrag/core/enrichment/table_context.py`](../../xrag/core/enrichment/table_context.py)
  - [`xrag/core/enrichment/auto_keywords.py`](../../xrag/core/enrichment/auto_keywords.py)
  - [`xrag/core/enrichment/auto_questions.py`](../../xrag/core/enrichment/auto_questions.py)
  - [`xrag/core/vector_store/qdrant.py`](../../xrag/core/vector_store/qdrant.py)
  - [`xrag/config/settings.py`](../../xrag/config/settings.py)
- Benchmark history: [`docs/BENCHMARK.md`](../BENCHMARK.md), per-chunker [`docs/BENCHMARK-chunk.md`](../BENCHMARK-chunk.md).
