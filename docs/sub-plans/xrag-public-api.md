# xrag public API design

**Status:** draft (proposal — awaiting sign-off on §5 layered surface)
**Author:** Claude (design pass, 2026-04-27)
**Companion:** [`llm-agent-integration.md`](llm-agent-integration.md), [`api/apis_design.md`](api/apis_design.md), [`ingest-module-plan.md`](ingest-module-plan.md)
**Scope:** the Python surface of `xrag` (the library) — what consumers `import xrag` and use. Wire-API shape (FastAPI in llm-agent) is separate and stays in `api/apis_design.md`.

---

## 1. Goals

1. **A 5-line "hello world"** — ingest a doc, ask a question, get an answer. Same shape as LlamaIndex's `VectorStoreIndex.from_documents → query_engine.query`.
2. **Typed end-to-end** — all inputs/outputs are pydantic v2 models, no untyped dicts in the public surface. Same discipline as Pydantic AI.
3. **Async-first with sync wrappers** — async is primary; sync exists for CLI/scripts. Pair of `run / run_sync` patterned on Pydantic AI and OpenAI Agents SDK. Streaming is **deferred to backlog** (see §7 / §11).
4. **Resource-namespaced operations** — `client.documents.*`, `client.retrievals.*`, `client.rag.*` mirror the wire API and match Stripe/OpenAI SDK ergonomics.
5. **Composable, not all-or-nothing.** Retrieve-only consumers (callers who own their own LLM stack) configure `Xrag` without `generation=` and use `documents.* + retrievals.*` only. Enrichment is similarly opt-out. xrag's value-add is *retrieval quality*; generation is a convenience layer on top.
6. **Stable contract** — only what's exported in `xrag/__init__.py` is SemVer-bound. Everything under `xrag.core.*` is internal.
7. **Existing functional API stays** — `run_ingest_pipeline` / `run_rag_query` remain importable as power-user escape hatches; the high-level client is built on them.

## 2. Non-goals

- A LangChain-style universal LLM abstraction. xrag is RAG-specific.
- Tools, agents, multi-step planning. Not in scope.
- Real-time multi-user collaboration on a single retrieval session.
- Replacing the wire API. The wire API is the *integration surface*; this doc is the *Python surface*.

---

## 3. Comparable-libraries survey

Concrete patterns observed in current docs (April 2026), via Context7. Survey is illustrative, not exhaustive.

| Library | Entry point | Sync/async/stream | Result type | Config style |
|---|---|---|---|---|
| **OpenAI Agents SDK** ([docs](https://github.com/openai/openai-agents-python)) | `Agent(name=, instructions=, tools=[...])` + `Runner.run(agent, input)` | `Runner.run` (async) / `Runner.run_sync` / `Runner.run_streamed` — separate methods | `RunResult` (`.final_output`, `.new_items`, `.last_agent`); streaming subclass adds `.stream_events()`, `.is_complete`, `.cancel()` | Constructor args; tools via `@function_tool` decorator |
| **Pydantic AI** ([docs](https://github.com/pydantic/pydantic-ai)) | `Agent('openai:gpt-5.2', deps_type=, output_type=, instructions=)` | `agent.run()` / `agent.run_sync()` / `agent.run_stream()` (async ctx mgr) / `agent.run_stream_events()` | `AgentRunResult` (`.output`, `.new_messages()`, `.all_messages()`); generic-typed `Agent[DepsT, OutputT]` | Model as string ID; deps via `RunContext`; tools via `@agent.tool` decorator |
| **LlamaIndex** ([docs](https://github.com/run-llama/llama_index)) | `VectorStoreIndex.from_documents(docs).as_query_engine().query("...")` | `query` / `aquery` (a-prefix convention); streaming via response generator | `Response` (`str`-castable, `.source_nodes`, `.metadata`) | Global `Settings.embed_model = ...` + builder methods on the index |
| **LangChain (LCEL)** | `chain = prompt | llm | parser`; `chain.invoke({"input": ...})` | `.invoke()` / `.ainvoke()` / `.stream()` / `.astream()` on every Runnable | Untyped dict by default; structured via `with_structured_output()` | Pipe-composition; very flexible, steep learning curve |
| **Haystack 2.x** | `Pipeline().add_component(name, component); pipe.connect(...)` | `.run({"comp": {"input": ...}})` / `.run_async(...)` | Dict-of-dicts keyed by component name | Builder API on Pipeline |

### Patterns worth stealing

1. **A 5-liner default path.** All five frameworks have one. xrag's current `run_rag_query(query, config: AppConfig)` requires building an `AppConfig` — too verbose.
2. **String-prefix model IDs.** Pydantic AI's `'openai:gpt-5.2'` lets users skip importing provider classes for the common case. Apply to xrag's embedding/generation/reranker config.
3. **Resource-namespaced methods.** Stripe / OpenAI SDK style (`client.files.create(...)`, `client.embeddings.create(...)`). Cleaner than a flat method list when the surface grows past ~6 verbs.
4. **Triple of run / run_sync / run_stream.** Separate methods, not flags. Streaming returns a different result type with extra controls — not just an iterator.
5. **Pydantic-typed inputs and outputs.** No dicts in the public surface. Validation happens at the boundary.
6. **`from_env()` constructor.** OpenAI/Anthropic SDKs both have this. Strips the boilerplate from quickstarts.
7. **Async ctx-manager for streaming.** Pydantic AI's `async with agent.run_stream(...) as response: async for text in response.stream_text():` — clean cancellation, clean teardown.

### Patterns *not* worth stealing

- **LangChain-style untyped dicts** (`chain.invoke({"input": x})` returning `{"text": "..."}`). Bad ergonomics, hard to refactor.
- **Global state via `Settings`** (LlamaIndex). Convenient for demos, painful for multi-tenant servers like llm-agent. Use a client object instead.
- **Component-builder DSL** (Haystack). Too much ceremony for xrag's small operation surface.
- **Decorator-based tools** (Pydantic AI `@agent.tool`). Not relevant — xrag isn't an agent framework.

---

## 4. Design principles

1. **Async is primary.** llm-agent is FastAPI. Sync surface is a wrapper, not the default.
2. **Pydantic v2 everywhere.** All config, request, and response objects are `BaseModel` subclasses with `model_config = ConfigDict(extra="forbid")`.
3. **Two layers of escape hatch.** High-level `Xrag` for ergonomics; functional `run_ingest_pipeline` / `run_rag_query` for power. Both are SemVer-bound; pick the one that fits.
4. **Tenant + collection are first-class.** Every retrieval and ingest operation requires both. The client supports binding a tenant once via `client.for_tenant(...)`.
5. **String-prefix provider IDs** for the simple cases (`"openai:text-embedding-3-small"`), full `ProviderConfig` objects for power users.
6. **`__all__` is the contract.** Anything not in `__all__` may move.
7. **No global state.** No `xrag.Settings` singleton. Each `Xrag` client is independent.
8. **Errors are typed.** `XragError` base with subclasses (`XragValidationError`, `XragDocumentNotFound`, `XragCollectionNotFound`, `XragCollectionDimMismatch`, `XragGenerationNotConfigured`, `XragTransientError`). Mirror the wire API error codes from `api/apis_design.md`.
9. **Capabilities are opt-in.** Constructor args declare which sub-resources a client supports. Calling `rag.ask` on a client built without `generation=` raises `XragGenerationNotConfigured` synchronously — never silently fakes an answer.

---

## 5. Public API surface

### 5.1 Layer overview

```
                      ┌─────────────────────────────────────────┐
                      │  Xrag        (high-level async client)  │
                      │   .documents.{ingest, get, list_chunks, │
                      │                delete, ingest_stream}   │
                      │   .retrievals.{search}                  │
                      │   .rag.{ask, ask_stream}                │
                      │   .for_tenant(tenant_id) -> XragTenant  │
                      └────────────────┬────────────────────────┘
                                       │ wraps
                      ┌────────────────▼────────────────────────┐
                      │  XragSync    (sync mirror, optional)    │
                      └────────────────┬────────────────────────┘
                                       │ wraps
                      ┌────────────────▼────────────────────────┐
                      │  Functional API (existing, unchanged)   │
                      │   run_ingest_pipeline(req)              │
                      │   run_rag_query(query, config)          │
                      └────────────────┬────────────────────────┘
                                       │ uses
                      ┌────────────────▼────────────────────────┐
                      │  Internal: xrag.core.* (NOT public)     │
                      └─────────────────────────────────────────┘
```

### 5.2 The 5-liner

```python
from xrag import Xrag

client = Xrag.from_env()
await client.documents.ingest("F1-file.docx", collection="ir_docs")
result = await client.rag.ask("What's the FY-23 revenue?", collection="ir_docs")
print(result.answer)
```

`tenant_id` defaults to `"default"` (see §5.4) — single-tenant prototypes get the 5-liner; multi-tenant servers like llm-agent pass it explicitly or use `for_tenant()`.

`Xrag.from_env()` reads:

| env var | maps to |
|---|---|
| `XRAG_QDRANT_URL` | `qdrant_url` |
| `OPENAI_API_KEY` | OpenAI client |
| `XRAG_DEFAULT_EMBEDDING` | `embedding` (default `"openai:text-embedding-3-small"`) |
| `XRAG_DEFAULT_GENERATION` | `generation` (default `"openai:gpt-4.1-nano"`) |
| `XRAG_DEFAULT_RERANKER` | `reranker` (default disabled) |
| `XRAG_UPLOAD_DIR` | per-tenant upload spool (where caller-uploaded files land) |
| `XRAG_ARTIFACTS_DIR` | default `artifacts_dir` for ingest (§5.5.6). Unset ⇒ ephemeral tempdir per call. |
| `LANGSMITH_API_KEY` | tracing (if set) |

### 5.3 Configured client

```python
from xrag import Xrag, RetrievalConfig

client = Xrag(
    qdrant_url="http://qdrant:6333",
    embedding="openai:text-embedding-3-small",   # required (always — used at ingest + retrieve)
    generation="openai:gpt-4.1-nano",            # optional — omit for retrieve-only consumers
    enrichment=("auto_keywords", "auto_questions"),  # optional — () or None disables LLM enrichment at ingest
    reranker=None,                               # or "cohere:rerank-v3.5"
    parser="unstructured:fast",
    chunker="section_table",
    retrieval_defaults=RetrievalConfig(
        top_k=10, hybrid=True, rerank=False,
        bm25_candidates=50, vector_candidates=50, rrf_k=60,
        dedup_family=True,
    ),
    upload_dir="/var/lib/xrag/uploads",
    timeout_s=30.0,
    ingest_timeout_s=600.0,
)
```

**Required vs optional capability matrix:**

| Capability | Required for | Constructor arg |
|---|---|---|
| `embedding` | always (ingest + retrieve both need it) | `embedding=` |
| `parser`, `chunker` | `documents.ingest` (full pipeline) — **not** required for `documents.index_chunks` (pre-chunked path, §5.5.1) | `parser=`, `chunker=` |
| `enrichment` | `documents.ingest` (optional — costs LLM tokens at ingest time). Overridable per-call (§5.5.5). | `enrichment=` (tuple of stage names; `()` or `None` disables) |
| `reranker` | retrieve with `rerank=True` | `reranker=` |
| `generation` | `rag.ask` only | `generation=` (omit if retrieve-only) |
| `artifacts_dir` | `documents.ingest` only — where stage 1–3 JSON lands. Defaults to ephemeral tempdir (§5.5.6). | `artifacts_dir=` |

Only `qdrant_url` and `embedding` are strictly required. Everything else has sensible defaults *or* can be left off, and the corresponding sub-resource simply refuses to operate (typed error — see §9).

### 5.4 Tenant binding

`tenant_id` is *not* required on per-call methods. Resolution order:

1. If a method is called on an `XragTenant` returned by `client.for_tenant("foo")`, the bound id wins. The method signature *does not* expose `tenant_id` at all on `XragTenant`.
2. If on the bare `Xrag` client, the per-call `tenant_id=` kwarg wins.
3. If neither, the literal string `"default"` is used.

```python
# Single-tenant prototype — implicit "default" tenant
await client.documents.ingest("F1-file.docx", collection="ir_docs")

# Explicit per-call (multi-tenant from a request handler)
await client.documents.ingest("F1-file.docx", collection="ir_docs", tenant_id="dev")

# Bound tenant for a sequence of calls (request-scoped)
tenant = client.for_tenant("dev")    # XragTenant — tenant_id pre-bound
await tenant.documents.ingest("F1-file.docx", collection="ir_docs")
await tenant.retrievals.search(query="...", collection="ir_docs", top_k=10)
```

`for_tenant` is cheap (stores the id only), so creating one per request is fine. Compare to Stripe's `Stripe(api_key=...)` per-tenant client.

**Why `"default"` and not "no tenant":** xrag's retrieval enforces `tenant_id` filtering on every Qdrant query. Single-tenant collections still get filtered against `"default"`, so the multi-tenant invariant holds even when callers haven't thought about it. The cost is one extra metadata field per chunk; the win is no special-case code path.

### 5.5 Documents resource

```python
class DocumentsResource:
    async def ingest(
        self,
        source: str | Path | bytes | BinaryIO,
        *,
        collection: str,
        tenant_id: str = "default",
        external_id: str | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        # Per-call capability overrides. None ⇒ use client default; tuple ⇒ override.
        enrichment: tuple[str, ...] | None = None,    # see §5.5.5
        # Intermediate artifacts (parsed/normalized/chunked stage JSON). See §5.5.6.
        artifacts_dir: str | Path | None = None,      # None ⇒ ephemeral tempdir
        keep_artifacts: bool | None = None,           # None ⇒ default policy
        config_overrides: AppConfigOverrides | None = None,
    ) -> Document: ...

    async def index_chunks(                       # see §5.5.1
        self,
        chunks: list[Chunk] | str | Path,
        *,
        collection: str,
        tenant_id: str = "default",
        document_id: str | None = None,           # caller-supplied or auto-allocated
        external_id: str | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Document: ...

    async def export_chunks(                      # see §5.5.4
        self,
        *,
        document_id: str | None = None,           # None ⇒ export all in collection
        collection: str,
        tenant_id: str = "default",
        output: str | Path | None = None,         # None ⇒ return list[Chunk]; Path ⇒ write file, return Path
        include_embeddings: bool = False,
    ) -> list[Chunk] | Path: ...

    async def get(self, document_id: str, *, tenant_id: str = "default") -> Document: ...

    async def list_chunks(
        self, document_id: str, *,
        tenant_id: str = "default",
        cursor: str | None = None,
        limit: int = 50,
    ) -> ChunksPage: ...

    async def delete(
        self, document_id: str, *, tenant_id: str = "default",
    ) -> None: ...
```

`ingest()` runs the pipeline to completion and returns the final `Document`. Consumers that need progress UX poll `documents.get(document_id)` (status state machine: `pending → parsing → chunking → indexing → ready | failed`).

> **Streaming ingest events are backlog (§7).** The `IngestEvent` variants exist on the functional API today (`run_ingest_pipeline(req, on_event=...)`) and remain reachable there for power users.

### 5.5.1 Pre-chunked input — `documents.index_chunks`

Some consumers already have chunks — they came from another pipeline (LangChain, LlamaIndex, a custom chunker), they're migrating from a different vector store, or they're A/B-testing chunkers against the same source. These callers don't need parsing, preprocessing, or chunking; they only need **embedding + Qdrant upsert** (and optionally enrichment).

```python
from xrag import Xrag, Chunk

client = Xrag(qdrant_url="http://qdrant:6333", embedding="openai:text-embedding-3-small")

# Option A: in-memory list of Chunk
chunks = [
    Chunk(id="c1", text="...", metadata={"page": 1, "section_title": "Revenue"}),
    Chunk(id="c2", text="...", metadata={"page": 2}),
    ...
]
doc = await client.documents.index_chunks(
    chunks, collection="ir_docs", tenant_id="dev", external_id="f1-doc-v2",
)

# Option B: path to chunks.json (xrag's native format, or anything that
# Chunk.model_validate parses)
doc = await client.documents.index_chunks(
    Path("data/dev/ir_document/chunked/chunks.json"),
    collection="ir_docs", tenant_id="dev",
)
```

**What runs:** embedding + vector_store upsert + registry write. Optionally enrichment (controlled by `enrichment=` arg if you want to re-enrich migrated chunks; defaults to `()` because incoming chunks are typically pre-enriched).

**What does *not* run:** parser, preprocess, chunker. The client doesn't need `parser=` or `chunker=` configured for this path.

**Input format:** see §5.5.3. Both legacy bare-list and envelope shapes accepted; round-trips with `export_chunks` (§5.5.4).

**Validation:** every input goes through `validate_chunks_file` (§5.5.3) before any embedding or Qdrant call. Malformed chunks raise `XragChunksInvalid` whose `.detail` is a list of `ChunkValidationError(index, field, message, code)` so callers can display per-line errors. The `index_chunks` call is atomic — either all chunks land in Qdrant or none do.

**Embedding model mismatch:** if the supplied chunks were embedded with a different model (e.g. `metadata.__embedding__` exported from another pipeline), xrag **re-embeds** every chunk using the client's configured `embedding=`. Pre-existing embedding vectors in `metadata.__embedding__` are ignored on input — this guarantees a single embedding-model invariant per Qdrant collection. If you want to pin a different embedding model for one call, drop into `config_overrides=`.

### 5.5.3 Chunks JSON schema + standalone validator

xrag's chunks file has a versioned shape. Both forms are accepted on input; `export_chunks` always emits the envelope form.

**Envelope form (preferred — forward-compatible):**
```json
{
  "schema_version": "1",
  "generated_by": "xrag@0.2.0",
  "embedding_model": null,
  "chunks": [
    {
      "id": "c_01HXY...",
      "text": "Revenue for FY-23 was $12.4M, up 8% YoY.",
      "metadata": {
        "section_title": "Financial Highlights",
        "page_start": 4,
        "page_end": 4,
        "doc_id": "f1-doc",
        "chunk_type": "section"
      },
      "parent_id": null
    }
  ]
}
```

**Legacy bare-list form (kept for backward compat with existing `chunks.json` files):**
```json
[
  {"id": "c1", "text": "...", "metadata": {...}},
  {"id": "c2", "text": "..."}
]
```

**`Chunk` field reference:**

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | `str` | yes | Unique within the file. Validation: non-empty, ≤128 chars. |
| `text` | `str` | yes | Validation: non-empty, ≤32 KiB. |
| `metadata` | `dict[str, Any]` | no | Free-form. xrag auto-injects `tenant_id` and `document_id` if absent. Reserved keys: `tenant_id`, `document_id`, `chunk_id`. |
| `parent_id` | `str \| null` | no | For parent/child chunking. Must reference another `id` in the same file or be `null`. |
| `chunk_type` | `str` | no | Free-form (`section`, `table`, `paragraph`, ...). xrag's retrieval can filter on this. |

**Standalone validator:**

```python
from xrag import validate_chunks_file, validate_chunks

# Path-based (use case: pre-flight check before ingest, CI lints, custom-chunker tests)
report = validate_chunks_file(Path("my_chunks.json"))
if not report.ok:
    for err in report.errors:
        print(f"chunk[{err.index}].{err.field}: {err.message}  ({err.code})")
    raise SystemExit(1)

# In-memory (use case: validate before passing to index_chunks)
report = validate_chunks(my_chunks_list)
report.ok           # bool
report.errors       # list[ChunkValidationError]
report.warnings     # list[ChunkValidationError]  (e.g. legacy bare-list shape)
report.chunk_count  # int
```

`ValidationReport` is a pydantic model; `ok=True` iff `errors` is empty. Warnings (e.g. "using legacy bare-list shape — recommended to migrate to envelope form") don't fail validation.

**Error codes** (`ChunkValidationError.code`):

| Code | Meaning |
|---|---|
| `chunks_invalid_root` | Root JSON is neither a list nor a dict with `chunks` key |
| `chunks_schema_version` | `schema_version` present but unsupported |
| `chunk_field_missing` | Required field (`id`, `text`) absent on a chunk |
| `chunk_field_type` | Field present but wrong type |
| `chunk_id_duplicate` | Two chunks share the same `id` |
| `chunk_id_too_long` | `id` exceeds 128 chars |
| `chunk_text_empty` | `text` is empty or whitespace-only |
| `chunk_text_too_long` | `text` exceeds 32 KiB |
| `chunk_parent_id_unknown` | `parent_id` references an `id` not present in this file |
| `chunk_metadata_reserved_key` | `metadata` contains a reserved key with the wrong value type |

The same validator runs implicitly inside `documents.index_chunks` — pre-flight calling it is purely an option for callers who want clearer errors without round-tripping through xrag's exception hierarchy.

**Helpers:**

```python
from xrag import chunks_json_schema, Chunk

# JSON Schema (draft-2020-12) — for use with external validators (ajv, yajsv, IDE tooling)
schema = chunks_json_schema()

# Equivalent: pydantic's own
schema = Chunk.model_json_schema()
```

### 5.5.4 Exporting chunks — `documents.export_chunks`

The symmetric pair of `index_chunks`. Use cases:
- audit a corpus before retrieval debugging
- migrate to a different vector store
- snapshot for reproducible eval runs
- hand off to downstream tools (LangSmith, custom analytics)

```python
# Export one document, in-memory
chunks = await client.documents.export_chunks(
    document_id="doc_01HXY...", collection="ir_docs", tenant_id="dev",
)

# Export entire collection to a file (envelope form)
out_path = await client.documents.export_chunks(
    collection="ir_docs", tenant_id="dev",
    output=Path("snapshots/ir_docs_20260427.json"),
)

# Round-trip — what export writes, index_chunks reads
await client.documents.index_chunks(out_path, collection="ir_docs_v2", tenant_id="dev")
```

**Behavior:**

| `output` | Returns |
|---|---|
| `None` (omitted) | `list[Chunk]` in-memory |
| `Path("...")` or `str` | the same Path; file written atomically (write-then-rename) in envelope form |

**Embeddings:** off by default. Pass `include_embeddings=True` to embed each chunk's vector under `metadata.__embedding__: list[float]`. Disabled by default because embedding vectors are large (typically 1536 floats × thousands of chunks) and most consumers don't want them.

**Scoping:** if `document_id=` is given, exports just that doc's chunks. If only `collection=`, exports every chunk in the (tenant_id, collection) pair. Iteration is cursor-paginated under the hood so large collections don't load fully into memory before write.

**Validation:** the file produced is guaranteed to pass `validate_chunks_file` — round-trip safety is part of the contract.

### 5.5.6 Intermediate artifacts (ingest stages)

`documents.ingest` runs four stages: `parser → preprocess → chunk → index`. Stages 1–3 produce JSON files (`parsed/unstructured_elements.json`, `normalized/elements.json`, `chunked/chunks.json`). Stage 4 upserts to Qdrant — the chunk data lands in the vector store.

The question: what happens to the stage 1–3 JSON after stage 4 is done?

**Survey of comparable libs:**

| Library | Default | Opt-in persistence |
|---|---|---|
| **LlamaIndex `IngestionPipeline`** | In-memory streaming through transformations; **no on-disk intermediates by default**. | `pipeline.persist(path)` to save state; `IngestionCache` (local-JSON or Redis) for cross-run dedup. |
| **LangChain text-splitters + vector stores** | Pure functional; in-memory. | None native — debug by capturing intermediate outputs in user code. |
| **Haystack 2 `Pipeline`** | In-memory through components. | `Pipeline.dump` for the pipeline definition (not intermediate data). |
| **Unstructured `partition()`** | Returns elements in-memory. | n/a |
| **xrag (today, functional API)** | Persistent on-disk under required `output_dir`. | Persistence is the default — required for resume-from-stage. |
| **xrag (proposed, high-level client)** | **Ephemeral tempdir, auto-cleanup on success.** Power-user persistence opt-in. | `artifacts_dir=Path(...)` per-call or constructor. |

xrag's existing on-disk-by-default design serves the experimentation workflow (eval reproduction, audit, resume). For the high-level client used by production services like llm-agent, ephemeral is the right default.

**Behavior matrix:**

| `artifacts_dir` | `keep_artifacts` | What happens |
|---|---|---|
| `None` (default) | `None` (default) | tempdir created via `tempfile.mkdtemp(prefix="xrag_ingest_")`. **Deleted on success, kept on failure** (so users can debug). |
| `None` | `True` | tempdir created; **never auto-deleted**. Useful when wiring up a debug session. |
| `None` | `False` | tempdir created; deleted on success **and** failure. Useful in tight-disk environments. |
| `Path(...)` | `None` (default) | use the path; **never auto-deleted** — user owns it. xrag will not even glob-clean it on success. |
| `Path(...)` | `True` | same as above (kept). |
| `Path(...)` | `False` | use the path; deleted on success only. Caller opted in to xrag managing cleanup. |

The constructor `Xrag(artifacts_dir=...)` sets the per-call default; per-call argument wins. `XRAG_ARTIFACTS_DIR` env var feeds the constructor only via `Xrag.from_env()`.

**Path semantics inside `artifacts_dir`:**
```
{artifacts_dir}/
  parsed/unstructured_elements.json
  normalized/elements.json
  chunked/chunks.json
```
Same layout as the functional API's `IngestRequest.output_dir`, so artifacts kept from a high-level call can be passed straight back to `run_ingest_pipeline(req, output_dir=...)` to skip stages on a re-run.

**Why `tempfile.mkdtemp`, not a hardcoded `/tmp`:** `tempfile.gettempdir()` respects `$TMPDIR`/`$TEMP`/`$TMP` and falls back appropriately per platform (Linux `/tmp`, macOS `/var/folders/...`, Windows `%TEMP%`). `mkdtemp` creates a unique 0700 dir and avoids race conditions with other processes. Hardcoding `/tmp` breaks on:
- containers with read-only `/tmp`
- macOS desktop dev (where `/tmp` is symlinked but `$TMPDIR` is preferred)
- Windows
- platforms where `/tmp` is `noexec` or full

**Failure cleanup details:**
- On `XragError`: artifacts kept by default (regardless of mode), so users can inspect partial output. Honor `keep_artifacts=False` to force delete even on failure.
- On `KeyboardInterrupt` / process kill: cleanup is best-effort. tempdir survives — `tempfile`'s atexit handler may run, may not. Document: clean up `xrag_ingest_*` dirs in your tempdir periodically if running interactive ingest sessions.
- On disk-full mid-write: typed `XragArtifactsError(code="artifacts_disk_full")`.
- On unwritable `artifacts_dir`: typed `XragArtifactsError(code="artifacts_dir_unwritable")` raised before parser stage starts.

**Concurrent-ingest collision detection (lockfile):**

User-supplied `artifacts_dir` paths can be reused across calls — that's the whole point of the persistent mode. But two **simultaneous** ingests writing the same `artifacts_dir` would clobber each other (parser stage 2 overwriting parser stage 1's `parsed/unstructured_elements.json` mid-flight). xrag detects this via a lockfile.

- **Path:** `{artifacts_dir}/.xrag_ingest.lock`
- **Content (JSON):**
  ```json
  {
    "pid": 12345,
    "hostname": "ingest-worker-3",
    "started_at": "2026-04-27T08:14:22.481Z",
    "document_id": "doc_01HXY...",
    "source_name": "F1-file.docx",
    "xrag_version": "0.2.0"
  }
  ```
- **Lifecycle:**
  - Created atomically (`O_CREAT | O_EXCL`) right after `artifacts_dir` is validated, **before** the parser stage runs.
  - Removed when `documents.ingest` returns — on success **and** on failure. The lockfile represents an *in-progress* run, not the artifacts themselves; even with `keep_artifacts=True`, the lockfile is removed.
- **Collision behavior:** if `O_CREAT | O_EXCL` fails because the file already exists, raise `XragArtifactsError(code="artifacts_path_collision")` immediately, with `.detail` containing the holder JSON so callers can identify the offending PID / hostname / start time.
- **Stale lock recovery:** v0.2 does **not** auto-recover stale locks. If a previous run crashed without removing the lockfile, the user gets `artifacts_path_collision` and must manually delete the file. Stale-lock detection (probe the recorded PID, hostname-match, age threshold) is a v0.3 enhancement — see backlog.
- **Ephemeral mode:** when `artifacts_dir=None`, every call gets a unique tempdir from `tempfile.mkdtemp` — collision is impossible by construction. The lockfile is still written for consistency, and trivially cleaned up.

**Examples:**

```python
# Production default — ephemeral, auto-cleanup
await client.documents.ingest("doc.pdf", collection="ir_docs", tenant_id="dev")

# Debug a misbehaving doc — keep tempdir even on success
doc = await client.documents.ingest(
    "weird.pdf", collection="ir_docs", tenant_id="dev",
    keep_artifacts=True,
)
# `doc.metadata.artifacts_dir` populated when artifacts kept — caller can ls / open files

# Persistent eval workflow — pin a known dir, never delete
await client.documents.ingest(
    "f1.docx", collection="ir_docs", tenant_id="dev",
    artifacts_dir=Path("data/dev/ir_document"),
)

# Tight-disk environment — force cleanup even on failure
await client.documents.ingest(
    "doc.pdf", collection="ir_docs", tenant_id="dev",
    keep_artifacts=False,
)
```

**`Document.metadata.artifacts_dir`** is populated whenever artifacts were kept (either user-supplied path or `keep_artifacts=True`). Field is `None` when the dir was ephemeral and cleaned up. Lets callers locate artifacts without remembering whether they passed a path.

### 5.5.5 Per-call enrichment override

Enrichment is configured on the client (`Xrag(enrichment=("auto_keywords", "auto_questions"))`) but each `ingest()` call can **override** it. Use cases:

- Skip enrichment on a bulk re-ingest to save LLM cost.
- Enable a richer enrichment set on an important document.
- Run only one enrichment stage (e.g. `auto_keywords` for searchable PDFs, full pipeline for prose documents).

```python
client = Xrag(
    qdrant_url="...",
    embedding="openai:text-embedding-3-small",
    enrichment=("auto_keywords", "auto_questions"),       # client default
)

# Use the client default (both stages run)
await client.documents.ingest("doc1.docx", collection="ir_docs", tenant_id="dev")

# Disable enrichment for this one call (saves LLM cost on bulk re-ingest)
await client.documents.ingest(
    "doc2.docx", collection="ir_docs", tenant_id="dev",
    enrichment=(),
)

# Run only auto_keywords for this call
await client.documents.ingest(
    "doc3.docx", collection="ir_docs", tenant_id="dev",
    enrichment=("auto_keywords",),
)

# explicit None → fall back to client default (same as omitting)
await client.documents.ingest(
    "doc4.docx", collection="ir_docs", tenant_id="dev",
    enrichment=None,
)
```

**Three-way semantics:**

| Per-call value | Effect |
|---|---|
| `None` (or omitted) | use client's `enrichment=` default |
| `()` | disable enrichment for this call |
| `(stage1, stage2, ...)` | run exactly these stages, ignoring the client default |

**Validation:** unknown stage names raise `XragValidationError` synchronously (not at the LLM call) with the list of valid stages.

**Why not stage *options* (model name, topn) per call?** Out of scope at this layer. If you need different `auto_keywords.topn` per call, drop into `config_overrides=AppConfigOverrides(enrichment=...)`. The per-call `enrichment=` arg is intentionally restricted to **which stages run**, not how they're tuned — keeps the common case ergonomic.

The same pattern is *not* applied to `parser=` or `chunker=` per-call. Switching parser/chunker mid-collection produces inconsistent retrieval; do it at the client (collection) level. If you really need it, use `config_overrides=`.

### 5.6 Retrievals resource

```python
class RetrievalsResource:
    async def search(
        self,
        *,
        query: str,
        collection: str,
        tenant_id: str = "default",
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
        rerank: bool | None = None,              # None ⇒ default OFF (mvp3 finding — see below)
        hybrid: bool | None = None,
        config_overrides: RetrievalConfig | None = None,
    ) -> RetrievalResult: ...
```

> **Reranker default is OFF**, even when the client was constructed with `reranker="cohere:rerank-v3.5"`. mvp3 evaluation found rerank adds 6.6× retrieval p95 latency for ~0 quality gain on PJ-doc (`docs/BENCHMARK.md`, row 02). Configure the reranker at the client level so it's *available*, then opt-in per call: `rerank=True`. To force on for an entire collection's queries, set `retrieval_defaults=RetrievalConfig(rerank=True)` at construction.

Result:
```python
class ScoredChunk(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    score_type: Literal["vector", "bm25", "hybrid", "rerank"]
    metadata: dict[str, Any] = Field(default_factory=dict)

class RetrievalResult(BaseModel):
    chunks: list[ScoredChunk]
    took_ms: int
    request_id: str
```

### 5.7 RAG resource (optional — only when `generation=` is configured)

```python
class RagResource:
    async def ask(
        self,
        *,
        query: str,
        collection: str,
        tenant_id: str = "default",
        top_k: int = 10,
        filter: dict[str, Any] | None = None,
        rerank: bool | None = None,                  # None ⇒ default OFF (see §5.6)
        config_overrides: AppConfigOverrides | None = None,
    ) -> RagResult: ...
```

`RagResult`:
```python
class RagResult(BaseModel):
    answer: str
    chunks: list[ScoredChunk]
    model: str
    usage: TokenUsage | None = None
    took_ms: int
    request_id: str

    def __str__(self) -> str:        # for `print(result)`
        return self.answer
```

**Precondition:** `client.rag.ask(...)` requires `generation=` to be configured at construction time. If not, the call raises `XragGenerationNotConfigured` synchronously — no silent no-op, no implicit fallback. Retrieve-only consumers should use `client.retrievals.search` and run their own generator over the returned chunks.

> **Token streaming is backlog (§7).** Consumers that need it today can call `client.rag.ask` and stream the `answer` field client-side, or drop into the functional API.

### 5.8 Retrieve-only mode

The most common consumer pattern outside llm-agent: caller has its own LLM stack (LangChain, OpenAI SDK, Anthropic SDK, Pydantic AI) and only wants xrag for the *retrieval* part — chunking, embedding, hybrid search, optional reranking. xrag fully supports this without ceremony.

**Construct without generation:**
```python
from xrag import Xrag

client = Xrag(
    qdrant_url="http://qdrant:6333",
    embedding="openai:text-embedding-3-small",
    # generation= omitted → client.rag.ask raises XragGenerationNotConfigured
    # enrichment=() to also skip LLM-based enrichment at ingest time (saves cost)
)
```

**Use `documents.*` + `retrievals.*` only:**
```python
# ingest as usual
await client.documents.ingest(
    "F1-file.docx", collection="ir_docs", tenant_id="dev",
)

# retrieve, then generate with whatever you want
result = await client.retrievals.search(
    query="What's the FY-23 revenue?",
    collection="ir_docs", tenant_id="dev",
    top_k=10, rerank=False,
)

# hand off to your own LLM
context = "\n\n".join(c.text for c in result.chunks)
prompt = f"Context:\n{context}\n\nQuestion: What's the FY-23 revenue?\nAnswer:"

answer = await my_own_llm.complete(prompt)        # OpenAI SDK, Anthropic, LangChain, …
```

**Why xrag still earns its keep in retrieve-only mode:**
- section-table-aware chunking (the mvp3 win — `recall@10=0.987`, `MRR@10=0.753`)
- hybrid retrieval (BM25 + vector with RRF) and dedup_family
- multi-tenant + multi-collection isolation
- artifact-store + registry, no raw Qdrant operations needed by the caller
- optional Cohere reranking when needed

What the caller controls themselves: prompt, model choice, temperature, structured output, tool-calling, multi-turn memory, post-processing, citation formatting. xrag has no opinion on any of these — they're the consumer's domain.

### 5.9 Sync mirror

> Renumbered from §5.8 in the prior draft.

```python
from xrag import XragSync

client = XragSync.from_env()
doc = client.documents.ingest("F1-file.docx", collection="ir_docs", tenant_id="dev")
print(client.rag.ask(query="...", collection="ir_docs", tenant_id="dev").answer)
```

`XragSync` mirrors `Xrag` exactly but every method is sync. Internally uses `asyncio.run` on a per-call basis (or a private event loop in a thread, TBD — see open questions). Same retrieve-only pattern from §5.8 applies — `XragSync(generation=None)` is fully supported.

### 5.10 Functional API

> Renamed from `run_ingest_pipeline` / `run_rag_query` to `run_ingest` / `run_rag` in v0.1.0 — drops the redundant suffixes and matches the convention in OpenAI Agents SDK / Pydantic AI (`run`).

```python
from xrag import run_ingest, run_rag, IngestRequest, AppConfig

req = IngestRequest(config=app_config, output_dir=Path("./data"))
result = run_ingest(req)

result = run_rag("What's the revenue?", app_config)
```

Use when you need full control of `AppConfig` (e.g. testing, custom pipelines, batch jobs, resume-from-stage). The `Xrag` client wraps these.

**`Xrag.from_app_config(cfg)` constructor:** for callers who already have an `AppConfig` (e.g. loaded from YAML for an eval run) and want the high-level surface anyway:

```python
from xrag import Xrag, load_config_yaml

cfg = load_config_yaml("configs/rag-ir-mvp3-all-docs.yml")
client = Xrag.from_app_config(cfg)            # mirrors every Xrag(...) field from cfg
await client.rag.ask(query="...", collection="ir_docs")
```

The resulting client uses `cfg.embedding`, `cfg.generation`, `cfg.retrieval`, etc. as its defaults. Per-call kwargs still override.


---

## 6. Type signatures — public exports

```python
# xrag/__init__.py — every symbol here is SemVer-bound

# High-level client
from xrag.client import Xrag, XragSync, XragTenant, XragSyncTenant

# Resources (typically accessed via client.documents etc., but importable for typing)
from xrag.client.resources import DocumentsResource, RetrievalsResource, RagResource

# Models — config
from xrag.config.models import (
    AppConfig, AppConfigOverrides,
    ProviderConfig, RetrievalConfig,
    SourceConfig, IngestStage,
)

# Models — request/response
from xrag.models.documents import Document, DocumentStatus, ChunksPage, Chunk
from xrag.models.chunks import (
    ValidationReport, ChunkValidationError,
    validate_chunks, validate_chunks_file, chunks_json_schema,
)
from xrag.models.retrieval import RetrievalRequest, RetrievalResult, ScoredChunk
from xrag.models.rag import RagRequest, RagResult, TokenUsage
from xrag.models.ingest import (
    IngestRequest, IngestResult,
    # Event variants below are exported for the functional API (`run_ingest_pipeline(req, on_event=...)`).
    # They are not used by the high-level Xrag client until streaming ships in backlog.
    IngestEvent,
    StageStarted, StageCompleted, SourceStarted,
    SourceCompleted, SourceFailed, SourceError, ProgressTick,
)

# Functional API
from xrag.pipelines.ingest import run_ingest
from xrag.pipelines.rag_query import run_rag

# Errors
from xrag.errors import (
    XragError,
    XragValidationError,
    XragDocumentNotFound,
    XragCollectionNotFound,
    XragCollectionDimMismatch,
    XragDocumentConflict,
    XragGenerationNotConfigured,
    XragChunksInvalid,
    XragArtifactsError,
    XragTransientError,
)

# Loaders (optional, for users who want to keep YAML configs)
from xrag.config.loader import load_config_dict, load_config_yaml

__version__ = "0.1.0"

__all__ = [
    "Xrag", "XragSync", "XragTenant", "XragSyncTenant",
    "DocumentsResource", "RetrievalsResource", "RagResource",
    "AppConfig", "AppConfigOverrides", "ProviderConfig", "RetrievalConfig",
    "SourceConfig", "IngestStage",
    "Document", "DocumentStatus", "ChunksPage", "Chunk",
    "ValidationReport", "ChunkValidationError",
    "validate_chunks", "validate_chunks_file", "chunks_json_schema",
    "RetrievalRequest", "RetrievalResult", "ScoredChunk",
    "RagRequest", "RagResult", "TokenUsage",
    "IngestRequest", "IngestResult", "IngestEvent",
    "StageStarted", "StageCompleted",
    "SourceStarted", "SourceCompleted", "SourceFailed", "SourceError", "ProgressTick",
    "run_ingest", "run_rag",
    "XragError",
    "XragValidationError", "XragDocumentNotFound", "XragCollectionNotFound",
    "XragCollectionDimMismatch", "XragDocumentConflict",
    "XragGenerationNotConfigured", "XragChunksInvalid",
    "XragArtifactsError", "XragTransientError",
    "load_config_dict", "load_config_yaml",
    "__version__",
]
```

Anything outside this list is internal — `xrag.core.parser.unstructured.UnstructuredParser`, etc., are accessible but **not** SemVer-bound. Document this prominently in the README.

---

## 7. Streaming — backlog

Streaming is **not in v0.1–v0.3**. Two shapes are pre-designed and parked here so we don't relitigate when they're picked up.

| Surface | Shape | When/why |
|---|---|---|
| `documents.ingest_stream` | async iterator of `IngestEvent` (`StageStarted`, `StageCompleted`, `ProgressTick`, `SourceCompleted`, `SourceFailed`) | When consumers need progress UX richer than the `pending → parsing → chunking → indexing → ready` polling state machine. |
| `rag.ask_stream` | async context manager — `async with stream as s: async for token in s.text_stream(): ...; final = await s.result()` | When token-by-token UI display matters (chat-style frontends). |

Until streaming ships:

- **Ingest progress** — consumers poll `documents.get(document_id)` for the coarse-grained status state machine. The functional API's `run_ingest_pipeline(req, on_event=...)` callback is available for in-process consumers that need finer-grained events without async iteration.
- **RAG token streaming** — call `rag.ask` and return the full `answer` string in one shot. Adequate for non-chat surfaces.

Picking up the backlog: target a v0.5 release (post-v0.3 sync, post-v0.4 overrides). Surfaces are designed so adding them is purely additive — no breaking change to v0.2–v0.4 callers.

---

## 8. Configuration hierarchy

Resolution order (lowest precedence → highest):

1. **xrag built-in defaults** (`top_k=10`, hybrid retrieval, no rerank, etc.)
2. **Environment variables** (`XRAG_*`, `OPENAI_API_KEY`, etc.) — only consulted by `Xrag.from_env()`
3. **Constructor args** to `Xrag(...)` / `XragSync(...)`
4. **Per-call args** on resource methods (`top_k=`, `rerank=`, etc.)
5. **`config_overrides=`** on resource methods (raw `AppConfigOverrides` for full control)

Every layer is optional. The 5-liner uses #1+#2 only.

---

## 9. Error model

All public methods raise from a small typed hierarchy. Mirrors the wire API codes in `api/apis_design.md` so consumers can map directly.

```python
class XragError(Exception):
    code: str           # matches wire API error.code
    request_id: str | None

class XragValidationError(XragError):     # wire: 4xx validation_error
    pass

class XragDocumentNotFound(XragError):    # wire: 404 document_not_found
    pass

class XragCollectionNotFound(XragError):  # wire: 404 collection_not_found
    pass

class XragCollectionDimMismatch(XragError):  # wire: 409 collection_dim_mismatch
    pass

class XragDocumentConflict(XragError):    # wire: 409 external_id_conflict
    pass

class XragGenerationNotConfigured(XragError):
    """Raised by `client.rag.ask` when the client was built without `generation=`.

    Hint: either pass `generation="openai:gpt-4.1-nano"` (or equivalent) at
    construction, or use `client.retrievals.search` and run your own LLM
    over the returned chunks (see §5.8).
    """

class XragChunksInvalid(XragError):       # wire: 422 chunks_invalid
    """Raised by `client.documents.index_chunks` when the supplied chunks
    fail validation (see §5.5.3).

    Attributes
    ----------
    detail : list[ChunkValidationError]
        One entry per offending chunk: `(index, field, message, code)`.
        `field` is `None` when the error is at the file/root level
        (e.g. malformed JSON, unknown schema_version).
    """
    detail: list[ChunkValidationError]

class XragArtifactsError(XragError):
    """Raised when ingest cannot write its intermediate artifacts (§5.5.6).

    Codes:
      artifacts_dir_unwritable — supplied `artifacts_dir` is not writable
      artifacts_disk_full      — write failed mid-ingest
      artifacts_path_collision — another ingest is already running against
                                  this `artifacts_dir` (lockfile present);
                                  `.detail` includes the holder's pid,
                                  hostname, started_at, and document_id.
    """

class XragTransientError(XragError):      # wire: 5xx + retried out
    pass
```

---

## 10. Migration from the existing functional API

No deprecation. Both APIs are public and supported.

**Before (today's xrag):**
```python
from src.config.loader import load_config_yaml
from src.config.models import AppConfig
from src.pipelines.ingest import run_ingest_pipeline
from src.pipelines.rag_query import run_rag_query
from src.models.ingest import IngestRequest

cfg = load_config_yaml("configs/rag-ir-mvp3-all-docs.yml")
ingest_result = run_ingest_pipeline(IngestRequest(config=cfg, output_dir=Path("./data")))
query_result = run_rag_query("What's the revenue?", cfg)
```

**After (high-level, full RAG):**
```python
from xrag import Xrag

client = Xrag.from_env()
await client.documents.ingest("F1-file.docx", collection="ir_docs")
result = await client.rag.ask(query="What's the revenue?", collection="ir_docs")
```

**After (retrieve-only, bring your own LLM):**
```python
from xrag import Xrag

client = Xrag(qdrant_url="http://qdrant:6333", embedding="openai:text-embedding-3-small")
await client.documents.ingest("F1-file.docx", collection="ir_docs")
search = await client.retrievals.search(
    query="What's the revenue?", collection="ir_docs", top_k=10,
)
# hand search.chunks off to your own LLM stack
```

**After (already have chunks, just index them):**
```python
from xrag import Xrag, validate_chunks_file

# Pre-flight (optional but recommended for hand-rolled chunks)
report = validate_chunks_file(Path("my_chunks.json"))
if not report.ok:
    for err in report.errors:
        print(f"chunk[{err.index}].{err.field}: {err.message}")
    raise SystemExit(1)

client = Xrag(qdrant_url="http://qdrant:6333", embedding="openai:text-embedding-3-small")
await client.documents.index_chunks(
    Path("my_chunks.json"), collection="ir_docs",
    external_id="from-other-pipeline-v1",
)
# parser=/chunker= not required — those stages are skipped
```

**After (export chunks for migration / snapshot / audit):**
```python
out = await client.documents.export_chunks(
    collection="ir_docs",
    output=Path("snapshots/ir_docs_20260427.json"),
)
# `out` is the same path; round-trips through index_chunks unchanged
```

**Or if you still want the YAML path:**
```python
from xrag import Xrag, load_config_yaml

cfg = load_config_yaml("configs/rag-ir-mvp3-all-docs.yml")
client = Xrag.from_app_config(cfg)            # see §5.10
await client.rag.ask(query="What's the revenue?", collection="ir_docs")
```

---

## 11. Phased delivery

The high-level client is **not** a Phase-0 deliverable. Phase 0 (the library shaping in `llm-agent-integration.md` §3) only ships the functional API + clean `__init__.py` exports. The `Xrag` class is Phase 1 of the API work, post-v0.1.0.

| Version | Surface |
|---|---|
| **v0.1.0** | Functional API (`run_ingest_pipeline`, `run_rag_query`), Pydantic models, configs, loaders. Already exists; just renamed and exported cleanly. |
| **v0.2.0** | `Xrag` async client + `DocumentsResource` + `RetrievalsResource` + `RagResource`. Tenant binding via `for_tenant`. Error hierarchy. |
| **v0.3.0** | `XragSync` mirror. |
| **v0.4.0** | Per-call `config_overrides`, batch ingest, persistent ingest registry contract. |
| **v0.5.0+ (backlog)** | Streaming surfaces — `documents.ingest_stream`, `rag.ask_stream`. Pre-designed in §7; deferred until a consumer actually needs them. |

llm-agent's `app/core/rag/service.py` (per integration plan §4.3) calls the **functional API** in v0.1.0 — sufficient for the wire surface. Migrating it to call `Xrag` directly is a Phase-2 consumer-side simplification (smaller `service.py`).

llm-agent's wire endpoints (`POST /api/v1/rag/documents`, `POST /api/v1/rag/ask`, etc.) are non-streaming in v0.1–v0.4. If/when llm-agent needs SSE token streaming or richer ingest progress, the corresponding xrag streaming surfaces unlock the wire feature additively.

---

## 12. Resolved decisions

- **Q10 — Resume-from-stage in the high-level client (resolved 2026-04-27):** **Defer to v0.3+.** v0.2 callers needing resume drop into `run_ingest(req, output_dir=Path(...), pipeline_stages=[...])` directly. The functional API already supports stage skipping; `Xrag.documents.ingest` does not expose `resume=True` in v0.2.
- **Q11 — `artifacts_dir` collision detection (resolved 2026-04-27):** **Lockfile.** Implementation contract: `{artifacts_dir}/.xrag_ingest.lock`, atomic `O_CREAT | O_EXCL`, JSON body with `pid`/`hostname`/`started_at`/`document_id`/`source_name`/`xrag_version`. Removed on both success and failure (regardless of `keep_artifacts`). Collision raises `XragArtifactsError(code="artifacts_path_collision")` synchronously before parser stage. Stale-lock auto-recovery is **not** in v0.2 — manual cleanup; revisit in v0.3.
- **Tenant default (resolved 2026-04-27):** **`tenant_id: str = "default"`** on every per-call method (and stored on `XragTenant` from `for_tenant()`). Single-tenant prototypes get the 5-liner without thinking about tenancy; multi-tenant servers pass it explicitly. xrag's retrieval still filters on `tenant_id` even when it's the literal `"default"` — no special-case path.
- **Provider-string registry (resolved 2026-04-27):** **Closed set in v0.2.** Recognized prefixes: `openai:` (embedding, generation), `cohere:` (reranker), `langsmith:` (tracing). Unknown prefixes raise `XragValidationError("unknown_provider")` at construction time. User-extensible registry deferred — revisit when third-party demand surfaces.
- **Reranker default (resolved 2026-04-27):** **`rerank=None` per-call ⇒ OFF**, even when the client was constructed with a reranker. mvp3 eval evidence: rerank costs 6.6× retrieval p95 for ~0 quality gain (`docs/BENCHMARK.md` row 02). Documented prominently in §5.6. Override at construction via `retrieval_defaults=RetrievalConfig(rerank=True)`.
- **Functional API names (resolved 2026-04-27):** **Renamed `run_ingest_pipeline` → `run_ingest` and `run_rag_query` → `run_rag`.** Drops the redundant suffixes; matches OpenAI Agents SDK / Pydantic AI convention. v0.1.0 ships the new names; no aliases for the old ones (since v0.1.0 is the first xrag release — internal names changing is in scope).
- **`Xrag.from_app_config(cfg)` (resolved 2026-04-27):** **Keep** as a documented constructor (§5.10). For callers who already build `AppConfig` from YAML and want the high-level surface anyway.
- **License (resolved 2026-04-27):** **MIT.** Standard SPDX `MIT` in `pyproject.toml`. `LICENSE` file at repo root with the full text.
- **Repo name (resolved 2026-04-27):** **Rename `henryle97/fin-rag` → `henryle97/xrag`** before tagging v0.1.0. Set up GitHub redirect from old name (automatic for GitHub) so existing checkouts still pull.
- **Token plumbing (resolved 2026-04-27):** **Reuse `${CASTALK_GITHUB_TOKEN}`.** It has read access to `henryle97/xrag`. No new secret needed in llm-agent's CI.

## 13. Open questions

1. **`XragSync` implementation** — `asyncio.run` per call, or a private background event loop in a thread? `asyncio.run` per call is simpler and avoids global state but pays loop-creation overhead per call. If most sync users do one call per process (CLI), per-call is fine. *(only matters at v0.3 — no Phase 0 impact)*
2. **Document handle vs id** — does `client.documents.get(document_id)` return a `Document` (data) or a `DocumentHandle` with methods (`.list_chunks()`, `.delete()`)? Lean: `Document` (data); chained methods feel clever but break refresh semantics.
3. **`AppConfigOverrides` shape** — same as `AppConfig` but every field optional? Or a smaller set of "tunable" fields? Lean: subset (`retrieval`, `generation`, `embedding`, `parser`) — full overrides confuse the hierarchy. *(only matters at v0.4 — no Phase 0 impact)*
4. **Pre-chunked input format** — should `index_chunks` accept LangChain `Document` / LlamaIndex `Node` shapes natively, or only xrag's `Chunk`? Lean: only `Chunk` in v0.2; provide adapter helpers (`xrag.adapters.from_langchain_documents`, etc.) in v0.3 if demand materialises.
5. **Per-call enrichment options** — currently per-call `enrichment=` only chooses *which* stages run; tuning (e.g. `auto_keywords.topn`) requires `config_overrides`. Promote tuning to a first-class per-call arg if/when this becomes painful.
6. **Schema-version policy** — v0.2 ships `schema_version: "1"`. Future-proofing: do we drop the legacy bare-list form in xrag v1.0, or keep it indefinitely? Lean: keep with a `DeprecationWarning` for one major; remove in xrag v2.0.
7. **Export embedding format** — when `include_embeddings=True`, vectors live under `metadata.__embedding__`. Should there be a dedicated `embedding: list[float] | None` field on `Chunk` instead? Lean: dedicated field in a future schema_version 2 if real demand emerges; metadata pollution is the cheapest path for v0.2.

---

## 14. What this doc does **not** cover

- Wire API contract — owned by [`api/apis_design.md`](api/apis_design.md). The Python surface mirrors it but is not bound to it (e.g. `client.documents.ingest` is async; the wire endpoint is HTTP).
- Internal module layout — see [`llm-agent-integration.md` §3.5](llm-agent-integration.md).
- LangSmith / Langfuse tracing surface — exposed via constructor arg only; no public hooks API in v0.2.
- Authentication on the library surface — none. The library trusts its caller; auth is the wire API's concern.

---

**Next action:** confirm §5 layered surface and the v0.1 → v0.4 phasing in §11. Then I'll draft `xrag/client.py` against this spec for v0.2.0 (after Phase 0 lands).
