# Ingest Module — End-to-End Ingestion as a Backend-Embeddable Service

## Summary

Today the ingestion path is four CLI commands stitched together by hand:
`parser` → `parser preprocess` → `chunk prepare` → `indexing`. Users (or
scripts) pass `--input` between them. There is no single entry point a
backend service can call as a Python module.

This plan adds **one unified ingestion entry point** that takes a config,
runs all four stages, and returns a structured result — usable from both
the CLI and from a backend handler (FastAPI / Celery / RQ) without
subprocess execution or stdout parsing.

The four existing per-stage pipelines stay as they are. The new module is
a thin orchestrator over them, plus a small refactor to remove
CLI-specific coupling that today blocks library use.

Scope is intentionally narrow: **v1 = pure-function `run_ingest_pipeline`
that the CLI and a backend can both call.** Re-ingest semantics, S3
artifact store, in-memory `BinaryIO` sources, cancellation, and async
embedding are all explicit non-goals — listed in [Future
work](#future-work).

## Goal

After this plan:

- A backend can `from xrag.pipelines.ingest import run_ingest_pipeline`,
  build an `AppConfig` from a request body (no YAML file required), call
  the function, and get back a typed `IngestResult` with `run_id`,
  per-stage results, and the `collection_name` the retrieve+generate
  phase will later use.
- The CLI gets a new `rag-cli ingest --config <yaml>` command that runs
  parser → preprocess → chunk → index in one shot, sharing one run
  directory.
- Progress is delivered via a pluggable `on_event` callback. The CLI
  installs a `rich.Progress` adapter; a backend installs whatever it
  needs (WebSocket, SSE, structured log).
- No new providers. One small `AppConfig` addition (`pipeline.stages`)
  to control which stages run on a given call; everything else is reused.

## Non-goals (v1)

These are real concerns, but explicitly **out of scope** for v1. Each is
re-listed with motivation in [Future work](#future-work).

- **Re-ingest / orphan cleanup.** Qdrant already upserts on `chunk_id`
  (`xrag/core/vector_store/qdrant.py:91-104, 220-234`), so re-ingesting
  the *same* chunks is idempotent. Stale chunks from prior runs (after
  chunker config or doc content changes) will linger. Acceptable for v1.
- **S3 / remote artifact store.** `local_fs` only.
- **`BinaryIO` / `UploadFile` sources.** Backend writes uploads to a temp
  dir and passes paths.
- **Cancellation token.** Long parser jobs run to completion or raise.
- **True async.** v1 is sync; backend wraps with `asyncio.to_thread`.

## Architecture

### Module layout

```
xrag/pipelines/ingest.py        # NEW — orchestrator (~150 LOC)
xrag/models/ingest.py           # NEW — IngestRequest / IngestEvent / IngestResult
xrag/cli.py                     # ADD — `ingest` command (~30 LOC shim)
```

### Data flow

```
IngestRequest
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ run_ingest_pipeline(req)                                    │
│                                                             │
│  1. resolve_output_dir → one shared run dir                 │
│  2. run_parser_pipeline(config, ...)        → parsed/...    │
│  3. for each doc_id in parser output:                       │
│       run_parser_preprocess_pipeline(...)   → normalized/   │
│  4. merge per-doc normalized → multi-doc elements.json      │
│  5. run_chunk_prepare_pipeline(...)         → chunked/...   │
│  6. run_indexing_pipeline(...)              → vectors       │
│  7. emit StageCompleted events along the way                │
│  8. return IngestResult                                     │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
IngestResult
```

### Why a module, not just a CLI command

- **Backends build configs dynamically.** Tenant ID from auth, doc IDs
  from upload metadata, collection name from project — none of these
  belong in a YAML file. `AppConfig` is already a Pydantic model;
  let the backend instantiate it directly.
- **No subprocess overhead.** The Unstructured/OpenAI/Qdrant clients
  are already heavyweight to construct; doing it inside the same process
  amortizes that cost across requests if the backend caches them.
- **Structured errors.** A subprocess gives back stdout + exit code; a
  module returns a typed result and raises typed exceptions.
- **Progress streaming.** A callback fits a backend's WebSocket / SSE /
  log handler without parsing CLI output.

## Module API

```python
# xrag/models/ingest.py

from typing import Callable, Literal, Union
from pydantic import BaseModel
from pathlib import Path
from xrag.config.models import AppConfig
from xrag.config.settings import Settings
from xrag.models.result import (
    PipelineResult, PreprocessResult, ChunkPrepareResult, IndexingResult,
)


class IngestRequest(BaseModel):
    """Inputs to run_ingest_pipeline. Built by CLI or a backend handler."""

    config: AppConfig
    output_dir: Path | None = None         # explicit override; defaults to artifact_dir/run_id
    tenant_id: str | None = None           # convenience override of config.pipeline.tenant_id
    settings: Settings | None = None       # override get_settings() for this call
    on_event: Callable[["IngestEvent"], None] | None = None
    strict: bool = False                   # raise on first source error vs collect

    # arbitrary types so AppConfig and Settings (BaseModel-but-not-trivial) work
    model_config = {"arbitrary_types_allowed": True}


# --- IngestEvent: discriminated union over IngestEventType ---

class StageStarted(BaseModel):
    type: Literal["stage_started"] = "stage_started"
    stage: Literal["parser", "preprocess", "chunk", "index"]
    run_id: str


class StageCompleted(BaseModel):
    type: Literal["stage_completed"] = "stage_completed"
    stage: Literal["parser", "preprocess", "chunk", "index"]
    run_id: str
    elapsed_seconds: float


class SourceStarted(BaseModel):
    type: Literal["source_started"] = "source_started"
    doc_id: str
    stage: str   # the stage that's processing this source


class SourceCompleted(BaseModel):
    type: Literal["source_completed"] = "source_completed"
    doc_id: str
    stage: str


class ProgressTick(BaseModel):
    type: Literal["progress_tick"] = "progress_tick"
    stage: str
    completed: int
    total: int


class SourceFailed(BaseModel):
    type: Literal["source_failed"] = "source_failed"
    doc_id: str
    stage: str
    error: str


IngestEvent = Union[
    StageStarted, StageCompleted,
    SourceStarted, SourceCompleted,
    ProgressTick, SourceFailed,
]


class SourceError(BaseModel):
    """Captured per-source failure when strict=False."""
    doc_id: str
    stage: str
    error: str


class IngestResult(BaseModel):
    """Output of run_ingest_pipeline. Mirrors the four per-stage results."""

    run_id: str
    output_dir: str
    parser: PipelineResult
    preprocess: dict[str, PreprocessResult]    # keyed by doc_id
    chunk: ChunkPrepareResult
    indexing: IndexingResult
    errors: list[SourceError] = []
    collection_name: str                       # the handle for retrieval/generation
```

```python
# xrag/pipelines/ingest.py

def run_ingest_pipeline(req: IngestRequest) -> IngestResult:
    """Run parser → preprocess → chunk → index in one call.

    Args:
        req: IngestRequest with at least a populated AppConfig.

    Returns:
        IngestResult with per-stage results and the collection_name
        downstream retrieve/generate will use.

    Raises:
        ValueError: config missing required sections (embedding, vector_store).
        Per-stage exceptions when ``req.strict=True``.
    """
```

## Resume / partial-stage runs

`pipeline.stages: list[Literal["parser","preprocess","chunk","index"]]`
controls which stages execute. Default = all four. Any subset is
allowed; the orchestrator always executes them in canonical order
regardless of list order.

**Conventional artifact paths** (the resume contract):

| Stage | Output path under `run_dir` |
|---|---|
| `parser` | `parsed/unstructured_elements.json` |
| `preprocess` | `normalized/elements.json` (multi-doc combined) + `preprocess/{doc_id}/elements.json` per source |
| `chunk` | `chunked/chunks.json` |
| `index` | (no on-disk artifact — vectors land in the configured store) |

**Resume rules:**

- When a stage is skipped, its predecessor's output must already exist
  at the conventional path. The orchestrator raises `FileNotFoundError`
  with a clear message otherwise.
- `output_dir` is **required** when an active stage's input must come
  from a skipped predecessor. (Equivalently: required when the lowest
  active stage is not `parser`.) Without it, the orchestrator has no
  prior run dir to read from.
- Validation is **scoped to active stages**:
  - `sources` required only if `parser` is active.
  - `embedding` and `vector_store` required only if `index` is active.
- Per-stage fields in `IngestResult` are `Optional`; skipped stages
  yield `None`. `collection_name` is `None` when `index` is skipped.

**Use cases this enables:**

- *Re-chunk on a new strategy*: `--stage chunk --stage index --output-dir <prior_run>`
  iterates chunker tuning without re-paying for parser/preprocess.
- *Re-index into a new collection*: `--stage index --output-dir <prior_run>`
  swaps vector store target or embedding model.
- *Parse-only*: `--stage parser` writes parsed output and returns;
  no embedding/vector_store config required.
- *Backend "stage upload then commit later"*: backend can run
  `[parser, preprocess, chunk]` on upload, expose chunks for human
  review, then run `[index]` after approval — all from the same
  `run_id` / `output_dir`.

**Example**:

```yaml
# Default config — full ingest
pipeline:
  stages: [parser, preprocess, chunk, index]
```

```yaml
# Re-chunk + re-index a prior run
pipeline:
  stages: [chunk, index]
```

```bash
# CLI override (repeatable --stage flag, beats config)
rag-cli ingest --config configs/rag-ir-mvp3.yml \
               --output-dir data/artifacts/<prior_run_id> \
               --stage chunk --stage index
```

## Refactor checklist (one-time)

These are needed before `run_ingest_pipeline` is genuinely
backend-friendly. Each is small and locally scoped.

| # | Change | File(s) | Why |
|---|---|---|---|
| 1 | Add `on_event` callback path through `run_indexing_pipeline`; keep `rich.Progress` as a default adapter when no callback is passed. | `xrag/pipelines/indexing.py:136-198` | Today rich.Progress is hardcoded and writes to stdout — unusable from a backend. |
| 2 | Lift the single-doc constraint OR loop per doc inside `ingest.py`. Recommend the loop in `ingest.py` (less invasive). | `xrag/pipelines/parser_preprocess.py:87-90` | Parser produces multi-doc payloads; preprocess rejects them. |
| 3 | Thread `Settings` through `run_indexing_pipeline` (defaults to `get_settings()` if None). Same pattern for any other place that calls `get_settings()` mid-pipeline. | `xrag/pipelines/indexing.py:106`, others as found | Backend wants per-request/per-tenant settings without touching the global. |
| 4 | Move `Settings.exclude_parents_from_index` into `AppConfig.indexing` (or `AppConfig.pipeline`) so it's per-config not per-process. | `xrag/config/models.py`, `xrag/config/settings.py` | Currently env-var-driven (see comment in `configs/rag-ir-mvp3.yml:8-11`). Two tenants on one process can't have different values. |

Items 1–3 are required for v1. Item 4 is recommended but can land
afterwards without breaking the ingest API.

## CLI surface

```bash
rag-cli ingest --config configs/rag-ir-mvp3.yml \
               [--tenant-id <id>] \
               [--output-dir <path>] \
               [--strict] \
               [--pretty]
```

Same config file as `rag-cli indexing` today (any `rag-*.yml` works) —
the existing `parser`, `chunker`, `embedding`, `vector_store`,
`enrichment` sections are reused. Retrieval/generation sections are
ignored by ingest but are not removed (the same config is used by
downstream `query` / `eval`).

The CLI is a 30-line shim:

```python
@app.command("ingest")
def ingest_command(config, tenant_id=None, output_dir=None, strict=False, pretty=False):
    parsed = load_rag_config(config)
    if tenant_id is not None:
        parsed.pipeline.tenant_id = tenant_id
    progress = _build_rich_progress_adapter()  # turns IngestEvent → rich bar
    result = run_ingest_pipeline(IngestRequest(
        config=parsed,
        output_dir=output_dir,
        on_event=progress.handle,
        strict=strict,
    ))
    typer.echo(json.dumps(result.model_dump(mode="json"), indent=2 if pretty else None))
```

## Backend integration sketch (FastAPI)

Illustrative only — not part of this repo, but shows the API shape works:

```python
# in some backend repo
from xrag.pipelines.ingest import run_ingest_pipeline
from xrag.models.ingest import IngestRequest
from xrag.config.models import AppConfig, SourceConfig

@app.post("/ingest")
async def ingest_endpoint(body: IngestApiRequest, user: User):
    config: AppConfig = build_config_for_tenant(user.tenant_id)
    config.sources = [
        SourceConfig(path=write_to_temp(upload), doc_id=stable_id(upload))
        for upload in body.uploads
    ]

    async def stream(events: asyncio.Queue):
        while True:
            ev = await events.get()
            await ws.send_json(ev.model_dump())
            if ev.type in ("stage_completed",) and ev.stage == "index":
                return

    events: asyncio.Queue = asyncio.Queue()
    task = asyncio.to_thread(
        run_ingest_pipeline,
        IngestRequest(
            config=config,
            tenant_id=user.tenant_id,
            on_event=lambda e: events.put_nowait(e),
        ),
    )
    asyncio.create_task(stream(events))
    result: IngestResult = await task
    return {"run_id": result.run_id, "collection": result.collection_name}
```

The backend stores `result.run_id` on its job row, then later references
the parser output, chunks, or collection by run_id — same pattern the
CLI already uses, just programmatic.

## Implementation steps (in order)

1. **Refactor item 1** — add `on_event` plumbing through `indexing.py`.
   Existing `rich.Progress` becomes the default when `on_event=None`.
   *Verify:* CLI `rag-cli indexing` still shows the same progress bar.

2. **Refactor item 3** — make `Settings` injectable into
   `run_indexing_pipeline`. Default `get_settings()` if None.

3. **Add `xrag/models/ingest.py`** — `IngestRequest`, `IngestEvent`
   union, `IngestResult`, `SourceError`. Pydantic models, no behavior.

4. **Add `xrag/pipelines/ingest.py`** — `run_ingest_pipeline`.
   Sequencing logic only; delegates each stage to the existing
   pipeline functions. Per-doc preprocess loop inside (refactor
   item 2 stays out of `parser_preprocess.py`).

5. **Add `rag-cli ingest`** — Typer command in `xrag/cli.py`. Builds
   a `RichProgressAdapter` that translates `IngestEvent` →
   `rich.Progress` updates.

6. **Tests** — `tests/unit/pipelines/test_ingest.py`:
   - Single-source happy path (uses an in-memory Qdrant + a small
     fixture DOCX, mirroring existing indexing tests).
   - Multi-source happy path (verifies per-doc preprocess loop and
     combined chunking).
   - `on_event` callback fires for all four stages.
   - `strict=False` collects `SourceError` for one bad source while
     completing others.
   - `tenant_id` override propagates to chunk payloads.

7. **Docs** — update `CLAUDE.md` "CLI Entry Point" table with the new
   command. Add a one-paragraph "Programmatic use" section pointing
   to `run_ingest_pipeline`.

8. **Refactor item 4** — move `exclude_parents_from_index` into config.
   Independent commit, ships after the ingest module is in.

## Open questions

- **Per-doc preprocess vs lifting the constraint.** Current proposal
  keeps the loop in `ingest.py`. If at some point we want CLI users
  to be able to pass a multi-doc parser output to `parser preprocess`
  directly, we'd lift the constraint instead. Defer until that's
  asked for.
- **Where does the `RichProgressAdapter` live?** Probably
  `src/cli_helpers/progress.py` (new file) — it's CLI-only code and
  shouldn't sit in `xrag/pipelines/`. Confirm during implementation.
- **Strict mode default.** Today every CLI command is implicitly
  strict (raises on first error). v1 keeps the same default
  (`strict=False` collects, but the CLI defaults to `--strict`). May
  flip if usage shows otherwise.

## Future work

Captured here so we don't lose them. Each becomes its own sub-plan when
it lands.

- **Re-ingest / orphan cleanup.** Add `IngestMode = upsert | append |
  recreate` and a `delete_by_filter` / `delete_collection` to the
  vector store interface. Default `upsert` would do
  insert-then-prune-stale-by-(doc_id, chunk_id NOT IN new) — no
  transaction needed, no stale-empty window. `recreate` drops the
  collection. `append` is the legacy/today behavior. Backend supplies
  stable `doc_id`; pipeline never auto-derives.
- **S3 / remote artifact store.** `artifact_store` already abstracts
  this; add a `s3` provider. Needed once backend workers run on
  multiple hosts.
- **`BinaryIO` / `UploadFile` sources.** Add a `Source` variant
  carrying bytes/streams instead of a path. Touches every parser
  provider — bigger change.
- **Cancellation token.** Pass an `asyncio.Event`-like or
  `CancellationToken` into `IngestRequest`; pipelines check between
  sources / batches.
- **True async.** Async embedding (OpenAI batch endpoints) and async
  Qdrant calls. Today's sync-in-thread is fine for v1.
- **Idempotency optimization.** Content-hash check to skip ingestion
  entirely when a doc with the same hash is already indexed under the
  same tenant. Backend-side concern primarily; pipeline could expose
  a `dry_run_existing_check` helper.
