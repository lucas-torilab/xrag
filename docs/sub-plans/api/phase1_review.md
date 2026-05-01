# Phase 1 — Architect Review

> Tech-lead / solution-architect review of [`phase1.md`](phase1.md).
> Verdict, gaps, and concrete amendments. Read with the plan open.

---

## TL;DR verdict

**The plan is a competent prototype plan. It is not production-quality
— and it openly says so. But it confuses two different reasons for
deferral:**

1. *Things that genuinely don't matter until Phase 2.* Postgres,
   object storage, real auth, multi-host workers, full Mongo filter
   operators. These are correctly deferred.
2. *Things that are FAANG day-one essentials, cost ~30 minutes each,
   and are painful to retrofit.* `/healthz`, structured logs with
   request-id propagation, stage timeouts, graceful shutdown, basic
   metrics, content-hash on the row. These are **incorrectly
   deferred.**

There is also one **structural risk** that is unsafe even on a
developer laptop, not just in production: `fastapi.BackgroundTasks`.
Recommend keeping the queue *interface* in Phase 1 and shipping a
`BackgroundTasks` *implementation* of it — so Phase 2 swaps an
adapter, not the call site.

The plan as written produces a working demo in ~2 days. The
amendments below add ~1 day and produce a Phase-1 build that is
honestly internal-prod-grade (single tenant, single host) instead of
prototype-grade.

---

## What the plan gets right

Worth saying out loud — these are non-trivial calls and they are correct:

- **Reusing `AppConfig` + cloning per request.** Avoids inventing a
  parallel API config schema. The deep-copy guard against mutating
  global state (because `_apply_pipeline_filter` writes into
  `retrieval_config.options["filter"]`) is the right instinct.
- **Singleton retrieval service with lazy warmup.** Matches what the
  hybrid retriever already does (`xrag/core/retrieval/hybrid.py:116-133`).
  Cold-start cost is paid once.
- **Coarse status enum tied to existing `IngestEvent`s.** The plan
  correctly resists Ragie's nine-state machine and exposes only what
  the pipeline can actually report.
- **`/v1` from day one.** Cheap, locks in the URL contract.
- **Refactor-before-route ordering** (lift `_apply_pipeline_filter`
  in step 6 *before* the retrieval route in step 11; ship `scroll()`
  in step 9 *before* the chunks route in step 10).
- **Tenant filter always applied via the lifted helper.** Single
  source of truth for the multi-tenant invariant.
- **Field renames at the API boundary** (`chunk_id → id`, `content →
  text`, ...). Internal field names stay internal.

---

## Critical gaps (P0 — fix in Phase 1)

These are blockers for "production-quality, single-host". Each is
≤ 1 hour of work and avoids a real failure mode the plan does not
currently address.

### P0-A. `BackgroundTasks` is unsafe even on dev laptops

**Failure mode (today, on a laptop).** A developer Ctrl-Cs uvicorn
mid-ingest. The row is stuck in `parsing/chunking/indexing` forever.
There is no detection mechanism, no retry path, no automatic
reconciliation. Next boot, the row stays stuck. The developer has to
manually `UPDATE documents SET status='failed' ...` or re-upload.

**Failure mode (tomorrow).** Phase 2 swaps in a real queue. Every
call site that touches `BackgroundTasks` has to be rewritten because
the plan wires `background_tasks.add_task(...)` directly inside the
route handler.

**Fix (~1 h).**

1. Define `JobQueue` interface in `xrag/api/services/queue.py`:

   ```python
   class JobQueue(ABC):
       @abstractmethod
       def enqueue_ingest(self, document_id: str, tenant_id: str) -> None: ...
   ```

2. Phase-1 implementation `BackgroundTaskQueue` wraps
   `BackgroundTasks` *and* a startup-recovery sweep:

   ```python
   class BackgroundTaskQueue(JobQueue):
       def __init__(self, app, db_path, base_config, settings):
           self._app = app  # for BackgroundTasks injection
           ...

       def recover_on_boot(self) -> int:
           """Mark any in-flight rows as failed with reason='restart'.
           Run once in lifespan startup. Returns count marked."""
           with open_connection(self._db_path) as conn:
               return conn.execute(
                   "UPDATE documents SET status='failed', "
                   "error='process restart while in flight', "
                   "updated_at=? "
                   "WHERE status IN ('pending','parsing','chunking','indexing')",
                   (now_iso(),),
               ).rowcount
   ```

3. Phase-2 implementation `ArqJobQueue` swaps in cleanly. The route
   handler is unchanged.

4. `recover_on_boot()` runs in `lifespan` *before* the app starts
   serving requests. Stranded rows surface immediately as `failed`
   instead of lingering as a forever-`parsing` lie.

**Why this is a P0, not a P1.** Without the recovery sweep, the bug
lands the *first time a developer Ctrl-Cs uvicorn*. That happens on
day one of integration testing.

### P0-B. No graceful shutdown — in-flight ingests die silently

`uvicorn`'s default SIGTERM handling waits for *in-flight HTTP
requests* but does **not** wait for `BackgroundTasks` and does not
notify them. An ingest mid-`indexing` gets the process killed; the
row stays `indexing` forever. The plan's recovery story (now P0-A
above) handles next-boot, but during a clean shutdown we should:

1. Stop accepting new uploads.
2. Wait up to `RAG_API_SHUTDOWN_GRACE_SECONDS` (default 30) for
   in-flight ingests to finish.
3. Mark anything still running as `failed` with `error='shutdown'`.

**Fix (~30 min).** Add a `lifespan`'s exit-side cleanup that uses an
`asyncio.Event` set in the `BackgroundTaskQueue` to track in-flight
job count.

### P0-C. No timeouts anywhere

The pipeline calls OpenAI (embeddings) and Qdrant (vector store).
Either can hang. Without timeouts:
- Parser stage can hang indefinitely on a malformed PDF that
  `unstructured` chokes on.
- Embedding stage hangs if OpenAI returns 500s with long socket-read
  delays.
- Qdrant connect hangs if the local DB is locked.

**Fix (~30 min).** Add per-stage timeouts to `ApiSettings` with
sane defaults:

```python
class ApiSettings(BaseSettings):
    parser_timeout_s: int = 600     # 10 min
    chunk_timeout_s: int = 120      # 2 min
    embed_timeout_s: int = 600      # 10 min
    index_timeout_s: int = 300      # 5 min
```

The ingest service wraps `run_ingest_pipeline` in a thread with
`concurrent.futures.ThreadPoolExecutor` + `future.result(timeout=...)`,
or splits per-stage if we want finer reporting. On timeout: status
= `failed`, error = `"timeout in stage <name>"`.

This is the same code Phase 2 will need (master plan P2-10); writing
it now costs nothing extra and prevents stuck-forever rows.

### P0-D. Threading-model footgun: sync handlers + `BackgroundTasks` share one threadpool

FastAPI runs `def`-style (sync) route handlers in
`anyio`'s default threadpool (default 40 threads). `BackgroundTasks`
also queues sync callables onto that same threadpool. So:

- A long-running ingest task **takes a thread for the duration of the
  ingest** (parser + chunk + embed + index, 30s–10min).
- `GET /v1/documents/{id}` is a sync handler (sqlite3 is sync) — it
  also takes a thread.
- Under sustained upload load, the threadpool fills with ingest
  workers. Status-poll requests **queue behind ingests**, breaking
  the polling UX.

**Fix (~30 min).**

1. Pin thread pool size explicitly in `lifespan`:

   ```python
   import anyio
   limiter = anyio.to_thread.current_default_thread_limiter()
   limiter.total_tokens = api_settings.thread_pool_size  # default 16
   ```

2. Hard-cap concurrent ingests in `BackgroundTaskQueue` with a
   `threading.Semaphore(api_settings.max_concurrent_ingests)` (default 4).
   Excess uploads still return 202 — they queue inside our wrapper, not
   in the shared anyio threadpool — so route handlers always have
   threadpool slack.

3. Document the budget: `thread_pool_size = max_concurrent_ingests
   + max_concurrent_route_handlers`. Sane Phase-1 defaults: 4 + 12 = 16.

This is invisible until you load-test, and then it bites hard. Cheap
to fix now.

### P0-E. No `/healthz` and `/readyz`

Phase 2 lists these as P2-8 with a 0.25-day estimate. They are 15
minutes of code (literally — see code below) and they pay back the
moment something goes wrong, including in dev:

```python
@router.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}

@router.get("/readyz")
async def readyz(request: Request) -> dict:
    api_settings = request.app.state.api_settings
    base_config = request.app.state.base_config
    checks = {
        "db":            _check_sqlite(api_settings.db_path),
        "vector_store":  _check_qdrant(base_config.vector_store),
        "upload_dir":    api_settings.upload_dir.exists()
                         and os.access(api_settings.upload_dir, os.W_OK),
    }
    if all(checks.values()):
        return {"status": "ok", "checks": checks}
    raise HTTPException(503, detail={"status":"not_ready","checks":checks})
```

**Fix:** Add `routes/health.py` in step 5; mount under `/v1`.
"Always free, always cheap, retrofitting is a tax."

### P0-F. No structured logs with request-id propagation

The plan mentions middleware that injects `request_id` into the error
envelope but the implementation steps never wire it into log records.
Result: the first time a 500 fires, you get an error envelope with
`request_id=req_X`, you grep the logs for `req_X`, and find nothing —
because route logs say nothing about request_id.

**Fix (~1 h).** Use stdlib `logging` with a `ContextVar`-backed filter:

```python
# xrag/api/logging_setup.py
import logging
from contextvars import ContextVar
import json, sys

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
tenant_id_var:  ContextVar[str | None] = ContextVar("tenant_id",  default=None)
doc_id_var:     ContextVar[str | None] = ContextVar("document_id", default=None)

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S.%fZ"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
            "tenant_id":  tenant_id_var.get(),
            "document_id": doc_id_var.get(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)
```

Middleware sets the ContextVars from the resolved request. The ingest
background task sets `doc_id_var` on entry. Every log record from
that ingest carries the doc id automatically — no manual threading.

No new deps (`structlog` is overkill for this). 60 lines of code,
zero retrofit cost later.

### P0-G. `external_id` is not unique → idempotency loophole

The plan's `idx_documents_tenant_external` index is non-unique. A
caller's network retry of `POST /v1/documents` with the same
`external_id` produces a duplicate row, duplicate Qdrant chunks, and
duplicate OpenAI spend.

**Fix (~5 min).** Make the index `UNIQUE`. On conflict:

- If the existing row is `pending/parsing/chunking/indexing/ready` →
  return `409 document_already_exists` with the existing `id` body
  (Stripe pattern: idempotency means *return the prior result*).
- If `failed` → release the index slot first (`UPDATE` the failed
  row's `external_id` to `NULL`), then insert. Old failed row stays
  for audit.

This is the cheapest possible idempotency — caller-driven, optional,
and zero surprise behavior when omitted.

### P0-H. Add `content_hash` column now (without uniqueness)

Phase 1 deferred this. But:

- Computing `sha256` while streaming the upload to disk is **free**
  (already iterating bytes).
- Storing it costs 64 bytes per row.
- Phase 2 adds the unique index — **non-breaking** because the column
  already exists with values populated.
- It enables manual dedup queries today (`SELECT id FROM documents
  WHERE content_hash = ?`).
- It enables forensics ("did this exact file come in from a different
  external_id?") — happens more than you'd think.

**Fix (~5 min).** Add `content_hash TEXT` column to schema. Populate
in `stage_upload`. No index in Phase 1. Phase 2 adds the unique
index in one migration.

---

## Should-fix gaps (P1 — strong recommendation)

P1 items are not strictly blockers but they are cheap and the cost
of skipping them is real.

### P1-A. CORS for browser clients

Phase 2 says CORS is "polish (P3)". But Phase 1's whole premise is
"internal demos". Internal demos with a browser frontend (Streamlit,
React playground) **fail without CORS**, and the failure mode is a
silent network error, not a clear message.

**Fix.** Add `CORSMiddleware` in `lifespan` with origins controlled by
`RAG_API_CORS_ORIGINS` (comma-separated, default `*` for Phase 1).
Phase 2 narrows this; the *capability* exists from day one.

### P1-B. Request-body size limit (not just upload)

`max_upload_mb` covers `multipart/form-data`. But `POST /v1/retrievals`
takes JSON. A pathological client sending a 100 MB filter object will
exhaust memory parsing it. Cap JSON bodies separately.

**Fix.** `RAG_API_MAX_JSON_BODY_KB = 256`. Middleware reads
`Content-Length` and rejects with 413 before Pydantic validation.

### P1-C. `request_id` should also tag Qdrant + OpenAI calls

The pipeline already has tracing (`xrag/core/tracing/`). Phase 1
should ensure the LangSmith run carries `metadata={"request_id":
..., "tenant_id": ..., "document_id": ...}` so a 500 on retrieval
links cleanly to its LangSmith trace. Tracking down "which retrieval
took 12s last Tuesday" is a daily task otherwise.

**Fix.** Pass `request_id` into the existing tracer's `metadata`
field. The tracer factory (`xrag/core/tracing/factory.py`) already
supports this; just plumb it through the retrieval service.

### P1-D. Status-update SQL races

The plan's update path is "background task opens its own connection,
writes status updates as events fire". With WAL, that's safe against
concurrent reads. But if a developer manually edits a row in
`sqlite3` CLI mid-ingest, the background task's next `UPDATE` blindly
overwrites it. Guard with optimistic versioning?

For Phase 1, **no** — not worth the complexity. But document it: any
manual surgery on `documents.db` should happen with the API stopped.

### P1-E. Test coverage gap: no real-OpenAI / real-Qdrant smoke test

Plan only requires unit tests with `:memory:` Qdrant and mocked
OpenAI. The first time a real environment misconfigures, the bug
lands in QA, not in CI.

**Fix.** One `tests/integration/api/test_smoke.py` that runs only
when `RAG_API_INTEGRATION=1` and points at a real Qdrant + a real
small-budget OpenAI key. Skipped in default `make unit-test`; run
manually before each release-candidate tag.

### P1-F. Filter parser is too narrow at the wire

Phase 1 limits the filter expression to `document_id` with `$eq`/`$in`
only. That's a defensible MVP, but the API design doc advertises full
Mongo operators. Customers will copy a Phase-2 example and get 400.

**Fix (one of two paths):**

- **Option A (cheap, recommended).** Update `apis_design.md` to mark
  every operator beyond `$eq`/`$in` on `document_id` as "Phase 2",
  visibly. Don't write code yet.
- **Option B (more work).** Implement the parser tree in Phase 1
  but only resolve the supported subset; return `400 invalid_request`
  with `details = {"unsupported_operators": ["$gt", "$gte", ...]}`.
  This is friendlier to customers but doubles the complexity.

Pick A unless customer feedback says otherwise.

### P1-G. No deployment artefact

Phase 2 lists "Dockerfile + Helm chart" as P3 polish. Even Phase 1
internal demos benefit from a `Dockerfile` + `compose.yml` that pins
Python, Qdrant, and the env vars. Without it, every demo starts with
"so I `uv sync`'d but...". 30 minutes once, paid back every demo.

**Fix.** Add `Dockerfile` + `compose.yml` in step 12 alongside the
`make api` target.

---

## Sequencing concerns

**Step 7 is overloaded.** "POST /v1/documents + ingest service +
tests" mixes three concerns — route handler, background-task
machinery, and the status-update mapping. Split:

- **Step 7a.** `JobQueue` interface + `BackgroundTaskQueue`
  implementation + `recover_on_boot` + tests (no route).
- **Step 7b.** `services/ingest.py` event-to-status mapper + timeout
  wrapper + tests using a stub queue.
- **Step 7c.** `POST /v1/documents` route + storage staging + happy/
  failure path tests.

This drops the largest commit from ~3 h to three ~1 h commits, each
with a clean test scope. PR review gets dramatically better.

**Step 9 (vector-store `scroll`) can ship before Step 7.** It only
touches `xrag/core/vector_store/` and is dependency-free. Pulling it
forward de-risks step 10 because the new abstract method's API can
be reviewed independently of the route work.

**Add Step 0: schema review.** Land `database.md` + `schema.sql` +
ADR for "SQLite Phase 1, Postgres Phase 2" as a single first commit.
Future me thanks present me when teammates ask "why SQLite?".

---

## FAANG-pattern gap analysis

Where the plan diverges from how a tier-1 shop would build the same
thing:

| FAANG default | Plan's choice | Worth doing in Phase 1? |
|---|---|---|
| Real queue (SQS / Pub-Sub / Cloud Tasks) | `BackgroundTasks` | **Hide behind interface (P0-A).** Don't actually run the queue infra in Phase 1. |
| `/healthz` + `/readyz` from day 1 | Deferred to P2-8 | **Yes (P0-E).** 15 min. |
| Structured JSON logs from day 1 | Deferred to P2-7 | **Yes (P0-F).** 1 h. |
| `request_id` propagation through every dep call | Partial (error envelope only) | **Yes (P0-F + P1-C).** Free with ContextVar. |
| Stage timeouts on every external call | None | **Yes (P0-C).** 30 min. |
| Graceful shutdown handler | None | **Yes (P0-B).** 30 min. |
| Idempotency hooks (even basic) | None | **Yes (P0-G).** Make `external_id` unique. |
| Content hashing for dedup + audit | None | **Yes (P0-H).** Free during streaming. |
| Metrics endpoint (Prometheus) | Deferred to P2-7 | No — Phase 1 demand doesn't justify the dep. |
| Multi-worker process | One uvicorn worker | No — SQLite forces this. Document it. |
| Real auth (mTLS / OIDC / API keys) | `X-Tenant-ID` header | No — Phase 1 is VPN-only by deploy gate. |
| OpenTelemetry tracing | LangSmith only | No — LangSmith is enough at this scale. |
| Load test in CI | Manual smoke only | No — Phase 1 traffic is a developer at a keyboard. |
| Helm chart / k8s manifest | None | **Optional (P1-G).** Dockerfile + compose, not Helm. |

**Summary:** of 13 FAANG defaults, 8 are cheap enough that Phase 1
should adopt them, 5 are correctly deferred. The amended plan picks
up the 8.

---

## Recommended Phase-1 amendments

The shortest possible diff that closes the P0 list. Apply as a single
amendment commit to `phase1.md` *before* implementation starts.

1. **Insert new step 0** — "Architecture decision record + schema"
   commit. Lands `sub_plans/api/adr-001-phase1-stack.md` (one-pager:
   why SQLite, why BackgroundTasks-with-an-interface, why
   X-Tenant-ID).
2. **Amend step 1** — add `httpx` (smoke tests) and `argon2-cffi` is
   *not* added (defer to Phase 2 where it actually gets used).
3. **Amend step 2** — `ApiSettings` adds:
   - `parser_timeout_s`, `chunk_timeout_s`, `embed_timeout_s`,
     `index_timeout_s`
   - `thread_pool_size`, `max_concurrent_ingests`
   - `shutdown_grace_seconds`
   - `cors_origins`
   - `max_json_body_kb`
   Plus tests for env override.
4. **Amend step 3** — `documents` schema gains `content_hash TEXT`
   and the `external_id` index becomes `UNIQUE`. State-machine
   helpers in registry.py gain a `release_external_id` method for
   the failed-row recycle path.
5. **Amend step 4** — `stage_upload` returns `content_hash`.
6. **Amend step 5** — lifespan adds:
   - `recover_on_boot()` (P0-A) before `yield`
   - structured JSON log handler installation (P0-F)
   - `anyio` thread pool sizing (P0-D)
   - CORS middleware (P1-A)
   - request-body size middleware (P1-B)
   - graceful-shutdown event after `yield` (P0-B)
   - `routes/health.py` mounting (P0-E)
7. **Split step 7** into 7a/7b/7c per *Sequencing concerns* above.
   7b includes the timeout wrapper (P0-C) and the
   `JobQueue` Phase-1 implementation. The route handler in 7c
   handles the `external_id` conflict path (P0-G).
8. **Amend step 11** — retrieval service threads `request_id` into
   the tracer metadata (P1-C); filter parser implementation matches
   *Option A* of P1-F (no parser yet, just whitelist).
9. **Amend step 12** — add `Dockerfile` + `compose.yml`; make `make
   api` use compose so Qdrant and the API come up together.
10. **New step 13** — integration smoke test gated on
    `RAG_API_INTEGRATION=1` (P1-E).

**Net effort delta:** plan estimates ~14.75 h. Amendments add ~7 h
(roughly: P0-A 1h, P0-B 0.5h, P0-C 0.5h, P0-D 0.5h, P0-E 0.25h, P0-F
1h, P0-G 0.25h, P0-H 0.25h, P1-A/B 0.5h, P1-C 0.25h, P1-G 0.5h,
docker 0.5h, smoke test 1h). New total: **~22 h, ~2.5–3 focused
days.**

---

## What I'd push back on if I were writing this plan myself

A solution architect's review is also a chance to flag overthinking.
Items where the plan is *right* not to do more, even though
instincts might say otherwise:

- **No alembic in Phase 1.** Single table, dev-only data. Drop and
  recreate. Anything else is overhead.
- **No `metadata` propagation into chunks.** Real schema change to
  `SourceConfig` and chunker output. Don't pull this forward — Phase
  2 needs to land it carefully with a re-index migration.
- **No `recency_bias`.** Requires stamping ingest timestamps on chunk
  payloads. Genuine work; correctly deferred.
- **No `delete_by_filter`.** Vector-store-level work; correctly
  deferred to Phase 2 with the DELETE endpoint.
- **No multi-Qdrant-collection per tenant.** Phase 1 single-collection
  with payload filter is correct (Qdrant's `is_tenant=True` index is
  already wired — `xrag/core/vector_store/qdrant.py:188-208`).
- **No connection pooling.** SQLite per-request is fine; don't import
  SQLAlchemy.
- **No Pydantic v2 → v3 prep.** Out of scope.

---

## Final recommendation

**Go.** Apply the amendments. The amended plan is honestly described
as "internal-prod-grade for one tenant, one host" — which is exactly
what the user needs from Phase 1, and it ships in 2.5–3 days instead
of 2.

**Do not** ship the unamended plan as written. The `BackgroundTasks`
strand-on-restart issue and the missing log/request-id story alone
will cause real debugging pain in week one.

The structural wins from the amendments — interface-hidden queue,
context-vared logs, graceful shutdown, stage timeouts, content-hash
on the row, unique `external_id` — are all things Phase 2 needs
anyway. Doing them in Phase 1 trades 1 day of work for ~3 days of
Phase-2 refactor pain and unknown debugging in the meantime. That is
the right trade.
