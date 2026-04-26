# llm-agent ↔ rag-ir_v2 integration plan

**Status:** draft (awaiting confirmation on §2 open questions)
**Author:** Claude (planning pass, 2026-04-26)
**Companion docs:** [`api/apis_design.md`](api/apis_design.md), [`api/phase1.md`](api/phase1.md), [`api/phase1_review.md`](api/phase1_review.md), [`api/system.md`](api/system.md), [`ingest-module-plan.md`](ingest-module-plan.md)
**Target repo:** `/data/lucas/projects/rag/llm-agent` (FastAPI + Django ORM + RabbitMQ; Python 3.11; uv)

**Integration shape (locked by user 2026-04-26):**
- ir_v2 runs as a separate FastAPI service (Path A — HTTP).
- **No existing llm-agent code is modified**, except adding a router include in `endpoints.py`.
- All new RAG code lives in `app/core/rag/`.
- llm-agent acts as a thin proxy/facade: clients hit `/api/v1/rag/*` on llm-agent, llm-agent forwards to ir_v2's `/v1/*`.
- Tenant_id is **caller-supplied** in the API request (header or body) — llm-agent does not derive it.

---

## 1. Architectural decision

The integration question reduces to one choice: **do these two services share a Python process?**

| | A. HTTP service (chosen) | B. Library import |
|---|---|---|
| ir_v2 runs as | own FastAPI on `:8001`, called over HTTP | `pip`-installed package inside llm-agent |
| Coupling | wire-only, swappable | Python deps merged |
| Dep-hell risk | none | high — llm-agent already pulls Django, LangChain 0.2, Haystack, Dify; ir_v2 brings unstructured, qdrant, ragas |
| LLM enrichment crash | isolated | takes down llm-agent |
| Latency overhead | +1–3 ms per retrieval (loopback) | ~0 |
| Phase-1 work | execute the existing 22h API plan | skip the API; publish ir_v2 as a wheel |
| Operability | independent scale + restart; can point at remote env later | one binary, simpler local dev |
| Python version | 3.11 vs 3.12 — irrelevant in HTTP path | must align |

**Decision: Path A.** Chosen by user. ir_v2's Phase-1 plan is already shaped for it; dependency isolation is the bigger long-term cost.

---

## 2. Open questions (resolve before code)

| # | Question | Resolution |
|---|---|---|
| Q1 | Tenant model — what maps to ir_v2's `tenant_id`? | **Caller-supplied** in the llm-agent request (header `X-Tenant-ID` or body field). llm-agent passes it through to ir_v2 as-is. No derivation from avatar/user. |
| Q2 | Vector store — share llm-agent's existing Qdrant or stand up a new one? | **Proposed:** share. ir_v2 owns collection naming (`ir_v2_<config-stem>`); llm-agent never sees collection names — it sees only `document_id`s. *(confirm)* |
| Q3 | Cutover scope | **No cutover.** V1 (`app/flow`) and V2 (`app/core/event_manager`) chat code are not touched. ir_v2 is purely an *additional* capability exposed through new endpoints. |
| Q4 | Auth on ir_v2 endpoints | **Proposed:** Phase-1 none (compose-internal, host network); ir_v2 is not exposed publicly — only llm-agent is. Phase-2: shared-secret header `X-Rag-Key` from llm-agent → ir_v2. *(confirm)* |
| Q5 | Async ingest UX | **Proposed:** Phase-1 callers poll `GET /api/v1/rag/documents/{id}` (which proxies ir_v2's status). Phase-2: ir_v2 publishes `rag.document.ready` onto llm-agent's existing RabbitMQ, llm-agent fans out to subscribers. *(confirm)* |

Q1 + Q3 are resolved. Q2/Q4/Q5 still need a thumbs-up.

---

## 3. Architecture

```
                         ┌──────────────────────────────────────┐
                         │  llm-agent (existing FastAPI)        │
                         │                                      │
   external client ─────►│  app/api/.../endpoints.py            │
   (POST /api/v1/rag/*)  │     └─ include_router(rag.router) ◄──┼── only existing-code
                         │                                      │   change
                         │  app/core/rag/        ◄─── all new   │
                         │   ├─ routes.py     (4 handlers)      │
                         │   ├─ client.py     (httpx wrapper)   │
                         │   ├─ models.py                       │
                         │   ├─ config.py                       │
                         │   └─ exceptions.py                   │
                         └──────────────┬───────────────────────┘
                                        │ HTTP (loopback)
                                        ▼
                         ┌──────────────────────────────────────┐
                         │  rag-ir_v2 Phase-1 API (NEW)         │
                         │   src/api/                           │
                         │     POST /v1/documents               │
                         │     GET  /v1/documents/{id}          │
                         │     GET  /v1/documents/{id}/chunks   │
                         │     POST /v1/retrievals              │
                         └──────────────┬───────────────────────┘
                                        ▼
                                 ┌─────────────┐
                                 │   Qdrant    │
                                 └─────────────┘
```

llm-agent is the **only** public surface. ir_v2 is internal, reachable only inside the compose network.

---

## 4. ir_v2 side — Phase-1 API (defer to existing plan)

Ship the four endpoints already specified in [`api/apis_design.md`](api/apis_design.md). Engine functions are import-ready:

- `run_ingest_pipeline(req: IngestRequest) -> IngestResult` — `src/pipelines/ingest.py:49`
- `run_rag_query(query: str, config: AppConfig) -> RagQueryResult` — `src/pipelines/rag_query.py:36`

Endpoints:

| Method | Path | Purpose | Returns |
|---|---|---|---|
| `POST` | `/v1/documents` | upload + enqueue ingest | `202` `DocumentResponse{status:"pending"}` |
| `GET`  | `/v1/documents/{id}` | poll status | `200` `DocumentResponse` |
| `GET`  | `/v1/documents/{id}/chunks` | audit (paginated) | `200` `ChunksPage` |
| `POST` | `/v1/retrievals` | query → scored chunks | `200` `RetrievalResponse` |

**Budget:** 22h with the P0 amendments from [`api/phase1_review.md`](api/phase1_review.md) (job-queue interface, `/healthz`+`/readyz`, structured request-id logs, content-hash on upload, unique `external_id` index, per-stage timeouts, graceful shutdown).

This doc does **not** redesign Phase-1 — ir_v2 just executes it as written.

---

## 5. llm-agent side — proxy module

### 5.1 New module: `app/core/rag/`

```
app/core/rag/
├── __init__.py        # public: router, RagClient, RagSettings
├── routes.py          # FastAPI APIRouter — 4 endpoint handlers
├── client.py          # async httpx wrapper to ir_v2
├── models.py          # pydantic v2 mirrors of ir_v2 wire types
├── config.py          # RagSettings (pydantic-settings, env_prefix="RAG_")
├── exceptions.py      # RagError, RagValidationError, RagDocumentNotFound, ...
└── tests/
    ├── test_routes.py     # FastAPI TestClient + respx-stubbed ir_v2
    ├── test_client.py     # respx unit tests
    └── conftest.py
```

### 5.2 Endpoint handlers (`app/core/rag/routes.py`)

Four passthrough handlers. They exist (rather than the client just hitting ir_v2 directly) because:
1. llm-agent is the public-facing service; ir_v2 is private inside the compose network
2. llm-agent's logging, tracing, and (future) auth middleware naturally cover them
3. Wire shape stays identical to ir_v2 — easy to reason about

```python
# app/core/rag/routes.py
from fastapi import APIRouter, UploadFile, File, Form, Header, HTTPException
from app.core.rag.client import RagClient
from app.core.rag.config import get_rag_settings

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])

@router.post("/documents", status_code=202)
async def ingest_document(
    file: UploadFile = File(...),
    name: str | None = Form(None),
    external_id: str | None = Form(None),
    metadata: str | None = Form(None),  # JSON string
    x_tenant_id: str = Header(..., alias="X-Tenant-ID"),
) -> DocumentResponse: ...

@router.get("/documents/{document_id}")
async def get_document(
    document_id: str,
    x_tenant_id: str = Header(..., alias="X-Tenant-ID"),
) -> DocumentResponse: ...

@router.get("/documents/{document_id}/chunks")
async def list_chunks(
    document_id: str,
    cursor: str | None = None,
    limit: int = 50,
    x_tenant_id: str = Header(..., alias="X-Tenant-ID"),
) -> ChunksPage: ...

@router.post("/retrievals")
async def retrieve(
    body: RetrievalRequest,
    x_tenant_id: str = Header(..., alias="X-Tenant-ID"),
) -> RetrievalResponse: ...
```

Each handler:
1. Reads `X-Tenant-ID` from header (FastAPI 422 if missing — Q1: caller-supplied)
2. Calls the matching `RagClient` method
3. Re-raises ir_v2 errors as `HTTPException` with the same status code, propagating `request_id` for correlation

No business logic in llm-agent. No persistence in llm-agent's DB. Pure proxy.

### 5.3 Single existing-code change: `endpoints.py`

The **only** modification to existing llm-agent code:

```python
# app/api/.../endpoints.py  (exact path TBD by llm-agent team)
from app.core.rag import router as rag_router

app.include_router(rag_router)
```

One import + one line. Nothing else in llm-agent moves.

### 5.4 Client (`app/core/rag/client.py`)

Async httpx wrapper, ~120 LOC:

```python
class RagClient:
    async def ingest_document(
        self, *, file: bytes | BinaryIO, filename: str, tenant_id: str,
        external_id: str | None = None, metadata: dict | None = None,
    ) -> DocumentResponse: ...

    async def get_document(self, document_id: str, *, tenant_id: str) -> DocumentResponse: ...

    async def list_chunks(
        self, document_id: str, *, tenant_id: str,
        cursor: str | None = None, limit: int = 50,
    ) -> ChunksPage: ...

    async def retrieve(
        self, *, query: str, tenant_id: str,
        filter: dict | None = None, top_k: int = 8, rerank: bool = True,
    ) -> RetrievalResponse: ...
```

Tenant_id is always passed through to ir_v2 via `X-Tenant-ID` header. Client retries `5xx`/timeout with backoff (max 3); never retries `4xx`.

### 5.5 Settings (`app/core/rag/config.py`)

```python
class RagSettings(BaseSettings):
    base_url: str = "http://rag-api:8001"
    timeout_s: float = 30.0
    ingest_timeout_s: float = 600.0
    api_key: str | None = None  # Phase-2

    model_config = SettingsConfigDict(env_prefix="RAG_")

@lru_cache
def get_rag_settings() -> RagSettings:
    return RagSettings()
```

Self-contained — does not piggyback on `EventManagerConfig`.

### 5.6 `.env.example` additions

Append (does not touch existing entries):

```
# rag-ir_v2 (sibling RAG service)
RAG_BASE_URL=http://rag-api:8001
RAG_TIMEOUT_S=30
RAG_INGEST_TIMEOUT_S=600
# RAG_API_KEY=  # Phase-2
```

### 5.7 Docker

Add a service to `dockers/docker-compose.yml`:

```yaml
services:
  rag-api:
    build:
      context: ../../ir_v2
      dockerfile: Dockerfile.api    # new in ir_v2 Phase-1
    network_mode: host
    environment:
      - RAG_API_HOST=0.0.0.0
      - RAG_API_PORT=8001
    volumes:
      - ../../ir_v2/data:/app/data
    depends_on:
      - qdrant
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8001/healthz"]
      interval: 10s
      timeout: 3s
      retries: 5

  ai-avatar-llm-agent:
    depends_on:
      rag-api:
        condition: service_healthy
```

---

## 6. API contract — concrete examples

### 6.1 Ingest (external client → llm-agent)

```bash
curl -X POST http://llm-agent:8000/api/v1/rag/documents \
  -H "X-Tenant-ID: my-tenant" \
  -F 'file=@onboarding-pack.pdf' \
  -F 'name=onboarding-pack.pdf' \
  -F 'external_id=onboarding-v1' \
  -F 'metadata={"doc_kind":"onboarding"}'
```

```json
HTTP/1.1 202 Accepted
{
  "id": "doc_01HXY9Z...",
  "tenant_id": "my-tenant",
  "name": "onboarding-pack.pdf",
  "external_id": "onboarding-v1",
  "status": "pending",
  "current_stage": null,
  "current_stage_progress_pct": 0,
  "chunk_count": null,
  "created_at": "2026-04-26T10:14:22.481Z",
  "metadata": {"doc_kind": "onboarding"}
}
```

The llm-agent handler reshapes nothing — body is the verbatim ir_v2 response.

### 6.2 Poll (external client)

```bash
curl http://llm-agent:8000/api/v1/rag/documents/doc_01HXY9Z... \
  -H "X-Tenant-ID: my-tenant"
```

Status state machine (from ir_v2): `pending → parsing → chunking → indexing → ready` | `failed`.

### 6.3 Retrieve (external client)

```bash
curl -X POST http://llm-agent:8000/api/v1/rag/retrievals \
  -H "X-Tenant-ID: my-tenant" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What did the user say about lunch yesterday?",
    "filter": {"document_id": {"$in": ["doc_01HXY9Z..."]}},
    "top_k": 8,
    "rerank": true
  }'
```

```json
{
  "scored_chunks": [
    {
      "chunk_id": "chk_…",
      "document_id": "doc_01HXY9Z...",
      "text": "…",
      "score": 0.812,
      "score_type": "hybrid",
      "metadata": {"section_title": "…", "page_start": 4, "page_end": 4}
    }
  ],
  "took_ms": 142
}
```

### 6.4 Error envelope (matches `api/schema_review.md`)

```json
HTTP/1.1 422 Unprocessable Entity
{
  "error": {
    "code": "validation_error",
    "message": "filter.document_id: $in requires non-empty array",
    "request_id": "req_01HXYA…"
  }
}
```

llm-agent passes the status code and `request_id` through unchanged.

| ir_v2 status | llm-agent client exception (internal) | Wire status to external client |
|---|---|---|
| `4xx` validation | `RagValidationError` | same `4xx` |
| `404` doc not found | `RagDocumentNotFound` | `404` |
| `409` conflict (duplicate `external_id`) | `RagDocumentConflict` | `409` |
| `5xx` / timeout (after retries) | `RagTransientError` | `502` Bad Gateway |

---

## 7. Phased PR breakdown

### Phase 1A — ir_v2 (engine repo)

Per [`api/phase1.md`](api/phase1.md). Not re-listed here; ~22h.

### Phase 1B — llm-agent (consumer)

| # | PR | Scope | Est. |
|---|---|---|---|
| 1 | `feat(rag): scaffold app/core/rag module` | New `app/core/rag/` with client, models, config, exceptions, routes. Respx + TestClient unit tests. **Router not yet included in endpoints.py.** | 5h |
| 2 | `chore(docker): add rag-api compose service` | docker-compose change + `.env.example` + healthcheck wait. Manual smoke test: `curl http://rag-api:8001/healthz` from inside llm-agent container. | 2h |
| 3 | `feat(rag): expose /api/v1/rag/* via endpoints.py` | One-line `include_router` change in existing `endpoints.py`. End-to-end smoke test against running rag-api. | 1h |

**Total llm-agent side: ~8h.**

### Phase 2 (deferred)

- Replace polling with RabbitMQ event from ir_v2 (`rag.document.ready`)
- Shared-secret auth on ir_v2 endpoints (`X-Rag-Key`)
- Per-tenant rate limiting in ir_v2
- Postgres backing for ir_v2 registry (per `api/database.md`)

---

## 8. Cutover & rollback

Trivial — there is no cutover from anything. ir_v2 is purely additive.

| Stage | Trigger | Rollback |
|---|---|---|
| Deploy rag-api alongside llm-agent (PR #2) | Compose up | `docker compose stop rag-api`. Endpoints not yet registered, no impact. |
| Register `/api/v1/rag/*` in endpoints.py (PR #3) | Deploy | Revert PR #3 — endpoints disappear, rag-api keeps running idle, no llm-agent code path is broken. |

**Acceptance gate:**
1. `POST /api/v1/rag/documents` returns 202 with valid `document_id` for a 1-page PDF
2. Polling `GET /api/v1/rag/documents/{id}` reaches `status="ready"` within 5 minutes for a 10 MB PDF
3. `POST /api/v1/rag/retrievals` against an indexed doc returns ≥1 scored_chunk with non-empty text
4. Validation error from ir_v2 surfaces as `4xx` with the same `request_id` to the external caller (no envelope mangling)
5. Killing rag-api → `/api/v1/rag/retrievals` returns `502` (not `500`); existing llm-agent endpoints unaffected

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| ir_v2 API drift from this doc | ir_v2 owns the wire contract via `api/apis_design.md`; llm-agent's `models.py` mirrors regenerated from ir_v2 OpenAPI on each release. |
| Tenant-id misuse (caller passes someone else's id) | Out of scope at this layer per Q1 — caller is trusted. Phase-2 auth pins `tenant_id` to authenticated principal. |
| rag-api outage takes down llm-agent's RAG endpoints | Acceptable — those endpoints are net-new. Existing llm-agent endpoints are isolated. Client returns `502` with retry-after. |
| Ingest backlog grows unbounded | ir_v2's BackgroundTask queue has bounded thread pool (P0-D in `phase1_review.md`). llm-agent does not buffer — backpressure surfaces immediately as `429` from ir_v2 if reached. |
| External caller forgets `X-Tenant-ID` | FastAPI rejects with `422` (unprocessable entity) before any proxy call. |

---

## 10. What this plan does **not** cover

- Generation API (Phase 2 in ir_v2's plan)
- **Any modification to existing llm-agent business logic** — chat flow, RAG in `app/flow`, V2 event_manager retrieval, Dify integration, avatar onboarding consumers. None are touched.
- Migration of historical V1 documents from `app/flow`'s Qdrant data into ir_v2 (separate plan if/when needed)
- Real-time streaming retrieval (token-by-token)
- Auth on the new `/api/v1/rag/*` endpoints — inherits whatever middleware llm-agent already applies to its FastAPI app

---

## Appendix A — file path reference

**ir_v2 (engine, NEW work):**
- `src/api/` — Phase-1 FastAPI app (per `api/phase1.md`)
- `src/pipelines/ingest.py:49` — `run_ingest_pipeline` (existing, called from API)
- `src/pipelines/rag_query.py:36` — `run_rag_query` (existing)
- `src/models/ingest.py` — `IngestRequest`, `IngestResult`, `IngestEvent` (existing)
- `src/config/models.py` — `AppConfig` (existing)
- `Dockerfile.api` — NEW, for compose

**llm-agent (consumer, NEW + ONE existing-file edit):**
- `app/core/rag/` — NEW module (router, client, models, config, exceptions, tests)
- `app/api/.../endpoints.py` — **only existing-code edit:** `app.include_router(rag.router)`
- `dockers/docker-compose.yml` — add `rag-api` service
- `.env.example` — append `RAG_*` block

---

**Next action (after sign-off on Q2/Q4/Q5):** open ir_v2 PR for Phase-1A per `api/phase1.md`. Hold llm-agent PRs until ir_v2 has a tagged release with healthy `/healthz` in a dev compose.
