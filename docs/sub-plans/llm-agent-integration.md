# llm-agent ↔ ir_v2 integration plan (Path C — `xrag` library install)

**Status:** draft (rewrite of 2026-04-26 Path-A plan; awaiting Phase-0 kickoff)
**Author:** Claude (planning pass, 2026-04-27)
**Companion docs:** [`api/apis_design.md`](api/apis_design.md), [`api/phase1.md`](api/phase1.md), [`api/phase1_review.md`](api/phase1_review.md), [`api/system.md`](api/system.md), [`ingest-module-plan.md`](ingest-module-plan.md), [`../../llm-agent/docs/langchain-compat-audit.md`](../../../llm-agent/docs/langchain-compat-audit.md)
**Target consumer repo:** `/data/lucas/projects/rag/llm-agent` (FastAPI + Django ORM + RabbitMQ; Python 3.11; uv)
**Engine repo:** `henryle97/xrag` (this repo, ir_v2/; renamed from `henryle97/fin-rag` on 2026-04-27)

---

## 0. What changed from the prior draft

The 2026-04-26 draft picked **Path A** — ir_v2 runs as its own FastAPI service on `:8001`, llm-agent proxies via HTTP. That plan is **superseded**. This rewrite implements **Path C — ir_v2 ships as an installable Python library named `xrag`**; llm-agent imports it in-process and owns the API surface natively at `/api/v1/rag/*`.

| | Old (Path A — HTTP) | New (Path C — `xrag` lib) |
|---|---|---|
| ir_v2 runs as | FastAPI on `:8001`, called over HTTP | `xrag` wheel imported into llm-agent process |
| Coupling | wire-only | Python deps merged |
| Dep risk | none | **resolved up-front** by langchain 0.3 audit (see migration doc) |
| LLM enrichment crash | isolated | takes down the request, not llm-agent |
| Latency overhead | +1–3 ms loopback | 0 |
| Phase-1 scope | 22h FastAPI + 8h llm-agent proxy | 8–12h library shaping + 12–16h llm-agent integration |
| Iteration | edit in ir_v2, restart sibling container | tag `xrag` release, bump pin in llm-agent (or `uv pip install -e` for local) |
| Python version | irrelevant | both pinned to 3.12 |

---

## 1. Locked decisions

| # | Decision | Resolution |
|---|---|---|
| D1 | Distribution channel | git+URL install with token, mirroring llm-agent's existing `message_hub` / `django-fernet-encrypted-fields` pattern. No PyPI. |
| D2 | Repo + token | **Repo renamed to `henryle97/xrag`** before tagging v0.1.0. CI/dev installs reuse the existing `${CASTALK_GITHUB_TOKEN}` (it has read access). License: **MIT**. |
| D3 | Python floor | **xrag downgrades to `>=3.11`** to match llm-agent. Audit confirms zero 3.12-only syntax in xrag (see [`langchain-compat-audit.md` §2](../../../llm-agent/docs/langchain-compat-audit.md)). llm-agent does **not** bump Python. |
| D4 | langchain | **xrag is dual-compatible with langchain 0.2 and 0.3** (see [`langchain-compat-audit.md`](../../../llm-agent/docs/langchain-compat-audit.md)). llm-agent stays on `langchain==0.2.17`; xrag pyproject pins are loosened to `langchain>=0.2.17,<0.4`. No migration in llm-agent. |
| D5 | Package / import name | **`xrag`**. Distribution name in pyproject = `xrag`; consumers do `from xrag import run_rag_query`. |
| D6 | Tenant model | Caller-supplied via `X-Tenant-ID` header on llm-agent routes. Passed verbatim into `xrag` request models. (unchanged from Path A) |
| D7 | Vector store | Reuse llm-agent's existing Qdrant. Caller specifies `collection` per request. (unchanged) |
| D8 | Cutover scope | Purely additive. `app/flow/`, `app/core/event_manager/`, `app/core/dify/` chat code are untouched. (unchanged) |
| D9 | Auth on `/api/v1/rag/*` | Inherits whatever middleware llm-agent's FastAPI app already applies. (unchanged) |
| D10 | Async ingest UX | Phase-1 polling via `GET /api/v1/rag/documents/{id}`. Phase-2 RabbitMQ event `rag.document.ready`. (unchanged) |

---

## 2. Architecture

```
                         ┌──────────────────────────────────────┐
                         │  llm-agent (existing FastAPI, 3.12)  │
                         │                                      │
   external client ─────►│  app/api/endpoints.py                │
   POST /api/v1/rag/*    │     └─ include_router(rag_router) ◄──┼── only existing-code
                         │                                      │   change
                         │  app/core/rag/        ◄─── NEW       │
                         │   ├─ api/routes.py   (4 handlers)    │
                         │   ├─ api/schemas.py  (req/resp)      │
                         │   ├─ service.py      (xrag bridge)   │
                         │   ├─ config.py       (RagSettings)   │
                         │   ├─ registry/       (doc status)    │
                         │   └─ tests/                          │
                         │                                      │
                         │  imports:                            │
                         │    from xrag import (                │
                         │      run_ingest_pipeline,            │
                         │      run_rag_query,                  │
                         │      AppConfig, ...                  │
                         │    )                                 │
                         └──────────────┬───────────────────────┘
                                        │ in-process call
                                        ▼
                         ┌──────────────────────────────────────┐
                         │  xrag (installed wheel, NEW)         │
                         │   xrag/                              │
                         │     ├─ pipelines/                    │
                         │     ├─ core/{parser,chunker,...}     │
                         │     ├─ models/                       │
                         │     ├─ config/                       │
                         │     └─ __init__.py  (public API)     │
                         └──────────────┬───────────────────────┘
                                        ▼
                                 ┌─────────────┐
                                 │   Qdrant    │
                                 └─────────────┘
```

llm-agent owns the public surface (`/api/v1/rag/*`). `xrag` is a library — no FastAPI of its own.

---

## 3. Phase 0 — Library shaping in ir_v2

Single PR (or chain of small PRs) on `henryle97/fin-rag`. End state: `pip install xrag` works.

### 3.1 Rename `src/` → `xrag/`

Mechanical commit:

- `git mv src xrag`
- Find/replace `from src.` → `from xrag.` (≈50 sites)
- Find/replace `import src` → `import xrag`
- `pyproject.toml` `[tool.setuptools.packages.find] include = ["src*"]` → `["xrag*"]`
- `[project.scripts] rag-cli = "src.cli:app"` → `"xrag.cli:app"`
- Update `tests/` imports likewise

### 3.2 Project metadata

```toml
[project]
name = "xrag"
version = "0.1.0"
description = "RAG ingest + retrieval engine — section_table chunker, hybrid retrieval"
requires-python = ">=3.11"
readme = "README.md"
license = {text = "MIT"}

[project.urls]
Repository = "https://github.com/henryle97/xrag"

[tool.ruff]
target-version = "py311"
```

Replace the current `readme = "docs/plans.md"` with a real top-level README. The ruff `target-version` change is required so lint flags any future PEP 695 / 3.12-only syntax that would break the 3.11 floor. Add a top-level `LICENSE` file with the MIT text; SPDX `MIT` in `pyproject.toml`.

### 3.3 Public API surface — `xrag/__init__.py`

```python
"""xrag — RAG ingest + retrieval engine."""
from xrag.pipelines.ingest import run_ingest_pipeline
from xrag.pipelines.rag_query import run_rag_query
from xrag.models.ingest import (
    IngestRequest, IngestResult, IngestEvent,
    StageStarted, StageCompleted, SourceStarted,
    SourceCompleted, SourceFailed, SourceError, ProgressTick,
)
from xrag.models.result import RagQueryResult
from xrag.config.models import (
    AppConfig, ProviderConfig, RetrievalConfig,
    SourceConfig, IngestStage,
)
from xrag.config.loader import load_config_dict, load_config_yaml

__version__ = "0.1.0"
__all__ = [
    "run_ingest_pipeline", "run_rag_query",
    "IngestRequest", "IngestResult", "IngestEvent",
    "RagQueryResult",
    "AppConfig", "ProviderConfig", "RetrievalConfig", "SourceConfig", "IngestStage",
    "load_config_dict", "load_config_yaml",
    "__version__",
]
```

Internals (`xrag.core.*`, `xrag.pipelines.helpers`, etc.) remain importable but are **not** SemVer-contracted. Document this in the README.

### 3.4 Split deps into core + extras

Pins set wide on purpose: the lower bounds match llm-agent's current pins so installing xrag will not move any langchain version (see [`langchain-compat-audit.md`](../../../llm-agent/docs/langchain-compat-audit.md)).

```toml
[project]
dependencies = [
    "pydantic>=2.7.0",
    "pydantic-settings>=2.4.0",
    "PyYAML>=6.0.2",
    "python-dotenv>=1.0.1",
    "openai>=1.0.0",
    "langchain>=0.2.17,<0.4",
    "langchain-core>=0.2.43,<0.4",
    "langchain-openai>=0.1.22,<0.4",
    "qdrant-client>=1.12.0",
    "rank-bm25>=0.2.2",
    "unstructured[docx]>=0.22.0",
    "boto3>=1.34.0",
]

[project.optional-dependencies]
parser-unstructured-local-pdf = ["unstructured[pdf]>=0.22.0"]
parser-unstructured-local = ["xrag[parser-unstructured-local-pdf]"]
parser-unstructured = ["xrag[parser-unstructured-local-pdf]"]
rerank-cohere = ["cohere>=5.11.0"]
eval = ["ragas>=0.2.0", "pyarrow>=23.0.1"]
cli = ["typer>=0.12.3"]
chroma = ["chromadb>=0.6.0"]
all = ["xrag[parser-unstructured-local-pdf,rerank-cohere,eval,cli,chroma]"]

[dependency-groups]
dev = ["pytest>=8.3.0", "ruff>=0.11.13", "pre-commit>=3.8.0"]
```

llm-agent installs `xrag[rerank-cohere]` for the hosted Unstructured API path.
Base installs keep lightweight local parsing. Only local PDF/OCR workers add
`xrag[parser-unstructured-local-pdf]`, which avoids dragging `torch` and CUDA
wheels into every consumer environment.

### 3.5 Carve non-library code out of the wheel

Modules to move out of `xrag/` and into a top-level `tools/` directory (excluded from packaging):

- `xrag/cli.py` → keep but lazy-import typer; only callable when `[cli]` extra installed
- `xrag/core/dataset_generation/` → `tools/dataset_generation/`
- `xrag/core/eval_dataset/` → `tools/eval_dataset/`
- `xrag/core/evaluation/` (ragas) → `tools/evaluation/`
- `xrag/pipelines/eval_run.py`, `eval_create_dataset.py`, `dataset_peek.py`, `chunk_eda.py`, `parser_review.py`, `rag_baseline.py` → `tools/pipelines/`
- All `*_review.py` HTML viewers → `tools/review/`

`tools/` keeps shipping with the source repo (so `make eval` still works for benchmark runs) but is excluded from `setuptools.packages.find` — never lands in the wheel.

### 3.6 Resource files audit

Grep for `Path(__file__).parent / ...` and any `open(...)` of relative paths. Anything the engine reads at runtime must be in `[tool.setuptools.package-data]`. Audit prompts, default templates, language tables.

### 3.7 Public-API contract test

`tests/contract/test_public_api.py`:

1. Imports `xrag`, asserts `xrag.__all__` matches the list in §3.3 exactly.
2. Builds a `mvp3-shaped AppConfig` programmatically (no YAML), runs ingest on a 1-page test docx, runs `run_rag_query` against the result, asserts ≥1 scored chunk with non-empty text. This reproduces the shape of the dev run at `experiments/eval/rag-ir-mvp3-all-docs-20260426-1658/`.

This test is the gate for tagging v0.1.0.

### 3.8 Build & verify the wheel locally

```bash
uv build                               # → dist/xrag-0.1.0-py3-none-any.whl
uv venv --python 3.12 /tmp/xrag-test
/tmp/xrag-test/bin/uv pip install \
    "/data/lucas/projects/rag/ir_v2/dist/xrag-0.1.0-py3-none-any.whl[rerank-cohere]"
/tmp/xrag-test/bin/python -c "from xrag import run_rag_query, run_ingest_pipeline; print('ok')"
```

Run the contract test against the **installed wheel**, not the source tree, to catch packaging bugs.

### 3.9 Tag release

- Rename GitHub repo: `henryle97/fin-rag` → `henryle97/xrag` (Settings → Rename — GitHub auto-redirects old URLs).
- Push commits.
- Tag `v0.1.0`, push tag.
- README install snippet:
  ```toml
  "xrag[rerank-cohere] @ git+https://${CASTALK_GITHUB_TOKEN}@github.com/henryle97/xrag.git@v0.1.0"
  ```

### 3.10 CI setup (new)

CI does not exist on `henryle97/fin-rag` today — set up GitHub Actions in this Phase. Minimum jobs:

1. **Lint**: `make lint` on push/PR.
2. **Unit tests**: `make unit-test` on push/PR.
3. **Contract test (matrix)**: 2×2 — Python {3.11, 3.12} × langchain {`==0.2.17` pin matching llm-agent, `>=0.3.0` latest}. Runs the wheel-install gate from §3.7. See [`langchain-compat-audit.md` §4](../../../llm-agent/docs/langchain-compat-audit.md).
4. **Build wheel**: on tag push, run `uv build` and attach `.whl` to the GitHub Release.

Workflow lives at `.github/workflows/ci.yml`. Secrets: none required for CI itself — public ops only. The `CASTALK_GITHUB_TOKEN` is consumed by *llm-agent's* CI when installing the xrag wheel, not by xrag's own CI.

### 3.11 Phase 0 budget

| Step | Hours |
|---|---|
| 3.1 Rename | 2 |
| 3.2 Metadata + LICENSE | 0.5 |
| 3.3 Public API surface | 1 |
| 3.4 Deps + extras | 1 |
| 3.5 Carve non-lib code | 2 |
| 3.6 Resource audit | 1 |
| 3.7 Contract test | 2 |
| 3.8 Wheel verify | 1 |
| 3.9 Repo rename + tag | 1 |
| 3.10 CI setup | 2 |
| **Total** | **~14h** |

---

## 4. Phase 1 — llm-agent integration

### 4.1 Pre-reqs: none

With D3 (Python 3.11 floor for xrag) and D4 (langchain dual-compat), there are **no preceding PRs**. llm-agent's current Python and langchain versions install xrag as-is.

### 4.2 Add `xrag` dep

```toml
"xrag[rerank-cohere] @ git+https://${CASTALK_GITHUB_TOKEN}@github.com/henryle97/xrag.git@v0.1.0"
```

For local dev, document `uv pip install -e ../ir_v2` in `llm-agent/CLAUDE.md`.

### 4.3 New module `app/core/rag/`

```
app/core/rag/
├── __init__.py             # exports router + RagSettings
├── api/
│   ├── routes.py           # FastAPI router, /api/v1/rag/*
│   └── schemas.py          # Pydantic v2 request/response models
├── service.py              # bridge: builds xrag.AppConfig from request, calls xrag.run_*
├── config.py               # RagSettings (env_prefix="RAG_")
├── registry/               # document_id → status (Phase 1: Django ORM model)
│   ├── models.py
│   └── repo.py
└── tests/
    ├── test_routes.py      # FastAPI TestClient + xrag stubbed via monkeypatch
    ├── test_service.py
    └── conftest.py
```

**Wire contract:** identical to `api/apis_design.md` §3 — endpoints, error envelope (`{error: {code, message, request_id}}`), state machine (`pending → parsing → chunking → indexing → ready | failed`), caller-supplied `tenant_id` (header) and `collection` (form/body field), pagination cursor on chunks. The work in `api/apis_design.md` is fully reusable — only the implementation moves from "remote service" to "in-process service module."

**`service.py`** is the only meaningful new code (~150 LOC):

```python
class RagService:
    def __init__(self, settings: RagSettings, registry: DocumentRegistry):
        self._settings = settings
        self._registry = registry

    async def ingest(
        self,
        *,
        file: UploadFile,
        tenant_id: str,
        collection: str,
        external_id: str | None,
        metadata: dict | None,
    ) -> DocumentResponse:
        # 1. Persist upload to settings.upload_dir
        # 2. Build xrag.AppConfig from RagSettings + per-request fields
        # 3. Insert registry row (status=pending)
        # 4. Schedule run_ingest_pipeline via FastAPI BackgroundTasks
        # 5. Return DocumentResponse
        ...

    async def query(self, *, query: str, tenant_id: str, collection: str,
                    filter: dict | None, top_k: int, rerank: bool) -> RetrievalResponse:
        cfg = self._build_query_config(tenant_id, collection, filter, top_k, rerank)
        result: RagQueryResult = xrag.run_rag_query(query, cfg)
        return self._to_response(result)
```

No business logic in routes.py beyond DTO mapping + service call.

### 4.4 Async ingest

**Phase 1:** FastAPI `BackgroundTasks` + Django-ORM-backed `DocumentRegistry`. Status updates flow via `xrag`'s `IngestEvent` callback (`req.on_event=...`) — the registry persists each `StageStarted` / `StageCompleted` / `SourceFailed`.

**Phase 2 (deferred):** Replace `BackgroundTasks` with llm-agent's existing RabbitMQ. `xrag.run_ingest_pipeline` runs in a worker; on success the worker publishes `rag.document.ready`.

### 4.5 One-line existing-code change in `endpoints.py`

```python
# app/api/endpoints.py
from app.core.rag import router as rag_router
...
app.include_router(rag_router)
```

That is the *only* edit to existing llm-agent code outside the new `app/core/rag/` module and the two pre-req migration PRs.

### 4.6 `.env.example` additions

```
# xrag (RAG engine library)
RAG_UPLOAD_DIR=/var/lib/llm-agent/rag/uploads
RAG_QDRANT_URL=http://qdrant:6333
RAG_DEFAULT_EMBED_MODEL=text-embedding-3-small
RAG_DEFAULT_GEN_MODEL=gpt-4.1-nano
RAG_INGEST_MAX_CONCURRENCY=2
```

Self-contained, does not piggyback on `EventManagerConfig`.

### 4.7 Verification

Reproduce the dev-run shape via the new API end-to-end:

1. `POST /api/v1/rag/documents` with `data/raw/ir_document/F1-file.docx` → status reaches `ready` within 2 minutes.
2. `POST /api/v1/rag/retrievals` with the 87-question testset queries → assert top-line metrics match `experiments/eval/rag-ir-mvp3-all-docs-20260426-1658/summary.txt` within noise:
   - `deterministic.retrieval_hit ≥ 0.99`
   - `deterministic.recall_at_10 ≥ 0.97`
   - `deterministic.mrr_at_10 ≥ 0.74`
3. Negative paths: missing `X-Tenant-ID` → 422; bad collection → 404 `collection_not_found`; engine raises → 500 with `request_id` propagated.

### 4.8 Phase 1 budget

| Step | Hours |
|---|---|
| 4.2 Add xrag dep | 0.5 |
| 4.3 `app/core/rag/` module | 6 |
| 4.4 Async ingest + registry | 3 |
| 4.5 Wire endpoints.py | 0.5 |
| 4.7 Verification | 3 |
| **Total Phase 1** | **~13h** |

No pre-reqs. Total end-to-end including Phase 0: **~24h** (down from ~34h after dropping both the langchain migration and the Python bump).

---

## 5. Phase 2 — deferred

- Switch `BackgroundTasks` → RabbitMQ workers; emit `rag.document.ready`.
- Per-tenant rate limiting in `RagService`.
- Generation API (currently only ingest + retrieval are exposed).
- Editable-install dev workflow documentation in llm-agent CLAUDE.md.
- `xrag` v0.2.0 with reranker-cohere as core (not extra) once memory budget audit allows.

---

## 6. Cutover & rollback

Trivial — purely additive.

| Stage | Trigger | Rollback |
|---|---|---|
| PR-1 (`xrag` dep + `app/core/rag/`) | merge | revert; new endpoints disappear, no other code path affected |
| PR-2 (`include_router`) | merge | revert; routes deregister, `app/core/rag/` stays unused |

**Acceptance gate** (any failure blocks merge):

1. V1 chat (`app/flow/components/chat/chatllm.py`) and V2 chat (`app/core/event_manager/...`) regression suites pass — confirms langchain 0.2 is unaffected.
2. `POST /api/v1/rag/retrievals` reproduces the mvp3 metrics within noise (§4.7 #2).
3. Killing Qdrant returns 502 from RAG endpoints; existing endpoints unaffected.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| xrag uses a langchain API that *looks* identical on 0.2 and 0.3 but behaves differently (e.g. pydantic v1 vs v2 internals) | xrag CI matrix runs Python {3.11, 3.12} × langchain {0.2.17, 0.3.x} — all four cells must pass the contract test. |
| A future xrag commit accidentally introduces 3.12-only syntax | Ruff `target-version = "py311"` enforces — `UP006` / `UP007` / etc. flag PEP 695 generics on lint. Caught pre-merge. |
| Local parser dependencies pull `torch` and large CUDA wheels into every environment | Keep hosted Unstructured API support and lightweight local parsing in the base install, and gate local PDF/OCR parsing behind `xrag[parser-unstructured-local-pdf]`. |
| Two-repo iteration tax | Editable install (`uv pip install -e ../ir_v2`) for local dev. Tagged versions only for PR/CI. CHANGELOG in xrag. |
| `xrag` private API import in llm-agent | Lint rule: only `from xrag import X` at module level; no `from xrag.core.* import *`. Reviewer-enforced; no automated check yet. |
| Resource files missed in package_data | Wheel-install contract test (§3.7) catches this — runs against installed wheel, not source. |
| Registry row drift if process crashes mid-ingest | Phase-1 acceptable (small fleet, low traffic); Phase-2 RabbitMQ + idempotent jobs fix it properly. |

---

## 8. What this plan does **not** cover

- Generation API surface beyond `run_rag_query` (Phase 2 of xrag's plan).
- **Any modification to existing llm-agent business logic.** Chat flow, V2 event_manager retrieval, Dify integration, avatar onboarding consumers — none touched. (Earlier draft scoped a langchain 0.3 migration; that pivot is dropped — see D4.)
- Migration of historical V1 documents from `app/flow`'s Qdrant data into xrag — separate plan when needed.
- Real-time streaming retrieval.
- Auth on `/api/v1/rag/*` endpoints — inherits llm-agent's existing FastAPI middleware.

---

## Appendix A — file path reference

**xrag (engine, NEW work in `henryle97/xrag`):**
- `xrag/` — renamed from `src/`, public + internal modules
- `xrag/__init__.py` — public API (§3.3)
- `xrag/pipelines/ingest.py:49` — `run_ingest` (renamed from `run_ingest_pipeline`)
- `xrag/pipelines/rag_query.py:36` — `run_rag` (renamed from `run_rag_query`)
- `xrag/models/ingest.py` — `IngestRequest`, `IngestResult`, `IngestEvent` (existing)
- `xrag/config/models.py` — `AppConfig` (existing)
- `tools/` — non-library code (CLI, eval, dataset-gen, HTML viewers) — kept in repo, excluded from wheel
- `pyproject.toml` — name/version/extras (§3.2, §3.4)
- `tests/contract/test_public_api.py` — wheel-install gate (§3.7)
- `README.md` — install snippet, public API reference

**llm-agent (consumer, NEW + 3 existing-file edits):**
- `app/core/rag/` — NEW module (routes, service, config, registry, tests)
- `app/api/endpoints.py` — `app.include_router(rag_router)` (1 line)
- `pyproject.toml` — `xrag` dep added (PR-1). Python and langchain pins **not** changed.
- `.env.example` — `RAG_*` block

---

**Next action:** confirm this plan; then start Phase 0.1 (rename `src/` → `xrag/`) on a feature branch in this repo.
