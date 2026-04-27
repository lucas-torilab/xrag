# xrag client status

**Status:** active
**Updated:** 2026-04-27
**Scope:** implementation status for the v0.2 `xrag` client branch relative to `main`

This document tracks concrete implementation issues found during review of the
new `Xrag` client surface. When an item is implemented, update its status in
the same change.

## Qdrant URL wiring

**Short desc:** `Xrag(qdrant_url=...)` does not reliably use the provided URL.
**Status:** resolved (2026-04-27)

- `xrag/core/vector_store/factory.py` now reads `config.options['url']` /
  `['api_key']` first and only falls back to `get_settings().qdrant_url` when
  the option is absent.
- Test: `tests/unit/test_vector_store.py::test_build_vector_store_qdrant_honors_config_url`.

## Default artifacts dir + keep_artifacts cleanup

**Short desc:** `documents.ingest()` fails on the default client path,
and `keep_artifacts=` was unwired.
**Status:** resolved (2026-04-27)

- `Xrag._resolve_artifact_dir(per_call)` returns `(path, was_ephemeral)`.
  Per-call ephemeral tempdirs (no per-client caching) so cleanup applies
  per ingest. Order: per-call > client-level > fresh `tempfile.mkdtemp`.
- `_build_app_config` no longer passes `None` into `PipelineConfig`.
- `documents.ingest` resolves once, runs ingest in a try/finally, and
  applies the spec §5.4 cleanup matrix in `_should_keep_artifacts`.
  When the dir is kept, `Document.metadata['artifacts_dir']` is set;
  absent otherwise.
- Tests: `tests/unit/test_keep_artifacts.py` (6 matrix cells),
  `tests/unit/test_client_ingest_cleanup.py` (8 end-to-end with stubbed
  `run_ingest`).

## Hybrid retrieval tenant filter

**Short desc:** hybrid BM25 retrieval is not scoped by tenant or request filter.
**Status:** resolved (2026-04-27)

- `xrag/core/retrieval/hybrid.py` applies the request filter
  (`options['filter']`) to the BM25 candidate pool before RRF fusion.
- New helper `_chunk_matches_filter` mirrors Qdrant's `must`-filter
  semantics (scalar = equality, list = IN). Empty filters and None
  values are treated as match-anything to stay compatible with the
  existing dense leg.
- Vector-only fallback now also fires when the filter eliminates every
  BM25 candidate.
- Tests: `tests/unit/test_retrieval_hybrid.py::test_bm25_leg_excludes_other_tenants`
  and four sibling tests.

## Retriever cache invalidation

**Short desc:** ingest and delete do not invalidate cached hybrid retrievers.
**Status:** resolved (2026-04-27)

- `Xrag._invalidate_retrievers(collection)` drops cached entries whose
  first key element matches.
- Called from `documents.ingest`, `documents.index_chunks`, and
  `documents.delete` — failed writes preserve the cache so the BM25
  snapshot stays consistent with the vector store.
- Tests: `test_index_chunks_invalidates_retriever_cache_for_collection`,
  `test_delete_invalidates_retriever_cache_for_collection`,
  `test_failed_delete_keeps_retriever_cache`.

## Public chunk text mapping

**Short desc:** retrieval and RAG results can drop chunk text.
**Status:** resolved (2026-04-27)

- `to_scored_chunk` now reads `payload['content']` first and falls back
  to `payload['text']`. Qdrant payloads written by the ingest pipeline
  use `content`; the public-facing key remains accepted so any provider
  already using it keeps working.
- Test: `tests/unit/test_chunk_convert.py::test_reads_content_key_used_by_qdrant_payloads`.

## external_id conflict detection

**Short desc:** `XragDocumentConflict` was declared but never raised.
**Status:** resolved (2026-04-27)

- `Xrag._check_external_id_conflict(tenant_id, collection, external_id)`
  raises `XragDocumentConflict` (`code="external_id_conflict"`) when a
  doc with the same `external_id` already exists in this client's
  in-process registry under the same `(tenant_id, collection)`.
- Wired into `documents.ingest` and `documents.index_chunks` — fail
  fast before any embedding / Qdrant calls.
- Documented as a best-effort guard: persistent uniqueness lives in
  the wire-API consumer's registry; a process restart clears the
  guard.
- Tests: `tests/unit/test_external_id_conflict.py` (7 tests covering
  uniqueness, multi-tenant isolation, multi-collection isolation, and
  fail-fast behaviour in `index_chunks`).

## Local Qdrant ingest config

**Short desc:** local-file Qdrant mode is not fully wired through ingest config.
**Status:** resolved (2026-04-27)

- `_build_app_config` emits `options['path']` when the client was built
  with `qdrant_path=`, otherwise `options['url']` — never both.
- `from_app_config` now reads either `cfg.vector_store.options['url']`
  or `['path']` (and respects `XRAG_QDRANT_URL` / `XRAG_QDRANT_PATH`
  env vars).
- Tests: `tests/unit/test_client_app_config.py` (3 tests covering
  url-mode, path-mode, and `from_app_config` path-only round-trip).

## Tenant-bound API contract mismatch

**Short desc:** `XragTenant` is documented as hiding `tenant_id`, but the
returned resource methods still expose the kwarg and silently ignore it.
**Status:** open

- `docs/sub-plans/xrag-public-api.md` §5.4 says methods on
  `XragTenant` do not expose `tenant_id` at all.
- Current implementation returns the same generic resource classes from
  `tenant.documents`, `tenant.retrievals`, and `tenant.rag`, so the
  signatures still include `tenant_id=...`.
- Runtime behavior uses `bound_tenant or tenant_id`, so an explicitly
  supplied `tenant_id` is accepted but has no effect.
- User impact: the API shape is misleading in IDEs and type hints;
  callers can believe they are overriding tenancy when they are not.

## from_app_config parity gap

**Short desc:** `Xrag.from_app_config(cfg)` claims to mirror client-level
fields from `AppConfig`, but currently forwards only a subset.
**Status:** open

- The constructor docstring currently implies parity with `Xrag(...)`.
- Implementation forwards Qdrant location, embedding, generation,
  reranker, and retrieval defaults only.
- It does not currently preserve client-facing settings such as
  `parser`, `chunker`, `enrichment`, `artifacts_dir`, `upload_dir`, or
  `tracing`.
- User impact: callers who load YAML and then switch to the high-level
  client can get materially different ingest behavior from the same
  config.

## Process-local document registry leaks into public semantics

**Short desc:** `documents.get`, `documents.list_chunks`, and
`documents.delete` look like persistent document-store operations but
actually depend on this client's in-memory registry.
**Status:** open

- `documents.ingest` / `documents.index_chunks` register returned docs in
  `Xrag._doc_registry`.
- `documents.get`, `documents.list_chunks`, and `documents.delete` use
  that registry as the source of truth instead of resolving against the
  vector store alone.
- After a process restart, a fresh `Xrag(...)` cannot manage a document
  that was previously ingested even if the chunks still exist in Qdrant.
- User impact: the surface feels more persistent than it really is,
  especially for library consumers who instantiate a fresh client per
  request or per script.

## Premature public config_overrides surface

**Short desc:** `rag.ask(..., config_overrides=...)` is publicly exposed
before the parameter is implemented.
**Status:** open

- The method signature accepts `config_overrides`, but the current
  implementation ignores it and always derives retrieval behavior from
  `self._retrieval_defaults`.
- README / API plan already place per-call `config_overrides` in a later
  phase (`v0.4`), so the implementation surface is ahead of the actual
  behavior.
- User impact: calls succeed while silently ignoring supplied overrides,
  which is worse than raising `NotImplementedError` or omitting the
  argument until it works.
