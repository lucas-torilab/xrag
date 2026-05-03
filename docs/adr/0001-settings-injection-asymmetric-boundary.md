# ADR 0001 — Settings injection across an asymmetric boundary

- **Status**: Accepted
- **Date**: 2026-05-03
- **Issue**: [#19](https://github.com/henryle97/xrag/issues/19)

## Context

`xrag` exposes `XragClient` (the public class is named `Xrag`) and
`IngestRequest` as the entry points for SDK consumers and a backend
service that needs per-tenant credentials.

Before this ADR, the contract for where `Settings` lived was
inconsistent. `IngestRequest.settings` and `run_indexing_pipeline`
already accepted a `Settings | None` and resolved it via
`get_settings()`, but the eleven adapters and seven factories below
those entry points reached for the process-wide `get_settings()`
themselves. The most concrete failure: the `Xrag._get_qdrant_client`
builder read `qdrant_api_key` from the global regardless of what was
passed at the public surface, so per-tenant Qdrant credentials never
took effect.

For multi-tenant backend usage this is a load-bearing bug: tenant A's
request can be served from tenant B's Qdrant cluster if the global
happens to have B's key.

## Decision

`Settings` is an explicit parameter that flows from the public surfaces
into every factory and adapter that needs it. The boundary is
**asymmetric**:

- **Above the boundary**, the parameter is optional. `None` falls back
  to env-derived defaults so casual CLI / REPL usage keeps working
  unchanged.
- **Below the boundary**, it is mandatory. No default, no fallback —
  it is impossible for an inner adapter to silently read a stale
  global.

The five role-classes that sit on the boundary are enumerable:

1. CLI command function bodies in `xrag/cli.py`.
2. The `Xrag.__init__` constructor.
3. The `IngestRequest` model.
4. Every `run_*` pipeline entry point in `xrag/pipelines/`.
5. The `_progress_logger`-style scripts under `scripts/` that act as
   alternate CLI surfaces.

These accept `Settings | None`; everything below them accepts a
required `Settings`.

`Settings` itself is unchanged structurally. Same fields, same
`@lru_cache` on `get_settings()`. The structural conflation of
credentials, operational config, and tuning defaults is preserved
deliberately — the per-adapter usage that this change makes visible
in constructor signatures is the data the structural-split follow-up
will use to derive `Credentials` / `OperationalConfig` / `Tuning`
groupings.

## Consequences

**Wins.**

- A backend integrator can hand `Xrag(settings=tenant_settings)` and
  trust that every nested client honors what arrived.
- The dependency graph is auditable in constructor signatures; a
  reviewer can trace credential flow at review time without running
  the code.
- The unit suite no longer monkey-patches `get_settings()` — tests
  pass `Settings(...)` directly via the `fake_settings` fixture in
  `tests/unit/conftest.py`. Test ordering and `lru_cache` state can
  no longer affect outcomes.
- Lint-level enforcement (forbid `get_settings()` outside the
  enumerable boundary list) is now feasible if we want it later. Not
  introduced today.

**Costs.**

- About 30 constructor signatures and ~40 call sites changed in one
  PR. Mechanical, but a large diff.
- `Settings` is still monolithic — every below-boundary adapter takes
  the full bag even when it only needs one field. The structural
  split is the documented follow-up.

## Alternatives considered

**Per-provider credential bundles** (e.g. `QdrantCredentials`,
`OpenAICredentials`) at every adapter constructor.
*Rejected for now.* Requires reading every adapter's settings
usage to derive the right grouping; doing it before this PR's seam
makes that usage visible in signatures would amount to guessing. The
per-adapter signature audit this PR enables is the prerequisite.

**Strict-everywhere migration** — `Settings` required at every public
surface, including `Xrag()` and `from_env()`.
*Rejected.* Breaks the casual `Xrag()` no-args path and the CLI flow
that relies on `.env` defaults. Adds ceremony to single-tenant local
usage with no benefit.

**Optional everywhere with fallback** — every layer accepts
`Settings | None` and falls back via `or get_settings()`.
*Rejected.* That is the status quo and the bug.

**Callable `SecretsProvider`** abstraction for Vault-backed lookup.
*Rejected for now.* Nothing today drives it. The current `Settings`
shape doesn't preclude a future `SecretsProvider`; introducing it
without a real driver is YAGNI.

**Per-subsystem PR sequencing** — split the change into a series of
PRs, one subsystem at a time.
*Rejected.* The contract is asymmetric: the boundary either holds
end-to-end or it doesn't. A half-converted state would re-introduce
the silent-reach bug at every still-unconverted seam, with no
mechanism to detect that. The diff is large but internally coherent.

## Trigger for the structural-split follow-up

Read each adapter constructor's `settings` usage and tabulate which
`Settings` fields it actually touches. When the per-provider grouping
is obvious from that data, file a follow-up issue to introduce the
new types and migrate. Until then, this monolithic `Settings` plus
the asymmetric boundary is the stable contract.

The legitimate callers of `get_settings()` after this change are:

- CLI command function bodies (one resolve-once at the top of each
  command).
- `Xrag.__init__` and its `from_*` factories (boundary fallback).
- The `run_*` pipeline entry points (boundary fallback).
- `IngestRequest`-handler functions resolving `req.settings or
  get_settings()`.

That is the allowlist for any future lint-level enforcement.
