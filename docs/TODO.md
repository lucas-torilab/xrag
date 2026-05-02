# TODO — open work

Single source of truth for **open** work items. Each row links out to a
detail plan in [`sub-plans/`](sub-plans/) when one exists; the GitHub
issue column links to the public spec when the task originated there.

Status lifecycle: `open → in_progress → done` (or `blocked` / `wontfix`
mid-flight). Update status as part of the work — see CLAUDE.md
"TODO maintenance" for the rule. `done` rows and their detail files
are deleted; git history is the audit trail.

## Conventions

- **Status**: `open` (not started) · `in_progress` (actively worked) ·
  `blocked` (waiting on a listed dependency) · `done` (shipped, awaiting
  cleanup) · `wontfix` (rejected with rationale).
- **Priority**: `high` (next up) · `medium` (soon) · `low` (polish).
- **ID prefix**: `LIB-NN` library/CLI/pipelines · `SDK-NN` xrag/client
  SDK · `INT-NN` integration tests.
- **Detail**: link to `sub-plans/<topic>.md` for the full plan
  (acceptance criteria, TDD steps, files touched). May be `—` for
  small tasks that don't warrant a detail doc.
- **Issue**: GitHub issue number when the task originated as a public
  feature request. May be `—` for purely-internal cleanup.

---

| ID | Title | Detail | Issue | Priority | Status |
|---|---|---|---|---|---|
| SDK-07 | Expose ingest progress events on `documents.ingest()` | [plan](sub-plans/sdk-ingest-event-handler.md) | [#4](https://github.com/henryle97/xrag/issues/4) | medium | open |
| SDK-05 | Lock `_get_qdrant_client` against concurrent first-call | [plan](sub-plans/qdrant-client-lock.md) | — | low | open |
| SDK-06 | Type-based error classification (drop string heuristics) | [plan](sub-plans/type-based-error-classification.md) | — | low | open |
| LIB-07 | `SimpleRetriever.warmup` error logging | [plan](sub-plans/simple-retriever-warmup-logging.md) | — | low | open |
| LIB-08 | YAML provider-name validation in config loader | [plan](sub-plans/yaml-provider-name-validation.md) | — | low | open |
| SDK-08 | Sync entry point for `Xrag` client (trigger-gated) | [plan](sub-plans/sync-sdk-support.md) | — | low | open |

## See also

- [`sub-plans/indexing-backlog.md`](sub-plans/indexing-backlog.md) —
  backlog items with trigger conditions (B10 retrieve-token
  optimization, B1–B9 indexing experiments). Different lifecycle: do
  not promote without a measured trigger firing.
- [`sub-plans/library-cleanup-plan.md`](sub-plans/library-cleanup-plan.md) —
  origin of many `LIB-*` tasks.
- [`sub-plans/xrag-client-cleanup-plan.md`](sub-plans/xrag-client-cleanup-plan.md) —
  origin of many `SDK-*` tasks.
