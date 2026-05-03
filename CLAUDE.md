# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Development

Package manager is **uv** (not pip). All commands go through `uv run` or Makefile targets.

```bash
uv sync                    # Install/lock dependencies
make lint                  # Ruff check
make format                # Ruff format
make check                 # Lint + compileall
make unit-test             # pytest tests/unit -q   (hermetic; runs in CI)
make integration-test      # pytest tests/integration -q  (network; not in CI)
make precommit-install     # Install pre-commit hooks (ruff auto-fix)
```

Run a single test file:
```bash
uv run pytest tests/unit/test_config.py -q
```

**Test layout:** `tests/unit/` is hermetic — every test must run offline,
using mocks/fakes/stubs for any provider client (OpenAI, Qdrant, Cohere,
LangSmith). Tests that need real network calls go in `tests/integration/`
and use the `requires_network` / `requires_qdrant` / `requires_openai`
pytest markers; see `tests/integration/README.md` for the convention.
The unit suite is what gates CI and PRs; integration tests are run on
demand by humans with the right env set.

Run the CLI:
```bash
uv run python -m xrag.cli --help
uv run python -m xrag.cli parser --config configs/baseline.yml --pretty
```

**Post-change checklist:** Always run `make lint` and `make unit-test` after changes. Also run a live CLI verification when the change affects CLI behavior or pipeline output.

## Architecture

**Config-driven RAG pipeline CLI** (`rag-cli`) built with Typer, Pydantic, and a provider-based plugin system.

### Core Pattern: Provider Subsystems

Each subsystem in `xrag/core/` follows the same three-file pattern:
- `base.py` — abstract interface (e.g., `BaseParser`, `BaseChunker`)
- `factory.py` — builds the concrete provider from config
- `<provider>.py` — implementation (e.g., `unstructured.py`, `ragflow.py`)

Provider names in YAML configs map directly to filenames: `parser.provider: unstructured` → `xrag/core/parser/unstructured.py`.

Current subsystems under `xrag/core/`: `parser/`, `convert/`, `chunker/`, `enrichment/`, `embedding/`, `vector_store/`, `retrieval/`, `reranker/`, `generation/`, `tracing/`, `artifact_store/`, `common/`.

### Pipelines

`xrag/pipelines/` contains thin orchestration layers that:
1. Load config → Pydantic models (`xrag/config/models.py`)
2. Build subsystem instances via factories
3. Chain stages and persist artifacts via `ArtifactStore`

Each pipeline returns a typed result from `xrag/models/result.py`.

### Config System

- YAML files in `configs/` define runtime behavior (parsed by `xrag/config/loader.py`)
- Pydantic models in `xrag/config/models.py` validate all config shapes
- Environment secrets (e.g., `UNSTRUCTURED_API_KEY`, `OPENAI_API_KEY`) loaded from `.env` via pydantic-settings (`xrag/config/settings.py`)
- **Settings injection — asymmetric boundary.** The orchestration
  boundary (CLI command bodies, `Xrag.__init__`, `IngestRequest`,
  every `run_*` pipeline entry point) accepts `Settings | None` and
  falls back to `get_settings()` when `None`. Everything below that
  boundary — every factory (`build_*`) and every adapter constructor
  in `xrag/core/**` — takes `Settings` as a **required keyword-only
  argument**. Below-boundary code never calls `get_settings()`; it
  uses what was supplied. New adapters and factories must follow the
  same shape. See [`docs/adr/0001-settings-injection-asymmetric-boundary.md`](docs/adr/0001-settings-injection-asymmetric-boundary.md) for the rationale and rejected alternatives.

### CLI Entry Point

`xrag/cli.py` defines all commands via Typer. Installed as `rag-cli` script.

| Command | Description |
|---|---|
| `convert` | Convert raw files (PDF → images, etc.) |
| `parser` | Parse a document via Unstructured and write normalized elements |
| `parser review` | Open parsed elements in a browser-based HTML viewer |
| `parser preprocess` | Post-process and clean raw parser output |
| `chunk prepare` | Build structured chunks from normalized elements |
| `chunk review --input <chunks.json>` | Generate a self-contained HTML chunk browser (type filter, search, detail view with rendered tables) |
| `dataset peek` | Inspect downloaded benchmark datasets (FinanceBench, etc.) |
| `indexing --input <chunks.json>` | Embed chunks and upsert into vector store |
| `delete-collection --config <yaml>` | Delete the vector-store collection named by the config (`--collection` to override the name, `--yes` to skip confirmation) |
| `ingest --config <yaml>` | Run parser → preprocess → chunk → index end-to-end from one config; leaves the vector-store collection ready for retrieve+generate |
| `query` | One-shot RAG query against an indexed collection |
| `eval create-dataset --input <chunks.json>` | Generate a QA testset from chunk artifacts (template provider) |
| `eval review --input <testset.jsonl> [--chunks <chunks.json>]` | Self-contained HTML browser for auditing a testset (filters by difficulty / reasoning_type / doc_id, inlines evidence chunk content when `--chunks` supplied) |
| `eval run --dataset <financebench\|testset>` | End-to-end RAG eval: retrieve → generate → score (RAGAS + deterministic metrics) |
| `eval preview --input <run-dir>` | React+JSX page for an eval run: headline metrics, fail-bucket pivot (mirrors fail-case taxonomy), `fail_cases.md` block, per-question table with click-to-expand. See [`docs/preview_command.md`](docs/preview_command.md) for all preview/review commands. |

### Programmatic ingestion (backend integration)

The `ingest` CLI command is a thin shim over `run_ingest` in
`xrag/pipelines/ingest.py`. A backend service can import it directly and
build `AppConfig` from a request body — no YAML required. Inputs and
outputs are typed via `IngestRequest` / `IngestResult` in
`xrag/models/ingest.py`; pass `on_event` to receive `IngestEvent`s
(stage transitions, per-source progress, batch ticks) for streaming UX.
See `docs/sub-plans/ingest-module-plan.md` for the full design.

## Code Style

- Python 3.11+, ruff line-length 100, double quotes, 4-space indent
- Pydantic models (not dataclasses) for config and domain data,
  **including parameter-object bundles** (e.g. `RagStack` collecting
  providers + per-call configs). When the bundle holds opaque
  non-Pydantic types (provider instances, third-party clients), use
  `model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)`
  rather than reaching for `@dataclass`. Pydantic still enforces the
  field-presence contract; `arbitrary_types_allowed` only relaxes
  inner-type validation, which we don't have for ABCs anyway.
- Google-style docstrings on all functions and classes. Use the Google Python
  style guide shape as the canonical format, matching popular Google-maintained
  Python open source projects.
- Docstring format rules:
  - First line is a short summary sentence ending with a period.
  - Multi-line docstrings use a blank line after the summary.
  - Use only these section headers when needed: `Args:`, `Returns:`,
    `Raises:`, `Yields:`.
  - Parameters are listed in signature order as `name: description`.
  - `Returns:` and `Yields:` should state the returned object or type and the
    caller-visible meaning.
  - Prefer behavior and contract over internal step-by-step narration.
  - Do not include empty or placeholder sections.
- `data/artifacts/` is generated output — never commit it.

## Plan before implementation

For any task pulled from `docs/TODO.md` or any
non-trivial feature work, produce a plan **before writing code** and
get the user's acceptance on it. Plans live in chat, not in files —
the task tracker already holds the durable spec; the plan is the
agreement on *how* before the diff lands.

A plan must cover, in this order:

1. **Goal.** 1–2 sentences naming what changes and why. Mirror the
   task tracker entry's "Why" line.
2. **Solution overview.** The shape of the change as a bullet list:
   files touched, new abstractions introduced, the surface that
   callers see. Not prose.
3. **Patterns invoked.** When the change uses a recognizable design
   pattern or code best-practice idiom (Strategy, Decorator, Builder,
   Double-Checked Locking, dependency injection, Null Object,
   context manager protocol, async iterator, registry, etc.):
   - **Name it** explicitly.
   - State **why it fits** this problem.
   - List **alternatives considered** and why each was rejected
     (1–2 lines each).
   - List **trade-offs** — at least one pro and one con. Patterns
     are tools, not virtue; if the only "con" you can think of is
     "more code," you haven't thought hard enough.

   When no recognizable pattern is in play, **skip this section**.
   Don't invent one to look thorough.
4. **TDD checkpoints.** The failing test(s) you'll write first,
   named explicitly (file::test_name). For race-condition or
   timing-sensitive tests, describe how you'll make the failure
   deterministic (mock-with-sleep, etc.).
5. **Acceptance criteria.** Mirror the task tracker checklist
   verbatim — no scope creep mid-plan.

After acceptance, the plan is the contract. If implementation reveals
the plan was wrong, **update the plan and re-confirm** rather than
silently diverging. Don't bundle scope from other tasks in.

## Workflow & PRs

- Conventional Commits: `feat(parser):`, `fix(config):`, `test(chunker):`, `docs(plans):`
- Update `docs/plans.md` and component-specific plan docs when implementation changes design or scope.
- **TODO maintenance — keep [`docs/TODO.md`](docs/TODO.md) in sync as you work.** Statuses are `open` → `in_progress` → `done` (or `blocked` mid-flight). Set `in_progress` when you pick up a task; set `done` **in the same PR that ships it**. Closed rows and their `docs/sub-plans/` detail files are deleted, not archived — git history is the audit trail.
- **GitHub workflow conventions** (commits, PR template, merge strategy) follow [`docs/contributing.md`](docs/contributing.md), which adapts the [`openclaw/openclaw`](https://github.com/openclaw/openclaw) playbook. Key points: Conventional Commits, **squash-merge** for every PR, four-bullet PR summary (Problem / Why / What changed / What did NOT change), one concern per PR, mark AI-assisted work in the PR body. Read the doc once before opening your first PR; it's the contract.
- **One PR per issue.** Each GitHub issue ships as exactly one PR — no staged rollout, no per-subsystem split, no "while we're at it" bundling of unrelated work. The issue is the scope contract; the PR title and branch name should map directly to the issue (`feat/<short-issue-slug>` or `fix/<short-issue-slug>`). When an issue calls for a deepening that touches many files (e.g. issue #19's settings-injection seam), the diff will be large by design — split only when the work pivots into a *different* issue, not because the diff is uncomfortable. AI iteration speed makes "ship coherent over ship small" the right tradeoff: a half-converted asymmetric boundary or partially-applied lint rule is worse than a single big diff that lands the contract end-to-end. Doc-only sweeps and tactical bug fixes that aren't tied to an issue still belong in their own PR.
- **Parent/child issue decomposition ships as the parent's PR.** When an issue (e.g. #19) is broken into work-tracking sub-issues (e.g. #20–#25) for parallel claiming or for slicing acceptance criteria, the *parent* is the PR-scoping unit, not the children. Children are claimed and tracked independently; their work all lands in the parent's PR. The sub-issue body should explicitly say "all N merge in a single PR, not separately" so the convention is unambiguous to whoever picks one up. The PR description closes the whole set with **one `Closes #N` per issue on its own content line** (`Closes #19. Closes #20. Closes #21.` — see [`docs/contributing.md` §3.1](docs/contributing.md#31-close-keyword-form-multi-issue-prs) for why a `## Closes` heading + comma-list silently fails GitHub's auto-close parser). Don't open one PR per child — that re-introduces the half-converted state that motivated the parent's "ships as one PR" decision.
- **Auto-open the PR when the task is done.** Once a feature branch has commits ahead of `main`, the last push succeeded, CI is green, and the work matches what the branch name says it should ship — run `gh pr create` with the four-bullet summary template. Don't ask permission first; the answer is consistently yes and the back-and-forth wastes a turn. Don't auto-create when the task is mid-flight (uncommitted work, failing tests, conversation pivoted) or when the user explicitly said not to. Never auto-merge — opening is automatic, landing stays human.
- **Pull `main` before branching.** Always run `git checkout main && git pull --ff-only origin main` *before* `git checkout -b <new-branch>`. Branching off a stale snapshot of `main` is the most common cause of avoidable merge conflicts on PRs that touch shared files (CLAUDE.md, contributing docs, plan docs). For an existing stale branch, the recovery is `git fetch origin main && git rebase origin/main`, resolve conflicts, then `git push --force-with-lease` (the lease variant fails loudly if the remote moved unexpectedly — safer than a bare `--force`). The "small one-line doc change" branches are exactly when this rule gets skipped and bites; no exceptions.

## Eval & Benchmark Discipline

The canonical benchmark table lives at [`docs/BENCHMARK.md`](docs/BENCHMARK.md).
Every RAG eval run that produces a new row MUST end with these steps:

1. Run the eval via a script under `scripts/eval/` (each run auto-writes
   `experiments/eval/<config-stem>-YYYYMMDD-HHMM/` with `config.yml`,
   `eval_results.json`, `per_question.jsonl`, `summary.txt`, and appends a
   line to `experiments/eval/experiments.jsonl`).
2. Regenerate Markdown rows with
   `uv run python scripts/eval/compile_benchmark.py --filter <config-prefix>`.
3. **Append (do not edit existing rows)** the new row to the appropriate
   table in `docs/BENCHMARK.md`, preserving bold on per-column best values.
4. Update the **Key findings** section with any new insight this run
   revealed — each finding is one row citing the specific evidence
   (run timestamps, deltas vs prior best). If nothing new is learned,
   say so explicitly rather than omitting the update.
5. Update the **Phase gate status** table if a target was crossed or
   a regression occurred.
6. For an MVP-bump run, also update the **MVP N — best config** section
   at the top with the verified numbers table (predicted vs actual).

### Fail-case analysis (alongside `summary.txt`)

When an eval run reveals interesting failures — anything beyond a clean
pass against phase targets — write a `fail_cases.md` into the same
`experiments/eval/<config-stem>-YYYYMMDD-HHMM/` directory. It complements
the auto-generated `summary.txt`: the summary is the headline, the
fail-case file is the human story behind the numbers.

Required structure:

1. **Header** — run dir path, config used, testset, indexed corpus.
2. **Headline metrics** repeated from `summary.txt` for context.
3. **Fail-bucket taxonomy** — categorise every miss by *actual cause*,
   not metric label. Distinguish:
   - metric-definition false fails (e.g. `no_answer` correctly refused
     but counted as `element_recall=0`)
   - metric-tolerance false fails (e.g. numeric rounding within 0.5%)
   - real generation errors (wrong cell, hallucinated refusal)
   - real retrieval misses (evidence not in top-k)
   - found-but-ranked-low cases (split into "answered correctly anyway"
     vs "answered wrong").
   Each bucket gets a row showing `n` and a "Real failure?" verdict.
4. **Per-bucket evidence** — concrete Q / gt / ans triples pulled from
   `per_question.jsonl` for at least 1–2 cases per bucket.
5. **Proposed fixes ranked P0/P1/P2** with expected metric impact and
   leverage notes. Distinguish metric-hygiene fixes (no model touch)
   from generator-quality and retrieval changes.
6. **Recommended next move** — one specific, smallest-first action.

Verify all bucket counts against `per_question.jsonl` before writing
(brief inline Python is fine). Net real failures = total questions
minus all "No — metric drag" buckets — surface this number explicitly
so future readers can compare runs.

When a fail-case file already exists for a prior run, write a *new* one
for the current run (not an edit). Cross-link in the body if useful.

### Two run modes — fast iteration vs promotion

`eval run` defaults to **deterministic-only** metrics: `ret_hit`,
`recall`, `MRR@10`, `num_match`, `latency_p95`. RAGAS LLM-judge metrics
(`faithfulness`, `answer_relevancy`, `context_precision`) are off by
default and run only when `--full-eval` is passed.

- **Fast iteration runs** (no `--full-eval`): expected for inner-loop
  experimentation — sub-minute on small testsets, no LLM-judge spend.
  Rows show `—` in the `fa / ar / cp` columns of `BENCHMARK.md` (the
  `compile_benchmark.py` script already renders missing metrics that
  way). These rows are valid history and **must be appended** like any
  other.
- **Promotion-grade runs** (`--full-eval`): required for any row that
  bumps an MVP gate or is cited as "best of" in the Key findings
  section. Must report the full set: `faith / ans_rel / cp / ret_hit /
  recall / MRR@10 / num_match / latency_p95`.

In short: deterministic-only is the default and is fully valid for the
log. Don't cherry-pick which deterministic metrics you report;
regressions go in unchanged. RAGAS columns are optional for the row
itself, but mandatory before promoting.

Source of truth: `experiments/eval/experiments.jsonl` (append-only log).
If the table in `docs/BENCHMARK.md` disagrees with the log, the log wins.

## Agent skills

### Issue tracker

GitHub Issues at `henryle97/xrag`, managed via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) — label strings match the role names verbatim. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repo — `CONTEXT.md` and `docs/adr/` at the repo root (created lazily). See `docs/agents/domain.md`.
