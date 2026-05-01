# Library Cleanup Plan — `xrag` orchestration & validation hygiene

Findings from a focused code review of `xrag/` (CLI, pipelines, config layer).
Scope: orchestration seams between `cli.py`, `xrag/pipelines/`, and
`tools/pipelines/eval_run.py`, plus the config validator. The
`xrag/client/` SDK is reviewed separately in
[`xrag-client-cleanup-plan.md`](xrag-client-cleanup-plan.md).

## Architecture assessment

The library is a config-driven RAG CLI with a clean three-file provider
pattern (`base.py` / `factory.py` / `<provider>.py`) across 11 subsystems.
Pydantic v2 + Typer + a YAML loader feed `AppConfig` into thin pipeline
orchestrators. The shape is sound — substituting a chunker or vector store
really is a one-line YAML change.

**Working well:** provider plugin pattern, `core/` (algorithms) vs
`pipelines/` (orchestration) separation, append-only experiment log,
factories returning Pydantic-typed results, `models/result.py` discipline.

**Drifting:**
- `xrag/cli.py` has grown to 1026 lines and now mixes argument parsing
  with business logic; commands repeat config-loading boilerplate.
- A second copy of pipeline code lives in `tools/pipelines/eval_run.py`
  (468 lines) outside the `xrag` package, structurally parallel to
  `xrag/pipelines/rag_query.py` but diverged in error handling, logging,
  and tracing.
- The config validator (`xrag/config/validator.py:14-17`) only knows
  about one command (`parser`); every other command runs without
  fail-fast checks.
- Documentation drift: `CLAUDE.md:25,144` reference `src/` but the
  actual package is `xrag/`.

This is a healthy 8/10 codebase about to hit the wall where the next 20%
of features will compound the duplication unless the orchestration seam
is cleaned up.

---

## Issues, priority-ordered

### P0 — Real defects

#### 1. Eval workers crash the entire run on a single question failure

`tools/pipelines/eval_run.py:158-217` — `_traced_process` has no
try/except. `future.result()` at line 253 re-raises in the main thread,
killing 86 in-flight questions for one timeout. **Severity: high** —
eval is the inner loop of this product.

*Category: maintainability / DX.*
*Fix:* wrap the body, log with `question_id` + `exc_info=True`, return
an `error` record, post-filter and surface the count in `summary.txt`.

#### 2. Asymmetric strictness in `run_rag` defaults

`xrag/pipelines/rag_query.py:50-60, 104-114` — `embedding=None` raises
with a strong "this would silently drift" message, but two lines later
`vector_store`, `retrieval`, and `generation` happily fall back to
hardcoded defaults (`chroma`, `simple top_k=5`, `openai gpt-4.1-nano`).
Either *all* of these matter for index/runtime consistency or none do.
Today, a misconfigured YAML can run an eval against a vector store the
user never named.

*Category: correctness / DX.*
*Fix:* either drop the embedding-only check or extend the same fail-fast
to vector_store and retrieval. Pick one stance.

#### 3. Config validator is a stub

`xrag/config/validator.py:14-17` — only handles `command == "parser"`;
every other branch raises `unsupported command`. None of the CLI
commands actually call `validate_config` (grep confirms). So a user
typoing `chunker.provider: section_tabel` discovers it after parser +
preprocess + 30 minutes of LLM enrichment.

*Category: DX.*
*Fix:* add per-command validators (`query`, `eval`, `ingest`,
`chunk prepare`, `indexing`) and call them at every command entry point
in `cli.py`. A 60-line file unblocks the actual fail-fast guarantee
CLAUDE.md claims.

### P1 — Structural debt

#### 4. `run_rag` and `run_rag_batch` duplicate ~30 lines of stack setup

`xrag/pipelines/rag_query.py:50-72` ≈ `:104-126` — same six builders,
same filter merge, same tracer setup. Any retrieval bug fixed in one is
forgotten in the other.

*Category: maintainability.*
*Fix:* extract a `RagStack` dataclass and `build_rag_stack(config) -> RagStack`
helper.

#### 5. `tools/pipelines/eval_run.py` lives outside the package

The eval pipeline duplicates retrieval+generation logic that already
exists in `xrag/pipelines/rag_query.py`. Two implementations means two
error policies (silent vs raise), two logging conventions, two places to
update when a generator option changes.

*Category: maintainability / scalability.*
*Fix:* move into `xrag/pipelines/rag_eval.py`, share the `RagStack`
builder above, expose `on_question_complete` and `on_question_error`
callbacks.

#### 6. CLI does business logic

`xrag/cli.py:1026 lines` — many commands construct configs, call
factories, write artifacts, and format output inline. A backend (the
nascent `llm-agent/`) will need to import these flows without going
through Typer.

*Category: scalability / DX.*
*Fix:* move flow logic into `xrag/api/` modules; CLI becomes thin Typer
wrappers. Same pattern that `xrag/pipelines/ingest.py:run_ingest_pipeline`
already exemplifies for ingest.

### P2 — Polish

#### 7. `SimpleRetriever.warmup()` swallows errors silently

`xrag/core/retrieval/simple.py:25-30` — `except Exception: pass`. If
warmup fails (network, auth, missing key), the user sees normal
cold-start latency on first query and assumes nothing happened. Comment
says "best-effort" but it's invisible.

*Category: DX / observability.*
*Fix:* log at `WARNING` with the exception class. Don't re-raise, don't
change behavior, just make it diagnosable.

#### 8. YAML provider names aren't validated until the factory runs

`xrag/config/loader.py` uses `yaml.safe_load` + `AppConfig.model_validate`,
but Pydantic only validates the *shape*, not whether
`chunker.provider="section_tabel"` resolves to a real factory entry.
Fails 20 minutes in.

*Category: DX.*
*Fix:* add a `_resolve_providers(config)` post-step that asks each
factory's registry whether the named provider exists. Cheap, no I/O.

#### 9. `CLAUDE.md` references stale `src/` package

Lines 25, 139, 144, 165. The package is `xrag/`. Misleads humans and
Claude Code agents alike.

*Category: DX.*

---

## Quick wins (each < 30 lines)

1. Fix `CLAUDE.md` `src/` → `xrag/` (5-line patch, removes a documented
   contradiction).
2. Wrap `_traced_process` in `eval_run.py` with try/except returning an
   error record (15 lines, eliminates "lost a 90-min eval to one timeout").
3. Log warmup exceptions at `WARNING` in `SimpleRetriever.warmup`
   (3 lines).

## Strategic refactors (multi-file, days of work)

1. **Unify `validate_config`** to cover all commands and call it at
   every CLI entry. Pre-flights config + env vars + provider-name
   resolution in one pass. ~150 lines of new code, deletes runtime
   surprises across 8 commands.
2. **Collapse `tools/pipelines/eval_run.py` and `xrag/pipelines/rag_query.py`**
   into a single `xrag/pipelines/rag.py` exposing `run_rag(query)`,
   `run_rag_batch(questions)`, and `run_rag_eval(questions, on_error=...)`.
   Roughly −250 LOC, one error policy, the evaluation loop becomes
   testable in isolation.

Suggested order: quick wins this week → strategic refactor 1 next sprint
→ strategic refactor 2 after that. Refactor 2 is much cleaner once the
validator surface exists.

---

## Before/after — highest-leverage changes

### A. Eval worker error swallowing (P0 #1)

**Before** — `tools/pipelines/eval_run.py:158-217`:
```python
@traceable(name="rag_eval_question", run_type="chain")
def _traced_process(question: EvalQuestion) -> dict[str, Any]:
    t_e2e = time.time()
    t0 = time.time()
    retrieved = run_retrieval(retriever, reranker, question.question, retrieval_config)
    t_retrieval = time.time() - t0
    t0 = time.time()
    gen_result = generator.generate(question.question, retrieved, generation_config.options)
    # ...
    return record
```
Then at line 252-253:
```python
for future in as_completed(futures):
    idx, record = future.result()  # re-raises, kills the run
```
A single OpenAI timeout on question 12 of 87 wipes out the entire run
with a stack trace and no per-question record on disk.

**After**:
```python
@traceable(name="rag_eval_question", run_type="chain")
def _traced_process(question: EvalQuestion) -> dict[str, Any]:
    t_e2e = time.time()
    try:
        t0 = time.time()
        retrieved = run_retrieval(retriever, reranker, question.question, retrieval_config)
        t_retrieval = time.time() - t0
        t0 = time.time()
        gen_result = generator.generate(question.question, retrieved, generation_config.options)
        # ... existing record build
        return record
    except Exception as exc:
        logger.warning(
            "eval question failed: id=%s doc=%s type=%s msg=%s",
            question.question_id, question.doc_id, type(exc).__name__, exc,
            exc_info=True,
        )
        return {
            "query": question.question,
            "question_id": question.question_id,
            "doc_id": question.doc_id,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "latency": {"e2e_ms": round((time.time() - t_e2e) * 1000, 1)},
            "deterministic": {},
        }
```
And after the executor completes:
```python
n_failed = sum(1 for r in eval_records if "error" in r)
if n_failed:
    _log(f"WARNING: {n_failed}/{len(eval_records)} questions failed (see per_question.jsonl)")
```
Now a single timeout costs you one row, not the run.

### B. Config validator stub (P0 #3)

**Before** — `xrag/config/validator.py` (entire file, 35 lines):
```python
def validate_config(config: AppConfig, command: str) -> None:
    if command == "parser":
        _validate_parser_config(config)
        return
    raise ValueError(f"unsupported command: {command}")
```
And at *zero* CLI command sites does anything actually call this.

**After** — extend to a real dispatcher and wire it in:
```python
# xrag/config/validator.py
_VALIDATORS: dict[str, Callable[[AppConfig], None]] = {}

def register(command: str):
    def deco(fn):
        _VALIDATORS[command] = fn
        return fn
    return deco

def validate_config(config: AppConfig, command: str) -> None:
    if command not in _VALIDATORS:
        return  # commands without explicit validators are tolerated
    _VALIDATORS[command](config)

@register("parser")
def _validate_parser(config: AppConfig) -> None:
    # ... existing checks

@register("query")
@register("eval")
def _validate_rag(config: AppConfig) -> None:
    if not config.embedding:
        raise ValueError("config.embedding required for RAG commands")
    if not config.vector_store:
        raise ValueError("config.vector_store required for RAG commands")
    if not config.retrieval:
        raise ValueError("config.retrieval required for RAG commands")
    if not config.generation:
        raise ValueError("config.generation required for RAG commands")
    _check_provider_names(config)  # new — see issue #8
```
Then in `xrag/cli.py`, every command gets this prelude:
```python
@app.command("query")
def query_command(config: Path, query: str, ...) -> None:
    parsed = load_config(config)
    validate_config(parsed, "query")  # fails in <50ms with a useful message
    run_rag(query, parsed)
```
That's the seam the rest of the cleanup hangs from. Strategic refactor 2
(collapsing the eval/query duplication) becomes much smaller once both
pipelines can trust that `validate_config` ran before they're called.

---

## Verdict

A well-architected codebase that has earned a midlife cleanup. The
provider pattern is doing its job; the orchestration layer is where time
is currently being lost. The four hours' worth of P0 fixes (eval
try/except, validator extension, asymmetric defaults, doc drift)
eliminate the most expensive recurring failure modes; the two strategic
refactors set up the next year of growth without a rewrite.

Nothing here is *broken*. The risks are all in the "10-line bug
compounds into a lost evening" category, which is exactly the class to
fix while the codebase is still small enough to fix them cheaply.
