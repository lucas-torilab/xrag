# Preview / Review CLI commands

This page lists every `rag-cli` command that emits a browseable artifact
(HTML, markdown, or rendered text) from a pipeline output. Use it as a
single landing page when you need to *look at* something rather than
*run* something.

All HTML outputs are **self-contained single files** — open in a browser,
no server needed. The eval-run preview embeds React + Babel via unpkg;
the others are vanilla JS.

## Quick reference

| Stage | Command | Reads | Writes (default) | UI |
|---|---|---|---|---|
| Parser | `rag-cli parser review` | parsed `unstructured_elements.json` | sibling rendered file (`.html` / `.md` / `.txt`) | Vendor-rendered (Unstructured) |
| Chunker | `rag-cli chunk review` | `chunks.json` | `<chunks_dir>/chunks_review.html` | Vanilla JS browser |
| Eval dataset | `rag-cli eval review` | testset `.jsonl` (+ optional `chunks.json`) | `<input_dir>/testset_review.html` | Vanilla JS browser |
| Eval run | `rag-cli eval preview` | run dir (`config.yml` + `eval_results.json` + `per_question.jsonl` [+ `fail_cases.md`]) | `<run-dir>/eval_preview.html` | React + JSX |
| (helper) | `scripts/eval/preview_latest.sh` | newest dir under `experiments/eval/` | runs `eval preview` then opens it | wraps the above |

---

## `parser review`

Render saved Unstructured parser output as a reviewable document. Useful
to eyeball whether the parser caught your tables, headings, and footnotes
before chunking.

```bash
rag-cli parser review \
  --input data/dev/ir_document/pj-doc/parsed/unstructured_elements.json \
  --output-format html
```

Options:

| Flag | Default | Notes |
|---|---|---|
| `--input` | required | Path to saved parser JSON. |
| `--output-format` | `html` | One of `html`, `markdown`, `text` (whatever Unstructured supports). |
| `--output` | sibling file | Explicit destination. |

The actual rendering is delegated to Unstructured; format options
follow their support matrix.

---

## `chunk review`

Self-contained HTML browser for a `chunks.json` produced by
`chunk prepare`. Use it to verify chunk boundaries, heading paths,
table HTML rendering, and parent/child relationships before indexing.

```bash
rag-cli chunk review \
  --input data/dev/ir_document/pj-doc/chunked/chunks.json
# → data/dev/ir_document/pj-doc/chunked/chunks_review.html
```

Options:

| Flag | Default | Notes |
|---|---|---|
| `--input` | required | Path to `chunks.json`. |
| `--output` | `<chunks_dir>/chunks_review.html` | Override path. |

UI features:

- Filter by `chunk_type` (section / text / table) via colored pills.
- Search across `content` and metadata.
- Per-chunk detail panel with rendered table HTML, heading path, and
  parent/child links.
- Vanilla JS, zero external deps — works offline.

---

## `eval review`

HTML browser for an **eval dataset** (a testset, before you run an eval).
Audits LLM-generated or curated QA datasets: scan questions, drill into
each item's answer + evidence, and sanity-check the distribution by
`difficulty` / `reasoning_type` / `doc_id`.

```bash
rag-cli eval review \
  --input data/dev/ir_document/eval-llm-50-multi/testset.jsonl \
  --chunks data/dev/ir_document/pj-doc/chunked/chunks.json
# → data/dev/ir_document/eval-llm-50-multi/testset_review.html
```

Options:

| Flag | Default | Notes |
|---|---|---|
| `--input` | required | Path to testset `.jsonl` or single-array `.json`. |
| `--chunks` | none | Optional `chunks.json`. When supplied, the detail view inline-resolves `evidence_chunk_ids` to chunk heading + content excerpts. |
| `--output` | `<input_dir>/testset_review.html` | Override path. |

The most useful audit comes from passing `--chunks`: you can see whether
the cited evidence really answers the labelled question. Without it the
evidence column is just a list of chunk IDs.

> Naming nit: this lives at `eval review` for historical reasons (it
> reviews the **dataset**, not a run). The run-results view is
> `eval preview`, see below.

---

## `eval preview`

React + JSX page for an **eval run** (after `eval run` has finished).
Renders headline metrics, a clickable fail-bucket pivot (taxonomy
mirrors [CLAUDE.md "Fail-case analysis"](../CLAUDE.md#benchmark-discipline)),
the run's `fail_cases.md` if present, and a per-question table with
search + filter + click-to-expand details.

```bash
rag-cli eval preview \
  --input experiments/eval/rag-ir-mvp3-all-docs-20260425-1819
# → experiments/eval/rag-ir-mvp3-all-docs-20260425-1819/eval_preview.html
```

`--input` accepts the run directory **or any file inside it**
(`eval_results.json`, `per_question.jsonl`); the loader resolves the
parent dir.

Options:

| Flag | Default | Notes |
|---|---|---|
| `--input` | required | Run dir or any file inside it. |
| `--output` | `<run-dir>/eval_preview.html` | Override path. |

What the page shows:

1. **Header** — pipeline / chunker / retriever / generator / `n` / run-dir path.
2. **Headline metrics** — three canonical retrieval KPIs first
   (`Recall@10`, `Recall@20`, `MRR@10`), then RAGAS judge metrics
   (`faithfulness`, `answer_relevancy`, `context_precision`),
   generation signals (`numeric_match`, `substring_match`),
   debug-only retrieval metrics (`retrieval_hit`, `retrieval_recall`,
   `element_recall`, `element_mrr@10`), and latency (`ret_p95`,
   `e2e_p95`). Each card has a description tooltip.
3. **Fail-bucket pivot** — clickable counts for each bucket
   (`refused`, `hallucinated`, `rounded`, `wrongcell`, `retmiss`,
   `rankok`, `rankwrong`, `correct`). Each is labelled `real` or
   `drag only` so the metric-hygiene story is visible at a glance.
   Net-real-fails count is surfaced explicitly.
4. **`fail_cases.md` block** — rendered when present (passthrough
   monospace).
5. **Per-question table** — doc / category / question / bucket /
   first-evidence-rank / element_recall / numeric_match / substring_match.
   Search box + doc filter + bucket-pill filter. Click a row to expand:
   - Question / ground truth / generated answer side-by-side.
   - Gold evidence chunk IDs.
   - Retrieved top-10 with `✓` for hits and `(cross-doc)` highlighting in amber.
   - Latency breakdown.

Stack: React 18 (production UMD) + Babel standalone via unpkg, JSX
compiled in-browser. One self-contained HTML file (~1.2 MB for a 99-Q run).

The bucket-assignment logic in JS mirrors the Python taxonomy in CLAUDE.md
so the page agrees with `fail_cases.md`. When you change one, change the
other.

---

## `scripts/eval/preview_latest.sh`

Convenience wrapper. Picks the latest run under `experiments/eval/` by
parsing the `-YYYYMMDD-HHMM` suffix in each dir name (not mtime — writing
eval_preview.html bumps mtimes and would mask the actual run order), runs
`eval preview` on it, and tries to open the result in a browser.

```bash
scripts/eval/preview_latest.sh                    # latest run, any config
scripts/eval/preview_latest.sh rag-ir-mvp3        # latest run with that prefix
scripts/eval/preview_latest.sh -o /tmp/p.html     # custom output path
```

Browser opening order: `$BROWSER` env var → `xdg-open` (Linux) → `open`
(macOS) → fallback prints a `file://` URL.

Pairs with any eval runner:

```bash
bash scripts/eval/ir_mvp3.sh && bash scripts/eval/preview_latest.sh
```

---

## Adding a new preview command

When you add a new pipeline stage that produces an inspectable artifact,
follow the existing pattern:

1. **Module placement.** Put the renderer in
   `xrag/core/<subsystem>/{review,preview}.py`, mirroring the chunker
   and eval examples. One pure function: `generate_X_html(payload) -> str`.
   For self-contained HTML, embed JSON inline:

   ```python
   _HTML_TEMPLATE = "..."
   return _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload))
   ```

2. **CLI command.** Register under the right subcommand group in
   `xrag/cli.py` (e.g. `@chunk_app.command("review")`). Default the
   output path to a sibling of the input so users don't need a flag.

3. **Lint exception.** Long CSS / JSX template strings can't be wrapped
   at 100 cols. Add the file to `tool.ruff.lint.per-file-ignores` in
   `pyproject.toml` with `["E501"]`, alongside the existing review modules.

4. **Update this doc.** Add a row to the quick-reference table and a
   section below it. Cross-link from any other doc that mentions the
   artifact.

5. **(Optional) latest-runner script.** If the artifact is timestamped
   into a per-run dir (eval / experiment style), consider a
   `scripts/.../preview_latest.sh` shim that picks the newest run and
   opens it — see `scripts/eval/preview_latest.sh` for the template.
