# `ir_v2`

Config-driven RAG pipeline repo.

Current implemented workflow:

- `rag-cli parser --config ...`

## Stack

- Python `3.12`
- `uv`
- `typer`
- `pydantic`
- `pydantic-settings`
- `langchain`
- `ruff`
- Unstructured API for the first parser provider

## Setup

Install dependencies:

```bash
uv sync
```

Provide environment variables in `.env`:

```env
UNSTRUCTURED_API_KEY=...
```

Optional:

```env
UNSTRUCTURED_API_URL=...
```

## Parser Command

Run the parser pipeline:

```bash
uv run python -m src.cli parser --config configs/baseline.yml --pretty
```

Override the output directory for a run:

```bash
uv run python -m src.cli parser \
  --config configs/baseline.yml \
  --output-dir data/artifacts/smoke-test \
  --pretty
```

Behavior:

- if `--output-dir` is provided, parser outputs are written directly under that directory
- if `--output-dir` is omitted, outputs are written under `pipeline.artifact_dir/<run_id>`

## Config Shape

Current parser baseline:

```yaml
pipeline:
  name: baseline
  mode: parser_only
  artifact_dir: data/artifacts

sources:
  - path: "data/Pj AVATAR_F page (260205)-with comments.docx"
    doc_id: avatar_comments_doc

parser:
  provider: unstructured
  options:
    mode: on_demand_job
    template_id: hi_res_and_enrichment
    poll_interval_seconds: 5
    save_raw_output: true

artifact_store:
  provider: local_fs
  options: {}
```

## Output Directory Format

Parser output directory structure:

```text
<output-dir>/
├── manifest.json
├── parsed/
│   └── documents.json
├── raw_provider_output/
│   └── <doc_id>.json
└── telemetry.json
```

Example:

```text
data/artifacts/smoke-test/
├── manifest.json
├── parsed/
│   └── documents.json
├── raw_provider_output/
│   └── avatar_comments_doc.json
└── telemetry.json
```

File meanings:

- `manifest.json`: run metadata and output file references
- `parsed/unstructured_elements.json`: canonical raw Unstructured parser output
- `telemetry.json`: timing metadata for the parser run

## Notes

- `parser` is parser-only. It does not chunk or index.
- The first parser provider is `unstructured`.
- Provider-specific implementation lives in [src/core/parser/unstructured.py](/data/lucas/projects/rag/ir_v2/src/core/parser/unstructured.py).
- Repo plans live in [docs/plans.md](/data/lucas/projects/rag/ir_v2/docs/plans.md) and [docs/parser-plan.md](/data/lucas/projects/rag/ir_v2/docs/parser-plan.md).
