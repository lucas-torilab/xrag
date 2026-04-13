# `ir_v2`

Config-driven RAG pipeline repo.

Current implemented workflow:

- `rag-cli convert --source docx --target pdf --input ... --output ...`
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

For DOCX to PDF conversion, install LibreOffice so `soffice` or `libreoffice` is available on `PATH`.

## Commands

The current CLI reference lives in [docs/command.md](/data/lucas/projects/rag/ir_v2/docs/command.md).

Implemented commands include:

- `convert`
- `chunk prepare`
- `parser`
- `parser review`
- `parser preprocess`
- `dataset peek`

Preprocess step toggles live in [configs/preprocess.yml](/data/lucas/projects/rag/ir_v2/configs/preprocess.yml). By default, `merge_table_columns` is disabled so extracted sparse table columns are preserved unless you explicitly opt in.
Chunking strategies live in [configs/chunker.yml](/data/lucas/projects/rag/ir_v2/configs/chunker.yml) and [configs/chunker-ragflow.yml](/data/lucas/projects/rag/ir_v2/configs/chunker-ragflow.yml). The repo currently supports the section-aware `current` chunker and a RAGFlow-inspired `ragflow` chunker.

## Convert Command

Convert a DOCX file to PDF:

```bash
uv run python -m src.cli convert \
  --source docx \
  --target pdf \
  --input "data/Pj AVATAR_F page (260205)-with comments.docx" \
  --output data/raw/avatar-comments.pdf
```

Notes:

- current supported conversion pair is `docx -> pdf`
- conversion uses LibreOffice in headless mode
- the command fails clearly if `soffice` or `libreoffice` is not installed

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

For `chunk prepare`, `parser review`, `parser preprocess`, and dataset commands, see [docs/command.md](/data/lucas/projects/rag/ir_v2/docs/command.md).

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
│   └── unstructured_elements.json
└── telemetry.json
```

Example:

```text
data/artifacts/smoke-test/
├── manifest.json
├── parsed/
│   └── unstructured_elements.json
└── telemetry.json
```

File meanings:

- `manifest.json`: run metadata and output file references
- `parsed/unstructured_elements.json`: canonical raw Unstructured parser output
- `telemetry.json`: timing metadata for the parser run

## Notes

- `parser` is parser-only. It does not chunk or index.
- `chunk prepare` builds structured text/table retrieval units from normalized parser output using pluggable chunker strategies.
- `convert` is intended to prepare page-preserving PDF inputs before parsing.
- The first parser provider is `unstructured`.
- Provider-specific implementation lives in [src/core/parser/unstructured.py](/data/lucas/projects/rag/ir_v2/src/core/parser/unstructured.py).
- Repo plans live in [docs/plans.md](/data/lucas/projects/rag/ir_v2/docs/plans.md), [docs/parser-plan.md](/data/lucas/projects/rag/ir_v2/docs/parser-plan.md), [docs/sub-plans/parser-preprocess-plan.md](/data/lucas/projects/rag/ir_v2/docs/sub-plans/parser-preprocess-plan.md), and [docs/sub-plans/chunking-plan.md](/data/lucas/projects/rag/ir_v2/docs/sub-plans/chunking-plan.md).
