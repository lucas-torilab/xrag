# CLI Command Reference

This document is the command reference for `rag-cli`.

## Overview

Top-level help:

```bash
uv run python -m src.cli --help
```

Current commands:

- `convert`
- `parser`
- `dataset peek`
- `indexing`

Implemented parser subcommands:

- `parser`
- `parser review`
- `parser preprocess`

## `convert`

Convert one file from a source format to a target format.

Help:

```bash
uv run python -m src.cli convert --help
```

Current supported pair:

- `docx -> pdf`

Example:

```bash
uv run python -m src.cli convert \
  --source docx \
  --target pdf \
  --input "data/Pj AVATAR_F page (260205)-with comments.docx" \
  --output data/raw/avatar-comments.pdf
```

Notes:

- conversion uses LibreOffice in headless mode
- requires `soffice` or `libreoffice` on `PATH`

## `parser`

Run the raw parser pipeline from a YAML config.

Help:

```bash
uv run python -m src.cli parser --help
```

Example:

```bash
uv run python -m src.cli parser --config configs/baseline.yml --pretty
```

Override the run output directory:

```bash
uv run python -m src.cli parser \
  --config configs/baseline.yml \
  --output-dir data/artifacts/smoke-test \
  --pretty
```

Behavior:

- writes raw parser artifacts, manifest, and telemetry
- if `--output-dir` is omitted, outputs are written under `pipeline.artifact_dir/<run_id>`
- if `--output-dir` is set, outputs are written directly under that directory

Primary raw artifact:

- `parsed/unstructured_elements.json`

## `parser review`

Render saved parser output into a reviewable file.

Help:

```bash
uv run python -m src.cli parser review --help
```

Example:

```bash
uv run python -m src.cli parser review \
  --input data/artifacts/smoke-test/parsed/unstructured_elements.json \
  --output-format html
```

Optional explicit output file:

```bash
uv run python -m src.cli parser review \
  --input data/artifacts/smoke-test/parsed/unstructured_elements.json \
  --output-format html \
  --output data/artifacts/smoke-test/parsed/unstructured_elements.html
```

Behavior:

- reads saved raw parser JSON
- reconstructs Unstructured elements
- writes a review file such as HTML
- falls back to non-paged HTML when `page_number` metadata is missing

Typical use:

- manual QA of raw parser output

## `parser preprocess`

Normalize saved parser output into lighter-weight artifacts.

Help:

```bash
uv run python -m src.cli parser preprocess --help
```

Example:

```bash
uv run python -m src.cli parser preprocess \
  --input data/artifacts/smoke-test/parsed/unstructured_elements.json
```

Use a YAML config to control preprocess steps:

```bash
uv run python -m src.cli parser preprocess \
  --input data/artifacts/smoke-test/parsed/unstructured_elements.json \
  --config configs/preprocess.yml
```

Explicit output directory:

```bash
uv run python -m src.cli parser preprocess \
  --input data/artifacts/smoke-test/parsed/unstructured_elements.json \
  --output-dir data/artifacts/smoke-test/normalized
```

Outputs:

- `normalized/elements.json`
- `normalized/review.html`

Behavior:

- keeps raw parser output unchanged
- normalizes text and metadata for downstream consumption
- accepts optional YAML step toggles through `--config`
- strips heavy image base64 payloads
- removes decorative elements and repeated boilerplate
- reclassifies heading-like bold `UncategorizedText`
- cleans table HTML for review and table text for retrieval
- emits structured warnings for extraction gaps such as missing page metadata
- `merge_table_columns` is disabled by default so sparse extracted table columns are preserved unless explicitly collapsed

Config example:

```yaml
preprocess:
  steps:
    merge_table_columns: true
```

Typical use:

- prepare parser output for human review
- prepare cleaner artifacts for later indexing work

## `dataset peek`

Inspect local benchmark datasets and print a compact JSON summary.

Help:

```bash
uv run python -m src.cli dataset peek --help
```

Example:

```bash
uv run python -m src.cli dataset peek \
  --dataset all \
  --root data/datasets \
  --pretty
```

Supported dataset selectors:

- `financebench`
- `t2-ragbench`
- `finder`
- `all`

## `indexing`

Reserved for the indexing pipeline.

Help:

```bash
uv run python -m src.cli indexing --help
```

Current status:

- placeholder only
- not implemented yet
