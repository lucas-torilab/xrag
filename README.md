# `ir_v2`

Config-driven RAG pipeline for financial documents with text and tables.

## Start Here

Use this README as the entrypoint. Detailed docs live under [`docs/`](docs/README.md).

Recommended path:

1. Read [`docs/README.md`](docs/README.md) to choose the right doc.
2. Use [`docs/command.md`](docs/command.md) for exact CLI commands.
3. Use [`docs/chunker.md`](docs/chunker.md) for chunking strategies and output schema.
4. Use [`docs/enrichment.md`](docs/enrichment.md) for indexing-time text enrichment.
5. Use [`docs/rag-baseline.md`](docs/rag-baseline.md) for the simple baseline RAG flow.
6. Use [`docs/plans.md`](docs/plans.md) and [`docs/sub-plans/`](docs/sub-plans/) for design status and implementation plans.

## Main Workflow

```text
source document
  -> convert
  -> parser
  -> parser preprocess
  -> chunk prepare
  -> indexing enrichment (optional)
  -> rag baseline OR indexing + query
  -> eval create-dataset / eval run
```

Common commands:

```bash
uv run python -m src.cli convert --help
uv run python -m src.cli parser --help
uv run python -m src.cli parser preprocess --help
uv run python -m src.cli chunk prepare --help
uv run python -m src.cli rag baseline --help
uv run python -m src.cli --help
```

## Setup

Install dependencies:

```bash
uv sync
```

Required for the Unstructured parser:

```env
UNSTRUCTURED_API_KEY=...
```

Optional:

```env
UNSTRUCTURED_API_URL=...
```

For DOCX to PDF conversion, install LibreOffice so `soffice` or `libreoffice` is available on `PATH`.

## Quick Smoke Flow

Parse a document:

```bash
uv run python -m src.cli parser \
  --config configs/baseline.yml \
  --output-dir data/artifacts/ir_document \
  --pretty
```

Preprocess parser output:

```bash
uv run python -m src.cli parser preprocess \
  --input data/artifacts/ir_document/parsed/unstructured_elements.json \
  --output-dir data/artifacts/ir_document/normalized
```

Chunk normalized output:

```bash
uv run python -m src.cli chunk prepare \
  --input data/artifacts/ir_document/normalized/elements.json \
  --config configs/chunker.yml \
  --output-dir data/artifacts/ir_document/chunked
```

Run simple baseline RAG:

```bash
uv run python -m src.cli rag baseline \
  --input data/artifacts/ir_document/chunked/chunks.json \
  --question "What was Cash as of December 31, 2024?" \
  --config configs/rag-simple-baseline.yml \
  --pretty
```

Preview enrichment output without embedding or vector-store writes:

```bash
uv run python scripts/enrichment/preview.py \
  --input data/artifacts/ir_document/chunked/chunks.json \
  --config configs/enrichment/table-context.yml

uv run python scripts/enrichment/show_chunks.py \
  --input data/artifacts/ir_document/enriched/table-context.json \
  --feature table_context \
  --chunk-type table \
  --limit 5

scripts/enrichment/run.sh \
  configs/enrichment/table-context.yml \
  data/artifacts/ir_document/chunked/chunks.json \
  table_context \
  table \
  5
```

## Key Defaults

- Parser provider: `unstructured`.
- Preprocess config: [`configs/preprocess.yml`](configs/preprocess.yml).
- Default chunker: `section_table` in [`configs/chunker.yml`](configs/chunker.yml).
- Alternative chunker: `ragflow` in [`configs/chunker-ragflow.yml`](configs/chunker-ragflow.yml).
- Simple one-shot RAG config: [`configs/rag-simple-baseline.yml`](configs/rag-simple-baseline.yml).
- Persistent index/query config: [`configs/rag-baseline.yml`](configs/rag-baseline.yml).
- Enrichment scenario configs: [`configs/enrichment/`](configs/enrichment).

## Project Layout

- [`src/cli.py`](src/cli.py): Typer CLI entrypoint.
- [`src/config/`](src/config/): YAML config and settings.
- [`src/core/`](src/core/): parser, chunker, enrichment, dataset, embedding, retrieval, generation, and tracing subsystems.
- [`src/pipelines/`](src/pipelines/): orchestration for CLI workflows.
- [`configs/`](configs/): runtime YAML configs.
- [`docs/`](docs/README.md): user docs, plans, surveys, and terminology.
- [`data/`](data/): local inputs and generated artifacts.

## Development Checks

```bash
make lint
make unit-test
```

After changing behavior, run a live CLI command that exercises the changed path.
