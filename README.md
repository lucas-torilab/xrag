# xrag

RAG ingest + retrieval engine for documents with text and tables. Section/table-aware chunking, hybrid retrieval, optional Cohere reranking, optional LLM-based enrichment, and end-to-end Q&A generation. Works as both a CLI and an installable Python library.

## Start Here

Use this README as the entrypoint. Detailed docs live under [`docs/`](docs/README.md).

Recommended path:

1. Read [`docs/README.md`](docs/README.md) to choose the right doc.
2. Use [`docs/command.md`](docs/command.md) for exact CLI commands.
3. Use [`docs/chunker.md`](docs/chunker.md) for chunking strategies and output schema.
4. Use [`docs/enrichment.md`](docs/enrichment.md) for indexing-time text enrichment.
5. Use [`docs/rag-baseline.md`](docs/rag-baseline.md) for the simple baseline RAG flow.
6. Use [`docs/plans.md`](docs/plans.md) and [`docs/sub-plans/`](docs/sub-plans/) for design status and implementation plans, including [`docs/sub-plans/xrag-public-api.md`](docs/sub-plans/xrag-public-api.md) and [`docs/sub-plans/llm-agent-integration.md`](docs/sub-plans/llm-agent-integration.md) for the library extraction.

## Install (as a library)

```toml
# pyproject.toml — install from a tagged release
"xrag[parser-unstructured,rerank-cohere] @ git+https://${CASTALK_GITHUB_TOKEN}@github.com/henryle97/xrag.git@v0.1.0"
```

For local development:

```bash
git clone git@github.com:henryle97/xrag.git
cd xrag
uv sync
```

## Quickstart — library (v0.1, functional API)

```python
from pathlib import Path

from xrag import (
    AppConfig, IngestRequest,
    load_config_yaml, run_ingest, run_rag,
)

cfg: AppConfig = load_config_yaml("configs/rag-ir-mvp3-all-docs.yml")

# Ingest
ingest_result = run_ingest(IngestRequest(config=cfg, output_dir=Path("./data/dev/ir_document")))

# Query
result = run_rag("What was Cash as of December 31, 2024?", cfg)
print(result.answer)
```

The high-level `Xrag` async client (`client.documents.ingest(...)`, `client.retrievals.search(...)`, `client.rag.ask(...)`) ships in v0.2 — see [`docs/sub-plans/xrag-public-api.md`](docs/sub-plans/xrag-public-api.md).

## Quickstart — CLI

End-to-end pipeline:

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
uv run python -m xrag.cli convert --help
uv run python -m xrag.cli parser --help
uv run python -m xrag.cli parser preprocess --help
uv run python -m xrag.cli chunk prepare --help
uv run python -m xrag.cli rag baseline --help
uv run python -m xrag.cli --help
```

Smoke flow:

```bash
# Parse
uv run python -m xrag.cli parser \
  --config configs/baseline.yml \
  --output-dir data/dev/ir_document \
  --pretty

# Preprocess
uv run python -m xrag.cli parser preprocess \
  --input data/dev/ir_document/parsed/unstructured_elements.json \
  --output-dir data/dev/ir_document/normalized

# Chunk
uv run python -m xrag.cli chunk prepare \
  --input data/dev/ir_document/normalized/elements.json \
  --config configs/chunker.yml \
  --output-dir data/dev/ir_document/chunked

# Baseline RAG
uv run python -m xrag.cli rag baseline \
  --input data/dev/ir_document/chunked/chunks.json \
  --question "What was Cash as of December 31, 2024?" \
  --config configs/rag-simple-baseline.yml \
  --pretty

# Preview enrichment without embedding/vector-store writes
uv run python scripts/enrichment/preview.py \
  --input data/dev/ir_document/chunked/chunks.json \
  --config configs/enrichment/table-context.yml
```

## Setup

Install dependencies:

```bash
uv sync
```

Environment for the Unstructured parser:

```env
UNSTRUCTURED_API_KEY=...
UNSTRUCTURED_API_URL=...   # optional
```

For DOCX-to-PDF conversion install LibreOffice so `soffice` / `libreoffice` is on `PATH`.

## Phasing

| Version | Surface |
|---|---|
| **v0.1** (current) | Functional API: `run_ingest`, `run_rag`, Pydantic models, configs, loaders. |
| **v0.2** | High-level `Xrag` async client with resource-namespaced ops (`documents.*`, `retrievals.*`, `rag.*`). Tenant binding via `for_tenant`. Typed error hierarchy. |
| **v0.3** | `XragSync` mirror. |
| **v0.4** | Per-call `config_overrides`, batch ingest, persistent registry contract. |
| **v0.5+ (backlog)** | Streaming surfaces (`documents.ingest_stream`, `rag.ask_stream`). |

Full design: [`docs/sub-plans/xrag-public-api.md`](docs/sub-plans/xrag-public-api.md).

## Optional dependency extras

- `xrag[parser-unstructured]` — `unstructured` + OCR (PDF, scanned docs)
- `xrag[rerank-cohere]` — Cohere v3.5 reranker
- `xrag[cli]` — Typer-based CLI (`rag-cli` entry point)
- `xrag[chroma]` — Chroma backend (alternative to Qdrant)
- `xrag[all]` — everything

The core wheel installs only the engine: `pydantic`, `openai`, `langchain (>=0.2.17, <0.4)`, `qdrant-client`, `rank-bm25`, `python-docx`, plus a few small utility deps.

### Dev-only tooling (`tools/`)

Eval scoring (RAGAS), dataset generation, and HTML viewers live under `tools/` at the repo root. They are **not** packaged into the wheel — wheel consumers don't need them. Running them requires a source clone plus the dev dependency group:

```bash
uv sync --all-extras --group dev
```

`make eval`, `make unit-test`, `python -m xrag.cli eval ...` and similar dev commands rely on `tools/` being on `sys.path` (pytest is configured for this).

## Key defaults

- Parser provider: `unstructured`.
- Preprocess config: [`configs/preprocess.yml`](configs/preprocess.yml).
- Default chunker: `section_table` in [`configs/chunker.yml`](configs/chunker.yml).
- Alternative chunker: `ragflow` in [`configs/chunker-ragflow.yml`](configs/chunker-ragflow.yml).
- Simple one-shot RAG config: [`configs/rag-simple-baseline.yml`](configs/rag-simple-baseline.yml).
- Persistent index/query config: [`configs/rag-baseline.yml`](configs/rag-baseline.yml).
- Enrichment scenario configs: [`configs/enrichment/`](configs/enrichment).

## Project layout

- [`xrag/cli.py`](xrag/cli.py): Typer CLI entrypoint (gated behind `[cli]` extra).
- [`xrag/config/`](xrag/config/): YAML config and settings.
- [`xrag/core/`](xrag/core/): parser, chunker, enrichment, embedding, retrieval, reranker, generation, and tracing subsystems.
- [`xrag/pipelines/`](xrag/pipelines/): library pipelines — `parser`, `parser_preprocess`, `chunk_prepare`, `indexing`, `ingest`, `rag_query`. (Eval/dataset/HTML-viewer pipelines live under [`tools/`](tools/).)
- [`tools/`](tools/): **dev-only** — eval scoring, dataset generation, HTML viewers, eval datasets. Excluded from the wheel.
- [`configs/`](configs/): runtime YAML configs.
- [`docs/`](docs/README.md): user docs, plans, surveys, and terminology.
- [`data/`](data/): local inputs and generated artifacts.

## Development checks

```bash
make lint
make unit-test
```

After changing behavior, run a live CLI command that exercises the changed path.

## License

MIT — see [LICENSE](LICENSE).
