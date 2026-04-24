# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Development Commands

Package manager is **uv** (not pip). All commands go through `uv run` or Makefile targets.

```bash
uv sync                    # Install/lock dependencies
make lint                  # Ruff check
make format                # Ruff format
make check                 # Lint + compileall
make unit-test             # pytest tests/unit -q
make precommit-install     # Install pre-commit hooks (ruff auto-fix)
```

Run a single test file:
```bash
uv run pytest tests/unit/test_config.py -q
```

Run the CLI:
```bash
uv run python -m src.cli --help
uv run python -m src.cli parser --config configs/baseline.yml --pretty
```

**Post-change checklist:** Always run `make lint` and `make unit-test` after changes. Also run a live CLI verification when the change affects CLI behavior or pipeline output.

## Architecture

**Config-driven RAG pipeline CLI** (`rag-cli`) built with Typer, Pydantic, and a provider-based plugin system.

### Core Pattern: Provider Subsystems

Each subsystem in `src/core/` follows the same three-file pattern:
- `base.py` — abstract interface (e.g., `BaseParser`, `BaseChunker`)
- `factory.py` — builds the concrete provider from config
- `<provider>.py` — implementation (e.g., `unstructured.py`, `ragflow.py`)

Provider names in YAML configs map directly to filenames: `parser.provider: unstructured` → `src/core/parser/unstructured.py`.

Current subsystems: `parser/`, `convert/`, `chunker/`, `artifact_store/`, `embedding/`, `vector_store/`, `retrieval/`, `generation/`, `evaluation/`, `dataset_generation/`.

### Pipelines

`src/pipelines/` contains thin orchestration layers that:
1. Load config → Pydantic models (`src/config/models.py`)
2. Build subsystem instances via factories
3. Chain stages and persist artifacts via `ArtifactStore`

Each pipeline returns a typed result from `src/models/result.py`.

### Config System

- YAML files in `configs/` define runtime behavior (parsed by `src/config/loader.py`)
- Pydantic models in `src/config/models.py` validate all config shapes
- Environment secrets (e.g., `UNSTRUCTURED_API_KEY`, `OPENAI_API_KEY`) loaded from `.env` via pydantic-settings (`src/config/settings.py`)
- Any code that needs an API key must read it from `get_settings()` and pass it explicitly to clients — do not rely on clients auto-detecting env vars

### CLI Entry Point

`src/cli.py` defines all commands via Typer. Installed as `rag-cli` script.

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
| `query` | One-shot RAG query against an indexed collection |
| `eval create-dataset --input <chunks.json>` | Generate a QA testset from chunk artifacts (template provider) |
| `eval run --dataset <financebench\|testset>` | End-to-end RAG eval: retrieve → generate → score (RAGAS + deterministic metrics) |

## Coding Conventions

- Python 3.12, ruff line-length 100, double quotes, 4-space indent
- Pydantic models (not dataclasses) for config and domain data
- Google-style docstrings on all functions and classes
- Conventional Commits: `feat(parser):`, `fix(config):`, `test(chunker):`, `docs(plans):`
- Update `docs/plans.md` and component-specific plan docs when implementation changes design or scope
- `data/artifacts/` is generated output — never commit it
