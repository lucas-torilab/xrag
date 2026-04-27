# Repository Guidelines

## Project Structure & Module Organization

- `src/cli.py`: Typer CLI entrypoint for `rag-cli`.
- `src/config/`: YAML loading, Pydantic config models, and environment-backed settings.
- `src/core/`: provider-based subsystems. Use one folder per subsystem, for example `src/core/parser/` with `base.py`, `factory.py`, and provider files such as `unstructured.py`.
- `src/models/`: repo-owned Pydantic models for normalized outputs such as `Document`, `Manifest`, and pipeline results.
- `src/pipelines/`: thin orchestration layers. `parser.py` runs the parser workflow.
- `configs/`: runtime YAML configs such as `baseline.yml`.
- `docs/`: master plan, parser plan, terminology, and survey notes.
- `data/`: local inputs and parser artifacts. Treat `data/artifacts/` as generated output.

## Build, Test, and Development Commands

- `uv sync`: install and lock dependencies.
- `uv run python -m src.cli --help`: show CLI commands.
- `uv run python -m src.cli parser --config configs/baseline.yml --pretty`: run the parser pipeline.
- `uv run python -m src.cli parser --config configs/baseline.yml --output-dir data/artifacts/dev-run --pretty`: run parser and force output into a specific directory.
- `uv run ruff check .`: lint the repo.
- `uv run ruff format .`: format Python code.
- `python3 -m compileall src`: quick syntax validation.

## Coding Style & Naming Conventions

- Target Python `3.11+`.
- Use 4-space indentation and ASCII unless a file already requires Unicode.
- Prefer small, explicit modules over large utility files.
- Use `snake_case` for files, functions, and variables; `PascalCase` for classes.
- Keep provider naming consistent with config values, for example `parser.provider: unstructured` maps to `src/core/parser/unstructured.py`.
- Use Pydantic models, not dataclasses, for config and repo-owned data models.
- Write docstrings for all functions and classes.
- Use Google-style docstrings consistently.

## Testing Guidelines

- Put tests under `tests/unit/` and `tests/integration/`.
- Name test files `test_<feature>.py`.
- Unit test factory selection, config validation, and parser normalization.
- Integration test the CLI path with `uv run python -m src.cli parser ...`, mocking Unstructured where possible.
- Always run lint after implementation changes.
- Always run the relevant tests after implementation changes.
- Always run a live verification command after finishing a task, not only unit or integration tests. Prefer exercising the real CLI or the real entrypoint touched by the change and confirm the observable output or generated artifact.
- For current local development, the minimum post-change checks are `make lint` and `make unit-test`.
- Always update related documentation after finishing a task when behavior, commands, interfaces, outputs, or workflow changed. This includes `README.md` when user-facing usage or command surface changed.
- Always update the relevant plan docs after finishing a feature.
- For current repo structure, update `docs/plans.md` and the component-specific plan such as `docs/parser-plan.md` when the implementation changes the intended design or completed scope.

## Security & Configuration Tips

- Keep secrets in `.env`; never commit API keys.
- Required setting for the current parser: `UNSTRUCTURED_API_KEY`.
- Save raw provider output for traceability, but keep downstream logic dependent on normalized repo models.

## Commit & Pull Request Guidelines

- Follow Conventional Commits: https://www.conventionalcommits.org/en/v1.0.0/
- Use commit messages like `feat(parser): add unstructured raw output` or `test(parser): add fast unit tests`.
- PRs should include: purpose, main files changed, command(s) run for verification, and any config or artifact format changes.
