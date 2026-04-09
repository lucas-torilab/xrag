from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from src.config.loader import load_config
from src.config.validator import validate_config
from src.pipelines.parser import run_parser_pipeline

app = typer.Typer(help="Config-driven RAG CLI")


@app.command("parser")
def parser_command(
    config: Annotated[
        Path, typer.Option(..., exists=True, dir_okay=False, help="Path to a YAML config file")
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            None,
            file_okay=False,
            help="Optional output directory override. If set, parser artifacts are written here.",
        ),
    ] = None,
    pretty: Annotated[bool, typer.Option(False, help="Pretty-print the pipeline result JSON.")] = (
        False
    ),
) -> None:
    """Run the parser pipeline from a YAML config.

    Args:
        config: Path to the runtime YAML config.
        output_dir: Optional explicit artifact directory for this run.
        pretty: Whether to pretty-print the JSON result.
    """
    parsed_config = load_config(config)
    validate_config(parsed_config, command="parser")
    result = run_parser_pipeline(
        config=parsed_config,
        config_path=config,
        output_dir=output_dir,
    )
    if pretty:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
    else:
        typer.echo(json.dumps(result.model_dump(mode="json")))


@app.command("indexing")
def indexing_command(
    config: Annotated[
        Path, typer.Option(..., exists=True, dir_okay=False, help="Path to a YAML config file")
    ],
) -> None:
    """Placeholder for the indexing pipeline command.

    Args:
        config: Path to the runtime YAML config.
    """
    raise NotImplementedError(f"indexing pipeline is not implemented yet for config {config}")


def main() -> None:
    """Run the Typer application."""
    app()


if __name__ == "__main__":
    main()
