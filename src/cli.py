from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from src.config.loader import load_config, load_preprocess_config
from src.config.validator import validate_config
from src.pipelines.convert import run_convert_pipeline
from src.pipelines.dataset_peek import peek_datasets
from src.pipelines.parser import run_parser_pipeline
from src.pipelines.parser_preprocess import run_parser_preprocess_pipeline
from src.pipelines.parser_review import run_parser_review_pipeline

app = typer.Typer(help="Config-driven RAG CLI")
eval_app = typer.Typer(help="Evaluation workflows")
dataset_app = typer.Typer(help="Dataset exploration workflows")
parser_app = typer.Typer(
    help="Parser workflows",
    invoke_without_command=True,
    no_args_is_help=False,
)
app.add_typer(eval_app, name="eval")
app.add_typer(dataset_app, name="dataset")
app.add_typer(parser_app, name="parser")


@app.command("convert")
def convert_command(
    source: Annotated[str, typer.Option(..., help="Source format, for example `docx`.")],
    target: Annotated[str, typer.Option(..., help="Target format, for example `pdf`.")],
    input_path: Annotated[
        Path,
        typer.Option("--input", exists=True, dir_okay=False, help="Input file path."),
    ],
    output_path: Annotated[
        Path,
        typer.Option("--output", dir_okay=False, help="Output file path."),
    ],
) -> None:
    """Convert one file from a source format to a target format.

    Args:
        source: Source file format.
        target: Target file format.
        input_path: Input file path.
        output_path: Output file path.
    """
    converted_path = run_convert_pipeline(
        source_format=source,
        target_format=target,
        input_path=input_path,
        output_path=output_path,
    )
    typer.echo(json.dumps({"output_path": str(converted_path)}))


@parser_app.callback()
def parser_command(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Path to a YAML config file"),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            file_okay=False,
            help="Optional output directory override. If set, parser artifacts are written here.",
        ),
    ] = None,
    pretty: Annotated[bool, typer.Option(help="Pretty-print the pipeline result JSON.")] = False,
) -> None:
    """Run the parser pipeline from a YAML config.

    Args:
        config: Path to the runtime YAML config.
        output_dir: Optional explicit artifact directory for this run.
        pretty: Whether to pretty-print the JSON result.
    """
    if ctx.invoked_subcommand is not None:
        return
    if config is None:
        raise typer.BadParameter("Missing option '--config'.")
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


@parser_app.command("review")
def parser_review_command(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            exists=True,
            dir_okay=False,
            help="Path to saved Unstructured JSON parser output.",
        ),
    ],
    output_format: Annotated[
        str,
        typer.Option(help="Review output format. Supported by Unstructured: html, markdown, text."),
    ] = "html",
    output_path: Annotated[
        Path | None,
        typer.Option("--output", dir_okay=False, help="Optional rendered output file path."),
    ] = None,
) -> None:
    """Render saved parser output into a reviewable document format.

    Args:
        input_path: Path to saved Unstructured parser output JSON.
        output_format: Requested review output format.
        output_path: Optional explicit destination path.
    """
    result = run_parser_review_pipeline(
        input_path=input_path,
        output_format=output_format,
        output_path=output_path,
    )
    typer.echo(json.dumps(result.model_dump(mode="json")))


@parser_app.command("preprocess")
def parser_preprocess_command(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            exists=True,
            dir_okay=False,
            help="Path to saved Unstructured JSON parser output.",
        ),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            file_okay=False,
            help="Optional output directory for normalized parser artifacts.",
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            exists=True,
            dir_okay=False,
            help="Optional YAML config for preprocess step toggles.",
        ),
    ] = None,
) -> None:
    """Normalize saved parser output into lighter-weight artifacts.

    Args:
        input_path: Path to saved Unstructured parser output JSON.
        output_dir: Optional explicit output directory for normalized artifacts.
        config: Optional preprocess YAML config path.
    """
    preprocess_config = load_preprocess_config(config) if config is not None else None
    result = run_parser_preprocess_pipeline(
        input_path=input_path,
        output_dir=output_dir,
        config=preprocess_config,
    )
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


@dataset_app.command("peek")
def dataset_peek_command(
    dataset: Annotated[
        str,
        typer.Option(
            "--dataset",
            help="Dataset to inspect: `financebench`, `t2-ragbench`, `finder`, or `all`.",
        ),
    ] = "all",
    root: Annotated[
        Path,
        typer.Option(
            "--root",
            file_okay=False,
            help="Root directory containing downloaded datasets.",
        ),
    ] = Path("data/datasets"),
    samples: Annotated[
        int,
        typer.Option("--samples", min=1, help="Number of sample rows or files to print."),
    ] = 2,
    pretty: Annotated[bool, typer.Option(help="Pretty-print the output JSON.")] = False,
) -> None:
    """Inspect downloaded benchmark datasets and print sample content.

    Args:
        dataset: Dataset selector or ``all``.
        root: Root directory containing downloaded datasets.
        samples: Number of sample rows or files to include.
        pretty: Whether to pretty-print the output JSON.
    """
    result = peek_datasets(dataset_root=root, dataset_name=dataset, samples=samples)
    if pretty:
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(json.dumps(result))


@eval_app.command("create-dataset")
def eval_create_dataset_command() -> None:
    """Placeholder for golden dataset generation workflow."""
    raise NotImplementedError("eval create-dataset is not implemented yet")


def main() -> None:
    """Run the Typer application."""
    app()


if __name__ == "__main__":
    main()
