from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from xrag.config.loader import load_rag_config
from xrag.config.models import EnrichmentConfig
from xrag.config.settings import get_settings
from xrag.core.enrichment.pipeline import run_enrichment_pipeline
from xrag.models.chunk_adapters import payload_to_chunk
from xrag.pipelines.helpers import flatten_chunks

app = typer.Typer(help="Run enrichment over chunks.json and save the enriched output.")


def _default_output_path(input_path: Path, config_path: Path) -> Path:
    """Build a stable default output path for preview artifacts."""
    return input_path.parent.parent / "enriched" / f"{config_path.stem}.json"


def _log(message: str, *, verbose: bool) -> None:
    """Write a progress line to stderr when verbose mode is enabled."""
    if verbose:
        typer.echo(message, err=True)


def _progress_logger(event: dict[str, Any], *, verbose: bool) -> None:
    """Render step-level progress events from the enrichment pipeline."""
    if not verbose:
        return
    if event.get("event") == "step_start":
        typer.echo(
            (
                f"[enrichment] step {event['step_index']}/{event['step_total']} "
                f"start {event['step_name']} on {event['chunk_count']} chunks"
            ),
            err=True,
        )
        return
    if event.get("event") == "step_end":
        typer.echo(
            (
                f"[enrichment] step {event['step_index']}/{event['step_total']} "
                f"done {event['step_name']} in {event['elapsed_seconds']:.3f}s"
            ),
            err=True,
        )
        return
    if event.get("event") == "step_error":
        typer.echo(
            (
                f"[enrichment] step {event['step_index']}/{event['step_total']} "
                f"failed {event['step_name']} after {event['elapsed_seconds']:.3f}s: "
                f"{event['error']}"
            ),
            err=True,
        )
        return
    if event.get("event") == "step_progress":
        typer.echo(
            (
                f"[enrichment] {event['step_name']} "
                f"{event['processed_chunks']}/{event['total_chunks']} chunks "
                f"(cache_hits={event['cache_hits']} api_calls={event['api_calls']}) "
                f"elapsed={event['elapsed_seconds']:.3f}s"
            ),
            err=True,
        )


def _enrich_payload(
    payload: Any,
    pipeline: list[str],
    options: dict[str, dict[str, Any]],
    *,
    verbose: bool,
) -> Any:
    """Apply enrichment while preserving the original payload shape."""
    settings = get_settings()
    if _is_envelope(payload):
        enriched = run_enrichment_pipeline(
            flatten_chunks(payload),
            config=_build_enrichment_config(pipeline, options),
            progress_callback=lambda event: _progress_logger(event, verbose=verbose),
            settings=settings,
        )
        return {
            "schema_version": str(payload.get("schema_version") or "1"),
            "chunks": [payload_to_chunk(chunk).model_dump(mode="json") for chunk in enriched],
        }
    if isinstance(payload, list):
        return run_enrichment_pipeline(
            flatten_chunks(payload),
            config=_build_enrichment_config(pipeline, options),
            progress_callback=lambda event: _progress_logger(event, verbose=verbose),
            settings=settings,
        )
    if isinstance(payload, dict):
        output: dict[str, list[dict[str, Any]]] = {}
        for doc_id, chunks in payload.items():
            if not isinstance(chunks, list):
                raise ValueError("chunks.json mapping values must be lists")
            _log(f"[enrichment] document {doc_id}: {len(chunks)} chunks", verbose=verbose)
            output[str(doc_id)] = run_enrichment_pipeline(
                flatten_chunks(chunks),
                config=_build_enrichment_config(pipeline, options),
                progress_callback=lambda event: _progress_logger(event, verbose=verbose),
                settings=settings,
            )
        return output
    raise ValueError("chunks.json must be a list of chunks or a doc_id-to-chunks mapping")


def _is_envelope(payload: Any) -> bool:
    """Return whether the payload is the canonical chunks envelope."""
    return isinstance(payload, dict) and "schema_version" in payload and "chunks" in payload


def _build_enrichment_config(
    pipeline: list[str],
    options: dict[str, dict[str, Any]],
) -> EnrichmentConfig:
    """Create the validated enrichment config used by the preview script."""
    return EnrichmentConfig(pipeline=pipeline, options=options)


@app.command()
def main(
    input_path: Annotated[
        Path,
        typer.Option(
            ...,
            "--input",
            exists=True,
            dir_okay=False,
            help="Path to chunked/chunks.json.",
        ),
    ],
    config_path: Annotated[
        Path,
        typer.Option(
            ...,
            "--config",
            exists=True,
            dir_okay=False,
            help="Path to a full RAG config with an enrichment section.",
        ),
    ],
    output_path: Annotated[
        str,
        typer.Option(
            "--output",
            help=(
                "Optional enriched output path. Defaults to "
                "data/artifacts/.../enriched/<config>.json."
            ),
        ),
    ] = "",
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            help="Print progress and step timing to stderr while enrichment runs.",
        ),
    ] = False,
) -> None:
    """Run the configured enrichment pipeline and save enriched chunks as JSON."""
    started_at = time.perf_counter()
    config = load_rag_config(config_path)
    if not config.enrichment.pipeline:
        raise typer.BadParameter("Config must include a non-empty enrichment.pipeline.")

    _log(f"[enrichment] config: {config_path}", verbose=verbose)
    _log(f"[enrichment] input: {input_path}", verbose=verbose)
    _log(
        f"[enrichment] pipeline: {', '.join(config.enrichment.pipeline)}",
        verbose=verbose,
    )
    payload = json.loads(input_path.read_text())
    enriched_payload = _enrich_payload(
        payload,
        pipeline=list(config.enrichment.pipeline),
        options=dict(config.enrichment.options),
        verbose=verbose,
    )

    resolved_output = (
        Path(output_path) if output_path else _default_output_path(input_path, config_path)
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(json.dumps(enriched_payload, indent=2))

    chunk_count = len(flatten_chunks(enriched_payload))
    _log(f"[enrichment] output: {resolved_output}", verbose=verbose)
    _log(
        f"[enrichment] finished {chunk_count} chunks in {time.perf_counter() - started_at:.3f}s",
        verbose=verbose,
    )
    typer.echo(
        json.dumps(
            {
                "input_path": str(input_path),
                "output_path": str(resolved_output),
                "chunk_count": chunk_count,
                "enrichment_steps": list(config.enrichment.pipeline),
            }
        )
    )


if __name__ == "__main__":
    app()
