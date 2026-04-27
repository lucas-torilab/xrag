from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from xrag.pipelines.helpers import flatten_chunks

app = typer.Typer(help="Print enrichment-relevant chunk fields from an enriched JSON artifact.")

_FEATURE_FIELDS = {
    "table_context": [
        "chunk_id",
        "chunk_type",
        "heading_path",
        "page_number",
        "content",
        "pre_text",
        "post_text",
        "content_with_weight",
    ],
    "auto_keywords": [
        "chunk_id",
        "chunk_type",
        "heading_path",
        "content",
        "important_kwd",
        "important_tks",
    ],
    "auto_questions": [
        "chunk_id",
        "chunk_type",
        "heading_path",
        "content",
        "question_kwd",
        "question_tks",
    ],
    "all": [
        "chunk_id",
        "chunk_type",
        "heading_path",
        "page_number",
        "content",
        "pre_text",
        "post_text",
        "content_with_weight",
        "important_kwd",
        "important_tks",
        "question_kwd",
        "question_tks",
    ],
}


def _has_feature(chunk: dict[str, Any], feature: str) -> bool:
    """Return whether a chunk contains fields from the selected enrichment feature."""
    if feature == "table_context":
        return any(chunk.get(field) for field in ("pre_text", "post_text", "content_with_weight"))
    if feature == "auto_keywords":
        return any(chunk.get(field) for field in ("important_kwd", "important_tks"))
    if feature == "auto_questions":
        return any(chunk.get(field) for field in ("question_kwd", "question_tks"))
    return True


def _matches_chunk_type(chunk: dict[str, Any], chunk_type: str) -> bool:
    """Filter chunks by chunk_type when requested."""
    if chunk_type == "all":
        return True
    return str(chunk.get("chunk_type", "")) == chunk_type


@app.command()
def main(
    input_path: Annotated[
        Path,
        typer.Option(
            ...,
            "--input",
            exists=True,
            dir_okay=False,
            help="Path to an enriched JSON artifact.",
        ),
    ],
    feature: Annotated[
        str,
        typer.Option(
            "--feature",
            help="One of: table_context, auto_keywords, auto_questions, all.",
        ),
    ] = "all",
    chunk_type: Annotated[
        str,
        typer.Option(
            "--chunk-type",
            help="Filter by chunk_type, for example table or text.",
        ),
    ] = "all",
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            min=1,
            help="Maximum number of chunks to print.",
        ),
    ] = 10,
) -> None:
    """Print a compact JSON array of selected enriched chunks."""
    if feature not in _FEATURE_FIELDS:
        raise typer.BadParameter(
            "feature must be one of: table_context, auto_keywords, auto_questions, all"
        )

    payload = json.loads(input_path.read_text())
    chunks = flatten_chunks(payload)

    selected: list[dict[str, Any]] = []
    for chunk in chunks:
        if not _matches_chunk_type(chunk, chunk_type):
            continue
        if not _has_feature(chunk, feature):
            continue
        selected.append(
            {field: chunk.get(field) for field in _FEATURE_FIELDS[feature] if field in chunk}
        )
        if len(selected) >= limit:
            break

    typer.echo(json.dumps(selected, indent=2))


if __name__ == "__main__":
    app()
