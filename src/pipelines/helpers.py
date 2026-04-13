from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config.models import AppConfig
from src.core.common.ids import new_run_id


def resolve_output_dir(config: AppConfig, output_dir: Path | None) -> tuple[str, Path]:
    """Resolve the artifact output directory for a run.

    Args:
        config: Application config.
        output_dir: Optional explicit output directory override.

    Returns:
        Tuple of run id and resolved output directory path.
    """
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = output_dir.name
        return run_id, output_dir

    run_id = new_run_id(prefix=config.pipeline.name)
    resolved = config.pipeline.artifact_dir / run_id
    resolved.mkdir(parents=True, exist_ok=True)
    return run_id, resolved


def flatten_chunks(payload: Any) -> list[dict[str, Any]]:
    """Flatten a chunks.json payload into a single list of chunk dicts.

    Args:
        payload: Either a list of chunks or a doc_id-to-chunks mapping.

    Returns:
        A flat list of chunk dicts.
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        chunks: list[dict[str, Any]] = []
        for doc_chunks in payload.values():
            if isinstance(doc_chunks, list):
                chunks.extend(doc_chunks)
        return chunks
    raise ValueError("chunks.json must be a list of chunks or a doc_id-to-chunks mapping")
