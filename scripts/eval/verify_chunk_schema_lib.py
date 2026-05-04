"""Shared helpers for verify_chunk_schema_refresh.py and verify_chunk_schema_convert.py.

Kept in a separate module so the executors stay thin orchestration shims and
the testable bits (derived-config rewriting, identity-set checks) are easy to
unit-test without spinning up rag-cli.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def derive_config(
    *,
    base_config_path: Path,
    pipeline_name: str,
    artifact_dir: Path,
    raw_dir: Path,
    qdrant_path: Path,
    collection_name: str,
) -> dict[str, Any]:
    """Load the canonical config and return a copy with verification paths rewritten.

    Rewrites:
        pipeline.name                          → pipeline_name
        pipeline.artifact_dir                  → artifact_dir
        sources[*].path                        → raw_dir / basename(original)
        vector_store.options.path              → qdrant_path
        vector_store.options.collection_name   → collection_name

    Every other field (chunker, parser, retrieval, generation, evaluation,
    enrichment, indexing, doc_ids, etc.) is preserved verbatim — verification
    must run the same stack as the canonical config, only relocated.
    """
    base = yaml.safe_load(Path(base_config_path).read_text())
    base["pipeline"]["name"] = pipeline_name
    base["pipeline"]["artifact_dir"] = str(artifact_dir)
    new_sources = []
    for src in base["sources"]:
        new_sources.append({**src, "path": str(Path(raw_dir) / Path(src["path"]).name)})
    base["sources"] = new_sources
    base["vector_store"]["options"]["path"] = str(qdrant_path)
    base["vector_store"]["options"]["collection_name"] = collection_name
    return base


def find_ingest_run_dir(parent: Path, before: set[Path]) -> Path:
    """Return the pipeline run-dir that ingest created under ``parent``.

    Filters to dirs that weren't in ``before`` AND contain the canonical
    ``chunked/chunks.json`` artifact.  This avoids false matches from
    ancillary dirs created during indexing (e.g. ``qdrant_db/``).

    Args:
        parent: The directory under which ingest writes its run-dir.
        before: Snapshot of directories that existed before ingest ran.

    Returns:
        The newest matching directory.

    Raises:
        RuntimeError: If no qualifying directory is found.
    """
    candidates = [
        p
        for p in parent.iterdir()
        if p.is_dir() and p not in before and (p / "chunked" / "chunks.json").exists()
    ]
    if not candidates:
        raise RuntimeError(
            f"ingest did not create a new run dir with chunked/chunks.json under {parent}"
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def chunk_id_set_from_artifact(path: Path) -> set[str]:
    """Return the set of ``chunk_id`` values from a chunks.json file.

    Tolerates both legacy shapes (multi-doc dict, bare list) and the V2
    envelope so the convert-mode identity-set guardrail can compare a
    pre-migration artifact against its post-migration form.
    """
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict) and "chunks" in raw:
        chunks = raw["chunks"]
    elif isinstance(raw, dict):
        chunks = [c for doc_chunks in raw.values() for c in doc_chunks]
    elif isinstance(raw, list):
        chunks = raw
    else:
        raise ValueError(f"unsupported chunks shape: {type(raw).__name__}")
    return {c["chunk_id"] for c in chunks}
