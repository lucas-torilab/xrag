"""Unit tests for the derived-config helper used by verify_chunk_schema_*.py."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.eval.verify_chunk_schema_lib import (
    chunk_id_set_from_artifact,
    derive_config,
    find_ingest_run_dir,
)


def _write_base(tmp_path: Path) -> Path:
    base = tmp_path / "base.yml"
    base.write_text(
        yaml.safe_dump(
            {
                "pipeline": {
                    "name": "rag-ir-mvp3-all-docs",
                    "artifact_dir": "data/dev/ir_document",
                    "doc_ids": ["f1-doc", "pj-doc"],
                },
                "sources": [
                    {"path": "data/raw/ir_document/F1-file.docx", "doc_id": "f1-doc"},
                    {"path": "data/raw/ir_document/Pj.docx", "doc_id": "pj-doc"},
                ],
                "vector_store": {
                    "provider": "qdrant",
                    "options": {
                        "collection_name": "ir_document_mvp3_all_docs",
                        "path": "data/dev/ir_document/qdrant_db",
                    },
                },
                "chunker": {"provider": "section_table"},
            }
        )
    )
    return base


def test_derive_config_rewrites_pipeline_and_paths(tmp_path: Path) -> None:
    """Derived config swaps pipeline.name, artifact_dir, sources, qdrant path, collection."""
    base = _write_base(tmp_path)
    raw_dir = tmp_path / "_verify-refresh-20260504-1530" / "raw"
    artifact_dir = tmp_path / "_verify-refresh-20260504-1530"
    qdrant_path = artifact_dir / "qdrant_db"

    derived = derive_config(
        base_config_path=base,
        pipeline_name="rag-ir-mvp3-all-docs-verify-refresh-a",
        artifact_dir=artifact_dir,
        raw_dir=raw_dir,
        qdrant_path=qdrant_path,
        collection_name="ir_document_mvp3_verify_refresh_20260504_1530",
    )

    assert derived["pipeline"]["name"] == "rag-ir-mvp3-all-docs-verify-refresh-a"
    assert derived["pipeline"]["artifact_dir"] == str(artifact_dir)
    # Sources keep their doc_id, paths rewritten under raw_dir by basename.
    assert derived["sources"] == [
        {"path": str(raw_dir / "F1-file.docx"), "doc_id": "f1-doc"},
        {"path": str(raw_dir / "Pj.docx"), "doc_id": "pj-doc"},
    ]
    assert derived["vector_store"]["options"]["path"] == str(qdrant_path)
    assert (
        derived["vector_store"]["options"]["collection_name"]
        == "ir_document_mvp3_verify_refresh_20260504_1530"
    )


def test_chunk_id_set_from_legacy_multi_doc_dict(tmp_path: Path) -> None:
    """Legacy multi-doc dict — IDs flattened across documents."""
    path = tmp_path / "chunks.json"
    path.write_text(
        json.dumps(
            {
                "f1-doc": [{"chunk_id": "f1-doc:1"}, {"chunk_id": "f1-doc:2"}],
                "pj-doc": [{"chunk_id": "pj-doc:1"}],
            }
        )
    )
    assert chunk_id_set_from_artifact(path) == {"f1-doc:1", "f1-doc:2", "pj-doc:1"}


def test_chunk_id_set_from_v2_envelope(tmp_path: Path) -> None:
    """V2 envelope — chunks under the top-level 'chunks' key."""
    path = tmp_path / "chunks.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {"chunk_id": "f1-doc:1"},
                    {"chunk_id": "f1-doc:2"},
                    {"chunk_id": "pj-doc:1"},
                ],
            }
        )
    )
    assert chunk_id_set_from_artifact(path) == {"f1-doc:1", "f1-doc:2", "pj-doc:1"}


def test_find_ingest_run_dir_ignores_qdrant_db(tmp_path: Path) -> None:
    """qdrant_db/ created during indexing must not be mistaken for the pipeline run-dir."""
    # Simulate pre-ingest snapshot: only raw/ existed.
    raw = tmp_path / "raw"
    raw.mkdir()
    before = {raw}

    # Simulate ingest outcome: pipeline run-dir + qdrant_db/ both appear.
    run_dir = tmp_path / "rag-ir-mvp3-all-docs-verify-refresh-a_20260504T150000Z_abc12345"
    run_dir.mkdir()
    (run_dir / "chunked").mkdir()
    (run_dir / "chunked" / "chunks.json").write_text("{}")

    qdrant_db = tmp_path / "qdrant_db"
    qdrant_db.mkdir()

    assert find_ingest_run_dir(tmp_path, before) == run_dir


def test_find_ingest_run_dir_raises_when_no_chunks(tmp_path: Path) -> None:
    """RuntimeError when no new dir with chunked/chunks.json exists."""
    raw = tmp_path / "raw"
    raw.mkdir()
    before = {raw}

    # Only qdrant_db/ appeared — no pipeline run-dir.
    (tmp_path / "qdrant_db").mkdir()

    import pytest

    with pytest.raises(RuntimeError, match="chunked/chunks.json"):
        find_ingest_run_dir(tmp_path, before)


def test_derive_config_preserves_unrelated_fields(tmp_path: Path) -> None:
    """Fields the helper does not touch (chunker, doc_ids) must come through unchanged."""
    base = _write_base(tmp_path)

    derived = derive_config(
        base_config_path=base,
        pipeline_name="x",
        artifact_dir=tmp_path / "out",
        raw_dir=tmp_path / "out" / "raw",
        qdrant_path=tmp_path / "out" / "qdrant_db",
        collection_name="x",
    )

    assert derived["chunker"] == {"provider": "section_table"}
    assert derived["pipeline"]["doc_ids"] == ["f1-doc", "pj-doc"]
