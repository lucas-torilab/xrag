"""Unit tests for scripts.eval.migrate_chunk_artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.eval.migrate_chunk_artifacts import migrate_chunks_file, migrate_path


def test_migrated_chunks_preserve_identity_set(tmp_path: Path) -> None:
    """Benchmark-neutrality guardrail: chunk_id set is byte-identical
    pre and post migration. Per PRD #30, any drift caused only by schema
    migration is a regression."""
    legacy = {
        "f1-doc": [
            {"chunk_id": f"f1-doc:chunk:{i}", "doc_id": "f1-doc", "content": f"c{i}"}
            for i in range(1, 11)
        ],
        "pj-doc": [
            {"chunk_id": f"pj-doc:chunk:{i}", "doc_id": "pj-doc", "content": f"p{i}"}
            for i in range(1, 6)
        ],
    }
    expected_ids = {c["chunk_id"] for chunks in legacy.values() for c in chunks}
    p = tmp_path / "chunks.json"
    p.write_text(json.dumps(legacy))

    migrate_chunks_file(p)

    after = json.loads(p.read_text())
    after_ids = {c["chunk_id"] for c in after["chunks"]}
    assert after_ids == expected_ids
    assert len(after["chunks"]) == 15  # 10 + 5, no de-dup, no loss


def test_migrate_path_walks_directory(tmp_path: Path) -> None:
    legacy = {"d1": [{"chunk_id": "c1", "doc_id": "d1", "content": "x"}]}
    (tmp_path / "run-a" / "chunked").mkdir(parents=True)
    (tmp_path / "run-b" / "chunked").mkdir(parents=True)
    (tmp_path / "run-c").mkdir()
    (tmp_path / "run-a" / "chunked" / "chunks.json").write_text(json.dumps(legacy))
    (tmp_path / "run-b" / "chunked" / "chunks.json").write_text(json.dumps(legacy))
    # Already-V2 file in run-c — excluded from the migrated list.
    (tmp_path / "run-c" / "chunks.json").write_text(
        json.dumps({"schema_version": "1", "chunks": []})
    )

    migrated = migrate_path(tmp_path)

    assert len(migrated) == 2
    for p in migrated:
        envelope = json.loads(p.read_text())
        assert envelope["schema_version"] == "1"


def test_migrate_path_dry_run_writes_nothing(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    legacy = {"d1": [{"chunk_id": "c1", "doc_id": "d1", "content": "alpha"}]}
    original_bytes = json.dumps(legacy)
    p.write_text(original_bytes)

    migrated = migrate_path(p, dry_run=True)

    assert p.read_text() == original_bytes
    assert not (p.parent / (p.name + ".legacy-bak")).exists()
    assert migrated == [p]  # reports the file it would have migrated


def test_migrate_writes_backup_with_original_bytes(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    legacy = {"d1": [{"chunk_id": "c1", "doc_id": "d1", "content": "alpha"}]}
    original_bytes = json.dumps(legacy)
    p.write_text(original_bytes)

    migrate_chunks_file(p)

    backup = p.parent / (p.name + ".legacy-bak")
    assert backup.exists()
    assert backup.read_text() == original_bytes


def test_migrate_already_v2_is_skipped(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    envelope = {
        "schema_version": "1",
        "chunks": [{"chunk_id": "c1", "doc_id": "d1", "content": "alpha"}],
    }
    original_bytes = json.dumps(envelope, indent=4)  # idiosyncratic indent
    p.write_text(original_bytes)

    migrate_chunks_file(p)

    assert p.read_text() == original_bytes  # untouched, byte-faithful


def test_migrate_flat_list_to_v2_envelope(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    p.write_text(
        json.dumps(
            [
                {"chunk_id": "c1", "doc_id": "d1", "content": "alpha"},
                {"chunk_id": "c2", "doc_id": "d1", "content": "beta"},
            ]
        )
    )

    migrate_chunks_file(p)

    after = json.loads(p.read_text())
    assert after["schema_version"] == "1"
    assert {c["chunk_id"] for c in after["chunks"]} == {"c1", "c2"}


def test_migrate_multi_doc_dict_to_v2_envelope(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    p.write_text(
        json.dumps(
            {
                "f1-doc": [{"chunk_id": "f1:1", "doc_id": "f1-doc", "content": "alpha"}],
                "pj-doc": [{"chunk_id": "pj:1", "doc_id": "pj-doc", "content": "beta"}],
            }
        )
    )

    migrate_chunks_file(p)

    after = json.loads(p.read_text())
    assert after["schema_version"] == "1"
    assert {c["chunk_id"] for c in after["chunks"]} == {"f1:1", "pj:1"}
