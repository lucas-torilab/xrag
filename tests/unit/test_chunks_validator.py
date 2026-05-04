"""Unit tests for xrag.models.chunks.

Covers validate_chunks, validate_chunks_file, chunks_json_schema.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from xrag.models.chunks import (
    chunks_json_schema,
    validate_chunks,
    validate_chunks_file,
)
from xrag.models.document import Chunk, ChunkMetadata

# ---------------------------------------------------------------- validate_chunks
# — Chunk objects


def test_chunk_requires_doc_id() -> None:
    with pytest.raises(ValidationError):
        Chunk(id="c1", text="alpha")


def test_chunk_metadata_rejects_wrong_heading_path_type() -> None:
    with pytest.raises(ValidationError):
        Chunk(
            id="c1",
            doc_id="d1",
            text="alpha",
            metadata={"heading_path": "Document > Revenue"},
        )


def test_chunk_metadata_accepts_typed_known_fields() -> None:
    chunk = Chunk(
        id="c1",
        doc_id="d1",
        text="alpha",
        metadata={"heading_path": ["Document", "Revenue"]},
    )

    assert isinstance(chunk.metadata, ChunkMetadata)
    assert chunk.metadata.heading_path == ["Document", "Revenue"]


def test_chunk_metadata_rejects_wrong_source_element_ids_type() -> None:
    with pytest.raises(ValidationError):
        Chunk(
            id="c1",
            doc_id="d1",
            text="alpha",
            metadata={"source_element_ids": "elem-1"},
        )


def test_valid_chunk_list_ok() -> None:
    r = validate_chunks(
        [Chunk(id="c1", doc_id="d1", text="alpha"), Chunk(id="c2", doc_id="d1", text="beta")]
    )
    assert r.ok
    assert r.chunk_count == 2
    assert r.errors == []


def test_empty_list_ok() -> None:
    r = validate_chunks([])
    assert r.ok
    assert r.chunk_count == 0


def test_not_a_list_returns_root_error() -> None:
    r = validate_chunks({"id": "c1", "text": "hello"})
    assert not r.ok
    assert any(e.code == "chunks_invalid_root" for e in r.errors)


def test_non_dict_non_chunk_item_returns_root_error() -> None:
    r = validate_chunks(["not-a-dict"])
    assert not r.ok
    assert any(e.code == "chunks_invalid_root" for e in r.errors)


def test_duplicate_id_chunk_objects() -> None:
    r = validate_chunks(
        [Chunk(id="c1", doc_id="d1", text="a"), Chunk(id="c1", doc_id="d1", text="b")]
    )
    assert not r.ok
    dups = [e for e in r.errors if e.code == "chunk_id_duplicate"]
    assert len(dups) == 1
    assert dups[0].index == 1


def test_reserved_metadata_key_error() -> None:
    r = validate_chunks([Chunk(id="c1", doc_id="d1", text="hello", metadata={"tenant_id": "dev"})])
    assert not r.ok
    assert any(e.code == "chunk_metadata_reserved_key" for e in r.errors)


def test_multiple_reserved_keys() -> None:
    r = validate_chunks(
        [Chunk(id="c1", doc_id="d1", text="hi", metadata={"tenant_id": "x", "document_id": "y"})]
    )
    assert not r.ok
    assert sum(1 for e in r.errors if e.code == "chunk_metadata_reserved_key") == 2


def test_parent_id_unknown_is_warning_not_error() -> None:
    r = validate_chunks([Chunk(id="c1", doc_id="d1", text="hello", parent_id="missing_parent")])
    assert r.ok  # warning only — parent may be in a different batch
    assert any(w.code == "chunk_parent_id_unknown" for w in r.warnings)


def test_parent_id_known_no_warning() -> None:
    r = validate_chunks(
        [
            Chunk(id="parent", doc_id="d1", text="parent text"),
            Chunk(id="child", doc_id="d1", text="child text", parent_id="parent"),
        ]
    )
    assert r.ok
    assert r.warnings == []


# ---------------------------------------------------------------- validate_chunks
# — raw dicts


def test_dict_valid() -> None:
    r = validate_chunks([{"id": "c1", "doc_id": "d1", "text": "hello world"}])
    assert r.ok


def test_dict_missing_id() -> None:
    r = validate_chunks([{"doc_id": "d1", "text": "hello"}])
    assert not r.ok
    errs = [e for e in r.errors if e.code == "chunk_field_missing" and e.field == "id"]
    assert errs


def test_dict_missing_doc_id() -> None:
    r = validate_chunks([{"id": "c1", "text": "hello"}])
    assert not r.ok
    errs = [e for e in r.errors if e.code == "chunk_field_missing" and e.field == "doc_id"]
    assert errs


def test_dict_missing_text() -> None:
    r = validate_chunks([{"id": "c1", "doc_id": "d1"}])
    assert not r.ok
    errs = [e for e in r.errors if e.code == "chunk_field_missing" and e.field == "text"]
    assert errs


def test_dict_text_whitespace_only() -> None:
    r = validate_chunks([{"id": "c1", "doc_id": "d1", "text": "   \n\t"}])
    assert not r.ok
    assert any(e.code == "chunk_text_empty" for e in r.errors)


def test_dict_id_too_long() -> None:
    r = validate_chunks([{"id": "x" * 129, "doc_id": "d1", "text": "hello"}])
    assert not r.ok
    assert any(e.code == "chunk_id_too_long" for e in r.errors)


def test_dict_id_at_limit_ok() -> None:
    r = validate_chunks([{"id": "x" * 128, "doc_id": "d1", "text": "hello"}])
    assert r.ok


def test_dict_text_too_long() -> None:
    r = validate_chunks([{"id": "c1", "doc_id": "d1", "text": "a" * (32 * 1024 + 1)}])
    assert not r.ok
    assert any(e.code == "chunk_text_too_long" for e in r.errors)


def test_dict_text_at_limit_ok() -> None:
    r = validate_chunks([{"id": "c1", "doc_id": "d1", "text": "a" * (32 * 1024)}])
    assert r.ok


def test_dict_reserved_metadata_key() -> None:
    r = validate_chunks([{"id": "c1", "doc_id": "d1", "text": "hi", "metadata": {"doc_id": "x"}}])
    assert not r.ok
    assert any(e.code == "chunk_metadata_reserved_key" for e in r.errors)


def test_dict_uses_chunk_id_key() -> None:
    """Dicts may use 'chunk_id' instead of 'id' — both are accepted."""
    r = validate_chunks([{"chunk_id": "c1", "doc_id": "d1", "text": "hello"}])
    assert r.ok


def test_dict_uses_content_key() -> None:
    """Dicts may use 'content' instead of 'text' — both are accepted."""
    r = validate_chunks([{"id": "c1", "doc_id": "d1", "content": "hello"}])
    assert r.ok


def test_dict_duplicate_ids() -> None:
    r = validate_chunks(
        [
            {"id": "c1", "doc_id": "d1", "text": "a"},
            {"id": "c1", "doc_id": "d1", "text": "b"},
        ]
    )
    assert not r.ok
    assert any(e.code == "chunk_id_duplicate" for e in r.errors)


def test_mixed_chunk_and_dict() -> None:
    r = validate_chunks(
        [Chunk(id="c1", doc_id="d1", text="hi"), {"id": "c2", "doc_id": "d1", "text": "there"}]
    )
    assert r.ok


def test_multiple_errors_collected() -> None:
    chunks = [
        {"doc_id": "d1", "text": "missing_id"},  # missing id
        {"id": "c1", "doc_id": "d1", "text": "   "},  # empty text
        {"id": "c1", "doc_id": "d1", "text": "dupe"},  # duplicate id
    ]
    r = validate_chunks(chunks)
    assert not r.ok
    codes = {e.code for e in r.errors}
    assert "chunk_field_missing" in codes
    assert "chunk_text_empty" in codes
    assert "chunk_id_duplicate" in codes


# ---------------------------------------------------------------- validate_chunks_file


def test_file_valid_envelope(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {"id": "c1", "doc_id": "d1", "text": "hello"},
                    {"id": "c2", "doc_id": "d1", "text": "world"},
                ],
            }
        )
    )
    r = validate_chunks_file(p)
    assert r.ok
    assert r.chunk_count == 2


def test_file_plain_array_rejected(tmp_path: Path) -> None:
    p = tmp_path / "plain.json"
    p.write_text(json.dumps([{"id": "c1", "doc_id": "d1", "text": "alpha"}]))
    r = validate_chunks_file(p)
    assert not r.ok
    assert any(e.code == "chunks_legacy_envelope" for e in r.errors)


def test_file_wrong_schema_version(tmp_path: Path) -> None:
    p = tmp_path / "bad_version.json"
    p.write_text(json.dumps({"schema_version": "99", "chunks": []}))
    r = validate_chunks_file(p)
    assert not r.ok
    assert any(e.code == "chunks_schema_version" for e in r.errors)


def test_file_missing_schema_version_raises(tmp_path: Path) -> None:
    p = tmp_path / "no_version.json"
    p.write_text(json.dumps({"chunks": [{"id": "c1", "doc_id": "d1", "text": "hi"}]}))
    r = validate_chunks_file(p)
    assert not r.ok
    assert any(e.code == "chunks_schema_version" for e in r.errors)


def test_validate_rejects_legacy_flat_list(tmp_path: Path) -> None:
    p = tmp_path / "legacy_list.json"
    p.write_text(json.dumps([{"id": "c1", "doc_id": "d1", "text": "hi"}]))
    r = validate_chunks_file(p)
    assert not r.ok
    assert any(e.code == "chunks_legacy_envelope" for e in r.errors)


def test_validate_rejects_legacy_multi_doc_dict_envelope(tmp_path: Path) -> None:
    p = tmp_path / "legacy.json"
    p.write_text(
        json.dumps(
            {
                "f1-doc": [{"id": "c1", "doc_id": "f1-doc", "text": "hello"}],
                "pj-doc": [{"id": "c2", "doc_id": "pj-doc", "text": "world"}],
            }
        )
    )
    r = validate_chunks_file(p)
    assert not r.ok
    assert any(e.code == "chunks_legacy_envelope" for e in r.errors)


def test_file_not_found() -> None:
    r = validate_chunks_file(Path("/nonexistent/path/chunks.json"))
    assert not r.ok
    assert any(e.code == "chunks_invalid_root" for e in r.errors)


def test_file_invalid_json(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{not: valid json}")
    r = validate_chunks_file(p)
    assert not r.ok
    assert any(e.code == "chunks_invalid_root" for e in r.errors)


def test_file_root_not_object_or_array(tmp_path: Path) -> None:
    p = tmp_path / "scalar.json"
    p.write_text('"just a string"')
    r = validate_chunks_file(p)
    assert not r.ok
    assert any(e.code == "chunks_invalid_root" for e in r.errors)


def test_file_schema_error_plus_chunk_errors_combined(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "99",
                "chunks": [{"text": "no id here"}],
            }
        )
    )
    r = validate_chunks_file(p)
    assert not r.ok
    codes = {e.code for e in r.errors}
    assert "chunks_schema_version" in codes
    assert "chunk_field_missing" in codes


# ---------------------------------------------------------------- chunks_json_schema


def test_chunks_json_schema_is_dict() -> None:
    schema = chunks_json_schema()
    assert isinstance(schema, dict)
    assert schema.get("type") == "object" or "properties" in schema
    assert "id" in schema.get("properties", {})
    assert "text" in schema.get("properties", {})
