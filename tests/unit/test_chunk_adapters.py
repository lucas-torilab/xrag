"""Single-source-of-truth chunk adapter — payload ⇄ Chunk + multi-shape JSON loader.

Covers the bugs that the prior scattered adapters had:
- chunk_type leaked into Chunk.metadata on round-trip
- parent_id was always None on round-trip (write key vs read key mismatch)
- embedding_model leaked into per-chunk metadata
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xrag.models.chunk_adapters import (
    chunk_to_payload,
    chunks_from_internal_json,
    flatten_chunks_payload,
    payload_to_chunk,
)
from xrag.models.document import Chunk

# ---------------------------------------------------------------------------
# Round-trip — Chunk → payload → Chunk
# ---------------------------------------------------------------------------


def test_round_trip_preserves_first_class_fields() -> None:
    original = Chunk(
        id="c1",
        text="hello world",
        metadata={"section_title": "Intro", "page": 4},
        chunk_type="section",
        parent_id="parent-x",
    )
    payload = chunk_to_payload(
        original, tenant_id="dev", document_id="doc_1", model_tag="openai:foo"
    )
    restored = payload_to_chunk(payload)
    assert restored.id == "c1"
    assert restored.text == "hello world"
    assert restored.chunk_type == "section"
    assert restored.parent_id == "parent-x"  # was a bug pre-consolidation
    assert restored.metadata == {"section_title": "Intro", "page": 4}


def test_chunk_type_does_not_leak_into_metadata() -> None:
    """Bug regression: payload had chunk_type both first-class AND in metadata."""
    chunk = Chunk(id="c1", text="hi", chunk_type="table")
    payload = chunk_to_payload(chunk, tenant_id="dev", document_id="d1", model_tag=None)
    restored = payload_to_chunk(payload)
    assert restored.chunk_type == "table"
    assert "chunk_type" not in restored.metadata


def test_parent_id_round_trips_through_payload() -> None:
    """Bug regression: write side used parent_chunk_id, read side used parent_id."""
    chunk = Chunk(id="child", text="t", parent_id="parent")
    payload = chunk_to_payload(chunk, tenant_id="dev", document_id="d1", model_tag=None)
    assert payload["parent_chunk_id"] == "parent"
    restored = payload_to_chunk(payload)
    assert restored.parent_id == "parent"


def test_embedding_model_does_not_leak_into_metadata() -> None:
    chunk = Chunk(id="c1", text="hi")
    payload = chunk_to_payload(
        chunk, tenant_id="dev", document_id="d1", model_tag="openai:text-embedding-3-small"
    )
    restored = payload_to_chunk(payload)
    assert "embedding_model" not in restored.metadata


def test_tenant_and_document_id_do_not_leak_into_metadata() -> None:
    chunk = Chunk(id="c1", text="hi", metadata={"page": 1})
    payload = chunk_to_payload(chunk, tenant_id="alice", document_id="doc_1", model_tag=None)
    restored = payload_to_chunk(payload)
    assert restored.metadata == {"page": 1}


def test_embedding_sentinel_only_when_requested() -> None:
    payload = {"chunk_id": "c1", "content": "hi", "__embedding__": [0.1, 0.2]}
    plain = payload_to_chunk(payload)
    assert "__embedding__" not in plain.metadata
    with_vec = payload_to_chunk(payload, include_embedding=True)
    assert with_vec.metadata["__embedding__"] == [0.1, 0.2]


def test_payload_to_chunk_accepts_internal_pipeline_fields() -> None:
    """Functional pipeline writes chunks with extras like heading_path,
    important_kwd, question_kwd — those land in metadata cleanly."""
    payload = {
        "chunk_id": "f1-doc:chunk:1",
        "content": "Section body...",
        "doc_id": "f1-doc",  # internal alias — must be stripped
        "chunk_type": "section",
        "heading_path": ["Document", "Revenues"],
        "important_kwd": ["revenue", "growth"],
        "question_kwd": ["What was revenue?"],
        "page_number": 4,
    }
    chunk = payload_to_chunk(payload)
    assert chunk.id == "f1-doc:chunk:1"
    assert chunk.text == "Section body..."
    assert chunk.chunk_type == "section"
    assert "doc_id" not in chunk.metadata  # reserved
    assert chunk.metadata["heading_path"] == ["Document", "Revenues"]
    assert chunk.metadata["important_kwd"] == ["revenue", "growth"]
    assert chunk.metadata["page_number"] == 4


# ---------------------------------------------------------------------------
# flatten_chunks_payload — root-shape detection
# ---------------------------------------------------------------------------


def test_flatten_envelope() -> None:
    raw = {"schema_version": "1", "chunks": [{"id": "c1", "text": "x"}]}
    assert flatten_chunks_payload(raw) == [{"id": "c1", "text": "x"}]


def test_flatten_bare_list() -> None:
    raw = [{"id": "c1", "text": "x"}, {"id": "c2", "text": "y"}]
    assert flatten_chunks_payload(raw) == raw


def test_flatten_multi_doc_dict() -> None:
    raw = {
        "f1-doc": [{"chunk_id": "f1:1", "content": "a"}],
        "pj-doc": [{"chunk_id": "pj:1", "content": "b"}, {"chunk_id": "pj:2", "content": "c"}],
    }
    flat = flatten_chunks_payload(raw)
    assert len(flat) == 3
    assert {c["chunk_id"] for c in flat} == {"f1:1", "pj:1", "pj:2"}


def test_flatten_rejects_unknown_root() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        flatten_chunks_payload("not a list or dict")


def test_flatten_rejects_non_list_value_in_dict() -> None:
    with pytest.raises(ValueError, match="multi-doc"):
        flatten_chunks_payload({"f1-doc": "not a list"})


# ---------------------------------------------------------------------------
# chunks_from_internal_json — file loading + parent filter
# ---------------------------------------------------------------------------


def test_chunks_from_internal_json_envelope(tmp_path: Path) -> None:
    p = tmp_path / "envelope.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {"id": "c1", "text": "hello", "metadata": {}},
                    {"id": "c2", "text": "world", "metadata": {"page": 2}},
                ],
            }
        )
    )
    out = chunks_from_internal_json(p)
    assert [c.id for c in out] == ["c1", "c2"]
    assert out[1].metadata == {"page": 2}


def test_chunks_from_internal_json_multi_doc(tmp_path: Path) -> None:
    p = tmp_path / "by-doc.json"
    p.write_text(
        json.dumps(
            {
                "f1-doc": [
                    {
                        "chunk_id": "f1:1",
                        "content": "alpha",
                        "doc_id": "f1-doc",
                        "chunk_type": "section",
                        "heading_path": ["A"],
                    }
                ],
                "pj-doc": [
                    {
                        "chunk_id": "pj:1",
                        "content": "beta",
                        "doc_id": "pj-doc",
                        "chunk_type": "section",
                    }
                ],
            }
        )
    )
    out = chunks_from_internal_json(p)
    assert {c.id for c in out} == {"f1:1", "pj:1"}
    assert out[0].chunk_type == "section"
    assert "doc_id" not in out[0].metadata  # reserved


def test_chunks_from_internal_json_filters_parents_by_default(tmp_path: Path) -> None:
    p = tmp_path / "with-parents.json"
    p.write_text(
        json.dumps(
            {
                "f1-doc": [
                    {
                        "chunk_id": "f1:parent",
                        "content": "section root",
                        "child_chunk_ids": ["f1:child1", "f1:child2"],
                    },
                    {"chunk_id": "f1:child1", "content": "child A"},
                    {"chunk_id": "f1:child2", "content": "child B"},
                ]
            }
        )
    )
    out = chunks_from_internal_json(p)
    assert [c.id for c in out] == ["f1:child1", "f1:child2"]


def test_chunks_from_internal_json_keeps_parents_when_disabled(tmp_path: Path) -> None:
    p = tmp_path / "with-parents.json"
    p.write_text(
        json.dumps(
            {
                "f1-doc": [
                    {
                        "chunk_id": "f1:parent",
                        "content": "section root",
                        "child_chunk_ids": ["f1:child1"],
                    },
                    {"chunk_id": "f1:child1", "content": "child A"},
                ]
            }
        )
    )
    out = chunks_from_internal_json(p, exclude_parents=False)
    assert [c.id for c in out] == ["f1:parent", "f1:child1"]
