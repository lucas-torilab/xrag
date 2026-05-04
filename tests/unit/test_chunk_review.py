from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.review.chunker_review import load_chunks


def test_load_chunks_rejects_legacy_doc_keyed_artifact(tmp_path: Path) -> None:
    """Chunk review rejects legacy multi-doc dict artifacts with a typed error."""
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps({"f1-doc": [{"chunk_id": "f1:1", "doc_id": "f1-doc", "content": "x"}]})
    )
    with pytest.raises(ValueError, match="legacy"):
        load_chunks(path)


def test_load_chunks_handles_canonical_envelope(tmp_path: Path) -> None:
    """Chunk review accepts canonical public chunks.json envelopes."""
    path = tmp_path / "chunks.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {
                        "id": "doc:chunk:1",
                        "doc_id": "doc",
                        "text": "Revenue increased year over year.",
                        "metadata": {
                            "heading_path": ["Results of Operations"],
                            "chunk_strategy": "section_table",
                        },
                        "parent_id": None,
                        "child_ids": [],
                        "chunk_type": "text",
                    }
                ],
            }
        )
    )

    chunks, title = load_chunks(path)

    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "doc:chunk:1"
    assert chunks[0]["content"] == "Revenue increased year over year."
    assert chunks[0]["heading_path"] == ["Results of Operations"]
    assert "doc" in title
    assert "section_table" in title
