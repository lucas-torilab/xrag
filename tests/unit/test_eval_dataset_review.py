from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tools.eval_dataset.review import (
    generate_dataset_review_html,
    load_chunks_index,
    load_dataset,
)
from xrag.cli import app


def _sample_items() -> list[dict]:
    return [
        {
            "example_id": "doc:qa:0001",
            "question": "What was total cash as of Dec 31?",
            "answer": "$7,351,900",
            "answer_type": "numeric",
            "reasoning_type": "table_lookup",
            "difficulty": "easy",
            "doc_id": "doc",
            "chunk_strategy": "section_table",
            "evidence_chunk_ids": ["doc:chunk:12"],
            "evidence_element_ids": ["abc123"],
            "page_numbers": [3],
            "metadata": {
                "generator_provider": "llm",
                "category": "table_lookup",
                "validation_status": "valid",
            },
        },
        {
            "example_id": "doc:qa:0002",
            "question": "What is the multi-hop revenue calculation?",
            "answer": "$5M",
            "reasoning_type": "multi_hop",
            "difficulty": "hard",
            "doc_id": "doc",
            "evidence_chunk_ids": [],
            "evidence_element_ids": [],
            "page_numbers": [],
            "metadata": {"validation_status": "invalid"},
        },
    ]


def test_load_dataset_jsonl(tmp_path: Path) -> None:
    """JSONL (one item per line) loads as a flat list."""
    items = _sample_items()
    path = tmp_path / "testset.jsonl"
    path.write_text("\n".join(json.dumps(i) for i in items))

    loaded, title = load_dataset(path)

    assert len(loaded) == 2
    assert loaded[0]["example_id"] == "doc:qa:0001"
    assert "2 items" in title
    assert "doc" in title


def test_load_dataset_json_array(tmp_path: Path) -> None:
    """A single JSON array file is also accepted."""
    items = _sample_items()
    path = tmp_path / "testset.json"
    path.write_text(json.dumps(items))

    loaded, _ = load_dataset(path)

    assert len(loaded) == 2


def test_load_dataset_skips_blank_lines(tmp_path: Path) -> None:
    """Empty / whitespace-only lines are skipped without error."""
    items = _sample_items()
    path = tmp_path / "testset.jsonl"
    path.write_text("\n".join([json.dumps(items[0]), "", "  ", json.dumps(items[1]), ""]))

    loaded, _ = load_dataset(path)

    assert len(loaded) == 2


def test_load_dataset_raises_on_bad_line(tmp_path: Path) -> None:
    """A malformed line raises a clear ValueError with line number context."""
    path = tmp_path / "testset.jsonl"
    path.write_text(json.dumps(_sample_items()[0]) + "\nnot-json\n")

    with pytest.raises(ValueError, match="line.*invalid|invalid JSON"):
        load_dataset(path)


def test_load_chunks_index_rejects_legacy_doc_keyed_payload(tmp_path: Path) -> None:
    """chunks.json in legacy doc_id-keyed shape is rejected with an actionable error."""
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(
        json.dumps(
            {
                "doc": [
                    {"chunk_id": "doc:chunk:1", "content": "first"},
                    {"chunk_id": "doc:chunk:2", "content": "second"},
                ]
            }
        )
    )

    with pytest.raises(ValueError, match="legacy"):
        load_chunks_index(chunks_path)


def test_load_chunks_index_handles_canonical_envelope(tmp_path: Path) -> None:
    """Eval review resolves canonical public chunks.json envelopes."""
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {
                        "id": "doc:chunk:12",
                        "doc_id": "doc",
                        "text": "Cash at Dec 31 was 7351900.",
                        "metadata": {
                            "heading_path": ["Balance Sheet"],
                        },
                        "parent_id": None,
                        "child_ids": [],
                        "chunk_type": "table",
                    }
                ],
            }
        )
    )

    index = load_chunks_index(chunks_path)

    assert index["doc:chunk:12"]["content"] == "Cash at Dec 31 was 7351900."
    assert index["doc:chunk:12"]["heading_path"] == ["Balance Sheet"]


def test_generate_dataset_review_html_contains_items_and_title() -> None:
    """The rendered HTML embeds the items JSON and respects the title."""
    items = _sample_items()
    html_out = generate_dataset_review_html(items, title="Audit me")

    assert "<title>Audit me</title>" in html_out
    assert "Audit me" in html_out
    # First question's text must appear in the embedded JSON
    assert "total cash" in html_out
    # Filter bar wiring is present
    assert "filter-btn" in html_out
    assert "renderFilterBar" in html_out
    # Both items rendered — embedded JSON contains both example_ids
    assert "doc:qa:0001" in html_out
    assert "doc:qa:0002" in html_out


def test_generate_dataset_review_html_with_chunks_resolves_evidence() -> None:
    """When chunks_by_id is supplied, the rendered HTML embeds the chunk index."""
    items = _sample_items()
    chunks_by_id = {
        "doc:chunk:12": {
            "chunk_id": "doc:chunk:12",
            "content": "Cash at Dec 31 was 7351900.",
            "heading_path": ["Balance Sheet"],
            "chunk_type": "table",
        }
    }
    html_out = generate_dataset_review_html(items, chunks_by_id=chunks_by_id)

    # The chunk content must be embedded somewhere so the JS can resolve it
    assert "Cash at Dec 31 was 7351900." in html_out
    assert "Balance Sheet" in html_out


def test_eval_review_cli_writes_html_and_default_path(tmp_path: Path) -> None:
    """`rag-cli eval review --input X` writes <input_dir>/testset_review.html by default."""
    items = _sample_items()
    input_path = tmp_path / "testset.jsonl"
    input_path.write_text("\n".join(json.dumps(i) for i in items))

    runner = CliRunner()
    result = runner.invoke(app, ["eval", "review", "--input", str(input_path)])

    assert result.exit_code == 0, result.stdout
    out_path = input_path.parent / "testset_review.html"
    assert out_path.exists()
    assert "<!DOCTYPE html>" in out_path.read_text()
    assert "Wrote 2 items" in result.stdout


def test_eval_review_cli_with_chunks(tmp_path: Path) -> None:
    """`--chunks` is accepted and the chunk content lands in the rendered HTML."""
    items = _sample_items()
    input_path = tmp_path / "testset.jsonl"
    input_path.write_text("\n".join(json.dumps(i) for i in items))

    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {
                        "chunk_id": "doc:chunk:12",
                        "content": "Cash at Dec 31 was 7351900.",
                        "heading_path": ["Balance Sheet"],
                        "chunk_type": "table",
                    }
                ],
            }
        )
    )

    output_path = tmp_path / "out.html"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "eval",
            "review",
            "--input",
            str(input_path),
            "--chunks",
            str(chunks_path),
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.stdout
    rendered = output_path.read_text()
    assert "Cash at Dec 31 was 7351900." in rendered
