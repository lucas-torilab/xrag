from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tools.dataset_generation.template import (
    TemplateDatasetGenerator,
    _find_value_columns,
    _interleave_by_type,
    parse_table_html,
)
from tools.pipelines.eval_create_dataset import run_eval_create_dataset_pipeline
from xrag.cli import app

_SIMPLE_TABLE_HTML = (
    "<table>"
    "<tr><td></td><td>December 31, 2023</td><td>December 31, 2024</td></tr>"
    "<tr><td>Cash</td><td>$4,431,280</td><td>$7,351,900</td></tr>"
    "<tr><td>Digital assets</td><td>$317,662</td><td>$1,012,543</td></tr>"
    "</table>"
)


def _build_table_chunk(
    doc_id: str = "test_doc",
    chunk_id: str = "test_doc:chunk:2",
    table_html: str = _SIMPLE_TABLE_HTML,
    heading_path: list[str] | None = None,
    page_number: int | None = 3,
) -> dict:
    """Build a minimal table chunk dict for testing."""
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "chunk_type": "table",
        "heading_path": heading_path or ["CONSOLIDATED BALANCE SHEETS"],
        "content": "Table content",
        "source_element_ids": ["table-1"],
        "page_number": page_number,
        "parent_chunk_id": "test_doc:chunk:1",
        "table_html": table_html,
        "table_text": "Cash | $4,431,280 | $7,351,900",
        "pre_text": "The balance sheets present the financial position.",
        "post_text": "Cash increased year over year.",
    }


def _build_section_chunk(doc_id: str = "test_doc") -> dict:
    """Build a minimal section chunk dict for testing."""
    return {
        "chunk_id": f"{doc_id}:chunk:1",
        "doc_id": doc_id,
        "chunk_type": "section",
        "heading_path": ["CONSOLIDATED BALANCE SHEETS"],
        "content": "CONSOLIDATED BALANCE SHEETS",
        "source_element_ids": ["title-1"],
        "page_number": 3,
        "parent_chunk_id": None,
        "child_chunk_ids": [f"{doc_id}:chunk:2"],
    }


def _build_chunks_json(tmp_path: Path) -> Path:
    """Write a chunks.json fixture and return the path."""
    section = _build_section_chunk()
    table = _build_table_chunk()
    payload = {"schema_version": "1", "chunks": [section, table]}
    chunks_path = tmp_path / "chunked" / "chunks.json"
    chunks_path.parent.mkdir(parents=True)
    chunks_path.write_text(json.dumps(payload))
    return chunks_path


# --- _find_value_columns fix (Bug 1: equal-density tie-break) ---


def test_find_value_columns_keeps_distinct_year_columns() -> None:
    """Two equal-density adjacent year columns must map to different value columns."""
    data_rows = [
        ["Net revenues", "23,762", "45,042"],
        ["Cost of revenues", "10,077", "16,190"],
    ]
    result = _find_value_columns(data_rows, [1, 2])
    assert result == [1, 2], f"expected [1, 2], got {result}"


def test_find_value_columns_still_shifts_offset_header() -> None:
    """When the actual data column is strictly denser than the header, prefer it."""
    # header at col 1 is empty; data is at col 2 for every row.
    data_rows = [
        ["Label", "", "100"],
        ["Label2", "", "200"],
    ]
    result = _find_value_columns(data_rows, [1])
    assert result == [2]


# --- _interleave_by_type fix (Bug 2: question-type diversity) ---


def test_interleave_by_type_round_robins() -> None:
    """Items are taken one-per-group before any group gets a second slot."""
    a = [{"t": "A1"}, {"t": "A2"}]
    b = [{"t": "B1"}]
    result = _interleave_by_type([a, b], 3)
    assert [r["t"] for r in result] == ["A1", "B1", "A2"]


def test_interleave_by_type_respects_n() -> None:
    """Result never exceeds n items."""
    groups = [[{"t": i} for i in range(5)], [{"t": i} for i in range(5)]]
    assert len(_interleave_by_type(groups, 3)) == 3


def test_template_generator_produces_mixed_types_when_available() -> None:
    """With a two-year table, generator produces both exact-value and comparison questions."""
    html = (
        "<table>"
        "<tr><td></td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Revenue</td><td>$100</td><td>$200</td></tr>"
        "</table>"
    )
    table = _build_table_chunk(table_html=html, heading_path=["INCOME STATEMENT"])
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[table], options={"max_questions_per_chunk": 10})

    types = {e["reasoning_type"] for e in examples}
    assert "single_hop_table" in types
    assert "table_compare" in types


def test_template_generator_two_year_table_has_distinct_gts() -> None:
    """2023 and 2024 questions for the same row must have different ground-truth answers."""
    html = (
        "<table>"
        "<tr><td></td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Net revenues</td><td>$23,762</td><td>$45,042</td></tr>"
        "</table>"
    )
    table = _build_table_chunk(table_html=html, heading_path=["SUMMARY FINANCIAL DATA"])
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[table], options={"max_questions_per_chunk": 10})

    exact = [e for e in examples if e["reasoning_type"] == "single_hop_table"]
    by_year = {e["question"]: e["answer"] for e in exact if "Net revenues" in e["question"]}
    assert len(by_year) == 2, f"expected 2 year questions, got {list(by_year.keys())}"
    answers = list(by_year.values())
    assert answers[0] != answers[1], f"both years got same GT: {answers[0]}"


# --- parse_table_html tests ---


def test_parse_table_html_extracts_grid() -> None:
    """Parse a simple financial table HTML into a structured grid."""
    grid = parse_table_html(_SIMPLE_TABLE_HTML)

    assert grid is not None
    assert len(grid.headers) == 2
    assert "December 31, 2023" in grid.headers
    assert "December 31, 2024" in grid.headers
    assert "Cash" in grid.row_labels
    assert "Digital assets" in grid.row_labels
    assert len(grid.values) == 2
    assert any("4,431,280" in v for v in grid.values[0])


def test_parse_table_html_returns_none_for_empty() -> None:
    """Return None for an empty or header-only table."""
    assert parse_table_html("") is None
    assert parse_table_html("<table></table>") is None


def test_parse_table_html_skips_structural_rows() -> None:
    """Structural sub-header rows should be excluded from the grid."""
    html = (
        "<table>"
        "<tr><td></td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Current assets:</td><td></td><td></td></tr>"
        "<tr><td>Cash</td><td>100</td><td>200</td></tr>"
        "</table>"
    )
    grid = parse_table_html(html)

    assert grid is not None
    assert "Cash" in grid.row_labels
    assert "Current assets:" not in grid.row_labels


# --- TemplateDatasetGenerator tests ---


def test_template_generator_produces_exact_value_questions() -> None:
    """Generate at least one exact value question from a table chunk."""
    section = _build_section_chunk()
    table = _build_table_chunk()
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[section, table], options={})

    assert len(examples) > 0
    exact = [e for e in examples if e["reasoning_type"] == "single_hop_table"]
    assert len(exact) > 0
    first = exact[0]
    assert "Cash" in first["question"]
    assert first["answer_type"] == "numeric"
    assert first["evidence_chunk_ids"] == ["test_doc:chunk:2"]
    assert first["doc_id"] == "test_doc"
    assert first["metadata"]["generator_provider"] == "template"
    assert first["metadata"]["validation_status"] == "valid"


def test_template_generator_respects_max_questions_per_chunk() -> None:
    """Limit output to max_questions_per_chunk."""
    section = _build_section_chunk()
    table = _build_table_chunk()
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[section, table], options={"max_questions_per_chunk": 1})

    assert len(examples) == 1


def test_template_generator_skips_text_chunk_without_deep_heading() -> None:
    """Text chunks with only one heading level produce no questions (trivial path)."""
    text_chunk = {
        "chunk_id": "test_doc:chunk:3",
        "doc_id": "test_doc",
        "chunk_type": "text",
        "heading_path": ["Introduction"],  # depth 1 — filtered
        "content": "Some narrative text.",
        "source_element_ids": ["text-1"],
        "page_number": 1,
    }
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[text_chunk], options={})

    assert len(examples) == 0


def test_template_generator_text_chunk_produces_section_grounding() -> None:
    """Text/section chunks with depth-2+ heading_path yield a section_grounding question."""
    text_chunk = {
        "chunk_id": "test_doc:chunk:3",
        "doc_id": "test_doc",
        "chunk_type": "text",
        "heading_path": ["RISK FACTORS", "Market Competition"],
        "content": "We face significant competition.",
        "source_element_ids": ["text-1"],
        "page_number": 2,
    }
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[text_chunk], options={})

    assert len(examples) == 1
    q = examples[0]
    assert q["reasoning_type"] == "section_grounding"
    assert q["answer_type"] == "string"
    assert "Market Competition" in q["question"]
    assert q["answer"] == "RISK FACTORS > Market Competition"
    assert q["evidence_chunk_ids"] == ["test_doc:chunk:3"]
    assert q["metadata"]["source_chunk_types"] == ["text"]


def _sibling_text_chunk(chunk_id: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": "test_doc",
        "chunk_type": "text",
        "heading_path": ["RISK FACTORS", "Market Competition"],
        "content": "...",
        "source_element_ids": [],
        "page_number": 2,
    }


def test_template_generator_deduplicates_text_headings_per_doc() -> None:
    """Two text chunks sharing the same leaf heading produce only one question."""
    generator = TemplateDatasetGenerator()

    examples = generator.run(
        chunks=[_sibling_text_chunk("test_doc:chunk:3"), _sibling_text_chunk("test_doc:chunk:4")],
        options={},
    )

    assert len(examples) == 1


def test_validation_rejects_trivial_answers() -> None:
    """QA items with trivial answers like '-' should be filtered out."""
    html = (
        "<table>"
        "<tr><td></td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Cash</td><td>$100</td><td>$200</td></tr>"
        "</table>"
    )
    table = _build_table_chunk(table_html=html)
    section = _build_section_chunk()
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[section, table], options={})

    for example in examples:
        assert example["answer"].strip() not in ("", "-", "$-", "$0", "0")


def test_template_generator_sets_chunk_strategy_default() -> None:
    """Default chunk_strategy is 'section_table' when not set on the chunk."""
    section = _build_section_chunk()
    table = _build_table_chunk()
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[section, table], options={})

    assert all(e["chunk_strategy"] == "section_table" for e in examples)


def test_template_generator_preserves_section_token_strategy() -> None:
    """Preserve chunk_strategy from section_token chunks."""
    section = _build_section_chunk()
    table = _build_table_chunk()
    table["chunk_strategy"] = "section_token"
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[section, table], options={})

    assert all(e["chunk_strategy"] == "section_token" for e in examples)


# --- Pipeline tests ---


def test_pipeline_writes_jsonl(tmp_path: Path) -> None:
    """Pipeline writes a valid JSONL dataset file."""
    chunks_path = _build_chunks_json(tmp_path)

    result = run_eval_create_dataset_pipeline(input_path=chunks_path)

    assert result.example_count > 0
    assert result.table_chunks_processed == 1
    assert result.generator_provider == "template"
    dataset_path = Path(result.dataset_path)
    assert dataset_path.exists()
    lines = dataset_path.read_text().strip().splitlines()
    assert len(lines) == result.example_count
    for line in lines:
        item = json.loads(line)
        assert "example_id" in item
        assert "question" in item
        assert "answer" in item


def test_pipeline_rejects_legacy_chunks_shape(tmp_path: Path) -> None:
    """Pipeline rejects chunks.json in legacy multi-doc dict shape."""
    table = _build_table_chunk()
    section = _build_section_chunk()
    chunks_path = tmp_path / "chunked" / "chunks.json"
    chunks_path.parent.mkdir(parents=True)
    chunks_path.write_text(json.dumps({"test_doc": [section, table]}))

    with pytest.raises(ValueError, match="legacy"):
        run_eval_create_dataset_pipeline(input_path=chunks_path)


# --- CLI tests ---


def test_cli_command_produces_output(tmp_path: Path) -> None:
    """Run the eval create-dataset CLI and get JSON output."""
    chunks_path = _build_chunks_json(tmp_path)
    runner = CliRunner()

    command_result = runner.invoke(app, ["eval", "create-dataset", "--input", str(chunks_path)])

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    assert "dataset_path" in payload
    assert payload["example_count"] > 0


def test_cli_command_accepts_config(tmp_path: Path) -> None:
    """Run the eval create-dataset CLI with a config file."""
    chunks_path = _build_chunks_json(tmp_path)
    config_path = tmp_path / "eval.yml"
    config_path.write_text(
        "dataset_generation:\n  provider: template\n  options:\n    max_questions_per_chunk: 1\n"
    )
    runner = CliRunner()

    command_result = runner.invoke(
        app,
        [
            "eval",
            "create-dataset",
            "--input",
            str(chunks_path),
            "--config",
            str(config_path),
        ],
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    assert payload["generator_provider"] == "template"
    assert payload["example_count"] == 1
