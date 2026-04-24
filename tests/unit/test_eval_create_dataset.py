from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from src.cli import app
from src.core.dataset_generation.template import (
    TemplateDatasetGenerator,
    parse_table_html,
)
from src.pipelines.eval_create_dataset import run_eval_create_dataset_pipeline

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
    payload = {"test_doc": [section, table]}
    chunks_path = tmp_path / "chunked" / "chunks.json"
    chunks_path.parent.mkdir(parents=True)
    chunks_path.write_text(json.dumps(payload))
    return chunks_path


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

    examples = generator.run(
        chunks=[section, table], options={"max_questions_per_chunk": 1}
    )

    assert len(examples) == 1


def test_template_generator_skips_non_table_chunks() -> None:
    """Only table chunks produce QA items."""
    text_chunk = {
        "chunk_id": "test_doc:chunk:3",
        "doc_id": "test_doc",
        "chunk_type": "text",
        "heading_path": ["Introduction"],
        "content": "Some narrative text.",
        "source_element_ids": ["text-1"],
        "page_number": 1,
        "parent_chunk_id": "test_doc:chunk:1",
    }
    generator = TemplateDatasetGenerator()

    examples = generator.run(chunks=[text_chunk], options={})

    assert len(examples) == 0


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


def test_pipeline_handles_flat_chunks_list(tmp_path: Path) -> None:
    """Pipeline handles chunks.json as a flat list (no doc_id keys)."""
    table = _build_table_chunk()
    section = _build_section_chunk()
    chunks_path = tmp_path / "chunked" / "chunks.json"
    chunks_path.parent.mkdir(parents=True)
    chunks_path.write_text(json.dumps([section, table]))

    result = run_eval_create_dataset_pipeline(input_path=chunks_path)

    assert result.example_count > 0


# --- CLI tests ---


def test_cli_command_produces_output(tmp_path: Path) -> None:
    """Run the eval create-dataset CLI and get JSON output."""
    chunks_path = _build_chunks_json(tmp_path)
    runner = CliRunner()

    command_result = runner.invoke(
        app, ["eval", "create-dataset", "--input", str(chunks_path)]
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    assert "dataset_path" in payload
    assert payload["example_count"] > 0


def test_cli_command_accepts_config(tmp_path: Path) -> None:
    """Run the eval create-dataset CLI with a config file."""
    chunks_path = _build_chunks_json(tmp_path)
    config_path = tmp_path / "eval.yml"
    config_path.write_text(
        "dataset_generation:\n"
        "  provider: template\n"
        "  options:\n"
        "    max_questions_per_chunk: 1\n"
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
