from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tools.pipelines.parser_review import run_parser_review_pipeline
from xrag.cli import app


def test_run_parser_review_pipeline_writes_html(tmp_path: Path) -> None:
    """Render saved parser output into an HTML review file."""
    input_path = tmp_path / "unstructured_elements.json"
    input_path.write_text(
        json.dumps(
            {
                "doc-1": [
                    {
                        "type": "Title",
                        "text": "Quarterly Results",
                        "element_id": "title-1",
                        "metadata": {"page_number": 1, "category_depth": 1},
                    },
                    {
                        "type": "NarrativeText",
                        "text": "Revenue increased year over year.",
                        "element_id": "text-1",
                        "metadata": {"page_number": 1},
                    },
                ]
            }
        )
    )

    result = run_parser_review_pipeline(input_path=input_path, output_format="html")

    output_path = Path(result.output_path)
    assert output_path.exists()
    assert output_path.suffix == ".html"
    html = output_path.read_text()
    assert "Quarterly Results" in html
    assert "Revenue increased year over year." in html


def test_run_parser_review_pipeline_rejects_multi_document_payload(tmp_path: Path) -> None:
    """Reject review input that contains multiple documents."""
    input_path = tmp_path / "unstructured_elements.json"
    input_path.write_text(
        json.dumps(
            {
                "doc-1": [{"type": "Title", "text": "One", "element_id": "one"}],
                "doc-2": [{"type": "Title", "text": "Two", "element_id": "two"}],
            }
        )
    )

    with pytest.raises(ValueError, match="single-document"):
        run_parser_review_pipeline(input_path=input_path, output_format="html")


def test_run_parser_review_pipeline_writes_html_without_page_numbers(tmp_path: Path) -> None:
    """Render HTML even when saved elements do not include page metadata."""
    input_path = tmp_path / "unstructured_elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "Title",
                    "text": "No Page Number",
                    "element_id": "title-1",
                    "metadata": {"category_depth": 1},
                },
                {
                    "type": "NarrativeText",
                    "text": "This should still render.",
                    "element_id": "text-1",
                    "metadata": {},
                },
            ]
        )
    )

    result = run_parser_review_pipeline(input_path=input_path, output_format="html")

    html = Path(result.output_path).read_text()
    assert "No Page Number" in html
    assert "This should still render." in html


def test_parser_review_command_prints_output_path(tmp_path: Path) -> None:
    """Run the parser review CLI command and print its JSON result."""
    input_path = tmp_path / "unstructured_elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "Title",
                    "text": "Review Me",
                    "element_id": "title-1",
                    "metadata": {"page_number": 1, "category_depth": 1},
                }
            ]
        )
    )

    runner = CliRunner()
    command_result = runner.invoke(
        app,
        [
            "parser",
            "review",
            "--input",
            str(input_path),
            "--output-format",
            "html",
        ],
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    assert payload["output_format"] == "html"
    assert Path(payload["output_path"]).exists()
