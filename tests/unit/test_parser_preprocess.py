from __future__ import annotations

import json
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from typer.testing import CliRunner

from xrag.cli import app
from xrag.config.models import PreprocessConfig, PreprocessStepsConfig
from xrag.pipelines.parser_preprocess import run_parser_preprocess_pipeline


def _table_rows_from_html(review_html: str) -> list[list[str]]:
    """Extract rendered table rows from review HTML."""
    soup = BeautifulSoup(review_html, "html.parser")
    return [
        [cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])]
        for row in soup.find_all("tr")
    ]


def test_run_parser_preprocess_pipeline_normalizes_elements(tmp_path: Path) -> None:
    """Normalize saved parser output and write cleaned artifacts."""
    input_path = tmp_path / "unstructured_elements.json"
    input_path.write_text(
        json.dumps(
            {
                "avatar_comments_doc": [
                    {
                        "type": "UncategorizedText",
                        "text": "NEKSAI INC.",
                        "element_id": "boilerplate-1",
                        "metadata": {
                            "category_depth": 0,
                            "emphasized_text_tags": ["b"],
                            "filename": "avatar-with-comments.docx",
                        },
                    },
                    {
                        "type": "UncategorizedText",
                        "text": "NEKSAI INC.",
                        "element_id": "boilerplate-2",
                        "metadata": {
                            "category_depth": 0,
                            "emphasized_text_tags": ["b"],
                            "filename": "avatar-with-comments.docx",
                        },
                    },
                    {
                        "type": "UncategorizedText",
                        "text": "NEKSAI INC.",
                        "element_id": "boilerplate-3",
                        "metadata": {
                            "category_depth": 0,
                            "emphasized_text_tags": ["b"],
                            "filename": "avatar-with-comments.docx",
                        },
                    },
                    {
                        "type": "UncategorizedText",
                        "text": "CONSOLIDATED BALANCE SHEETS",
                        "element_id": "heading-1",
                        "metadata": {
                            "category_depth": 0,
                            "emphasized_text_tags": ["b"],
                            "filename": "avatar-with-comments.docx",
                        },
                    },
                    {
                        "type": "UncategorizedText",
                        "text": "____________",
                        "element_id": "decorative-1",
                        "metadata": {"filename": "avatar-with-comments.docx"},
                    },
                    {
                        "type": "NarrativeText",
                        "text": "Cash\u00a0flow \u2014 details",
                        "element_id": "text-1",
                        "metadata": {
                            "filename": "avatar-with-comments.docx",
                            "data_source": {"url": "file:///home/etl/node/downloads/raw.docx"},
                        },
                    },
                    {
                        "type": "Image",
                        "text": "WWC, P.C. CERTIFIED PUBLIC ACCOUNTANTS",
                        "element_id": "image-1",
                        "metadata": {
                            "filename": "avatar-with-comments.docx",
                            "image_base64": "abc123",
                        },
                    },
                    {
                        "type": "Table",
                        "text": "Cash $ 4,431,280 $ 7,351,900",
                        "element_id": "table-1",
                        "metadata": {
                            "filename": "avatar-with-comments.docx",
                            "text_as_html": (
                                "<table>"
                                "<tr><td></td><td>December 31, 2023</td><td>December 31, 2023</td>"
                                "<td></td><td>December 31, 2024</td><td>December 31, 2024</td></tr>"
                                "<tr><td>Cash</td><td>$</td><td>4,431,280</td><td>$</td><td>7,351,900</td><td></td></tr>"
                                "</table>"
                            ),
                        },
                    },
                ]
            }
        )
    )

    result = run_parser_preprocess_pipeline(input_path=input_path)

    normalized_payload = json.loads(Path(result.normalized_elements_path).read_text())
    normalized_elements = normalized_payload["avatar_comments_doc"]
    normalized_types = {element["element_id"]: element["type"] for element in normalized_elements}

    assert normalized_types["heading-1"] == "Title"
    assert "decorative-1" not in {element["element_id"] for element in normalized_elements}
    assert "boilerplate-1" not in {element["element_id"] for element in normalized_elements}

    text_element = next(
        element for element in normalized_elements if element["element_id"] == "text-1"
    )
    assert text_element["text"] == "Cash flow - details"
    assert "data_source" not in text_element["metadata"]

    image_element = next(
        element for element in normalized_elements if element["element_id"] == "image-1"
    )
    assert "image_base64" not in image_element["metadata"]

    table_element = next(
        element for element in normalized_elements if element["element_id"] == "table-1"
    )
    assert "$4,431,280" in table_element["text"]
    assert "December 31, 2023" in table_element["text"]
    assert "December 31, 2024" in table_element["text"]

    review_html = Path(result.review_html_path).read_text()
    rendered_rows = _table_rows_from_html(review_html)
    assert "$4,431,280" in review_html
    assert "$7,351,900" in review_html
    assert "><td>$</td>" not in review_html
    assert rendered_rows[0] == ["", "December 31, 2023", "", "December 31, 2024"]
    assert rendered_rows[1] == ["Cash", "", "$4,431,280", "$7,351,900"]

    warning_codes = {warning.code for warning in result.warnings}
    assert "missing_page_numbers" in warning_codes
    assert "missing_comments_metadata" in warning_codes
    assert "stripped_image_base64" in warning_codes
    assert "removed_boilerplate" in warning_codes


def test_run_parser_preprocess_pipeline_rejects_multi_document_payload(tmp_path: Path) -> None:
    """Reject preprocessing input that contains multiple documents."""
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
        run_parser_preprocess_pipeline(input_path=input_path)


def test_parser_preprocess_command_writes_outputs(tmp_path: Path) -> None:
    """Run the parser preprocess CLI command and print its JSON result."""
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
            "preprocess",
            "--input",
            str(input_path),
        ],
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    assert Path(payload["normalized_elements_path"]).exists()
    assert Path(payload["review_html_path"]).exists()


def test_run_parser_preprocess_pipeline_can_enable_table_column_merge(tmp_path: Path) -> None:
    """Enable sparse header-column collapse via preprocess config."""
    input_path = tmp_path / "unstructured_elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "Table",
                    "text": "Cash $ 4,431,280 $ 7,351,900",
                    "element_id": "table-1",
                    "metadata": {
                        "text_as_html": (
                            "<table>"
                            "<tr><td></td><td>December 31, 2023</td><td>December 31, 2023</td>"
                            "<td></td><td>December 31, 2024</td><td>December 31, 2024</td></tr>"
                            "<tr><td>Cash</td><td>$</td><td>4,431,280</td><td>$</td><td>7,351,900</td><td></td></tr>"
                            "</table>"
                        ),
                    },
                }
            ]
        )
    )

    result = run_parser_preprocess_pipeline(
        input_path=input_path,
        config=PreprocessConfig(
            steps=PreprocessStepsConfig(
                merge_table_columns=True,
            )
        ),
    )

    review_html = Path(result.review_html_path).read_text()
    rendered_rows = _table_rows_from_html(review_html)
    assert rendered_rows[0] == ["", "December 31, 2023", "December 31, 2024"]
    assert rendered_rows[1] == ["Cash", "$4,431,280", "$7,351,900"]


def test_parser_preprocess_command_accepts_config(tmp_path: Path) -> None:
    """Run the parser preprocess CLI command with a YAML step-toggle config."""
    input_path = tmp_path / "unstructured_elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "Table",
                    "text": "Cash $ 4,431,280 $ 7,351,900",
                    "element_id": "table-1",
                    "metadata": {
                        "text_as_html": (
                            "<table>"
                            "<tr><td></td><td>December 31, 2023</td><td>December 31, 2023</td>"
                            "<td></td><td>December 31, 2024</td><td>December 31, 2024</td></tr>"
                            "<tr><td>Cash</td><td>$</td><td>4,431,280</td><td>$</td><td>7,351,900</td><td></td></tr>"
                            "</table>"
                        ),
                    },
                }
            ]
        )
    )
    config_path = tmp_path / "preprocess.yml"
    config_path.write_text(
        """
steps:
  merge_table_columns: true
""".strip()
    )

    runner = CliRunner()
    command_result = runner.invoke(
        app,
        [
            "parser",
            "preprocess",
            "--input",
            str(input_path),
            "--config",
            str(config_path),
        ],
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    review_html = Path(payload["review_html_path"]).read_text()
    rendered_rows = _table_rows_from_html(review_html)
    assert rendered_rows[0] == ["", "December 31, 2023", "December 31, 2024"]
