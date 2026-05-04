from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from xrag.cli import app
from xrag.config.models import EnrichmentConfig, ProviderConfig
from xrag.pipelines.chunk_prepare import run_chunk_prepare_pipeline


def _chunks(payload: dict) -> list[dict]:
    return payload["chunks"]


def test_run_chunk_prepare_pipeline_builds_section_text_and_table_chunks(tmp_path: Path) -> None:
    """Build section, text, and table chunks from normalized elements."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            {
                "avatar_comments_doc": [
                    {
                        "type": "Title",
                        "text": "CONSOLIDATED BALANCE SHEETS",
                        "element_id": "title-1",
                        "metadata": {"category_depth": 0, "page_number": 3},
                    },
                    {
                        "type": "NarrativeText",
                        "text": "The balance sheets present the financial position.",
                        "element_id": "text-1",
                        "metadata": {"page_number": 3},
                    },
                    {
                        "type": "Table",
                        "text": "Cash | $4,431,280 | $7,351,900",
                        "element_id": "table-1",
                        "metadata": {
                            "page_number": 3,
                            "text_as_html": (
                                "<table><tr><td>Cash</td><td>$4,431,280</td>"
                                "<td>$7,351,900</td></tr></table>"
                            ),
                        },
                    },
                    {
                        "type": "NarrativeText",
                        "text": "Cash increased year over year.",
                        "element_id": "text-2",
                        "metadata": {"page_number": 3},
                    },
                ]
            }
        )
    )

    result = run_chunk_prepare_pipeline(input_path=input_path)

    payload = json.loads(Path(result.chunks_path).read_text())
    chunks = _chunks(payload)
    section_chunk = next(chunk for chunk in chunks if chunk["chunk_type"] == "section")
    text_chunk = next(chunk for chunk in chunks if chunk["chunk_type"] == "text")
    table_chunk = next(chunk for chunk in chunks if chunk["chunk_type"] == "table")

    assert result.document_count == 1
    assert result.chunk_count == 4
    assert section_chunk["doc_id"] == "avatar_comments_doc"
    assert section_chunk["metadata"]["chunk_strategy"] == "section_table"
    assert text_chunk["metadata"]["chunk_strategy"] == "section_table"
    assert table_chunk["metadata"]["chunk_strategy"] == "section_table"
    assert section_chunk["metadata"]["heading_path"] == ["CONSOLIDATED BALANCE SHEETS"]
    assert "The balance sheets present the financial position." in section_chunk["text"]
    assert text_chunk["parent_id"] == section_chunk["id"]
    assert table_chunk["parent_id"] == section_chunk["id"]
    assert table_chunk["metadata"]["table_html"].startswith("<table>")
    assert table_chunk["metadata"]["table_text"] == "Cash | $4,431,280 | $7,351,900"
    assert table_chunk["metadata"]["table_text_markdown"] == (
        "| Cash | $4,431,280 | $7,351,900 |\n| --- | --- | --- |"
    )
    assert (
        "The balance sheets present the financial position." in table_chunk["metadata"]["pre_text"]
    )
    assert "Cash increased year over year." in table_chunk["metadata"]["post_text"]
    trailing_text_chunk = next(
        chunk
        for chunk in chunks
        if chunk["chunk_type"] == "text" and "Cash increased year over year." in chunk["text"]
    )
    assert trailing_text_chunk["parent_id"] == section_chunk["id"]


def test_chunk_prepare_command_writes_chunks(tmp_path: Path) -> None:
    """Run the chunk prepare CLI and write chunk artifacts."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "NarrativeText",
                    "text": "Standalone document text.",
                    "element_id": "text-1",
                    "metadata": {"page_number": 1},
                }
            ]
        )
    )

    runner = CliRunner()
    command_result = runner.invoke(
        app,
        [
            "chunk",
            "prepare",
            "--input",
            str(input_path),
        ],
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    assert Path(payload["chunks_path"]).exists()
    chunks_payload = json.loads(Path(payload["chunks_path"]).read_text())
    assert chunks_payload["schema_version"] == "1"
    assert len(chunks_payload["chunks"]) == 2
    first_chunk = chunks_payload["chunks"][0]
    assert first_chunk["doc_id"] == "document"
    assert "id" in first_chunk
    assert "text" in first_chunk
    assert "metadata" in first_chunk


def test_run_chunk_prepare_pipeline_supports_section_token_strategy(tmp_path: Path) -> None:
    """Build chunks using the section-token chunker strategy."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            {
                "avatar_comments_doc": [
                    {
                        "type": "Title",
                        "text": "CONSOLIDATED BALANCE SHEETS",
                        "element_id": "title-1",
                        "metadata": {"category_depth": 0, "page_number": 3},
                    },
                    {
                        "type": "NarrativeText",
                        "text": "This section introduces the statements.",
                        "element_id": "text-1",
                        "metadata": {"page_number": 3},
                    },
                    {
                        "type": "Table",
                        "text": "Cash | $4,431,280 | $7,351,900",
                        "element_id": "table-1",
                        "metadata": {
                            "page_number": 3,
                            "text_as_html": (
                                "<table><tr><td>Cash</td><td>$4,431,280</td>"
                                "<td>$7,351,900</td></tr></table>"
                            ),
                        },
                    },
                    {
                        "type": "NarrativeText",
                        "text": "Cash increased year over year. Liquidity improved as a result.",
                        "element_id": "text-2",
                        "metadata": {"page_number": 3},
                    },
                ]
            }
        )
    )

    result = run_chunk_prepare_pipeline(
        input_path=input_path,
        config=ProviderConfig(
            provider="section_token",
            options={
                "chunk_token_size": 8,
                "children_delimiters": ["\n\n"],
                "use_parent_child": True,
                "table_context_size": 10,
            },
        ),
    )

    payload = json.loads(Path(result.chunks_path).read_text())
    chunks = _chunks(payload)
    assert result.chunker_provider == "section_token"
    section_chunk = next(chunk for chunk in chunks if chunk["chunk_type"] == "section")
    table_chunk = next(chunk for chunk in chunks if chunk["chunk_type"] == "table")
    assert section_chunk["metadata"]["chunk_strategy"] == "section_token"
    assert table_chunk["metadata"]["chunk_strategy"] == "section_token"
    assert table_chunk["parent_id"] == section_chunk["id"]
    assert table_chunk["metadata"]["table_text_markdown"].startswith(
        "| Cash | $4,431,280 | $7,351,900 |"
    )
    assert table_chunk["metadata"]["pre_text"]
    assert table_chunk["metadata"]["post_text"]


def test_chunk_prepare_command_accepts_chunker_config(tmp_path: Path) -> None:
    """Run the chunk prepare CLI with a chunker YAML config."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "NarrativeText",
                    "text": "Standalone document text.",
                    "element_id": "text-1",
                    "metadata": {"page_number": 1},
                }
            ]
        )
    )
    config_path = tmp_path / "chunker.yml"
    config_path.write_text(
        """
provider: section_token
options:
  chunk_token_size: 16
""".strip()
    )

    runner = CliRunner()
    command_result = runner.invoke(
        app,
        [
            "chunk",
            "prepare",
            "--input",
            str(input_path),
            "--config",
            str(config_path),
        ],
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    assert payload["chunker_provider"] == "section_token"


def test_chunk_prepare_keeps_current_provider_as_section_table_alias(tmp_path: Path) -> None:
    """Support the old current provider name as a compatibility alias."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "NarrativeText",
                    "text": "Standalone document text.",
                    "element_id": "text-1",
                    "metadata": {"page_number": 1},
                }
            ]
        )
    )

    result = run_chunk_prepare_pipeline(
        input_path=input_path,
        config=ProviderConfig(provider="current", options={}),
    )

    payload = json.loads(Path(result.chunks_path).read_text())
    assert result.chunker_provider == "current"
    assert {chunk["metadata"]["chunk_strategy"] for chunk in _chunks(payload)} == {"section_table"}


def test_chunk_prepare_keeps_ragflow_provider_as_section_token_alias(tmp_path: Path) -> None:
    """Support the legacy ragflow provider name as a section_token alias."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "NarrativeText",
                    "text": "Standalone document text.",
                    "element_id": "text-1",
                    "metadata": {"page_number": 1},
                }
            ]
        )
    )

    result = run_chunk_prepare_pipeline(
        input_path=input_path,
        config=ProviderConfig(provider="ragflow", options={}),
    )

    payload = json.loads(Path(result.chunks_path).read_text())
    assert result.chunker_provider == "ragflow"
    assert {chunk["metadata"]["chunk_strategy"] for chunk in _chunks(payload)} == {"section_token"}


def test_section_table_chunker_skips_parenthetical_caption_as_heading(
    tmp_path: Path,
) -> None:
    """F2: parenthetical captions are not promoted to heading_path.

    The real preceding Title stays as the section heading; the caption text
    becomes body content so it is still searchable but does not displace the
    heading-level signal on financial statement chunks.
    """
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "Title",
                    "text": "CONSOLIDATED BALANCE SHEETS",
                    "element_id": "title-1",
                    "metadata": {"category_depth": 0, "page_number": 3},
                },
                {
                    "type": "Title",
                    "text": '(Stated in U.S. Dollars ("US$"))',
                    "element_id": "caption-1",
                    "metadata": {"category_depth": 1, "page_number": 3},
                },
                {
                    "type": "Table",
                    "text": "Cash | 4,431,280 | 7,351,900",
                    "element_id": "table-1",
                    "metadata": {
                        "page_number": 3,
                        "text_as_html": (
                            "<table><tr><td>Cash</td><td>4,431,280</td>"
                            "<td>7,351,900</td></tr></table>"
                        ),
                    },
                },
            ]
        )
    )

    result = run_chunk_prepare_pipeline(input_path=input_path)
    payload = json.loads(Path(result.chunks_path).read_text())

    table_chunk = next(chunk for chunk in _chunks(payload) if chunk["chunk_type"] == "table")
    assert table_chunk["metadata"]["heading_path"] == ["CONSOLIDATED BALANCE SHEETS"]

    # The caption text still lives somewhere — either in the section body or
    # the table pre_text — so it is not lost, just not a heading.
    section_chunk = next(chunk for chunk in _chunks(payload) if chunk["chunk_type"] == "section")
    all_text = section_chunk["text"] + (table_chunk["metadata"].get("pre_text") or "")
    assert "Stated in U.S. Dollars" in all_text


@patch("xrag.pipelines.chunk_prepare.run_enrichment_pipeline")
def test_run_chunk_prepare_pipeline_runs_enrichment_when_configured(
    mock_run_enrichment: MagicMock,
    tmp_path: Path,
) -> None:
    """Enrichment runs after chunking and the LLM-derived fields land in chunks.json."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "NarrativeText",
                    "text": "Standalone document text.",
                    "element_id": "text-1",
                    "metadata": {"page_number": 1},
                }
            ]
        )
    )

    def _fake_enrich(chunks, _config, **_kwargs):
        return [{**chunk, "summary_kwd": "fake summary"} for chunk in chunks]

    mock_run_enrichment.side_effect = _fake_enrich

    result = run_chunk_prepare_pipeline(
        input_path=input_path,
        enrichment_config=EnrichmentConfig(pipeline=["table_summary"]),
    )

    assert mock_run_enrichment.call_count == 1
    assert result.enrichment_steps == ["table_summary"]
    payload = json.loads(Path(result.chunks_path).read_text())
    assert all(chunk["metadata"]["summary_kwd"] == "fake summary" for chunk in _chunks(payload))


@patch("xrag.pipelines.chunk_prepare.run_enrichment_pipeline")
def test_run_chunk_prepare_pipeline_skips_enrichment_when_pipeline_empty(
    mock_run_enrichment: MagicMock,
    tmp_path: Path,
) -> None:
    """An empty enrichment.pipeline must not invoke the enricher."""
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "NarrativeText",
                    "text": "Standalone document text.",
                    "element_id": "text-1",
                    "metadata": {"page_number": 1},
                }
            ]
        )
    )

    result = run_chunk_prepare_pipeline(
        input_path=input_path,
        enrichment_config=EnrichmentConfig(pipeline=[]),
    )

    mock_run_enrichment.assert_not_called()
    assert result.enrichment_steps == []


def test_section_table_chunker_dedupes_section_body_paragraphs(tmp_path: Path) -> None:
    """F3: section body never contains the same paragraph twice.

    ``flush_text_group`` and ``_build_table_chunk`` both feed
    ``update_section_context``; without dedup, paragraphs immediately
    preceding a table are emitted in the section body twice.
    """
    input_path = tmp_path / "elements.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "type": "Title",
                    "text": "7. ROU Assets and Lease Liabilities",
                    "element_id": "title-7",
                    "metadata": {"category_depth": 0, "page_number": 12},
                },
                {
                    "type": "NarrativeText",
                    "text": (
                        "Operating lease commitments — The Company's maturity "
                        "analysis of operating lease obligations is as follows:"
                    ),
                    "element_id": "text-1",
                    "metadata": {"page_number": 12},
                },
                {
                    "type": "Table",
                    "text": "Year | Amount\n2024 | 100\n2025 | 200",
                    "element_id": "table-7",
                    "metadata": {
                        "page_number": 12,
                        "text_as_html": (
                            "<table><tr><th>Year</th><th>Amount</th></tr>"
                            "<tr><td>2024</td><td>100</td></tr></table>"
                        ),
                    },
                },
            ]
        )
    )

    result = run_chunk_prepare_pipeline(input_path=input_path)
    payload = json.loads(Path(result.chunks_path).read_text())

    section_chunk = next(chunk for chunk in _chunks(payload) if chunk["chunk_type"] == "section")
    duplicate_snippet = "Operating lease commitments"
    assert section_chunk["text"].count(duplicate_snippet) == 1
