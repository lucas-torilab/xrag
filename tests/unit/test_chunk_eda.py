from __future__ import annotations

import json
from pathlib import Path

from tools.pipelines.chunk_eda import run_chunk_eda


def test_run_chunk_eda_reads_canonical_envelope(tmp_path: Path) -> None:
    """Chunk EDA accepts the canonical public chunks.json envelope."""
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
                            "page_number": 10,
                        },
                        "parent_id": None,
                        "child_ids": [],
                        "chunk_type": "text",
                    },
                    {
                        "id": "doc:chunk:2",
                        "doc_id": "doc",
                        "text": "Net revenue | 100",
                        "metadata": {
                            "heading_path": ["Results of Operations"],
                            "chunk_strategy": "section_table",
                            "table_text": "Net revenue | 100",
                            "table_html": (
                                "<table><tr><td>Net revenue</td><td>100</td></tr></table>"
                            ),
                        },
                        "parent_id": "doc:chunk:1",
                        "child_ids": [],
                        "chunk_type": "table",
                    },
                ],
            }
        )
    )

    report = run_chunk_eda(path)

    assert report["totals"]["chunks"] == 2
    assert report["totals"]["docs"] == 1
    assert report["totals"]["by_type"]["text"] == 1
    assert report["totals"]["by_type"]["table"] == 1
    assert report["totals"]["by_strategy"]["section_table"] == 2
    assert report["per_doc"][0]["doc_id"] == "doc"
