from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_enrichment_preview_and_show_scripts(tmp_path: Path) -> None:
    """Preview table-context enrichment and inspect the saved output."""
    chunks = {
        "schema_version": "1",
        "chunks": [
            {
                "id": "text-1",
                "doc_id": "AMD_2022_10K",
                "text": "Revenue increased year over year.",
                "metadata": {
                    "heading_path": ["Results of Operations"],
                    "page_number": 10,
                },
                "parent_id": None,
                "child_ids": [],
                "chunk_type": "text",
            },
            {
                "id": "table-1",
                "doc_id": "AMD_2022_10K",
                "text": "Net revenue | 100",
                "metadata": {
                    "table_text": "Net revenue | 100",
                    "heading_path": ["Results of Operations"],
                    "page_number": 10,
                },
                "parent_id": None,
                "child_ids": [],
                "chunk_type": "table",
            },
        ],
    }
    chunk_dir = tmp_path / "chunked"
    chunk_dir.mkdir()
    input_path = chunk_dir / "chunks.json"
    input_path.write_text(json.dumps(chunks))

    config_path = tmp_path / "enrichment.yml"
    config_path.write_text(
        """
pipeline:
  name: test-enrichment
  mode: full
  artifact_dir: data/artifacts

sources:
  - path: "data/raw/AMD_2022_10K.pdf"
    doc_id: AMD_2022_10K

parser:
  provider: unstructured
  options: {}

artifact_store:
  provider: local_fs
  options: {}

chunker:
  provider: section_table
  options: {}

enrichment:
  pipeline:
    - table_context
  options:
    table_context:
      table_context_size: 64

embedding:
  provider: openai
  options:
    model: text-embedding-3-small

vector_store:
  provider: chroma
  options:
    collection_name: test
    persist_directory: data/chroma_db
"""
    )

    preview = subprocess.run(
        [
            sys.executable,
            "scripts/enrichment/preview.py",
            "--input",
            str(input_path),
            "--config",
            str(config_path),
        ],
        cwd=Path.cwd(),
        check=True,
        capture_output=True,
        text=True,
    )
    preview_payload = json.loads(preview.stdout)
    output_path = Path(preview_payload["output_path"])
    assert output_path.exists()

    enriched = json.loads(output_path.read_text())
    assert enriched["schema_version"] == "1"
    table_chunk = next(chunk for chunk in enriched["chunks"] if chunk["id"] == "table-1")
    assert table_chunk["metadata"]["pre_text"] == "Revenue increased year over year."
    assert "content_with_weight" in table_chunk["metadata"]

    show = subprocess.run(
        [
            sys.executable,
            "scripts/enrichment/show_chunks.py",
            "--input",
            str(output_path),
            "--feature",
            "table_context",
            "--chunk-type",
            "table",
            "--limit",
            "1",
        ],
        cwd=Path.cwd(),
        check=True,
        capture_output=True,
        text=True,
    )
    show_payload = json.loads(show.stdout)
    assert len(show_payload) == 1
    assert show_payload[0]["chunk_id"] == "table-1"
    assert "content_with_weight" in show_payload[0]
