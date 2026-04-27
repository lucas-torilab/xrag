from __future__ import annotations

import json
from pathlib import Path

from xrag.core.artifact_store.local_fs import LocalFsArtifactStore
from xrag.models.manifest import Manifest


def test_local_fs_artifact_store_writes_expected_files(tmp_path: Path) -> None:
    """Write parser artifacts to the local filesystem."""
    store = LocalFsArtifactStore(output_dir=tmp_path)

    manifest_path = store.save_manifest(
        Manifest(
            run_id="run-1",
            command="parser",
            config_path="configs/test.yml",
            output_dir=str(tmp_path),
            parser_provider="unstructured",
            parser_output_format="unstructured_raw",
            source_count=1,
            status="completed",
            files={"parser_output": "parsed/unstructured_elements.json"},
        )
    )
    output_path = store.save_parser_output({"doc-1": [{"type": "Title", "text": "Hello"}]})
    telemetry_path = store.save_telemetry({"elapsed_ms": 12})

    assert manifest_path.exists()
    assert output_path.exists()
    assert telemetry_path.exists()

    payload = json.loads(output_path.read_text())
    assert payload["doc-1"][0]["text"] == "Hello"
