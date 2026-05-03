from __future__ import annotations

import json
from pathlib import Path

import pytest

from xrag.config.models import AppConfig, PipelineConfig, ProviderConfig, SourceConfig
from xrag.models.result import ParseBundle
from xrag.pipelines.parser import run_parser_pipeline


class FakeParser:
    """Test parser that returns static raw output."""

    def run(self, sources: list[SourceConfig], options: dict) -> ParseBundle:
        """Return a deterministic raw parser payload.

        Args:
            sources: Source file declarations.
            options: Provider-specific parser options.

        Returns:
            Fixed raw parser output bundle.
        """
        return ParseBundle(
            raw_outputs={
                sources[0].doc_id: [
                    {
                        "type": "Title",
                        "text": "Example title",
                    }
                ]
            }
        )


def _app_config(tmp_path: Path) -> AppConfig:
    """Create a minimal parser config for pipeline tests."""
    source_file = tmp_path / "sample.docx"
    source_file.write_text("sample")
    return AppConfig(
        pipeline=PipelineConfig(
            name="baseline",
            mode="parser_only",
            artifact_dir=tmp_path / "artifacts",
        ),
        sources=[SourceConfig(path=source_file, doc_id="doc-1")],
        parser=ProviderConfig(provider="unstructured", options={}),
        artifact_store=ProviderConfig(provider="local_fs", options={}),
    )


def test_run_parser_pipeline_writes_raw_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Persist only the raw parser artifact, manifest, and telemetry."""
    config = _app_config(tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    (output_dir / "chunks").mkdir()
    stale_documents = output_dir / "parsed" / "documents.json"
    stale_documents.parent.mkdir(parents=True, exist_ok=True)
    stale_documents.write_text("{}")

    monkeypatch.setattr("xrag.pipelines.parser.build_parser", lambda _, **_kw: FakeParser())

    result = run_parser_pipeline(
        config=config,
        config_path=Path("configs/test.yml"),
        output_dir=output_dir,
    )

    assert Path(result.manifest_path).exists()
    assert Path(result.raw_outputs_path).exists()
    assert Path(result.telemetry_path).exists()
    assert not (output_dir / "chunks").exists()
    assert not stale_documents.exists()

    parser_output = json.loads(Path(result.raw_outputs_path).read_text())
    assert parser_output["doc-1"][0]["text"] == "Example title"

    manifest = json.loads(Path(result.manifest_path).read_text())
    assert manifest["parser_output_format"] == "unstructured_raw"
    assert manifest["files"]["parser_output"].endswith("parsed/unstructured_elements.json")
