from __future__ import annotations

from pathlib import Path

from src.config.models import AppConfig, PipelineConfig, ProviderConfig, SourceConfig
from src.pipelines.helpers import resolve_output_dir


def _app_config(tmp_path: Path) -> AppConfig:
    """Create a minimal config for pipeline helper tests."""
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


def test_resolve_output_dir_uses_override(tmp_path: Path) -> None:
    """Prefer an explicit output directory override."""
    config = _app_config(tmp_path)
    override_dir = tmp_path / "custom-output"

    run_id, resolved_dir = resolve_output_dir(config, override_dir)

    assert run_id == "custom-output"
    assert resolved_dir == override_dir
    assert resolved_dir.exists()


def test_resolve_output_dir_creates_generated_run_dir(tmp_path: Path) -> None:
    """Create a generated run directory when no override is provided."""
    config = _app_config(tmp_path)

    run_id, resolved_dir = resolve_output_dir(config, None)

    assert run_id.startswith("baseline_")
    assert resolved_dir.exists()
    assert resolved_dir.parent == config.pipeline.artifact_dir
