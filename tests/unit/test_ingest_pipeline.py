from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.config.models import (
    AppConfig,
    EnrichmentConfig,
    PipelineConfig,
    PreprocessConfig,
    ProviderConfig,
    SourceConfig,
)
from src.models.ingest import (
    IngestEvent,
    IngestRequest,
    ProgressTick,
    SourceCompleted,
    SourceFailed,
    SourceStarted,
    StageCompleted,
    StageStarted,
)
from src.models.result import ParseBundle
from src.pipelines.ingest import run_ingest_pipeline

# --- Test fixtures ---------------------------------------------------------


def _doc_elements(doc_filename: str) -> list[dict[str, Any]]:
    """Build a minimal but realistic per-doc element payload.

    Three elements: a Title, a NarrativeText, and a Table — enough for
    section_table to emit at least one section + table chunk.
    """
    return [
        {
            "type": "Title",
            "text": "CONSOLIDATED BALANCE SHEETS",
            "element_id": f"{doc_filename}-title-1",
            "metadata": {"category_depth": 0, "page_number": 1, "filename": doc_filename},
        },
        {
            "type": "NarrativeText",
            "text": "The balance sheets present the financial position.",
            "element_id": f"{doc_filename}-text-1",
            "metadata": {"page_number": 1, "filename": doc_filename},
        },
        {
            "type": "Table",
            "text": "Cash | $1,000 | $2,000",
            "element_id": f"{doc_filename}-table-1",
            "metadata": {
                "page_number": 1,
                "filename": doc_filename,
                "text_as_html": (
                    "<table><tr><td>Cash</td><td>$1,000</td><td>$2,000</td></tr></table>"
                ),
            },
        },
    ]


class _FakeParser:
    """Test parser that returns a deterministic multi-doc payload."""

    def __init__(self, raw_outputs: dict[str, list[dict[str, Any]]]) -> None:
        self._raw_outputs = raw_outputs

    def run(self, sources: list[SourceConfig], options: dict[str, Any]) -> ParseBundle:
        return ParseBundle(raw_outputs=self._raw_outputs, source_metadata=[])


def _build_app_config(
    tmp_path: Path,
    sources: list[tuple[str, str]],
) -> AppConfig:
    """Build a minimal AppConfig backed by real source files."""
    source_configs = []
    for filename, doc_id in sources:
        source_path = tmp_path / "raw" / filename
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(b"placeholder")
        source_configs.append(SourceConfig(path=source_path, doc_id=doc_id))

    return AppConfig(
        pipeline=PipelineConfig(
            name="ingest-test",
            mode="full",
            artifact_dir=tmp_path / "artifacts",
            tenant_id="config_tenant",
        ),
        sources=source_configs,
        parser=ProviderConfig(provider="unstructured", options={}),
        artifact_store=ProviderConfig(provider="local_fs", options={}),
        chunker=ProviderConfig(provider="section_table", options={}),
        preprocess=PreprocessConfig(),
        enrichment=EnrichmentConfig(),
        embedding=ProviderConfig(
            provider="openai", options={"model": "text-embedding-3-small"}
        ),
        vector_store=ProviderConfig(
            provider="chroma", options={"collection_name": "test_collection"}
        ),
    )


# --- Tests -----------------------------------------------------------------


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_single_source(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """End-to-end ingest with one source produces non-empty per-stage results."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"avatar": _doc_elements("avatar.docx")}),
    )

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = lambda texts, _: [[0.1] for _ in texts]
    mock_build_embedding.return_value = mock_embedding

    mock_vs = MagicMock()
    mock_build_vector_store.return_value = mock_vs

    result = run_ingest_pipeline(IngestRequest(config=config))

    assert result.run_id
    assert Path(result.output_dir).is_dir()
    assert result.parser.raw_outputs_path
    assert "avatar" in result.preprocess
    assert result.chunk.document_count == 1
    assert result.chunk.chunk_count > 0
    assert result.indexing.collection_name == "test_collection"
    assert result.indexing.chunk_count > 0
    assert result.collection_name == "test_collection"
    assert result.errors == []

    # Combined normalized file written for the chunker
    assert (Path(result.output_dir) / "normalized" / "elements.json").exists()
    # Per-doc preprocess directory created
    assert (Path(result.output_dir) / "preprocess" / "avatar" / "elements.json").exists()


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_multi_source_runs_per_doc_preprocess(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Multi-doc payload is split, preprocessed per-doc, then chunked together."""
    config = _build_app_config(
        tmp_path,
        [("avatar.docx", "doc_a"), ("dawn.docx", "doc_b")],
    )
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser(
            {
                "doc_a": _doc_elements("avatar.docx"),
                "doc_b": _doc_elements("dawn.docx"),
            }
        ),
    )

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = lambda texts, _: [[0.1] for _ in texts]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    result = run_ingest_pipeline(IngestRequest(config=config))

    assert set(result.preprocess.keys()) == {"doc_a", "doc_b"}
    assert result.chunk.document_count == 2
    # Both docs have their own per-doc preprocess artifacts
    out = Path(result.output_dir)
    assert (out / "preprocess" / "doc_a" / "elements.json").exists()
    assert (out / "preprocess" / "doc_b" / "elements.json").exists()


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_emits_events_in_order(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """on_event fires StageStarted/Completed for all four stages plus per-source for preprocess."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"avatar": _doc_elements("avatar.docx")}),
    )

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = lambda texts, _: [[0.1] for _ in texts]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    events: list[IngestEvent] = []
    run_ingest_pipeline(
        IngestRequest(config=config, on_event=events.append)
    )

    stage_starts = [e.stage for e in events if isinstance(e, StageStarted)]
    stage_completes = [e.stage for e in events if isinstance(e, StageCompleted)]
    source_started = [e for e in events if isinstance(e, SourceStarted)]
    source_completed = [e for e in events if isinstance(e, SourceCompleted)]
    progress_ticks = [e for e in events if isinstance(e, ProgressTick)]

    assert stage_starts == ["parser", "preprocess", "chunk", "index"]
    assert stage_completes == ["parser", "preprocess", "chunk", "index"]
    assert [e.doc_id for e in source_started] == ["avatar"]
    assert [e.doc_id for e in source_completed] == ["avatar"]
    # ProgressTick must fire from the indexing stage at least once
    assert any(t.stage == "embedding" for t in progress_ticks)
    assert any(t.stage == "storing" for t in progress_ticks)


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_strict_false_collects_per_source_errors(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When strict=False, a failing per-doc preprocess does not abort the run."""
    config = _build_app_config(
        tmp_path,
        [("avatar.docx", "doc_a"), ("dawn.docx", "doc_b")],
    )
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser(
            {
                "doc_a": _doc_elements("avatar.docx"),
                "doc_b": _doc_elements("dawn.docx"),
            }
        ),
    )

    real_run_preprocess = __import__(
        "src.pipelines.parser_preprocess", fromlist=["run_parser_preprocess_pipeline"]
    ).run_parser_preprocess_pipeline

    def fake_preprocess(input_path, output_dir=None, config=None):
        if "doc_b" in str(input_path):
            raise RuntimeError("simulated preprocess failure")
        return real_run_preprocess(input_path=input_path, output_dir=output_dir, config=config)

    monkeypatch.setattr(
        "src.pipelines.ingest.run_parser_preprocess_pipeline", fake_preprocess
    )

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = lambda texts, _: [[0.1] for _ in texts]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    events: list[IngestEvent] = []
    result = run_ingest_pipeline(
        IngestRequest(config=config, on_event=events.append, strict=False)
    )

    assert len(result.errors) == 1
    assert result.errors[0].doc_id == "doc_b"
    assert result.errors[0].stage == "preprocess"
    assert "simulated preprocess failure" in result.errors[0].error
    # The good doc still made it to indexing
    assert "doc_a" in result.preprocess
    assert "doc_b" not in result.preprocess
    assert result.chunk.document_count == 1
    # SourceFailed event was emitted
    assert any(
        isinstance(e, SourceFailed) and e.doc_id == "doc_b" for e in events
    )


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_strict_true_raises_on_per_source_error(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When strict=True, a failing per-doc preprocess raises immediately."""
    config = _build_app_config(tmp_path, [("dawn.docx", "doc_b")])
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"doc_b": _doc_elements("dawn.docx")}),
    )

    def boom(input_path, output_dir=None, config=None):
        raise RuntimeError("boom")

    monkeypatch.setattr("src.pipelines.ingest.run_parser_preprocess_pipeline", boom)

    mock_build_embedding.return_value = MagicMock()
    mock_build_vector_store.return_value = MagicMock()

    with pytest.raises(RuntimeError, match="boom"):
        run_ingest_pipeline(IngestRequest(config=config, strict=True))


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_tenant_override_propagates_to_chunks(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """tenant_id on the request overrides config and is stamped on every chunk."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"avatar": _doc_elements("avatar.docx")}),
    )

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = lambda texts, _: [[0.1] for _ in texts]
    mock_build_embedding.return_value = mock_embedding

    mock_vs = MagicMock()
    mock_build_vector_store.return_value = mock_vs

    run_ingest_pipeline(
        IngestRequest(config=config, tenant_id="override_tenant")
    )

    stored_chunks = mock_vs.add_chunks.call_args[0][0]
    assert stored_chunks
    assert all(chunk["tenant_id"] == "override_tenant" for chunk in stored_chunks)


def test_run_ingest_pipeline_requires_embedding_section(tmp_path: Path) -> None:
    """Missing embedding section is rejected up-front."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.embedding = None

    with pytest.raises(ValueError, match="embedding"):
        run_ingest_pipeline(IngestRequest(config=config))


def test_run_ingest_pipeline_requires_vector_store_section(tmp_path: Path) -> None:
    """Missing vector_store section is rejected up-front."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.vector_store = None

    with pytest.raises(ValueError, match="vector_store"):
        run_ingest_pipeline(IngestRequest(config=config))


def test_run_ingest_pipeline_requires_existing_source_files(tmp_path: Path) -> None:
    """Source files that do not exist are rejected before parser runs."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.sources[0].path = tmp_path / "missing.docx"

    with pytest.raises(FileNotFoundError):
        run_ingest_pipeline(IngestRequest(config=config))


# --- Resume / partial-stage scenarios -------------------------------------


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_resume_chunk_and_index_only(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A second call with stages=[chunk,index] and the prior output_dir reuses parsed/normalized."""
    # First, run the full pipeline to populate the run dir.
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"avatar": _doc_elements("avatar.docx")}),
    )
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = lambda texts, _: [[0.1] for _ in texts]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    first = run_ingest_pipeline(IngestRequest(config=config))
    prior_run_dir = Path(first.output_dir)

    # Now resume: re-chunk + re-index without re-parsing or re-preprocessing.
    # Make the parser raise loudly if it gets called (it shouldn't).
    def parser_should_not_run(_):
        raise AssertionError("parser stage must not run when skipped")

    monkeypatch.setattr("src.pipelines.parser.build_parser", parser_should_not_run)

    config_resume = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config_resume.pipeline.stages = ["chunk", "index"]

    second = run_ingest_pipeline(
        IngestRequest(config=config_resume, output_dir=prior_run_dir)
    )

    assert second.output_dir == str(prior_run_dir)
    assert second.stages_run == ["chunk", "index"]
    assert second.parser is None
    assert second.preprocess == {}
    assert second.chunk is not None
    assert second.indexing is not None
    assert second.collection_name == "test_collection"


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_resume_index_only(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """stages=[index] reuses prior chunked/chunks.json and only re-embeds."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"avatar": _doc_elements("avatar.docx")}),
    )
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = lambda texts, _: [[0.1] for _ in texts]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    first = run_ingest_pipeline(IngestRequest(config=config))
    prior_run_dir = Path(first.output_dir)

    config_resume = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config_resume.pipeline.stages = ["index"]

    result = run_ingest_pipeline(
        IngestRequest(config=config_resume, output_dir=prior_run_dir)
    )

    assert result.stages_run == ["index"]
    assert result.parser is None
    assert result.chunk is None
    assert result.indexing is not None


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_ingest_pipeline_parser_only_does_not_require_embedding(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """stages=[parser] runs without an embedding/vector_store section configured."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.embedding = None
    config.vector_store = None
    config.pipeline.stages = ["parser"]
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"avatar": _doc_elements("avatar.docx")}),
    )

    result = run_ingest_pipeline(IngestRequest(config=config))

    assert result.stages_run == ["parser"]
    assert result.parser is not None
    assert result.preprocess == {}
    assert result.chunk is None
    assert result.indexing is None
    assert result.collection_name is None
    # build_embedding/build_vector_store must NOT have been called
    mock_build_embedding.assert_not_called()
    mock_build_vector_store.assert_not_called()


def test_run_ingest_pipeline_skipping_requires_output_dir(tmp_path: Path) -> None:
    """Skipping a stage that an active stage depends on requires output_dir."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.pipeline.stages = ["chunk", "index"]

    with pytest.raises(ValueError, match="output_dir is required"):
        run_ingest_pipeline(IngestRequest(config=config))


def test_run_ingest_pipeline_skipping_fails_on_missing_artifact(tmp_path: Path) -> None:
    """Skipping a stage whose artifact is not on disk raises FileNotFoundError."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.pipeline.stages = ["chunk", "index"]
    empty_run_dir = tmp_path / "empty_run"
    empty_run_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="preprocess stage skipped"):
        run_ingest_pipeline(
            IngestRequest(config=config, output_dir=empty_run_dir)
        )


def test_run_ingest_pipeline_rejects_empty_stages(tmp_path: Path) -> None:
    """An empty pipeline.stages list is rejected up-front."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.pipeline.stages = []

    with pytest.raises(ValueError, match="at least one stage"):
        run_ingest_pipeline(IngestRequest(config=config))


def test_run_ingest_pipeline_normalizes_stage_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Out-of-order stage list still executes in canonical order."""
    config = _build_app_config(tmp_path, [("avatar.docx", "avatar")])
    config.pipeline.stages = ["index", "chunk", "preprocess", "parser"]
    monkeypatch.setattr(
        "src.pipelines.parser.build_parser",
        lambda _: _FakeParser({"avatar": _doc_elements("avatar.docx")}),
    )

    with patch("src.pipelines.indexing.build_vector_store"), patch(
        "src.pipelines.indexing.build_embedding"
    ) as mock_emb:
        mock_emb.return_value.embed_texts.side_effect = (
            lambda texts, _: [[0.1] for _ in texts]
        )
        events: list[IngestEvent] = []
        result = run_ingest_pipeline(
            IngestRequest(config=config, on_event=events.append)
        )

    assert result.stages_run == ["parser", "preprocess", "chunk", "index"]
    starts = [e.stage for e in events if isinstance(e, StageStarted)]
    assert starts == ["parser", "preprocess", "chunk", "index"]
