"""Integration tests for documents.ingest cleanup behavior — exercises
the keep_artifacts matrix and Document.metadata['artifacts_dir']
population end-to-end with a stubbed run_ingest."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

from xrag import Xrag
from xrag.models.ingest import IngestResult
from xrag.models.result import IndexingResult


def _client(tmp_path: Path, *, artifacts_dir: Path | None = None) -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
        upload_dir=str(tmp_path / "upload"),
        artifacts_dir=str(artifacts_dir) if artifacts_dir else None,
    )


def _fake_result(output_dir: Path) -> IngestResult:
    return IngestResult(
        run_id="run_test",
        output_dir=str(output_dir),
        stages_run=["parser", "preprocess", "chunk", "index"],
        indexing=IndexingResult(
            input_path=str(output_dir / "chunked" / "chunks.json"),
            chunk_count=5,
            embedding_provider="openai",
            vector_store_provider="qdrant",
            collection_name="ir",
        ),
        collection_name="ir",
    )


def _ingest(client: Xrag, source: Path, **kwargs):
    captured: dict = {}

    def fake_run_ingest(req):
        # Capture the resolved artifacts dir so the test can also assert
        # on whether it survived afterwards.
        captured["artifact_dir"] = Path(req.config.pipeline.artifact_dir)
        return _fake_result(captured["artifact_dir"])

    with patch("xrag.pipelines.ingest.run_ingest", side_effect=fake_run_ingest):
        doc = asyncio.run(
            client.documents.ingest(source, collection="ir", tenant_id="dev", **kwargs)
        )
    return doc, captured["artifact_dir"]


# ---------------------------------------------------------------------------
# Default policy: ephemeral dir deleted on success, kept on failure.
# Document.metadata['artifacts_dir'] reflects whether it survived.
# ---------------------------------------------------------------------------


def test_default_ephemeral_dir_deleted_on_success(tmp_path: Path) -> None:
    src = tmp_path / "doc.docx"
    src.write_bytes(b"binary content")
    client = _client(tmp_path)
    doc, art_dir = _ingest(client, src)
    assert not art_dir.exists()
    assert "artifacts_dir" not in doc.metadata


def test_explicit_path_kept_on_success_and_metadata_set(tmp_path: Path) -> None:
    src = tmp_path / "doc.docx"
    src.write_bytes(b"binary content")
    explicit = tmp_path / "my_artifacts"
    client = _client(tmp_path)
    doc, art_dir = _ingest(client, src, artifacts_dir=explicit)
    assert art_dir == explicit
    assert art_dir.exists()
    assert doc.metadata["artifacts_dir"] == str(explicit)


def test_keep_artifacts_true_preserves_ephemeral_dir(tmp_path: Path) -> None:
    src = tmp_path / "doc.docx"
    src.write_bytes(b"binary content")
    client = _client(tmp_path)
    doc, art_dir = _ingest(client, src, keep_artifacts=True)
    assert art_dir.exists()
    assert doc.metadata["artifacts_dir"] == str(art_dir)


def test_keep_artifacts_false_deletes_explicit_on_success(tmp_path: Path) -> None:
    src = tmp_path / "doc.docx"
    src.write_bytes(b"binary content")
    explicit = tmp_path / "user_path"
    client = _client(tmp_path)
    doc, art_dir = _ingest(client, src, artifacts_dir=explicit, keep_artifacts=False)
    assert not art_dir.exists()
    assert "artifacts_dir" not in doc.metadata


def test_failure_keeps_ephemeral_dir_for_debugging(tmp_path: Path) -> None:
    """Default: ingest failure preserves the ephemeral dir so the user
    can inspect partial output."""
    src = tmp_path / "doc.docx"
    src.write_bytes(b"binary content")
    client = _client(tmp_path)

    captured: dict = {}

    def boom(req):
        captured["artifact_dir"] = Path(req.config.pipeline.artifact_dir)
        raise RuntimeError("simulated failure")

    import pytest

    with patch("xrag.pipelines.ingest.run_ingest", side_effect=boom):
        with pytest.raises(Exception, match="simulated"):
            asyncio.run(
                client.documents.ingest(src, collection="ir", tenant_id="dev")
            )
    # Ephemeral dir survives so the user can ls / open partial output.
    assert captured["artifact_dir"].exists()


def test_failure_with_keep_false_deletes_ephemeral_dir(tmp_path: Path) -> None:
    """keep_artifacts=False on ephemeral mode forces delete even on failure."""
    src = tmp_path / "doc.docx"
    src.write_bytes(b"binary content")
    client = _client(tmp_path)

    captured: dict = {}

    def boom(req):
        captured["artifact_dir"] = Path(req.config.pipeline.artifact_dir)
        raise RuntimeError("simulated failure")

    import pytest

    with patch("xrag.pipelines.ingest.run_ingest", side_effect=boom):
        with pytest.raises(Exception, match="simulated"):
            asyncio.run(
                client.documents.ingest(
                    src, collection="ir", tenant_id="dev", keep_artifacts=False
                )
            )
    assert not captured["artifact_dir"].exists()


def test_failure_with_explicit_path_keeps_dir_even_under_keep_false(tmp_path: Path) -> None:
    """User-supplied path survives failure regardless of keep_artifacts=False —
    xrag won't blow away state the user owns just because their pipeline broke."""
    src = tmp_path / "doc.docx"
    src.write_bytes(b"binary content")
    explicit = tmp_path / "user_path"
    explicit.mkdir()
    (explicit / "marker.txt").write_text("preserved")
    client = _client(tmp_path)

    def boom(req):
        raise RuntimeError("simulated failure")

    import pytest

    with patch("xrag.pipelines.ingest.run_ingest", side_effect=boom):
        with pytest.raises(Exception, match="simulated"):
            asyncio.run(
                client.documents.ingest(
                    src,
                    collection="ir",
                    tenant_id="dev",
                    artifacts_dir=explicit,
                    keep_artifacts=False,
                )
            )
    assert explicit.exists()
    assert (explicit / "marker.txt").read_text() == "preserved"


def test_parallel_ingests_get_independent_ephemeral_dirs(tmp_path: Path) -> None:
    """Two ingests on a default-config client must NOT share a temp dir —
    they'd otherwise collide on the lockfile when run sequentially-and-fast,
    and clobber each other's artifacts when truly parallel."""
    src = tmp_path / "doc.docx"
    src.write_bytes(b"x")
    client = _client(tmp_path)
    _, dir_a = _ingest(client, src)
    _, dir_b = _ingest(client, src)
    # Both deleted on success, but they were different dirs while alive.
    assert dir_a != dir_b
