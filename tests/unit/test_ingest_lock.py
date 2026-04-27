"""Unit tests for the artifacts-dir lockfile used by documents.ingest.

The lock guards against two ingest runs writing to the same artifacts
dir concurrently — they would clobber each other's intermediate files
otherwise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from xrag.client.resources.documents import _LOCK_FILENAME, _ingest_lock
from xrag.errors import XragArtifactsError


def test_lock_creates_and_removes_file_on_success(tmp_path: Path) -> None:
    lock_path = tmp_path / _LOCK_FILENAME
    with _ingest_lock(tmp_path, document_id="doc_1", source_name="a.docx"):
        assert lock_path.exists()
        # Holder payload is well-formed JSON with the expected keys
        payload = json.loads(lock_path.read_text())
        assert payload["document_id"] == "doc_1"
        assert payload["source_name"] == "a.docx"
        assert payload["pid"] == os.getpid()
        assert "hostname" in payload
        assert "started_at" in payload
        assert "xrag_version" in payload
    # Released after the with block
    assert not lock_path.exists()


def test_lock_releases_on_exception(tmp_path: Path) -> None:
    lock_path = tmp_path / _LOCK_FILENAME
    with pytest.raises(RuntimeError, match="boom"):
        with _ingest_lock(tmp_path, document_id="doc_1", source_name="x"):
            assert lock_path.exists()
            raise RuntimeError("boom")
    assert not lock_path.exists()


def test_collision_raises_with_holder_detail(tmp_path: Path) -> None:
    """A second ingest into the same dir must fail fast with the
    holder's lockfile contents in the error detail."""
    with _ingest_lock(tmp_path, document_id="doc_first", source_name="a.docx"):
        with pytest.raises(XragArtifactsError) as exc_info:
            with _ingest_lock(tmp_path, document_id="doc_second", source_name="b.docx"):
                pass
    assert exc_info.value.code == "artifacts_path_collision"
    assert exc_info.value.detail.get("document_id") == "doc_first"
    assert exc_info.value.detail.get("source_name") == "a.docx"
    # First holder's lock is still releasable normally — outer with
    # exited, so no leftover file.
    assert not (tmp_path / _LOCK_FILENAME).exists()


def test_collision_with_corrupted_lockfile_returns_empty_detail(tmp_path: Path) -> None:
    """If the existing lockfile is unreadable JSON, we still raise
    artifacts_path_collision but the detail dict is empty (best-effort)."""
    (tmp_path / _LOCK_FILENAME).write_text("not valid json {{{")
    with pytest.raises(XragArtifactsError) as exc_info:
        with _ingest_lock(tmp_path, document_id="doc_1", source_name="x"):
            pass
    assert exc_info.value.code == "artifacts_path_collision"
    assert exc_info.value.detail == {}
    # Original (corrupted) lockfile is preserved — we didn't acquire it
    assert (tmp_path / _LOCK_FILENAME).exists()


def test_no_artifacts_dir_is_noop(tmp_path: Path) -> None:
    """When artifacts_dir is None, the lock context is a no-op — nothing
    on disk to collide on."""
    with _ingest_lock(None, document_id="doc_1", source_name="x"):
        # Nothing was created
        assert not (tmp_path / _LOCK_FILENAME).exists()


def test_creates_artifacts_dir_if_missing(tmp_path: Path) -> None:
    """Lock should create the artifacts dir if it doesn't yet exist."""
    artifacts_dir = tmp_path / "fresh" / "ingest_run"
    assert not artifacts_dir.exists()
    with _ingest_lock(artifacts_dir, document_id="doc_1", source_name="x"):
        assert artifacts_dir.is_dir()
        assert (artifacts_dir / _LOCK_FILENAME).exists()
    assert not (artifacts_dir / _LOCK_FILENAME).exists()


def test_sequential_runs_can_reuse_dir(tmp_path: Path) -> None:
    """After one run releases, the next can acquire — no permanent
    block from a prior successful ingest."""
    for doc_id in ("doc_1", "doc_2", "doc_3"):
        with _ingest_lock(tmp_path, document_id=doc_id, source_name="x"):
            assert (tmp_path / _LOCK_FILENAME).exists()
        assert not (tmp_path / _LOCK_FILENAME).exists()
