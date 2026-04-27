"""Unit tests for the keep_artifacts cleanup matrix and
Document.metadata['artifacts_dir'] population (spec §5.4)."""

from __future__ import annotations

from xrag.client.resources.documents import _should_keep_artifacts

# ---------------------------------------------------------------------------
# Cleanup matrix — spec §5.4
# ---------------------------------------------------------------------------


def test_ephemeral_default_keep_on_failure_delete_on_success() -> None:
    assert _should_keep_artifacts(was_ephemeral=True, keep=None, success=True) is False
    assert _should_keep_artifacts(was_ephemeral=True, keep=None, success=False) is True


def test_ephemeral_force_keep_always_keeps() -> None:
    assert _should_keep_artifacts(was_ephemeral=True, keep=True, success=True) is True
    assert _should_keep_artifacts(was_ephemeral=True, keep=True, success=False) is True


def test_ephemeral_force_delete_always_deletes() -> None:
    assert _should_keep_artifacts(was_ephemeral=True, keep=False, success=True) is False
    assert _should_keep_artifacts(was_ephemeral=True, keep=False, success=False) is False


def test_explicit_default_never_auto_deletes() -> None:
    """User supplied a path → xrag never blows it away by default."""
    assert _should_keep_artifacts(was_ephemeral=False, keep=None, success=True) is True
    assert _should_keep_artifacts(was_ephemeral=False, keep=None, success=False) is True


def test_explicit_force_keep_always_keeps() -> None:
    assert _should_keep_artifacts(was_ephemeral=False, keep=True, success=True) is True
    assert _should_keep_artifacts(was_ephemeral=False, keep=True, success=False) is True


def test_explicit_force_delete_only_on_success() -> None:
    """When user explicitly asks for delete on a path they own, honor it on
    success — but on failure keep the partial output for debugging."""
    assert _should_keep_artifacts(was_ephemeral=False, keep=False, success=True) is False
    assert _should_keep_artifacts(was_ephemeral=False, keep=False, success=False) is True
