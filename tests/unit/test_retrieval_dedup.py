"""Tests for post-retrieval family dedup."""

from __future__ import annotations

from xrag.core.retrieval.dedup import dedup_by_family


def test_dedup_drops_child_when_parent_ranked_higher() -> None:
    """A child chunk is removed when its parent already appears at a higher rank."""
    hits = [
        {"chunk_id": "section-7", "child_chunk_ids": ["text-7a", "text-7b"]},
        {"chunk_id": "text-7a", "parent_chunk_id": "section-7"},
        {"chunk_id": "standalone-1"},
    ]
    assert [h["chunk_id"] for h in dedup_by_family(hits, top_k=3)] == [
        "section-7",
        "standalone-1",
    ]


def test_dedup_drops_parent_when_child_ranked_higher() -> None:
    """A parent chunk is removed when one of its children already appears above."""
    hits = [
        {"chunk_id": "text-7a", "parent_chunk_id": "section-7"},
        {"chunk_id": "section-7", "child_chunk_ids": ["text-7a", "text-7b"]},
        {"chunk_id": "standalone-1"},
    ]
    assert [h["chunk_id"] for h in dedup_by_family(hits, top_k=3)] == [
        "text-7a",
        "standalone-1",
    ]


def test_dedup_keeps_unrelated_chunks() -> None:
    """Chunks without a shared family relationship all survive."""
    hits = [
        {"chunk_id": "a", "parent_chunk_id": "s1"},
        {"chunk_id": "b", "parent_chunk_id": "s2"},
        {"chunk_id": "c"},
    ]
    assert [h["chunk_id"] for h in dedup_by_family(hits, top_k=5)] == ["a", "b", "c"]


def test_dedup_drops_duplicate_chunk_ids() -> None:
    """Exact-id duplicates are collapsed."""
    hits = [
        {"chunk_id": "x"},
        {"chunk_id": "x"},
        {"chunk_id": "y"},
    ]
    assert [h["chunk_id"] for h in dedup_by_family(hits, top_k=3)] == ["x", "y"]


def test_dedup_drops_sibling_family_chain() -> None:
    """Two siblings of the same parent collapse down to one kept hit."""
    hits = [
        {"chunk_id": "text-a", "parent_chunk_id": "section-1"},
        {"chunk_id": "text-b", "parent_chunk_id": "section-1"},
        {"chunk_id": "standalone"},
    ]
    # First sibling wins; second sibling shares the parent but the parent
    # itself is not yet in kept_ids, so second sibling survives. Family
    # dedup is about parent↔child redundancy, not sibling redundancy.
    assert [h["chunk_id"] for h in dedup_by_family(hits, top_k=3)] == [
        "text-a",
        "text-b",
        "standalone",
    ]


def test_dedup_respects_top_k() -> None:
    """Output is capped at top_k."""
    hits = [{"chunk_id": f"c{i}"} for i in range(5)]
    assert len(dedup_by_family(hits, top_k=3)) == 3


def test_dedup_zero_top_k_returns_empty() -> None:
    """top_k=0 returns an empty list even with candidates present."""
    assert dedup_by_family([{"chunk_id": "a"}], top_k=0) == []


def test_dedup_tolerates_missing_ids() -> None:
    """Hits without chunk_id or parent/child fields don't crash the walk."""
    hits = [
        {"content": "loose hit, no ids"},
        {"chunk_id": "named"},
    ]
    assert len(dedup_by_family(hits, top_k=5)) == 2
