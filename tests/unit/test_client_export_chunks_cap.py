"""``export_chunks(output=None)`` must refuse to load unbounded data.

When the in-memory accumulator would exceed ``max_in_memory``, the call
raises :class:`XragValidationError` with code ``chunks_too_large_for_memory``
instead of allocating a multi-GB list of ``Chunk`` objects.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest

from xrag import Xrag, XragValidationError


def _client() -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
    )


class _PagedVS:
    """Paginates a deterministic stream of N chunks across small pages."""

    def __init__(self, *, total: int, page_size: int = 3) -> None:
        self._total = total
        self._page_size = page_size

    def scroll(
        self,
        *,
        filter,  # noqa: A002
        limit,
        offset,
        with_vectors=False,
    ):
        start = 0 if offset is None else int(offset)
        stop = min(start + self._page_size, self._total)
        payloads = [
            {
                "chunk_id": f"c{i}",
                "content": f"text-{i}",
                "tenant_id": "dev",
                "document_id": "doc_1",
            }
            for i in range(start, stop)
        ]
        next_off: int | None = stop if stop < self._total else None
        return payloads, next_off


def test_export_chunks_in_memory_raises_when_over_cap() -> None:
    c = _client()
    fake_vs = _PagedVS(total=10)
    with (
        patch.object(c, "_get_vector_store", return_value=fake_vs),
        pytest.raises(XragValidationError) as exc_info,
    ):
        asyncio.run(c.documents.export_chunks(collection="ir", tenant_id="dev", max_in_memory=5))
    assert exc_info.value.code == "chunks_too_large_for_memory"
    # Mention the cap value so the operator sees it.
    assert "5" in str(exc_info.value)


def test_export_chunks_in_memory_within_cap_returns_list() -> None:
    """At-cap is OK; only strictly-over-cap trips the guard."""
    c = _client()
    fake_vs = _PagedVS(total=4)
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        result = asyncio.run(
            c.documents.export_chunks(collection="ir", tenant_id="dev", max_in_memory=10)
        )
    assert [ch.id for ch in result] == ["c0", "c1", "c2", "c3"]


def test_export_chunks_to_file_ignores_max_in_memory(tmp_path: Any) -> None:
    """``output=<path>`` streams to disk and is exempt from the cap."""
    c = _client()
    fake_vs = _PagedVS(total=10_000, page_size=2_500)
    out = tmp_path / "all.json"
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        returned = asyncio.run(
            c.documents.export_chunks(
                collection="ir",
                tenant_id="dev",
                output=out,
                max_in_memory=5,
            )
        )
    assert returned == out
    assert out.exists()
