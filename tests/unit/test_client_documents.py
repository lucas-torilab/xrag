"""Unit tests for ``Xrag.documents`` resource methods that don't go
through the heavy ingest path: ``get``, ``list_chunks``, ``delete``.
The Qdrant interactions are stubbed so these run with no I/O."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest

from xrag import (
    Document,
    DocumentStatus,
    Xrag,
    XragDocumentNotFound,
    XragValidationError,
)


def _client() -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
    )


def _seed(client: Xrag, *, document_id: str, tenant_id: str, collection: str) -> Document:
    now = datetime.now(UTC)
    doc = Document(
        id=document_id,
        tenant_id=tenant_id,
        collection=collection,
        name="seed.docx",
        status=DocumentStatus.READY,
        chunk_count=3,
        created_at=now,
        updated_at=now,
    )
    client._doc_registry[document_id] = doc
    return doc


# ----------------------------------------------------------------- get


def test_get_returns_registered_doc() -> None:
    c = _client()
    seeded = _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    got = asyncio.run(c.documents.get("doc_1", tenant_id="dev"))
    assert got is seeded


def test_get_unknown_doc_raises() -> None:
    c = _client()
    with pytest.raises(XragDocumentNotFound):
        asyncio.run(c.documents.get("doc_missing", tenant_id="dev"))


def test_get_other_tenant_isolated() -> None:
    """A doc registered under tenant A must not be visible to tenant B."""
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="alice", collection="ir")
    with pytest.raises(XragDocumentNotFound):
        asyncio.run(c.documents.get("doc_1", tenant_id="bob"))


# ----------------------------------------------------------------- list_chunks


class _FakeVectorStore:
    def __init__(self) -> None:
        self.scroll_calls: list[dict[str, Any]] = []
        # Simulate a 5-chunk collection split across 3 pages.
        self.pages: list[tuple[list[dict[str, Any]], Any]] = [
            (
                [
                    {"chunk_id": "c1", "content": "alpha", "doc_id": "d", "section": "1"},
                    {"chunk_id": "c2", "content": "beta", "doc_id": "d", "section": "1"},
                ],
                "cursor-2",
            ),
            (
                [
                    {"chunk_id": "c3", "content": "gamma", "doc_id": "d"},
                    {"chunk_id": "c4", "content": "delta", "doc_id": "d"},
                ],
                "cursor-3",
            ),
            ([{"chunk_id": "c5", "content": "epsilon", "doc_id": "d"}], None),
        ]

    def scroll(self, *, filter, limit, offset):  # noqa: A002, ARG002
        self.scroll_calls.append({"filter": filter, "limit": limit, "offset": offset})
        if offset is None:
            return self.pages[0]
        if offset == "cursor-2":
            return self.pages[1]
        if offset == "cursor-3":
            return self.pages[2]
        raise AssertionError(f"unexpected offset {offset!r}")


def test_list_chunks_paginates_via_cursor() -> None:
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    fake_vs = _FakeVectorStore()

    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        page1 = asyncio.run(c.documents.list_chunks("doc_1", tenant_id="dev", limit=2))
        assert page1.next_cursor == "cursor-2"
        assert [ch.id for ch in page1.chunks] == ["c1", "c2"]
        # Filter must include both tenant_id and document_id (the multi-
        # tenant invariant — never trust collection isolation alone).
        assert fake_vs.scroll_calls[0]["filter"] == {
            "tenant_id": "dev",
            "document_id": "doc_1",
        }

        page2 = asyncio.run(
            c.documents.list_chunks("doc_1", tenant_id="dev", limit=2, cursor=page1.next_cursor)
        )
        assert page2.next_cursor == "cursor-3"
        assert [ch.id for ch in page2.chunks] == ["c3", "c4"]

        page3 = asyncio.run(
            c.documents.list_chunks("doc_1", tenant_id="dev", limit=2, cursor=page2.next_cursor)
        )
        assert page3.next_cursor is None  # end of pages
        assert [ch.id for ch in page3.chunks] == ["c5"]


def test_list_chunks_unknown_doc_raises() -> None:
    c = _client()
    with pytest.raises(XragDocumentNotFound):
        asyncio.run(c.documents.list_chunks("doc_missing", tenant_id="dev"))


def test_list_chunks_limit_bounds() -> None:
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    with pytest.raises(XragValidationError):
        asyncio.run(c.documents.list_chunks("doc_1", tenant_id="dev", limit=0))
    with pytest.raises(XragValidationError):
        asyncio.run(c.documents.list_chunks("doc_1", tenant_id="dev", limit=10_000))


def test_list_chunks_strips_first_class_keys_from_metadata() -> None:
    """Reserved keys (chunk_id, content, tenant_id, document_id, ...)
    must not leak into Chunk.metadata; section/page/etc. carry through."""
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    fake_vs = _FakeVectorStore()
    fake_vs.pages = [
        (
            [
                {
                    "chunk_id": "c1",
                    "content": "body",
                    "tenant_id": "dev",
                    "document_id": "doc_1",
                    "doc_id": "doc_1",
                    "section_title": "Intro",
                    "page_start": 1,
                    "page_end": 2,
                }
            ],
            None,
        )
    ]
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        page = asyncio.run(c.documents.list_chunks("doc_1", tenant_id="dev"))
    chunk = page.chunks[0]
    assert chunk.id == "c1"
    assert chunk.text == "body"
    assert chunk.metadata == {"section_title": "Intro", "page_start": 1, "page_end": 2}
    # No first-class fields leaked
    assert "tenant_id" not in chunk.metadata
    assert "document_id" not in chunk.metadata
    assert "doc_id" not in chunk.metadata


def test_list_chunks_promotes_doc_id_and_child_ids() -> None:
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    fake_vs = _FakeVectorStore()
    fake_vs.pages = [
        (
            [
                {
                    "chunk_id": "c1",
                    "content": "body",
                    "document_id": "doc_1",
                    "child_chunk_ids": ["c2", "c3"],
                }
            ],
            None,
        )
    ]
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        page = asyncio.run(c.documents.list_chunks("doc_1", tenant_id="dev"))

    chunk = page.chunks[0]
    assert chunk.doc_id == "doc_1"
    assert chunk.child_ids == ["c2", "c3"]
    assert "child_chunk_ids" not in chunk.metadata


# ----------------------------------------------------------------- delete


class _DeleteVS:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.raise_next = False

    def delete_by_filter(self, filter):  # noqa: A002
        if self.raise_next:
            raise RuntimeError("simulated qdrant failure")
        self.calls.append({"filter": filter})


def test_delete_filters_by_tenant_and_doc_then_drops_registry() -> None:
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    fake_vs = _DeleteVS()
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        asyncio.run(c.documents.delete("doc_1", tenant_id="dev"))
    assert fake_vs.calls == [{"filter": {"tenant_id": "dev", "document_id": "doc_1"}}]
    assert "doc_1" not in c._doc_registry


def test_delete_unknown_doc_raises() -> None:
    c = _client()
    with pytest.raises(XragDocumentNotFound):
        asyncio.run(c.documents.delete("doc_missing", tenant_id="dev"))


def test_delete_failure_keeps_registry_entry_for_retry() -> None:
    """If the vector store raises, the registry entry must NOT be removed —
    callers can retry the delete."""
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    fake_vs = _DeleteVS()
    fake_vs.raise_next = True
    with (
        patch.object(c, "_get_vector_store", return_value=fake_vs),
        pytest.raises(RuntimeError, match="simulated"),
    ):
        asyncio.run(c.documents.delete("doc_1", tenant_id="dev"))
    assert "doc_1" in c._doc_registry  # retry possible


def test_delete_other_tenant_isolated() -> None:
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="alice", collection="ir")
    with pytest.raises(XragDocumentNotFound):
        asyncio.run(c.documents.delete("doc_1", tenant_id="bob"))
    assert "doc_1" in c._doc_registry  # alice's doc untouched


def test_delete_invalidates_retriever_cache_for_collection() -> None:
    """A successful delete drops cached retrievers whose BM25 corpus
    still references the now-deleted points."""
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    sentinel_ir = object()
    sentinel_other = object()
    c._retrievers[("ir", "hybrid")] = sentinel_ir  # type: ignore[assignment]
    c._retrievers[("other", "hybrid")] = sentinel_other  # type: ignore[assignment]
    fake_vs = _DeleteVS()
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        asyncio.run(c.documents.delete("doc_1", tenant_id="dev"))
    assert ("ir", "hybrid") not in c._retrievers
    assert c._retrievers.get(("other", "hybrid")) is sentinel_other


def test_failed_delete_keeps_retriever_cache() -> None:
    """If the vector store raises, the cached retriever is NOT dropped —
    the points are still there, the BM25 snapshot is still consistent."""
    c = _client()
    _seed(c, document_id="doc_1", tenant_id="dev", collection="ir")
    sentinel = object()
    c._retrievers[("ir", "hybrid")] = sentinel  # type: ignore[assignment]
    fake_vs = _DeleteVS()
    fake_vs.raise_next = True
    with (
        patch.object(c, "_get_vector_store", return_value=fake_vs),
        pytest.raises(RuntimeError, match="simulated"),
    ):
        asyncio.run(c.documents.delete("doc_1", tenant_id="dev"))
    assert c._retrievers.get(("ir", "hybrid")) is sentinel


# ----------------------------------------------------------------- export_chunks


class _ExportVS:
    """A scrollable fake vector store that accepts ``with_vectors=`` and
    optionally raises on the second page (to exercise tmp-file cleanup)."""

    def __init__(self, *, raise_on_page: int | None = None) -> None:
        self.scroll_calls: list[dict[str, Any]] = []
        self._raise_on_page = raise_on_page
        # 5 chunks across 3 pages of 2/2/1.
        self._page_data: list[tuple[list[dict[str, Any]], Any]] = [
            (
                [
                    {
                        "chunk_id": "c1",
                        "content": "alpha",
                        "tenant_id": "dev",
                        "document_id": "doc_1",
                        "section_title": "S1",
                    },
                    {
                        "chunk_id": "c2",
                        "content": "beta",
                        "tenant_id": "dev",
                        "document_id": "doc_1",
                    },
                ],
                "p2",
            ),
            (
                [
                    {
                        "chunk_id": "c3",
                        "content": "gamma",
                        "tenant_id": "dev",
                        "document_id": "doc_1",
                    },
                    {
                        "chunk_id": "c4",
                        "content": "delta",
                        "tenant_id": "dev",
                        "document_id": "doc_1",
                    },
                ],
                "p3",
            ),
            (
                [
                    {
                        "chunk_id": "c5",
                        "content": "epsilon",
                        "tenant_id": "dev",
                        "document_id": "doc_1",
                    }
                ],
                None,
            ),
        ]
        # Match offsets used by _scroll_to_file/_list to the page index.
        self._offset_to_page = {None: 0, "p2": 1, "p3": 2}

    def scroll(self, *, filter, limit, offset, with_vectors=False):  # noqa: A002, ARG002
        self.scroll_calls.append(
            {"filter": dict(filter), "limit": limit, "offset": offset, "with_vectors": with_vectors}
        )
        page_idx = self._offset_to_page[offset]
        if self._raise_on_page is not None and page_idx == self._raise_on_page:
            raise RuntimeError(f"simulated qdrant failure on page {page_idx}")
        payloads, next_off = self._page_data[page_idx]
        if with_vectors:
            # Attach a tiny fake embedding so include_embeddings round-trips.
            payloads = [{**p, "__embedding__": [0.1, 0.2, 0.3]} for p in payloads]
        return payloads, next_off


def test_export_chunks_in_memory() -> None:
    c = _client()
    fake_vs = _ExportVS()
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        result = asyncio.run(c.documents.export_chunks(collection="ir", tenant_id="dev"))
    assert [ch.id for ch in result] == ["c1", "c2", "c3", "c4", "c5"]
    # Filter must include tenant; document_id absent (whole-collection export).
    assert fake_vs.scroll_calls[0]["filter"] == {"tenant_id": "dev"}
    # Reserved keys stripped from metadata.
    assert "tenant_id" not in result[0].metadata
    assert "document_id" not in result[0].metadata
    assert result[0].metadata.get("section_title") == "S1"


def test_export_chunks_filters_by_document_id() -> None:
    c = _client()
    fake_vs = _ExportVS()
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        asyncio.run(
            c.documents.export_chunks(collection="ir", tenant_id="dev", document_id="doc_1")
        )
    assert fake_vs.scroll_calls[0]["filter"] == {"tenant_id": "dev", "document_id": "doc_1"}


def test_export_chunks_to_file_writes_envelope_atomically(tmp_path) -> None:
    c = _client()
    fake_vs = _ExportVS()
    out = tmp_path / "snap" / "chunks.json"
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        returned = asyncio.run(
            c.documents.export_chunks(collection="ir", tenant_id="dev", output=out)
        )
    assert returned == out
    assert out.exists()
    # No leftover .tmp file.
    assert not out.with_suffix(out.suffix + ".tmp").exists()
    payload = json.loads(out.read_text())
    assert payload["schema_version"] == "1"
    assert payload["generated_by"].startswith("xrag@")
    assert payload["embedding_model"] is None  # include_embeddings=False
    assert "exported_at" in payload
    assert [ch["id"] for ch in payload["chunks"]] == ["c1", "c2", "c3", "c4", "c5"]
    assert payload["chunks"][0]["text"] == "alpha"
    assert payload["chunks"][0]["metadata"]["section_title"] == "S1"


def test_export_chunks_to_file_writes_doc_id_and_child_ids(tmp_path) -> None:
    c = _client()
    fake_vs = _ExportVS()
    fake_vs._page_data = [
        (
            [
                {
                    "chunk_id": "c1",
                    "content": "alpha",
                    "tenant_id": "dev",
                    "document_id": "doc_1",
                    "child_chunk_ids": ["c2", "c3"],
                }
            ],
            None,
        )
    ]
    out = tmp_path / "chunks.json"
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        asyncio.run(c.documents.export_chunks(collection="ir", tenant_id="dev", output=out))

    payload = json.loads(out.read_text())
    assert payload["chunks"][0]["doc_id"] == "doc_1"
    assert payload["chunks"][0]["child_ids"] == ["c2", "c3"]
    assert "child_chunk_ids" not in payload["chunks"][0]["metadata"]


def test_export_chunks_with_embeddings_records_model() -> None:
    c = _client()  # embedding="openai:text-embedding-3-small"
    fake_vs = _ExportVS()
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        result = asyncio.run(
            c.documents.export_chunks(collection="ir", tenant_id="dev", include_embeddings=True)
        )
    # All scroll calls must request vectors.
    assert all(call["with_vectors"] for call in fake_vs.scroll_calls)
    # Vectors live in metadata.__embedding__ (per spec §5.5.4).
    assert result[0].metadata["__embedding__"] == [0.1, 0.2, 0.3]


def test_export_chunks_to_file_with_embeddings_records_model(tmp_path) -> None:
    c = _client()
    fake_vs = _ExportVS()
    out = tmp_path / "with_vectors.json"
    with patch.object(c, "_get_vector_store", return_value=fake_vs):
        asyncio.run(
            c.documents.export_chunks(
                collection="ir",
                tenant_id="dev",
                output=out,
                include_embeddings=True,
            )
        )
    payload = json.loads(out.read_text())
    assert payload["embedding_model"] == "openai:text-embedding-3-small"
    assert payload["chunks"][0]["metadata"]["__embedding__"] == [0.1, 0.2, 0.3]


def test_export_chunks_to_file_cleans_up_tmp_on_failure(tmp_path) -> None:
    """Mid-stream failure must not leave the .tmp file on disk and must
    not partially overwrite the destination."""
    c = _client()
    fake_vs = _ExportVS(raise_on_page=1)  # fails on the second scroll call
    out = tmp_path / "doomed.json"
    # Pre-populate the destination so we can verify it wasn't touched.
    out.write_text('{"sentinel": true}')
    with (
        patch.object(c, "_get_vector_store", return_value=fake_vs),
        pytest.raises(RuntimeError, match="simulated"),
    ):
        asyncio.run(c.documents.export_chunks(collection="ir", tenant_id="dev", output=out))
    # Destination preserved (atomic rename never happened).
    assert json.loads(out.read_text()) == {"sentinel": True}
    # No .tmp leak.
    assert not out.with_suffix(out.suffix + ".tmp").exists()
