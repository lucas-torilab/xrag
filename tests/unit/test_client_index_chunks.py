"""Unit tests for ``documents.index_chunks`` — embedding + vector-store are stubbed."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from xrag import Chunk, Document, DocumentStatus, Xrag, XragChunksInvalid, XragValidationError


def _client() -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
    )


class _FakeEmbedding:
    """Returns deterministic tiny embeddings without hitting OpenAI."""

    def __init__(self, dim: int = 3) -> None:
        self._dim = dim
        self.calls: list[int] = []

    def embed_texts(self, texts: list[str], options: dict) -> list[list[float]]:
        self.calls.append(len(texts))
        return [[float(i % 100) / 100] * self._dim for i in range(len(texts))]


class _FakeVS:
    def __init__(self) -> None:
        self.add_calls: list[dict[str, Any]] = []

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]], options: dict) -> int:
        self.add_calls.append({"chunks": list(chunks), "embeddings": list(embeddings)})
        return len(chunks)


# ----------------------------------------------------------------- happy path


def test_index_chunks_returns_ready_document() -> None:
    c = _client()
    chunks = [
        Chunk(id="c1", doc_id="doc_ready", text="hello"),
        Chunk(id="c2", doc_id="doc_ready", text="world"),
    ]
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        doc = asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    assert isinstance(doc, Document)
    assert doc.status == DocumentStatus.READY
    assert doc.chunk_count == 2
    assert doc.collection == "ir"
    assert doc.tenant_id == "dev"


def test_index_chunks_registers_document() -> None:
    c = _client()
    chunks = [Chunk(id="c1", doc_id="doc_alpha", text="alpha")]
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        doc = asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    assert doc.id in c._doc_registry
    assert c._doc_registry[doc.id] is doc


def test_index_chunks_uses_chunk_doc_id_as_document_id() -> None:
    c = _client()
    chunks = [Chunk(id="c1", doc_id="doc_fixed", text="hello")]
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        doc = asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    assert doc.id == "doc_fixed"


def test_index_chunks_rejects_request_document_id_override() -> None:
    c = _client()
    chunks = [Chunk(id="c1", doc_id="doc_fixed", text="hello")]
    with pytest.raises(XragValidationError, match="document_id"):
        asyncio.run(
            c.documents.index_chunks(
                chunks,
                collection="ir",
                tenant_id="dev",
                document_id="different_doc",
            )
        )


def test_index_chunks_rejects_mixed_doc_ids() -> None:
    c = _client()
    chunks = [
        Chunk(id="c1", doc_id="doc_a", text="hello"),
        Chunk(id="c2", doc_id="doc_b", text="world"),
    ]
    with pytest.raises(XragChunksInvalid, match="doc_id"):
        asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))


def test_index_chunks_injects_tenant_and_document_id_into_payload() -> None:
    c = _client()
    chunks = [Chunk(id="c1", doc_id="doc_abc", text="hello", metadata={"section": "intro"})]
    fake_vs = _FakeVS()
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=fake_vs),
    ):
        doc = asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    stored = fake_vs.add_calls[0]["chunks"][0]
    assert stored["chunk_id"] == "c1"
    assert stored["content"] == "hello"
    assert stored["tenant_id"] == "dev"
    assert stored["document_id"] == "doc_abc"
    assert stored["section"] == "intro"  # metadata passes through
    assert doc.id == "doc_abc"


def test_index_chunks_embeds_texts_correctly() -> None:
    c = _client()
    chunks = [Chunk(id=f"c{i}", doc_id="doc_embed", text=f"text {i}") for i in range(5)]
    fake_embed = _FakeEmbedding()
    fake_vs = _FakeVS()
    with (
        patch.object(c, "_get_embedding", return_value=fake_embed),
        patch.object(c, "_get_vector_store", return_value=fake_vs),
    ):
        asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    # All 5 texts embedded in a single batch (< 100 batch limit)
    assert sum(fake_embed.calls) == 5
    # Stored embeddings match chunk count
    total_stored = sum(len(call["chunks"]) for call in fake_vs.add_calls)
    assert total_stored == 5


def test_index_chunks_stores_optional_fields() -> None:
    c = _client()
    chunks = [
        Chunk(id="c1", doc_id="doc_table", text="text", chunk_type="table", parent_id="p1"),
    ]
    fake_vs = _FakeVS()
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=fake_vs),
    ):
        asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    stored = fake_vs.add_calls[0]["chunks"][0]
    assert stored["chunk_type"] == "table"
    assert stored["parent_chunk_id"] == "p1"


def test_index_chunks_custom_name_and_metadata() -> None:
    c = _client()
    chunks = [Chunk(id="c1", doc_id="doc_hi", text="hi")]
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        doc = asyncio.run(
            c.documents.index_chunks(
                chunks,
                collection="ir",
                tenant_id="dev",
                name="My Chunks",
                metadata={"source": "pdf"},
            )
        )
    assert doc.name == "My Chunks"
    assert doc.metadata == {"source": "pdf"}


# ----------------------------------------------------------------- validation errors


def test_index_chunks_invalid_reserved_metadata_raises() -> None:
    c = _client()
    bad = [Chunk(id="c1", doc_id="doc_bad", text="hi", metadata={"tenant_id": "reserved"})]
    with pytest.raises(XragChunksInvalid) as exc_info:
        asyncio.run(c.documents.index_chunks(bad, collection="ir", tenant_id="dev"))
    assert exc_info.value.detail  # at least one error detail


def test_index_chunks_duplicate_ids_raises() -> None:
    c = _client()
    chunks = [
        Chunk(id="c1", doc_id="doc_dup", text="a"),
        Chunk(id="c1", doc_id="doc_dup", text="b"),
    ]
    with pytest.raises(XragChunksInvalid):
        asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))


def test_index_chunks_empty_list_raises() -> None:
    c = _client()
    with pytest.raises(XragValidationError, match="empty"):
        asyncio.run(c.documents.index_chunks([], collection="ir", tenant_id="dev"))


# ----------------------------------------------------------------- file input


def test_index_chunks_from_json_file(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {"id": "c1", "doc_id": "doc_file", "text": "from file"},
                    {"id": "c2", "doc_id": "doc_file", "text": "second chunk"},
                ],
            }
        )
    )
    c = _client()
    fake_vs = _FakeVS()
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=fake_vs),
    ):
        doc = asyncio.run(c.documents.index_chunks(p, collection="ir", tenant_id="dev"))
    assert doc.chunk_count == 2
    assert doc.status == DocumentStatus.READY
    assert fake_vs.add_calls[0]["chunks"][0]["chunk_id"] == "c1"


def test_index_chunks_from_string_path(tmp_path: Path) -> None:
    p = tmp_path / "chunks.json"
    p.write_text(
        json.dumps(
            {"schema_version": "1", "chunks": [{"id": "c1", "doc_id": "doc_hi", "text": "hi"}]}
        )
    )
    c = _client()
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        doc = asyncio.run(c.documents.index_chunks(str(p), collection="ir", tenant_id="dev"))
    assert doc.chunk_count == 1


def test_index_chunks_envelope_rejects_mixed_doc_ids(
    tmp_path: Path,
) -> None:
    p = tmp_path / "chunks.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {
                        "chunk_id": "f1:section",
                        "doc_id": "f1-doc",
                        "content": "section root",
                        "child_chunk_ids": ["f1:leaf1"],  # parent — filtered
                    },
                    {
                        "chunk_id": "f1:leaf1",
                        "content": "leaf chunk text",
                        "doc_id": "f1-doc",
                        "chunk_type": "section",
                        "heading_path": ["A", "B"],
                    },
                    {
                        "chunk_id": "pj:leaf1",
                        "content": "another doc's chunk",
                        "doc_id": "pj-doc",
                        "chunk_type": "section",
                    },
                ],
            }
        )
    )
    c = _client()
    fake_vs = _FakeVS()
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=fake_vs),
    ):
        with pytest.raises(XragChunksInvalid, match="doc_id"):
            asyncio.run(c.documents.index_chunks(p, collection="ir", tenant_id="dev"))


def test_index_chunks_file_not_found_raises() -> None:
    c = _client()
    with pytest.raises(XragValidationError, match="not found"):
        asyncio.run(
            c.documents.index_chunks("/nonexistent/chunks.json", collection="ir", tenant_id="dev")
        )


def test_index_chunks_invalid_file_raises_chunks_invalid(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"schema_version": "1", "chunks": [{"text": "no_id"}]}))
    c = _client()
    with pytest.raises(XragChunksInvalid):
        asyncio.run(c.documents.index_chunks(p, collection="ir", tenant_id="dev"))


# ----------------------------------------------------------------- Xrag.close


def test_index_chunks_invalidates_retriever_cache_for_collection() -> None:
    """After index_chunks lands new chunks, any cached HybridRetriever
    for that collection has a stale BM25 corpus and must be dropped."""
    c = _client()
    sentinel_a = object()
    sentinel_b = object()
    c._retrievers[("ir", "hybrid")] = sentinel_a  # type: ignore[assignment]
    c._retrievers[("ir", "simple")] = sentinel_a  # type: ignore[assignment]
    c._retrievers[("other", "hybrid")] = sentinel_b  # type: ignore[assignment]

    chunks = [Chunk(id="c1", doc_id="doc_cache", text="hello")]
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    # ir entries dropped; the unrelated 'other' collection survives.
    assert ("ir", "hybrid") not in c._retrievers
    assert ("ir", "simple") not in c._retrievers
    assert c._retrievers.get(("other", "hybrid")) is sentinel_b


def test_xrag_close_clears_caches() -> None:
    c = _client()
    chunks = [Chunk(id="c1", doc_id="doc_close", text="hello")]
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        asyncio.run(c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"))
    c.close()
    assert c._vector_stores == {}
    assert c._retrievers == {}
    assert c._embedding is None
    assert c._generator is None
