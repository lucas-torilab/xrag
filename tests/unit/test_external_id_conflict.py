"""external_id conflict detection — best-effort within the in-process registry.

Persistent uniqueness lives in the wire-API consumer; this is the
client-side guard for accidental re-ingests in a single long-running
process.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest

from xrag import (
    Chunk,
    Document,
    DocumentStatus,
    Xrag,
    XragDocumentConflict,
)


def _client() -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
    )


def _seed_doc(
    client: Xrag,
    *,
    document_id: str,
    tenant_id: str,
    collection: str,
    external_id: str | None,
) -> Document:
    now = datetime.now(UTC)
    doc = Document(
        id=document_id,
        tenant_id=tenant_id,
        collection=collection,
        name="seed.docx",
        external_id=external_id,
        status=DocumentStatus.READY,
        chunk_count=1,
        created_at=now,
        updated_at=now,
    )
    client._doc_registry[document_id] = doc
    return doc


# ---------------------------------------------------------------------------
# _check_external_id_conflict — direct
# ---------------------------------------------------------------------------


def test_check_passes_when_external_id_is_none() -> None:
    c = _client()
    _seed_doc(c, document_id="d1", tenant_id="dev", collection="ir", external_id="x")
    # external_id=None never collides
    c._check_external_id_conflict(tenant_id="dev", collection="ir", external_id=None)


def test_check_passes_on_unique_external_id() -> None:
    c = _client()
    _seed_doc(c, document_id="d1", tenant_id="dev", collection="ir", external_id="x")
    c._check_external_id_conflict(tenant_id="dev", collection="ir", external_id="other")


def test_check_raises_on_duplicate_within_same_tenant_collection() -> None:
    c = _client()
    _seed_doc(c, document_id="d1", tenant_id="dev", collection="ir", external_id="abc")
    with pytest.raises(XragDocumentConflict) as exc_info:
        c._check_external_id_conflict(
            tenant_id="dev", collection="ir", external_id="abc"
        )
    assert exc_info.value.code == "external_id_conflict"
    assert "abc" in str(exc_info.value)


def test_check_isolates_by_tenant() -> None:
    """Same external_id in a different tenant is fine — multi-tenancy
    invariant."""
    c = _client()
    _seed_doc(c, document_id="d1", tenant_id="alice", collection="ir", external_id="x")
    c._check_external_id_conflict(tenant_id="bob", collection="ir", external_id="x")


def test_check_isolates_by_collection() -> None:
    c = _client()
    _seed_doc(c, document_id="d1", tenant_id="dev", collection="ir", external_id="x")
    c._check_external_id_conflict(tenant_id="dev", collection="other", external_id="x")


# ---------------------------------------------------------------------------
# Wired into documents.index_chunks
# ---------------------------------------------------------------------------


class _FakeEmbedding:
    def embed_texts(self, texts: list[str], options: dict) -> list[list[float]]:
        return [[0.0] * 3 for _ in texts]


class _FakeVS:
    def __init__(self) -> None:
        self.add_calls: list[Any] = []

    def add_chunks(self, chunks, embeddings, options) -> int:
        self.add_calls.append(chunks)
        return len(chunks)


def test_index_chunks_raises_on_external_id_dup() -> None:
    c = _client()
    _seed_doc(
        c, document_id="d1", tenant_id="dev", collection="ir", external_id="report-v1"
    )
    chunks = [Chunk(id="c1", text="hello")]
    fake_vs = _FakeVS()
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=fake_vs),
        pytest.raises(XragDocumentConflict, match="report-v1"),
    ):
        asyncio.run(
            c.documents.index_chunks(
                chunks, collection="ir", tenant_id="dev", external_id="report-v1"
            )
        )
    # Should NOT have hit the embedding/vector store at all — we fail fast.
    assert fake_vs.add_calls == []


def test_index_chunks_succeeds_with_unique_external_id() -> None:
    c = _client()
    _seed_doc(
        c, document_id="d1", tenant_id="dev", collection="ir", external_id="report-v1"
    )
    chunks = [Chunk(id="c1", text="hello")]
    with (
        patch.object(c, "_get_embedding", return_value=_FakeEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
    ):
        doc = asyncio.run(
            c.documents.index_chunks(
                chunks, collection="ir", tenant_id="dev", external_id="report-v2"
            )
        )
    assert doc.external_id == "report-v2"
