"""Timeout enforcement on the public client surface.

The constructor accepts ``timeout_s`` / ``ingest_timeout_s``; this module
asserts those are wired through to the per-operation ``asyncio.to_thread``
calls in the resources, translating ``asyncio.TimeoutError`` into a typed
``XragError`` with the right code.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from xrag import (
    Chunk,
    Xrag,
    XragError,
)


def _client(*, timeout_s: float = 30.0, ingest_timeout_s: float = 600.0) -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation="openai:gpt-4.1-nano",
        timeout_s=timeout_s,
        ingest_timeout_s=ingest_timeout_s,
    )


# --------------------------------------------------------------- retrievals.search


def test_retrievals_search_raises_timeout_when_to_thread_exceeds_budget() -> None:
    c = _client(timeout_s=0.05)

    def slow_run_retrieval(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        time.sleep(0.3)
        return []

    # Patch the helper imported lazily inside retrievals.search.
    sentinel_retriever = object()
    with (
        patch.object(c, "_get_retriever", return_value=sentinel_retriever),
        patch("xrag.pipelines.helpers.run_retrieval", side_effect=slow_run_retrieval),
        pytest.raises(XragError) as exc_info,
    ):
        asyncio.run(
            c.retrievals.search(query="q", collection="ir", tenant_id="dev"),
        )

    assert exc_info.value.code == "timeout"
    assert "0.05" in str(exc_info.value)


# --------------------------------------------------------------- rag.ask


def test_rag_ask_raises_timeout_when_to_thread_exceeds_budget() -> None:
    c = _client(timeout_s=0.05)

    def slow_run_retrieval(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        time.sleep(0.3)
        return []

    class _FakeGenerator:
        def generate(self, query: str, retrieved: list[dict], options: dict) -> dict:
            return {"answer": "x", "model": "fake", "usage": {}}

    with (
        patch.object(c, "_get_retriever", return_value=object()),
        patch.object(c, "_get_generator", return_value=_FakeGenerator()),
        patch("xrag.pipelines.helpers.run_retrieval", side_effect=slow_run_retrieval),
        pytest.raises(XragError) as exc_info,
    ):
        asyncio.run(
            c.rag.ask(query="q", collection="ir", tenant_id="dev"),
        )

    assert exc_info.value.code == "timeout"


# --------------------------------------------------------------- documents.list_chunks


def test_documents_list_chunks_raises_timeout() -> None:
    c = _client(timeout_s=0.05)
    from datetime import UTC, datetime

    from xrag.models.document import Document, DocumentStatus

    now = datetime.now(UTC)
    c._doc_registry["doc_1"] = Document(
        id="doc_1",
        tenant_id="dev",
        collection="ir",
        name="x",
        status=DocumentStatus.READY,
        chunk_count=0,
        created_at=now,
        updated_at=now,
    )

    class _SlowVS:
        def scroll(self, *, filter, limit, offset):  # noqa: A002
            time.sleep(0.3)
            return ([], None)

    with (
        patch.object(c, "_get_vector_store", return_value=_SlowVS()),
        pytest.raises(XragError) as exc_info,
    ):
        asyncio.run(c.documents.list_chunks("doc_1", tenant_id="dev"))

    assert exc_info.value.code == "timeout"


# --------------------------------------------------------------- documents.delete


def test_documents_delete_raises_timeout() -> None:
    c = _client(timeout_s=0.05)
    from datetime import UTC, datetime

    from xrag.models.document import Document, DocumentStatus

    now = datetime.now(UTC)
    c._doc_registry["doc_1"] = Document(
        id="doc_1",
        tenant_id="dev",
        collection="ir",
        name="x",
        status=DocumentStatus.READY,
        chunk_count=0,
        created_at=now,
        updated_at=now,
    )

    class _SlowVS:
        def delete_by_filter(self, flt: dict) -> None:
            time.sleep(0.3)

    with (
        patch.object(c, "_get_vector_store", return_value=_SlowVS()),
        pytest.raises(XragError) as exc_info,
    ):
        asyncio.run(c.documents.delete("doc_1", tenant_id="dev"))

    assert exc_info.value.code == "timeout"


# --------------------------------------------------------------- documents.export_chunks


def test_export_chunks_raises_timeout_in_memory() -> None:
    c = _client(timeout_s=0.05)

    class _SlowVS:
        def scroll(self, *, filter, limit, offset, with_vectors=False):  # noqa: A002
            time.sleep(0.3)
            return ([], None)

    with (
        patch.object(c, "_get_vector_store", return_value=_SlowVS()),
        pytest.raises(XragError) as exc_info,
    ):
        asyncio.run(c.documents.export_chunks(collection="ir", tenant_id="dev"))

    assert exc_info.value.code == "timeout"


def test_export_chunks_raises_timeout_to_file(tmp_path: Path) -> None:
    c = _client(timeout_s=0.05)

    class _SlowVS:
        def scroll(self, *, filter, limit, offset, with_vectors=False):  # noqa: A002
            time.sleep(0.3)
            return ([], None)

    with (
        patch.object(c, "_get_vector_store", return_value=_SlowVS()),
        pytest.raises(XragError) as exc_info,
    ):
        asyncio.run(
            c.documents.export_chunks(
                collection="ir", tenant_id="dev", output=tmp_path / "out.json"
            )
        )

    assert exc_info.value.code == "timeout"


# ----------------------------------------------- documents.index_chunks (ingest_timeout_s)


def test_index_chunks_raises_ingest_timeout() -> None:
    c = _client(ingest_timeout_s=0.05)

    class _SlowEmbedding:
        def embed_texts(self, texts: list[str], options: dict) -> list[list[float]]:
            time.sleep(0.3)
            return [[0.0] * 3 for _ in texts]

    class _FakeVS:
        def add_chunks(self, chunks, embeddings, options) -> int:  # pragma: no cover
            return len(chunks)

    chunks = [Chunk(id="c1", doc_id="doc_timeout", text="hello")]
    with (
        patch.object(c, "_get_embedding", return_value=_SlowEmbedding()),
        patch.object(c, "_get_vector_store", return_value=_FakeVS()),
        pytest.raises(XragError) as exc_info,
    ):
        asyncio.run(
            c.documents.index_chunks(chunks, collection="ir", tenant_id="dev"),
        )

    assert exc_info.value.code == "ingest_timeout"
