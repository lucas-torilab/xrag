from __future__ import annotations

import pytest

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.vector_store.chroma import ChromaVectorStore
from xrag.core.vector_store.factory import build_vector_store
from xrag.core.vector_store.qdrant import QdrantVectorStore


def test_build_vector_store_requires_settings_kwarg() -> None:
    """Below-boundary contract (issue #19): factories must demand explicit
    ``settings``. Calling without it raises ``TypeError`` so the asymmetric
    boundary is enforced at the type level — no silent reach for a global.
    """
    with pytest.raises(TypeError):
        build_vector_store(ProviderConfig(provider="qdrant", options={"path": ":memory:"}))  # type: ignore[call-arg]


def test_build_vector_store_raises_on_unsupported_provider() -> None:
    """Reject unknown vector store provider names."""
    with pytest.raises(ValueError, match="unsupported vector store provider"):
        build_vector_store(ProviderConfig(provider="unknown", options={}), settings=Settings())


def test_build_vector_store_chroma_ephemeral() -> None:
    """Build Chroma vector store in ephemeral mode."""
    vs = build_vector_store(
        ProviderConfig(provider="chroma", options={"collection_name": "test"}),
        settings=Settings(),
    )
    assert isinstance(vs, ChromaVectorStore)


def test_chroma_add_and_query() -> None:
    """Store chunks and retrieve by vector similarity."""
    vs = ChromaVectorStore(collection_name="test_add_query")

    chunks = [
        {"chunk_id": "c1", "content": "Revenue was $10M", "doc_id": "doc1", "chunk_type": "text"},
        {"chunk_id": "c2", "content": "Expenses were $5M", "doc_id": "doc1", "chunk_type": "text"},
        {"chunk_id": "c3", "content": "Net income $5M", "doc_id": "doc1", "chunk_type": "text"},
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.0],
    ]

    stored = vs.add_chunks(chunks, embeddings, {})
    assert stored == 3

    results = vs.query([1.0, 0.0, 0.0], top_k=2, options={})
    assert len(results) == 2
    assert results[0]["chunk_id"] == "c1"
    assert "score" in results[0]
    assert results[0]["score"] >= results[1]["score"]


def test_chroma_stores_metadata() -> None:
    """Chunk metadata is preserved through store and query."""
    vs = ChromaVectorStore(collection_name="test_metadata")

    chunks = [
        {
            "chunk_id": "m1",
            "content": "Test content",
            "doc_id": "doc1",
            "chunk_type": "table",
            "chunk_strategy": "section_table",
            "page_number": 5,
            "heading_path": ["Section A", "Subsection B"],
            "content_with_weight": "Section A\n\nTable context",
            "important_kwd": ["cash", "assets"],
            "important_tks": "cash assets",
            "question_kwd": ["What was cash?"],
            "question_tks": "what was cash",
            "token_count": 128,
            "embedding_model": "text-embedding-3-small",
        },
    ]
    embeddings = [[1.0, 0.0]]

    vs.add_chunks(chunks, embeddings, {})
    results = vs.query([1.0, 0.0], top_k=1, options={})

    assert len(results) == 1
    assert results[0]["doc_id"] == "doc1"
    assert results[0]["chunk_type"] == "table"
    assert results[0]["chunk_strategy"] == "section_table"
    assert results[0]["page_number"] == 5
    assert results[0]["heading_path"] == ["Section A", "Subsection B"]
    assert results[0]["content_with_weight"] == "Section A\n\nTable context"
    assert results[0]["important_kwd"] == ["cash", "assets"]
    assert results[0]["important_tks"] == "cash assets"
    assert results[0]["question_kwd"] == ["What was cash?"]
    assert results[0]["question_tks"] == "what was cash"
    assert results[0]["token_count"] == 128
    assert results[0]["embedding_model"] == "text-embedding-3-small"


def test_chroma_upsert_deduplicates() -> None:
    """Upserting the same chunk_id updates rather than duplicates."""
    vs = ChromaVectorStore(collection_name="test_upsert")

    chunks = [{"chunk_id": "u1", "content": "original"}]
    vs.add_chunks(chunks, [[1.0, 0.0]], {})

    chunks_updated = [{"chunk_id": "u1", "content": "updated"}]
    vs.add_chunks(chunks_updated, [[1.0, 0.0]], {})

    results = vs.query([1.0, 0.0], top_k=10, options={})
    assert len(results) == 1
    assert results[0]["content"] == "updated"


def test_build_vector_store_qdrant_in_memory() -> None:
    """Build Qdrant vector store in in-memory mode."""
    vs = build_vector_store(
        ProviderConfig(
            provider="qdrant",
            options={"collection_name": "test_qdrant_factory", "path": ":memory:"},
        ),
        settings=Settings(),
    )
    assert isinstance(vs, QdrantVectorStore)


def test_build_vector_store_qdrant_honors_config_url() -> None:
    """Caller-supplied URL must win over settings — otherwise Xrag(qdrant_url=...)
    silently falls back to whatever's in env (regression: factory used to read
    only settings.qdrant_url and ignore the per-call config)."""
    from unittest.mock import patch

    captured: dict = {}

    def _fake_init(self, **kwargs):
        captured.update(kwargs)
        # Don't actually construct a client.
        self._client = None
        self._collection_name = kwargs.get("collection_name", "default")

    with patch.object(QdrantVectorStore, "__init__", _fake_init):
        build_vector_store(
            ProviderConfig(
                provider="qdrant",
                options={
                    "collection_name": "c",
                    "url": "http://caller-supplied:6333",
                },
            ),
            settings=Settings(qdrant_url="http://settings-default:6333"),
        )
    assert captured["url"] == "http://caller-supplied:6333"


def test_build_vector_store_qdrant_path_takes_precedence() -> None:
    """When config supplies path, the resulting store must use the local-file
    backend (path-mode wins over any env-supplied URL)."""
    vs = build_vector_store(
        ProviderConfig(
            provider="qdrant",
            options={"collection_name": "test_path_wins", "path": ":memory:"},
        ),
        settings=Settings(),
    )
    assert isinstance(vs, QdrantVectorStore)


def test_qdrant_add_and_query() -> None:
    """Store chunks and retrieve by vector similarity from Qdrant."""
    vs = QdrantVectorStore(collection_name="test_qdrant_add_query", path=":memory:")

    chunks = [
        {"chunk_id": "c1", "content": "Revenue was $10M", "doc_id": "doc1", "chunk_type": "text"},
        {"chunk_id": "c2", "content": "Expenses were $5M", "doc_id": "doc1", "chunk_type": "text"},
        {"chunk_id": "c3", "content": "Net income $5M", "doc_id": "doc1", "chunk_type": "text"},
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.0],
    ]

    stored = vs.add_chunks(chunks, embeddings, {})
    assert stored == 3

    results = vs.query([1.0, 0.0, 0.0], top_k=2, options={})
    assert len(results) == 2
    assert results[0]["chunk_id"] == "c1"
    assert "score" in results[0]
    assert results[0]["score"] >= results[1]["score"]


def test_qdrant_stores_metadata() -> None:
    """Chunk metadata is preserved through Qdrant store and query."""
    vs = QdrantVectorStore(collection_name="test_qdrant_metadata", path=":memory:")

    chunks = [
        {
            "chunk_id": "m1",
            "content": "Test content",
            "doc_id": "doc1",
            "chunk_type": "table",
            "chunk_strategy": "section_table",
            "page_number": 5,
            "heading_path": ["Section A", "Subsection B"],
            "content_with_weight": "Section A\n\nTable context",
            "important_kwd": ["cash", "assets"],
            "important_tks": "cash assets",
            "question_kwd": ["What was cash?"],
            "question_tks": "what was cash",
        },
    ]
    embeddings = [[1.0, 0.0]]

    vs.add_chunks(chunks, embeddings, {})
    results = vs.query([1.0, 0.0], top_k=1, options={})

    assert len(results) == 1
    assert results[0]["doc_id"] == "doc1"
    assert results[0]["chunk_type"] == "table"
    assert results[0]["chunk_strategy"] == "section_table"
    assert results[0]["page_number"] == 5
    assert results[0]["heading_path"] == ["Section A", "Subsection B"]
    assert results[0]["content_with_weight"] == "Section A\n\nTable context"
    assert results[0]["important_kwd"] == ["cash", "assets"]
    assert results[0]["important_tks"] == "cash assets"
    assert results[0]["question_kwd"] == ["What was cash?"]
    assert results[0]["question_tks"] == "what was cash"


def test_qdrant_upsert_deduplicates() -> None:
    """Upserting the same chunk_id in Qdrant updates rather than duplicates."""
    vs = QdrantVectorStore(collection_name="test_qdrant_upsert", path=":memory:")

    chunks = [{"chunk_id": "u1", "content": "original"}]
    vs.add_chunks(chunks, [[1.0, 0.0]], {})

    chunks_updated = [{"chunk_id": "u1", "content": "updated"}]
    vs.add_chunks(chunks_updated, [[1.0, 0.0]], {})

    results = vs.query([1.0, 0.0], top_k=10, options={})
    assert len(results) == 1
    assert results[0]["content"] == "updated"


def test_qdrant_get_all() -> None:
    """Qdrant get_all returns all stored chunks without embeddings."""
    vs = QdrantVectorStore(collection_name="test_qdrant_get_all", path=":memory:")

    chunks = [
        {"chunk_id": "g1", "content": "one", "doc_id": "d"},
        {"chunk_id": "g2", "content": "two", "doc_id": "d"},
    ]
    vs.add_chunks(chunks, [[1.0, 0.0], [0.0, 1.0]], {})

    stored = vs.get_all()
    assert {c["chunk_id"] for c in stored} == {"g1", "g2"}
    assert all("content" in c for c in stored)


def test_qdrant_rejects_unknown_distance() -> None:
    """Unknown distance metric raises a clear error."""
    with pytest.raises(ValueError, match="unsupported qdrant distance metric"):
        QdrantVectorStore(
            collection_name="test_qdrant_bad_dist",
            path=":memory:",
            distance="manhalanobis",
        )


def test_chroma_delete_collection_returns_true_when_present() -> None:
    """Chroma delete_collection drops contents and reports True."""
    vs = ChromaVectorStore(collection_name="test_chroma_delete")
    vs.add_chunks(
        [{"chunk_id": "x", "content": "hello"}],
        [[1.0, 0.0]],
        {},
    )
    assert vs.delete_collection() is True
    # Re-add must succeed against the freshly recreated empty collection.
    vs.add_chunks(
        [{"chunk_id": "y", "content": "world"}],
        [[1.0, 0.0]],
        {},
    )
    results = vs.query([1.0, 0.0], top_k=10, options={})
    assert {r["chunk_id"] for r in results} == {"y"}


def test_chroma_delete_collection_returns_false_when_absent() -> None:
    """Chroma delete_collection on a never-stored collection reports False."""
    vs = ChromaVectorStore(collection_name="test_chroma_delete_missing")
    # Construction is lazy — the collection has not been materialized yet.
    assert vs.delete_collection() is False


def test_qdrant_delete_collection_returns_true_when_present() -> None:
    """Qdrant delete_collection drops the collection and reports True."""
    vs = QdrantVectorStore(collection_name="test_qdrant_delete", path=":memory:")
    vs.add_chunks(
        [{"chunk_id": "x", "content": "hello"}],
        [[1.0, 0.0]],
        {},
    )
    assert vs.delete_collection() is True
    # Lazy recreation on the next add must work.
    vs.add_chunks(
        [{"chunk_id": "y", "content": "world"}],
        [[1.0, 0.0]],
        {},
    )
    results = vs.query([1.0, 0.0], top_k=10, options={})
    assert {r["chunk_id"] for r in results} == {"y"}


def test_qdrant_delete_collection_returns_false_when_absent() -> None:
    """Qdrant delete_collection on an unused collection reports False."""
    vs = QdrantVectorStore(collection_name="test_qdrant_delete_missing", path=":memory:")
    assert vs.delete_collection() is False
