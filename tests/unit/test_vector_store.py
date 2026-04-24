from __future__ import annotations

import pytest

from src.config.models import ProviderConfig
from src.core.vector_store.chroma import ChromaVectorStore
from src.core.vector_store.factory import build_vector_store


def test_build_vector_store_raises_on_unsupported_provider() -> None:
    """Reject unknown vector store provider names."""
    with pytest.raises(ValueError, match="unsupported vector store provider"):
        build_vector_store(ProviderConfig(provider="unknown", options={}))


def test_build_vector_store_chroma_ephemeral() -> None:
    """Build Chroma vector store in ephemeral mode."""
    vs = build_vector_store(
        ProviderConfig(provider="chroma", options={"collection_name": "test"})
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
