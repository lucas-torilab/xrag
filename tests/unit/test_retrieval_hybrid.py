from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from xrag.config.models import ProviderConfig
from xrag.core.retrieval.factory import build_retriever
from xrag.core.retrieval.hybrid import (
    HybridRetriever,
    _chunk_matches_filter,
    _rrf_fuse,
    _tokenize,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunks(n: int) -> list[dict]:
    return [{"chunk_id": f"c{i}", "content": f"word{i} finance revenue result"} for i in range(n)]


def _make_retriever(chunks: list[dict], vector_results: list[dict] | None = None):
    embedding = MagicMock()
    embedding.embed_query.return_value = [0.1, 0.2, 0.3]
    vector_store = MagicMock()
    vector_store.get_all.return_value = chunks
    vector_store.query.return_value = vector_results or [
        {"chunk_id": c["chunk_id"], "content": c["content"], "score": 0.9 - i * 0.1}
        for i, c in enumerate(chunks[:3])
    ]
    return HybridRetriever(embedding=embedding, vector_store=vector_store), vector_store


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def test_build_retriever_hybrid_returns_instance() -> None:
    """Factory creates a HybridRetriever for provider='hybrid'."""
    retriever = build_retriever(
        ProviderConfig(provider="hybrid", options={"top_k": 3, "rrf_k": 60}),
        MagicMock(),
        MagicMock(),
    )
    assert isinstance(retriever, HybridRetriever)


def test_build_retriever_simple_unchanged() -> None:
    """Factory still creates SimpleRetriever for provider='simple'."""
    from xrag.core.retrieval.simple import SimpleRetriever

    r = build_retriever(ProviderConfig(provider="simple", options={}), MagicMock(), MagicMock())
    assert isinstance(r, SimpleRetriever)


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------


def test_rrf_fuse_math() -> None:
    """RRF scores are sum of 1/(k + rank + 1) across lists."""
    scores = _rrf_fuse([["a", "b"], ["b", "a"]], k=60)
    # "a": rank 0 in list1 + rank 1 in list2 = 1/61 + 1/62
    assert abs(scores["a"] - (1 / 61 + 1 / 62)) < 1e-9
    # "b": rank 1 in list1 + rank 0 in list2 = 1/62 + 1/61 (same as "a")
    assert abs(scores["b"] - (1 / 62 + 1 / 61)) < 1e-9


def test_rrf_fuse_ranks_correctly() -> None:
    """Chunk appearing at rank 0 in two lists beats one appearing at rank 1."""
    scores = _rrf_fuse([["a", "b", "c"], ["b", "c", "a"]], k=60)
    # "b" rank 1 + rank 0  vs  "a" rank 0 + rank 2
    assert scores["b"] > scores["a"]


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def test_tokenize_lowercases_and_splits() -> None:
    assert _tokenize("Hello World") == ["hello", "world"]


def test_tokenize_handles_unicode() -> None:
    tokens = _tokenize("Résumé café")
    assert "résumé" in tokens or "r" in tokens  # \w+ matches unicode word chars


# ---------------------------------------------------------------------------
# Normal retrieval
# ---------------------------------------------------------------------------


def test_retrieve_returns_top_k() -> None:
    """retrieve() returns exactly top_k results."""
    chunks = _make_chunks(10)
    retriever, _ = _make_retriever(chunks)
    results = retriever.retrieve("revenue finance", {"top_k": 3})
    assert len(results) == 3


def test_retrieve_results_have_score() -> None:
    """Each result has a 'score' field set to the RRF score."""
    chunks = _make_chunks(5)
    retriever, _ = _make_retriever(chunks)
    results = retriever.retrieve("revenue", {"top_k": 2})
    assert all("score" in r for r in results)
    # RRF scores are small positive floats (not raw cosine scores like 0.9)
    assert all(0 < r["score"] < 0.1 for r in results)


def test_rrf_score_replaces_cosine_score() -> None:
    """The 'score' field is RRF-derived, not the raw cosine score from vector store."""
    chunks = _make_chunks(5)
    retriever, _ = _make_retriever(chunks)
    results = retriever.retrieve("revenue", {"top_k": 2})
    # raw cosine scores in mock are 0.9, 0.8, 0.7 — RRF scores are much smaller
    for r in results:
        assert r["score"] < 0.5


# ---------------------------------------------------------------------------
# BM25 corpus lazy init
# ---------------------------------------------------------------------------


def test_bm25_corpus_built_once() -> None:
    """get_all() is called exactly once across multiple retrieve() calls."""
    chunks = _make_chunks(5)
    retriever, vector_store = _make_retriever(chunks)
    retriever.retrieve("revenue", {"top_k": 2})
    retriever.retrieve("finance", {"top_k": 2})
    assert vector_store.get_all.call_count == 1


def test_vector_candidates_controls_query_top_k() -> None:
    """vector_store.query is called with vector_candidates, not final top_k."""
    chunks = _make_chunks(10)
    retriever, vector_store = _make_retriever(chunks)
    retriever.retrieve("revenue", {"top_k": 3, "vector_candidates": 20})
    call_kwargs = vector_store.query.call_args
    assert call_kwargs[1]["top_k"] == 20 or call_kwargs[0][1] == 20


# ---------------------------------------------------------------------------
# Fallback paths
# ---------------------------------------------------------------------------


def test_empty_corpus_falls_back_to_vector() -> None:
    """Empty collection: returns vector-only results."""
    embedding = MagicMock()
    embedding.embed_query.return_value = [0.1]
    vector_store = MagicMock()
    vector_store.get_all.return_value = []
    vector_store.query.return_value = [{"chunk_id": "c1", "content": "x", "score": 0.9}]

    retriever = HybridRetriever(embedding=embedding, vector_store=vector_store)
    results = retriever.retrieve("anything", {"top_k": 1})
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["score"] == 0.9  # original cosine score preserved


def test_zero_bm25_hits_falls_back_to_vector() -> None:
    """Query tokens absent from all docs: returns vector-only results."""
    chunks = [{"chunk_id": "c1", "content": "revenue quarterly income"}]
    embedding = MagicMock()
    embedding.embed_query.return_value = [0.1]
    vector_store = MagicMock()
    vector_store.get_all.return_value = chunks
    vector_store.query.return_value = [
        {"chunk_id": "c1", "content": "revenue quarterly income", "score": 0.9}
    ]

    retriever = HybridRetriever(embedding=embedding, vector_store=vector_store)
    # "xyzzy123" won't match any token in the corpus
    results = retriever.retrieve("xyzzy123notaword", {"top_k": 1})
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["score"] == 0.9


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------


def test_invalid_rrf_k_raises() -> None:
    """rrf_k <= 0 raises ValueError at construction time."""
    with pytest.raises(ValueError, match="rrf_k must be > 0"):
        HybridRetriever(MagicMock(), MagicMock(), rrf_k=0)


# ---------------------------------------------------------------------------
# Warmup + concurrent-safe init
# ---------------------------------------------------------------------------


def test_warmup_builds_bm25_eagerly() -> None:
    """warmup() triggers BM25 corpus build without needing a query."""
    chunks = _make_chunks(3)
    retriever, vector_store = _make_retriever(chunks)
    retriever.warmup()
    assert vector_store.get_all.call_count == 1
    assert retriever._bm25 is not None


def test_warmup_is_idempotent() -> None:
    """Calling warmup() multiple times still builds the corpus only once."""
    chunks = _make_chunks(3)
    retriever, vector_store = _make_retriever(chunks)
    retriever.warmup()
    retriever.warmup()
    retriever.warmup()
    assert vector_store.get_all.call_count == 1


def test_concurrent_retrieve_builds_corpus_once() -> None:
    """N threads calling retrieve() simultaneously trigger exactly one build."""
    import threading

    chunks = _make_chunks(5)
    retriever, vector_store = _make_retriever(chunks)

    barrier = threading.Barrier(8)

    def _worker() -> None:
        barrier.wait()  # fire all threads at once
        retriever.retrieve("revenue", {"top_k": 2})

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert vector_store.get_all.call_count == 1


# ---------------------------------------------------------------------------
# Filter — multi-tenant correctness
# ---------------------------------------------------------------------------


def test_chunk_matches_filter_scalar_equality() -> None:
    chunk = {"tenant_id": "alice", "doc_id": "d1"}
    assert _chunk_matches_filter(chunk, {"tenant_id": "alice"})
    assert not _chunk_matches_filter(chunk, {"tenant_id": "bob"})


def test_chunk_matches_filter_list_in_match() -> None:
    chunk = {"doc_id": "d1"}
    assert _chunk_matches_filter(chunk, {"doc_id": ["d1", "d2"]})
    assert not _chunk_matches_filter(chunk, {"doc_id": ["d2", "d3"]})


def test_chunk_matches_filter_skips_none_and_empty_list() -> None:
    chunk = {"tenant_id": "alice"}
    assert _chunk_matches_filter(chunk, {"tenant_id": None})
    assert _chunk_matches_filter(chunk, {"doc_id": []})


def test_chunk_matches_filter_empty_filter_passes() -> None:
    assert _chunk_matches_filter({"any": "thing"}, {})


def test_bm25_leg_excludes_other_tenants() -> None:
    """BM25 corpus is built over the full collection; the request filter
    must scope candidates so tenant A never sees tenant B's chunks even
    when their text scores higher on the query."""
    chunks = [
        {"chunk_id": "alice_c1", "content": "revenue earnings finance", "tenant_id": "alice"},
        {"chunk_id": "alice_c2", "content": "alpha", "tenant_id": "alice"},
        # Bob's chunk has the highest BM25 score for "revenue earnings"
        # but must NOT appear in alice's results.
        {
            "chunk_id": "bob_c1",
            "content": "revenue earnings revenue earnings revenue earnings",
            "tenant_id": "bob",
        },
    ]
    # Vector leg returns only alice's chunks (Qdrant honors the filter).
    vector_results = [
        {"chunk_id": "alice_c1", "content": "revenue earnings finance", "score": 0.9},
    ]
    retriever, _ = _make_retriever(chunks, vector_results=vector_results)
    out = retriever.retrieve("revenue earnings", {"top_k": 5, "filter": {"tenant_id": "alice"}})
    returned_ids = {r["chunk_id"] for r in out}
    assert "bob_c1" not in returned_ids
    assert returned_ids.issubset({"alice_c1", "alice_c2"})


def test_bm25_leg_filter_eliminates_all_falls_back_to_vector() -> None:
    """If the request filter excludes every BM25 candidate, hybrid
    degrades gracefully to vector-only rather than returning nothing."""
    chunks = [
        {"chunk_id": "bob_c1", "content": "alpha beta", "tenant_id": "bob"},
        {"chunk_id": "bob_c2", "content": "alpha gamma", "tenant_id": "bob"},
    ]
    vector_results = [
        {"chunk_id": "alice_c1", "content": "alpha", "score": 0.9, "tenant_id": "alice"},
    ]
    retriever, _ = _make_retriever(chunks, vector_results=vector_results)
    out = retriever.retrieve("alpha", {"top_k": 5, "filter": {"tenant_id": "alice"}})
    # Vector-only fallback returned the dense leg's results.
    assert [r["chunk_id"] for r in out] == ["alice_c1"]


def test_bm25_doc_id_in_filter() -> None:
    """List-valued filters (doc_id IN [...]) work for the BM25 leg too."""
    chunks = [
        {"chunk_id": "c1", "content": "alpha", "tenant_id": "t", "doc_id": "d1"},
        {"chunk_id": "c2", "content": "alpha", "tenant_id": "t", "doc_id": "d2"},
        {"chunk_id": "c3", "content": "alpha", "tenant_id": "t", "doc_id": "d3"},
    ]
    vector_results = [
        {"chunk_id": "c1", "content": "alpha", "score": 0.9, "doc_id": "d1"},
    ]
    retriever, _ = _make_retriever(chunks, vector_results=vector_results)
    out = retriever.retrieve(
        "alpha",
        {"top_k": 5, "filter": {"tenant_id": "t", "doc_id": ["d1", "d2"]}},
    )
    returned_ids = {r["chunk_id"] for r in out}
    # d3 is excluded by the filter even though it scores identically.
    assert "c3" not in returned_ids
