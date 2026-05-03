"""Verify the v0.2 :class:`Xrag` client caches provider instances
(embedding, reranker, generator, tracer, vector_store) so warm calls
don't pay HTTP-client construction cost.

These tests don't issue real OpenAI/Qdrant/Cohere requests — they
exercise the lazy getters and assert object-identity on repeated
access. The pricey cost is the client-construction call inside the
factory; identity-equal across calls means the factory ran once.
"""

from __future__ import annotations

from unittest.mock import patch

from xrag import Xrag


def _client(**overrides):
    defaults = {
        "qdrant_url": "http://localhost:6333",
        "embedding": "openai:text-embedding-3-small",
        "generation": None,
        "reranker": None,
        "tracing": None,
    }
    defaults.update(overrides)
    return Xrag(**defaults)


def test_caches_start_empty() -> None:
    c = _client()
    assert c._embedding is None
    assert c._reranker is None
    assert c._generator is None
    assert c._tracer is None
    assert c._vector_stores == {}
    assert c._retrievers == {}


def test_retriever_cached_per_collection_and_provider() -> None:
    """Two distinct (collection, hybrid|simple) keys → two builds; same
    key → exactly one. This is the BM25-index-rebuild fix.
    """
    c = _client()
    built: list[tuple[str, str]] = []

    def fake_build_retriever(cfg, _embedding, vector_store):
        # vector_store is a fake too — provided by the patched _get_vector_store.
        built.append((vector_store.collection_name, cfg.provider))
        return ("retriever", vector_store.collection_name, cfg.provider)

    class _FakeVS:
        def __init__(self, collection_name):
            self.collection_name = collection_name

    def fake_get_vs(collection):
        return _FakeVS(collection)

    def fake_build_embedding(_cfg, *, settings):
        return ("embedding-singleton",)

    with (
        patch("xrag.core.embedding.factory.build_embedding", side_effect=fake_build_embedding),
        patch.object(c, "_get_vector_store", side_effect=fake_get_vs),
        patch("xrag.core.retrieval.factory.build_retriever", side_effect=fake_build_retriever),
    ):
        h1 = c._get_retriever("alpha", hybrid=True)
        h2 = c._get_retriever("alpha", hybrid=True)
        s1 = c._get_retriever("alpha", hybrid=False)
        s2 = c._get_retriever("alpha", hybrid=False)
        h_beta = c._get_retriever("beta", hybrid=True)

    # Same (collection, provider) → identical instance
    assert h1 is h2
    assert s1 is s2
    # Different provider for the same collection → distinct instance
    assert h1 is not s1
    # Different collection → distinct instance
    assert h1 is not h_beta
    # Exactly three builds (alpha-hybrid, alpha-simple, beta-hybrid)
    assert built == [("alpha", "hybrid"), ("alpha", "simple"), ("beta", "hybrid")]


def test_embedding_built_once_and_reused() -> None:
    """First _get_embedding builds; subsequent calls return the same object."""
    c = _client()
    sentinel = object()
    with patch("xrag.core.embedding.factory.build_embedding", return_value=sentinel) as m:
        first = c._get_embedding()
        second = c._get_embedding()
        third = c._get_embedding()
    assert first is second is third is sentinel
    assert m.call_count == 1


def test_vector_store_cached_per_collection() -> None:
    """Two distinct collections build twice; same collection builds once.

    All vector stores in one Xrag share a single QdrantClient — verified
    by ``test_qdrant_client_shared_across_collections`` below.
    """
    c = _client()

    # Patch the shared-client getter to return a sentinel so we don't
    # actually hit Qdrant during construction.
    fake_client = object()
    with patch.object(c, "_get_qdrant_client", return_value=fake_client):
        a1 = c._get_vector_store("alpha")
        a2 = c._get_vector_store("alpha")
        b1 = c._get_vector_store("beta")
        b2 = c._get_vector_store("beta")
    assert a1 is a2  # same collection → same store
    assert b1 is b2
    assert a1 is not b1  # different collections → different stores
    # All stores wrap the same shared client.
    assert a1._client is b1._client is fake_client


def test_qdrant_client_shared_across_collections() -> None:
    """Multiple collections in one Xrag share one QdrantClient — fixes
    local-mode multi-collection failure and reduces cloud connection
    sprawl."""
    c = _client()
    with patch.object(c, "_get_qdrant_client", wraps=c._get_qdrant_client) as get_client:
        # In a fully-mocked test we'd avoid hitting QdrantClient(); here
        # we patch QdrantClient to a sentinel before any call.
        with patch("qdrant_client.QdrantClient") as fake_ctor:
            fake_ctor.return_value = object()
            c._get_vector_store("alpha")
            c._get_vector_store("beta")
            c._get_vector_store("gamma")
    # _get_qdrant_client may be called per collection, but only one
    # underlying QdrantClient is constructed.
    assert fake_ctor.call_count == 1
    # The cache holds exactly one client.
    assert len(c._qdrant_clients) == 1
    # And it's been invoked at least three times (once per collection).
    assert get_client.call_count == 3


def test_qdrant_client_separate_per_xrag_instance() -> None:
    """Per-Xrag scope: two clients with the same config get DIFFERENT
    QdrantClients — test isolation, lifecycle isolation, no global state."""
    a = _client()
    b = _client()
    with patch("qdrant_client.QdrantClient") as fake_ctor:
        fake_ctor.side_effect = [object(), object()]  # two distinct sentinels
        client_a = a._get_qdrant_client()
        client_b = b._get_qdrant_client()
    assert client_a is not client_b
    assert fake_ctor.call_count == 2


def test_reranker_returns_none_when_unconfigured() -> None:
    c = _client(reranker=None)
    assert c._get_reranker() is None
    # Calling again must not lazily build anything either.
    assert c._get_reranker() is None
    assert c._reranker is None


def test_reranker_built_once_when_configured() -> None:
    c = _client(reranker="cohere:rerank-v3.5")
    sentinel = object()
    with patch("xrag.core.reranker.factory.build_reranker", return_value=sentinel) as m:
        first = c._get_reranker()
        second = c._get_reranker()
    assert first is second is sentinel
    assert m.call_count == 1


def test_tracer_built_once_with_setup() -> None:
    """_get_tracer must call setup() exactly once."""
    c = _client()

    class FakeTracer:
        def __init__(self) -> None:
            self.setup_calls = 0

        def setup(self) -> None:
            self.setup_calls += 1

        def get_callbacks(self) -> list:
            return []

        def shutdown(self) -> None:  # not called by the cache, but exists
            pass

    fake = FakeTracer()
    with patch("xrag.core.tracing.factory.build_tracer", return_value=fake) as m:
        first = c._get_tracer()
        second = c._get_tracer()
        third = c._get_tracer()
    assert first is second is third is fake
    assert m.call_count == 1
    assert fake.setup_calls == 1


def test_generator_requires_generation_config() -> None:
    """Asking for a generator without `generation=` must raise — the
    rag resource catches XragGenerationNotConfigured at the public
    surface; this getter is the lower-level enforcer."""
    c = _client(generation=None)
    try:
        c._get_generator()
    except Exception as e:
        assert "generation" in str(e).lower()
        return
    raise AssertionError("expected XragValidationError")


def test_generator_built_once_when_configured() -> None:
    c = _client(generation="openai:gpt-4.1-nano")
    sentinel = object()

    class FakeTracer:
        def setup(self) -> None:
            pass

        def get_callbacks(self) -> list:
            return []

    with (
        patch("xrag.core.generation.factory.build_generator", return_value=sentinel) as m,
        patch("xrag.core.tracing.factory.build_tracer", return_value=FakeTracer()),
    ):
        first = c._get_generator()
        second = c._get_generator()
    assert first is second is sentinel
    assert m.call_count == 1
