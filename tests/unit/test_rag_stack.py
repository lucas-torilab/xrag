"""Verify the ``RagStack`` parameter object + ``build_rag_stack`` builder
that consolidates the per-call provider construction shared by
``run_rag`` and ``run_rag_batch`` (and, after LIB-05, the eval pipeline).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from xrag.config.models import (
    AppConfig,
    PipelineConfig,
    ProviderConfig,
    RetrievalConfig,
    SourceConfig,
)
from xrag.config.settings import Settings
from xrag.core.embedding.base import BaseEmbedding
from xrag.core.generation.base import BaseGenerator
from xrag.core.retrieval.base import BaseRetriever
from xrag.core.tracing.base import BaseTracer
from xrag.core.vector_store.base import BaseVectorStore
from xrag.pipelines.rag import RagStack, build_rag_stack


def _config(
    *,
    tenant_id: str = "test-tenant",
    doc_ids: tuple[str, ...] = (),
    retrieval_options: dict | None = None,
) -> AppConfig:
    return AppConfig(
        pipeline=PipelineConfig(name="test", tenant_id=tenant_id, doc_ids=list(doc_ids)),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={"model": "text-embedding-3-small"}),
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=RetrievalConfig(provider="simple", options=retrieval_options or {"top_k": 3}),
        generation=ProviderConfig(provider="openai", options={"model": "gpt-4.1-nano"}),
    )


@patch("xrag.pipelines.rag.build_tracer")
@patch("xrag.pipelines.rag.build_generator")
@patch("xrag.pipelines.rag.build_reranker")
@patch("xrag.pipelines.rag.build_retriever")
@patch("xrag.pipelines.rag.build_vector_store")
@patch("xrag.pipelines.rag.build_embedding")
def test_build_rag_stack_returns_typed_bundle(
    mock_emb: MagicMock,
    mock_vs: MagicMock,
    mock_ret: MagicMock,
    mock_rr: MagicMock,
    mock_gen: MagicMock,
    mock_tr: MagicMock,
) -> None:
    """build_rag_stack assembles all six providers and exposes them as
    named fields on a ``RagStack`` bundle. ``reranker`` is ``None`` when
    the retrieval config has no effective reranker.
    """
    mock_emb.return_value = MagicMock(spec=BaseEmbedding, name="embedding")
    mock_vs.return_value = MagicMock(spec=BaseVectorStore, name="vector_store")
    mock_ret.return_value = MagicMock(spec=BaseRetriever, name="retriever")
    mock_gen.return_value = MagicMock(spec=BaseGenerator, name="generator")
    mock_tracer = MagicMock(spec=BaseTracer, name="tracer")
    mock_tracer.get_callbacks.return_value = []
    mock_tr.return_value = mock_tracer

    stack = build_rag_stack(_config(), settings=Settings())

    assert isinstance(stack, RagStack)
    assert stack.embedding is mock_emb.return_value
    assert stack.vector_store is mock_vs.return_value
    assert stack.retriever is mock_ret.return_value
    assert stack.generator is mock_gen.return_value
    assert stack.tracer is mock_tracer
    # No reranker configured on a bare RetrievalConfig — `effective_reranker`
    # returns None, so build_reranker is never called.
    assert stack.reranker is None
    mock_rr.assert_not_called()
    # Tracer setup was called as part of construction (callers don't have
    # to remember to call it before generate()).
    mock_tracer.setup.assert_called_once()


@patch("xrag.pipelines.rag.build_tracer")
@patch("xrag.pipelines.rag.build_generator")
@patch("xrag.pipelines.rag.build_retriever")
@patch("xrag.pipelines.rag.build_vector_store")
@patch("xrag.pipelines.rag.build_embedding")
def test_build_rag_stack_applies_pipeline_filter(
    mock_emb: MagicMock,
    mock_vs: MagicMock,
    mock_ret: MagicMock,
    mock_gen: MagicMock,
    mock_tr: MagicMock,
) -> None:
    """build_rag_stack merges pipeline.tenant_id (always) and
    pipeline.doc_ids (when set) into retrieval.options.filter so the
    underlying retriever sees the right scope without each caller having
    to remember to apply it.
    """
    mock_emb.return_value = MagicMock(spec=BaseEmbedding)
    mock_vs.return_value = MagicMock(spec=BaseVectorStore)
    mock_ret.return_value = MagicMock(spec=BaseRetriever)
    mock_gen.return_value = MagicMock(spec=BaseGenerator)
    mock_tracer = MagicMock(spec=BaseTracer)
    mock_tracer.get_callbacks.return_value = []
    mock_tr.return_value = mock_tracer

    stack = build_rag_stack(
        _config(tenant_id="acme", doc_ids=("doc-1", "doc-2")), settings=Settings()
    )

    filter_dict = stack.retrieval_config.options.get("filter")
    assert filter_dict == {"tenant_id": "acme", "doc_id": ["doc-1", "doc-2"]}
