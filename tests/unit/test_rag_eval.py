"""Verify ``run_rag_eval`` and the underlying ``_run_eval_question``
helper that consolidate the retrieve+generate inner loop shared by
``run_rag`` and the eval pipeline.

The error-isolation contract (failed records carry ``error.type`` and
``error.message`` while the rest of the run continues) was first
shipped in LIB P0 #1 inside ``tools/pipelines/eval_run.py``; LIB-05
moves it into ``xrag/pipelines/rag.py`` so the SDK and CLI can rely on
the same contract.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from xrag.config.models import ProviderConfig, RetrievalConfig
from xrag.core.embedding.base import BaseEmbedding
from xrag.core.generation.base import BaseGenerator
from xrag.core.retrieval.base import BaseRetriever
from xrag.core.tracing.base import BaseTracer
from xrag.core.vector_store.base import BaseVectorStore
from xrag.pipelines.rag import RagStack, run_rag_eval


class _Question:
    """Minimal duck-typed eval question matching the EvalQuestionLike
    protocol — avoids coupling xrag/pipelines/rag.py to
    tools/eval_dataset/."""

    def __init__(
        self,
        question_id: str,
        question: str,
        doc_id: str | None = None,
        evidence_chunk_ids: list[str] | None = None,
        answer_type: str | None = None,
    ) -> None:
        self.question_id = question_id
        self.question = question
        self.doc_id = doc_id
        self.evidence_chunk_ids = evidence_chunk_ids or []
        self.answer_type = answer_type


def _build_stack(generator_side_effect: Any | None = None) -> RagStack:
    """Build a RagStack with all-mock providers. ``generator_side_effect``
    overrides the generator's ``generate`` behavior — useful for forcing
    a per-question failure.
    """
    embedding = MagicMock(spec=BaseEmbedding)
    vector_store = MagicMock(spec=BaseVectorStore)

    retriever = MagicMock(spec=BaseRetriever)
    retriever.retrieve.return_value = [
        {
            "chunk_id": "c1",
            "content": "Revenue $10M",
            "score": 0.9,
            "source_element_ids": ["e1"],
        }
    ]

    generator = MagicMock(spec=BaseGenerator)
    if generator_side_effect is not None:
        generator.generate.side_effect = generator_side_effect
    else:
        generator.generate.return_value = {
            "answer": "$10 million",
            "model": "gpt-4.1-nano",
            "context_chunk_ids": ["c1"],
        }

    tracer = MagicMock(spec=BaseTracer)
    tracer.get_callbacks.return_value = []

    return RagStack(
        embedding=embedding,
        vector_store=vector_store,
        retriever=retriever,
        reranker=None,
        generator=generator,
        tracer=tracer,
        retrieval_config=RetrievalConfig(provider="simple", options={"top_k": 1}),
        generation_config=ProviderConfig(provider="openai", options={"model": "gpt-4.1-nano"}),
    )


def test_run_rag_eval_returns_records_for_all_questions_when_all_succeed() -> None:
    """Happy path: each question produces a record with the canonical
    field set (query, answer, contexts, retrieved_chunk_ids, latency,
    context, plus per-question metadata)."""
    stack = _build_stack()
    questions = [
        _Question("q1", "Q1?", doc_id="d1", evidence_chunk_ids=["c1"]),
        _Question("q2", "Q2?", doc_id="d2", evidence_chunk_ids=[]),
    ]

    records = run_rag_eval(questions, stack)

    assert len(records) == 2
    for q, r in zip(questions, records, strict=True):
        assert r["query"] == q.question
        assert r["question_id"] == q.question_id
        assert r["doc_id"] == q.doc_id
        assert r["evidence_chunk_ids"] == q.evidence_chunk_ids
        assert r["answer"] == "$10 million"
        assert r["contexts"] == ["Revenue $10M"]
        assert r["retrieved_chunk_ids"] == ["c1"]
        assert "error" not in r
        # Latencies are populated
        assert "retrieval_ms" in r["latency"]
        assert "generation_ms" in r["latency"]
        assert "e2e_ms" in r["latency"]
        # Context summary matches retrieved
        assert r["context"]["chunks_retrieved"] == 1
        assert r["context"]["chars_total"] == len("Revenue $10M")


def test_run_rag_eval_isolates_failure_to_single_question() -> None:
    """The error-isolation contract from LIB P0 #1: one question raising
    inside the inner loop produces a degenerate ``error``-shaped record
    while every other question completes normally."""

    # Generator raises on q2 only.
    def _flaky_generate(query: str, retrieved: list[dict], options: dict) -> dict:
        if query == "Q2?":
            raise RuntimeError("simulated upstream timeout")
        return {
            "answer": "ok",
            "model": "gpt-4.1-nano",
            "context_chunk_ids": ["c1"],
        }

    stack = _build_stack(generator_side_effect=_flaky_generate)
    questions = [
        _Question("q1", "Q1?", doc_id="d1"),
        _Question("q2", "Q2?", doc_id="d2"),
        _Question("q3", "Q3?", doc_id="d3"),
    ]

    records = run_rag_eval(questions, stack)

    assert len(records) == 3
    assert "error" not in records[0]
    assert records[0]["answer"] == "ok"

    failed = records[1]
    assert failed["question_id"] == "q2"
    assert failed["doc_id"] == "d2"
    assert "answer" not in failed
    assert failed["error"]["type"] == "RuntimeError"
    assert failed["error"]["message"] == "simulated upstream timeout"
    # Partial latency: only e2e_ms is captured on the error path.
    assert "e2e_ms" in failed["latency"]

    assert "error" not in records[2]
    assert records[2]["answer"] == "ok"
