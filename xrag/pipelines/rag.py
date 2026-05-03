from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from xrag.config.models import AppConfig, ProviderConfig, RetrievalConfig
from xrag.config.settings import Settings, get_settings
from xrag.core.embedding.base import BaseEmbedding
from xrag.core.embedding.factory import build_embedding
from xrag.core.generation.base import BaseGenerator
from xrag.core.generation.factory import build_generator
from xrag.core.reranker.base import BaseReranker
from xrag.core.reranker.factory import build_reranker
from xrag.core.retrieval.base import BaseRetriever
from xrag.core.retrieval.factory import build_retriever
from xrag.core.tracing.base import BaseTracer
from xrag.core.tracing.factory import build_tracer
from xrag.core.vector_store.base import BaseVectorStore
from xrag.core.vector_store.factory import build_vector_store
from xrag.models.result import RagQueryResult
from xrag.pipelines.helpers import count_context_chars, family_key, run_retrieval

logger = logging.getLogger(__name__)


@runtime_checkable
class EvalQuestionLike(Protocol):
    """Structural duck-type for the question objects ``run_rag_eval``
    expects. Mirrors the field set on
    ``tools.eval_dataset.base.EvalQuestion`` without importing it —
    ``xrag/pipelines`` should not depend on ``tools/``.
    """

    question_id: str
    question: str
    doc_id: str | None
    evidence_chunk_ids: list[str]
    answer_type: str | None


def _apply_pipeline_filter(retrieval_config: RetrievalConfig, config: AppConfig) -> None:
    """Merge ``tenant_id`` (always) and ``doc_ids`` (optional) into the
    retriever's ``options.filter`` dict.

    Caller-supplied filter keys win — this only fills in payload fields
    the run config asserted, so ad-hoc overrides via YAML still work.
    """
    pipeline = config.pipeline
    existing = dict(retrieval_config.options.get("filter") or {})
    existing.setdefault("tenant_id", pipeline.tenant_id)
    if pipeline.doc_ids and "doc_id" not in existing:
        existing["doc_id"] = list(pipeline.doc_ids)
    retrieval_config.options["filter"] = existing


class RagStack(BaseModel):
    """Bundle of providers + per-call configs needed to run a RAG query.

    Built once per pipeline invocation by :func:`build_rag_stack`; consumed
    by :func:`run_rag` and :func:`run_rag_batch` (and, after LIB-05, by the
    eval pipeline). Frozen so a downstream call can't accidentally swap a
    component mid-flight. ``arbitrary_types_allowed`` is required because
    the provider fields hold ABC subclasses (``BaseEmbedding`` etc.) that
    aren't Pydantic-validatable; we still get field-presence enforcement.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    embedding: BaseEmbedding
    vector_store: BaseVectorStore
    retriever: BaseRetriever
    reranker: BaseReranker | None
    generator: BaseGenerator
    tracer: BaseTracer
    retrieval_config: RetrievalConfig
    generation_config: ProviderConfig


def _require_rag_config(config: AppConfig) -> None:
    """Raise ``ValueError`` if any RAG-required section is missing.

    Mirrors the fail-fast contract previously inlined in ``run_rag`` /
    ``run_rag_batch``: every section must be set explicitly so silent
    drift against the indexed vectors / store / generator is impossible.
    """
    if config.embedding is None:
        raise ValueError(
            "config.embedding is required: must match the model used at index time. "
            "Silently defaulting would risk drifting against the indexed vectors."
        )
    if config.vector_store is None:
        raise ValueError(
            "config.vector_store is required: must match the store written at index "
            "time. Silently defaulting would risk querying a different collection "
            "than the one populated."
        )
    if config.retrieval is None:
        raise ValueError(
            "config.retrieval is required: top_k and reranker shape define the "
            "input the generator sees. Silently defaulting would mask config drift "
            "across runs."
        )
    if config.generation is None:
        raise ValueError(
            "config.generation is required: provider+model decide answer quality "
            "and cost. Silently defaulting would mask config drift across runs."
        )


def build_rag_stack(config: AppConfig, *, settings: Settings) -> RagStack:
    """Construct the full provider stack for a RAG run.

    The build order matters: tracer goes first so its callbacks are
    available to the generator, embedding feeds the retriever, and the
    pipeline filter (tenant_id / doc_ids) is merged into the retrieval
    config before the retriever is built so it sees the same options
    payload that the caller will pass to it.

    Args:
        config: Application config with embedding, vector_store,
            retrieval, and generation sections populated.
        settings: Resolved settings supplied by the caller. Mandatory —
            this builder sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.

    Returns:
        A frozen :class:`RagStack` ready for ``run_rag`` /
        ``run_rag_batch`` consumption.

    Raises:
        ValueError: A required section is missing on ``config``.
    """
    _require_rag_config(config)
    embedding_config = config.embedding
    vs_config = config.vector_store
    retrieval_config = config.retrieval
    generation_config = config.generation
    assert embedding_config is not None
    assert vs_config is not None
    assert retrieval_config is not None
    assert generation_config is not None

    _apply_pipeline_filter(retrieval_config, config)

    tracer = build_tracer(config.tracing, settings=settings)
    tracer.setup()

    embedding = build_embedding(embedding_config, settings=settings)
    vector_store = build_vector_store(vs_config, settings=settings)
    retriever = build_retriever(retrieval_config, embedding, vector_store)
    rr_cfg = retrieval_config.effective_reranker
    reranker = build_reranker(rr_cfg, settings=settings) if rr_cfg else None
    generator = build_generator(
        generation_config, settings=settings, callbacks=tracer.get_callbacks()
    )

    return RagStack(
        embedding=embedding,
        vector_store=vector_store,
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        tracer=tracer,
        retrieval_config=retrieval_config,
        generation_config=generation_config,
    )


def run_rag(
    query: str,
    config: AppConfig,
    *,
    settings: Settings | None = None,
) -> RagQueryResult:
    """Run a single RAG query: retrieve context and generate an answer.

    Args:
        query: The user question.
        config: Application config with embedding, vector_store, retrieval,
            and generation sections populated.
        settings: Optional settings override. ``None`` falls back to
            ``get_settings()`` — boundary fallback for casual / CLI use.

    Returns:
        Structured RAG query result.
    """
    resolved_settings = settings or get_settings()
    stack = build_rag_stack(config, settings=resolved_settings)

    retrieved = run_retrieval(stack.retriever, stack.reranker, query, stack.retrieval_config)
    logger.info("Retrieved %d chunks for query", len(retrieved))

    result = stack.generator.generate(query, retrieved, stack.generation_config.options)
    stack.tracer.shutdown()

    return RagQueryResult(
        query=query,
        answer=result["answer"],
        model=result["model"],
        retrieved_chunks=len(retrieved),
        context_chunk_ids=result.get("context_chunk_ids", []),
    )


def run_rag_batch(
    input_path: Path,
    output_path: Path,
    config: AppConfig,
    *,
    settings: Settings | None = None,
) -> list[RagQueryResult]:
    """Run RAG queries in batch from a JSONL file.

    Args:
        input_path: Path to a JSONL file with ``question`` fields.
        output_path: Path to write results JSONL.
        config: Application config.
        settings: Optional settings override. ``None`` falls back to
            ``get_settings()`` — boundary fallback for casual / CLI use.

    Returns:
        List of RAG query results.
    """
    resolved_settings = settings or get_settings()
    stack = build_rag_stack(config, settings=resolved_settings)

    results: list[RagQueryResult] = []
    rows: list[dict[str, Any]] = []
    with input_path.open() as fh:
        for line in fh:
            rows.append(json.loads(line))

    with output_path.open("w") as out:
        for row in rows:
            query = row.get("question", row.get("query", ""))
            retrieved = run_retrieval(
                stack.retriever, stack.reranker, query, stack.retrieval_config
            )
            gen_result = stack.generator.generate(query, retrieved, stack.generation_config.options)
            result = RagQueryResult(
                query=query,
                answer=gen_result["answer"],
                model=gen_result["model"],
                retrieved_chunks=len(retrieved),
                context_chunk_ids=gen_result.get("context_chunk_ids", []),
            )
            results.append(result)
            out.write(json.dumps(result.model_dump(mode="json")) + "\n")

    stack.tracer.shutdown()
    logger.info("Processed %d queries, results written to %s", len(results), output_path)
    return results


def _run_eval_question(question: EvalQuestionLike, stack: RagStack) -> dict[str, Any]:
    """Run retrieve+generate for one eval question with error isolation.

    On success, returns a dict carrying the canonical retrieve+generate
    record shape (query, answer, contexts, retrieved_chunk_ids,
    retrieved_family_ids, retrieved_source_element_ids, latency, context)
    plus the question's own metadata (question_id, doc_id,
    evidence_chunk_ids, answer_type).

    On any exception inside the inner loop, returns a degenerate record
    with ``error.type`` and ``error.message``, plus a partial latency
    block carrying only ``e2e_ms``. The exception is logged at WARNING
    with full traceback. Caller-specific eval enrichment (ground_truth,
    deterministic metrics) is the responsibility of the caller.
    """
    t_e2e = time.time()
    base = {
        "query": question.question,
        "question_id": question.question_id,
        "doc_id": question.doc_id,
        "evidence_chunk_ids": list(question.evidence_chunk_ids),
        "answer_type": question.answer_type,
    }
    try:
        t0 = time.time()
        retrieved = run_retrieval(
            stack.retriever, stack.reranker, question.question, stack.retrieval_config
        )
        t_retrieval = time.time() - t0

        t0 = time.time()
        gen_result = stack.generator.generate(
            question.question, retrieved, stack.generation_config.options
        )
        t_generation = time.time() - t0

        t_e2e_total = time.time() - t_e2e

        contexts = [chunk.get("content", "") for chunk in retrieved]
        retrieved_ids = gen_result.get("context_chunk_ids", [])
        retrieved_family_ids = [family_key(chunk) for chunk in retrieved]
        # Per-position list of source-element-ID lists. Enables
        # chunker-agnostic retrieval metrics — ``section_table``,
        # ``section_token``, and ``title_hierarchy`` produce different
        # chunk_ids for the same source content, so chunk-id-keyed
        # hit/recall is unfair across chunkers. Element IDs come from
        # the parser and are stable across chunkers.
        retrieved_source_element_ids = [
            list(chunk.get("source_element_ids") or []) for chunk in retrieved
        ]

        ctx_chars_total, ctx_chars_mean = count_context_chars(retrieved)

        return {
            **base,
            "answer": gen_result["answer"],
            "contexts": contexts,
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved_family_ids": retrieved_family_ids,
            "retrieved_source_element_ids": retrieved_source_element_ids,
            "latency": {
                "retrieval_ms": round(t_retrieval * 1000, 1),
                "generation_ms": round(t_generation * 1000, 1),
                "e2e_ms": round(t_e2e_total * 1000, 1),
            },
            "context": {
                "chars_total": ctx_chars_total,
                "chars_mean": ctx_chars_mean,
                "chunks_retrieved": len(retrieved),
            },
        }
    except Exception as exc:
        logger.warning(
            "eval question failed: id=%s doc=%s type=%s msg=%s",
            question.question_id,
            question.doc_id,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        return {
            **base,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "latency": {"e2e_ms": round((time.time() - t_e2e) * 1000, 1)},
        }


def run_rag_eval(
    questions: Iterable[EvalQuestionLike],
    stack: RagStack,
) -> list[dict[str, Any]]:
    """Run a list of eval questions with shared error isolation and timing.

    Each question runs through :func:`_run_eval_question`; one question
    raising does not poison the rest of the run — it returns a degenerate
    record while every other question completes normally.

    Args:
        questions: Iterable of question-shaped objects matching
            :class:`EvalQuestionLike`.
        stack: Pre-built :class:`RagStack` (caller is responsible for
            calling :func:`build_rag_stack` once and reusing the same
            stack across the whole batch).

    Returns:
        One record per question, in input order. Records carry the
        retrieve+generate output and per-question metadata; eval-specific
        enrichment (ground_truth, deterministic metrics, RAGAS scores)
        is the caller's responsibility.
    """
    return [_run_eval_question(q, stack) for q in questions]
