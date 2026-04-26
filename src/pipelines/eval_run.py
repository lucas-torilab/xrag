from __future__ import annotations

import json
import logging
import os
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from langsmith import traceable

from src.config.models import AppConfig, ProviderConfig, RetrievalConfig
from src.core.embedding.factory import build_embedding
from src.core.eval_dataset.base import EvalQuestion
from src.core.eval_dataset.factory import build_eval_dataset
from src.core.evaluation.factory import build_evaluator
from src.core.generation.factory import build_generator
from src.core.reranker.factory import build_reranker
from src.core.retrieval.factory import build_retriever
from src.core.tracing.factory import build_tracer
from src.core.vector_store.factory import build_vector_store
from src.models.result import EvalRunResult
from src.pipelines.helpers import count_context_chars, run_retrieval
from src.pipelines.rag_query import _apply_pipeline_filter

logger = logging.getLogger(__name__)


def _log(msg: str) -> None:
    """Print progress to stderr."""
    print(msg, file=sys.stderr, flush=True)


def run_eval_pipeline(
    config: AppConfig,
    eval_dataset_config: ProviderConfig,
    output_dir: Path | None = None,
    config_name: str | None = None,
    max_workers: int = 1,
    full_eval: bool = False,
) -> EvalRunResult:
    """Run end-to-end RAG evaluation against an eval dataset.

    Args:
        config: Application config with embedding, vector_store, retrieval,
            and generation sections populated.
        eval_dataset_config: Provider config selecting the eval dataset.
        output_dir: Optional output directory for eval artifacts.
        config_name: Optional config file stem, used for auto-naming the
            experiment directory (e.g. "rag-avatar-eval" for rag-avatar-eval.yml).
        max_workers: Concurrency for retrieve+generate phase. Each question is
            independent (pure I/O) so threads scale well up to the provider's
            rate limit. Default 1 (sequential).
        full_eval: When True, run RAGAS LLM-judge metrics
            (``faithfulness``, ``answer_relevancy``, ``context_precision``)
            on top of the deterministic retrieval metrics. Off by default
            so the inner-loop run is fast and cheap; flip on for
            promotion-grade rows in BENCHMARK.md.

    Returns:
        Structured evaluation result with aggregate scores.
    """
    t_pipeline = time.time()

    dataset = build_eval_dataset(eval_dataset_config)
    questions = dataset.load(eval_dataset_config.options)
    filter_doc = eval_dataset_config.options.get("filter_doc")

    _log(f"Dataset:   {eval_dataset_config.provider}")
    _log(f"Questions: {len(questions)}")
    if filter_doc:
        _log(f"Filter:    {filter_doc}")

    embedding_config = config.embedding or ProviderConfig(
        provider="openai", options={"model": "text-embedding-3-small"}
    )
    vs_config = config.vector_store or ProviderConfig(provider="chroma", options={})
    retrieval_config = config.retrieval or RetrievalConfig(
        provider="simple", options={"top_k": 5}
    )
    generation_config = config.generation or ProviderConfig(
        provider="openai", options={"model": "gpt-4.1-nano"}
    )
    _apply_pipeline_filter(retrieval_config, config)

    # Recall@k cutoffs to compute. Default = [10] (the canonical KPI).
    # Add more (e.g. [10, 20]) via evaluation_options.recall_ks to expose
    # reranker headroom or debug specific configs.
    eval_opts_for_metrics = (config.evaluation.options if config.evaluation else {}) or {}
    recall_ks = eval_opts_for_metrics.get("recall_ks") or [10]
    if not isinstance(recall_ks, list) or not all(
        isinstance(k, int) and k > 0 for k in recall_ks
    ):
        raise ValueError(
            f"evaluation_options.recall_ks must be a list of positive ints, got {recall_ks!r}"
        )

    top_k = retrieval_config.options.get("top_k", "?")
    retrieval_line = f"Retrieval: {retrieval_config.provider} (top_k={top_k})"
    rr_effective = retrieval_config.effective_reranker
    if rr_effective is not None:
        candidates = rr_effective.options.get("candidates", 30)
        rr_top_k = rr_effective.options.get("top_k", top_k)
        retrieval_line += (
            f" → rerank: {rr_effective.provider} "
            f"(candidates={candidates}, top_k={rr_top_k})"
        )
    elif retrieval_config.reranker is not None:
        retrieval_line += f" → rerank: {retrieval_config.reranker.provider} (disabled)"
    _log(retrieval_line)
    _log(f"Generator: {generation_config.options.get('model', '?')}")

    resolved_dir = output_dir or _auto_experiment_dir(config_name)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Output:    {resolved_dir}")
    _log("")

    # Default LangSmith session to the experiment dir when config does not
    # pin one, so each eval run appears as its own group in the UI.
    if (
        config.tracing
        and config.tracing.provider == "langsmith"
        and not (config.tracing.options or {}).get("session")
    ):
        os.environ["LANGSMITH_SESSION"] = resolved_dir.name

    tracer = build_tracer(config.tracing)
    tracer.setup()
    eval_tags = [resolved_dir.name, eval_dataset_config.provider]
    if config_name:
        eval_tags.append(config_name)

    embedding = build_embedding(embedding_config)
    vector_store = build_vector_store(vs_config)
    retriever = build_retriever(retrieval_config, embedding, vector_store)
    reranker = build_reranker(rr_effective) if rr_effective else None
    generator = build_generator(generation_config, callbacks=tracer.get_callbacks())

    # Warm up retriever state that would otherwise race on first-query init
    # (e.g. BM25 corpus build in the hybrid retriever).
    if hasattr(retriever, "warmup"):
        t_warm = time.time()
        retriever.warmup()
        _log(f"Retriever warmup: {time.time()-t_warm:.1f}s")

    _log(f"=== Retrieve + Generate (workers={max_workers}) ===")
    t_phase = time.time()

    results_by_idx: dict[int, dict[str, Any]] = {}
    log_lock = threading.Lock()
    completed = [0]

    @traceable(name="rag_eval_question", run_type="chain")
    def _traced_process(question: EvalQuestion) -> dict[str, Any]:
        t_e2e = time.time()

        t0 = time.time()
        retrieved = run_retrieval(retriever, reranker, question.question, retrieval_config)
        t_retrieval = time.time() - t0

        t0 = time.time()
        gen_result = generator.generate(
            question.question, retrieved, generation_config.options
        )
        t_generation = time.time() - t0

        t_e2e_total = time.time() - t_e2e

        contexts = [chunk.get("content", "") for chunk in retrieved]
        retrieved_ids = gen_result.get("context_chunk_ids", [])
        retrieved_family_ids = [_family_key(chunk) for chunk in retrieved]
        # Per-position list of source-element-ID lists. Enables
        # chunker-agnostic retrieval metrics — `section_table`,
        # `section_token`, and `title_hierarchy` produce different
        # chunk_ids for the same source content, so chunk-id-keyed
        # hit/recall is unfair across chunkers. Element IDs come from
        # the parser and are stable across chunkers.
        retrieved_source_element_ids = [
            list(chunk.get("source_element_ids") or []) for chunk in retrieved
        ]

        ctx_chars_total, ctx_chars_mean = count_context_chars(retrieved)

        record: dict[str, Any] = {
            "query": question.question,
            "answer": gen_result["answer"],
            "contexts": contexts,
            "ground_truth": question.ground_truth,
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved_family_ids": retrieved_family_ids,
            "question_id": question.question_id,
            "doc_id": question.doc_id,
            "evidence_chunk_ids": question.evidence_chunk_ids,
            "answer_type": question.answer_type,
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
        record["deterministic"] = _compute_deterministic_metrics(
            question,
            gen_result["answer"],
            retrieved_ids,
            retrieved_family_ids,
            retrieved_source_element_ids,
            recall_ks=recall_ks,
        )
        return record

    def _process(idx: int, q: EvalQuestion) -> tuple[int, dict[str, Any]]:
        record = _traced_process(
            q,
            langsmith_extra={
                "tags": eval_tags,
                "metadata": {
                    "question_id": q.question_id,
                    "doc_id": q.doc_id,
                    "evidence_chunk_ids": q.evidence_chunk_ids,
                    "answer_type": q.answer_type,
                    "experiment_dir": resolved_dir.name,
                },
            },
        )

        ret_hit = record["deterministic"].get("retrieval_hit")
        hit_tag = "HIT " if ret_hit == 1.0 else ("MISS" if ret_hit == 0.0 else "    ")
        lat = record["latency"]
        with log_lock:
            completed[0] += 1
            _log(
                f"  [{completed[0]:3d}/{len(questions)}] {hit_tag}  "
                f"ret={lat['retrieval_ms']:6.0f}ms  "
                f"gen={lat['generation_ms']:6.0f}ms  "
                f"e2e={lat['e2e_ms']:6.0f}ms  "
                f"{q.question[:50]}"
            )

        return idx, record

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(_process, i, q) for i, q in enumerate(questions)
            ]
            for future in as_completed(futures):
                idx, record = future.result()
                results_by_idx[idx] = record
    else:
        for i, q in enumerate(questions):
            idx, record = _process(i, q)
            results_by_idx[idx] = record

    eval_records: list[dict[str, Any]] = [
        results_by_idx[i] for i in range(len(questions))
    ]
    _log(f"Retrieve+Generate phase: {time.time()-t_phase:.1f}s")

    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    config_snapshot = _build_config_snapshot(config, eval_dataset_config)

    # Save config snapshot as YAML
    config_path = resolved_dir / "config.yml"
    config_path.write_text(yaml.dump(config_snapshot, default_flow_style=False))

    # Save per-question results
    per_question_path = resolved_dir / "per_question.jsonl"
    with per_question_path.open("w") as fh:
        for rec in eval_records:
            fh.write(json.dumps(rec) + "\n")

    evaluation_config = config.evaluation or ProviderConfig(provider="ragas", options={})
    evaluation_options = evaluation_config.options

    eval_output: dict[str, Any] = {"scores": {}, "per_question": []}
    ragas_elapsed = 0.0

    if full_eval:
        _log("=== RAGAS Scoring ===")
        metric_names = evaluation_options.get("metrics") or ["faithfulness", "answer_relevancy"]
        # Expected LLM-call count so progress can be reasoned about.
        # Each metric typically issues ~1 judge call per sample; `answer_relevancy`
        # asks the LLM for N (default 3) generations per sample. `context_precision`
        # scales with retrieved contexts (top_k per sample).
        expected_calls = len(eval_records) * len(metric_names)
        _log(
            f"Evaluator: {evaluation_config.provider} "
            f"(metrics={metric_names}, "
            f"samples={len(eval_records)}, "
            f"≈{expected_calls} judge jobs, "
            f"workers={evaluation_options.get('max_workers', 32)}, "
            f"judge={evaluation_options.get('judge_model', 'gpt-4o-mini')})"
        )
        _log("  (RAGAS tqdm bar follows — one bar per metric)")
        t_ragas = time.time()
        evaluator = build_evaluator(evaluation_config)
        eval_output = evaluator.evaluate(eval_records, evaluation_options)
        ragas_elapsed = time.time() - t_ragas
        _log(
            f"RAGAS completed in {ragas_elapsed:.1f}s "
            f"({ragas_elapsed/len(eval_records):.2f}s/sample)"
        )
    else:
        _log(
            "=== RAGAS Scoring SKIPPED "
            "(deterministic-only; rerun with --full-eval to include) ==="
        )

    scores: dict[str, float] = dict(eval_output.get("scores", {}))
    scores.update(_aggregate_deterministic_metrics(eval_records))
    scores.update(_aggregate_latency_metrics(eval_records))
    scores.update(_aggregate_context_metrics(eval_records))
    if full_eval:
        scores["latency.ragas_s"] = round(ragas_elapsed, 1)
    eval_output["scores"] = scores

    # Save aggregate results
    results_path = resolved_dir / "eval_results.json"
    results_path.write_text(json.dumps(eval_output, indent=2))

    # Save summary as human-readable text
    summary_path = resolved_dir / "summary.txt"
    summary_path.write_text(_build_summary_text(
        scores=scores,
        question_count=len(questions),
        config_snapshot=config_snapshot,
        timestamp=timestamp,
        experiment_dir=str(resolved_dir),
    ))

    tracer.shutdown()

    experiment_log_path = _append_experiment(
        run_dir=resolved_dir,
        timestamp=timestamp,
        dataset_name=eval_dataset_config.provider,
        filter_doc=filter_doc,
        question_count=len(questions),
        scores=scores,
        config_snapshot=config_snapshot,
        results_path=results_path,
        per_question_path=per_question_path,
    )

    pipeline_elapsed = time.time() - t_pipeline
    scores["latency.pipeline_s"] = round(pipeline_elapsed, 1)

    # Print summary — quality scores first, then latency breakdown
    _log("")
    _log("=== Results ===")
    _log(f"Questions:        {len(questions)}")
    _log("")
    _log("Quality")
    _log("-" * 60)
    for k, v in sorted(scores.items()):
        if k.startswith(("latency.", "context.")):
            continue
        _log(f"  {k:40s} {v:>10.3f}")

    _log("")
    _log("Latency")
    _log("-" * 60)
    _log(_format_latency_block(scores, pipeline_elapsed, ragas_elapsed))
    _log("")
    _log("Context")
    _log("-" * 60)
    _log(_format_context_block(scores))
    _log("")
    _log(f"Experiment:       {resolved_dir}")
    _log("  config.yml        — full config snapshot")
    _log("  eval_results.json — aggregate scores + per-question RAGAS")
    _log("  per_question.jsonl — per-question details with latency")
    _log("  summary.txt       — human-readable summary")

    return EvalRunResult(
        dataset_name=eval_dataset_config.provider,
        filter_doc=filter_doc,
        question_count=len(questions),
        scores=scores,
        results_path=str(results_path),
        per_question_path=str(per_question_path),
        experiment_path=experiment_log_path,
        timestamp=timestamp,
        config_snapshot=config_snapshot,
    )


def _auto_experiment_dir(config_name: str | None) -> Path:
    """Generate an experiment directory name.

    Pattern: experiments/eval/{config-name}-{YYYYMMDD}-{HHMM}/
    Example: experiments/eval/rag-avatar-eval-20260424-0525/
    """
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    stem = config_name or "eval"
    return Path("experiments/eval") / f"{stem}-{stamp}"


def _build_summary_text(
    scores: dict[str, float],
    question_count: int,
    config_snapshot: dict[str, Any],
    timestamp: str,
    experiment_dir: str,
) -> str:
    """Build a human-readable summary text file."""
    pipeline_s = scores.get("latency.pipeline_s", 0.0)
    ragas_s = scores.get("latency.ragas_s", 0.0)

    lines = [
        "Eval Run Summary",
        f"{'=' * 60}",
        f"Timestamp:    {timestamp}",
        f"Questions:    {question_count}",
        f"Dataset:      {config_snapshot.get('eval_dataset', '?')}",
        f"Retrieval:    {config_snapshot.get('retrieval', '?')}",
        f"Generation:   {config_snapshot.get('generation', '?')}",
        f"Experiment:   {experiment_dir}",
        "",
        "Quality",
        f"{'-' * 60}",
    ]
    for k, v in sorted(scores.items()):
        if k.startswith(("latency.", "context.")):
            continue
        lines.append(f"  {k:40s} {v:>10.3f}")

    lines.extend([
        "",
        "Latency",
        f"{'-' * 60}",
        _format_latency_block(scores, pipeline_s, ragas_s),
        "",
        "Context",
        f"{'-' * 60}",
        _format_context_block(scores),
        "",
        "Config",
        f"{'-' * 60}",
    ])
    for k, v in sorted(config_snapshot.items()):
        if k.endswith("_options"):
            continue
        lines.append(f"  {k:25s} {v}")

    lines.append("")
    return "\n".join(lines)


def _format_latency_block(
    scores: dict[str, float],
    pipeline_elapsed: float,
    ragas_elapsed: float,
) -> str:
    """Render the latency breakdown: retrieval / generation / e2e / ragas / total.

    Per-question metrics are aggregated as mean / p50 / p95.
    Phase totals (ragas, pipeline) are wall-clock seconds.
    """
    rows = [
        f"  {'Phase':<12s} {'Mean':>9s} {'P50':>9s} {'P95':>9s}  (per-question)",
    ]
    for label, key in (
        ("Retrieval",  "latency.retrieval_ms"),
        ("Generation", "latency.generation_ms"),
        ("E2E",        "latency.e2e_ms"),
    ):
        mean = scores.get(f"{key}.mean")
        p50 = scores.get(f"{key}.p50")
        p95 = scores.get(f"{key}.p95")
        if mean is None:
            rows.append(f"  {label:<12s}      n/a")
            continue
        rows.append(
            f"  {label:<12s} {mean:>7.0f}ms {p50:>7.0f}ms {p95:>7.0f}ms"
        )
    rows.append("")
    if ragas_elapsed > 0:
        rows.append(
            f"  {'RAGAS total':<12s} {ragas_elapsed:>7.1f}s   (whole eval-score phase)"
        )
    else:
        rows.append(
            f"  {'RAGAS total':<12s}    skipped  (rerun with --full-eval to include)"
        )
    rows.append(
        f"  {'Pipeline':<12s} {pipeline_elapsed:>7.1f}s   "
        "(end-to-end: retrieve+generate+ragas+I/O)"
    )
    return "\n".join(rows)


def _format_context_block(scores: dict[str, float]) -> str:
    """Render the per-question context-size breakdown.

    Three rows: total characters across the retrieved chunks,
    mean characters per chunk, and the chunk count itself. Char totals
    are the BENCHMARK headline; mean and count exist to spot whether a
    delta is driven by larger chunks or more chunks.
    """
    rows = [
        f"  {'Signal':<14s} {'Mean':>9s} {'P50':>9s} {'P95':>9s}  (per-question)",
    ]
    for label, key, unit in (
        ("Chars total",  "context.chars_total",      "chars"),
        ("Chars/chunk",  "context.chars_mean",       "chars"),
        ("Chunks",       "context.chunks_retrieved", ""),
    ):
        mean = scores.get(f"{key}.mean")
        p50 = scores.get(f"{key}.p50")
        p95 = scores.get(f"{key}.p95")
        if mean is None:
            rows.append(f"  {label:<14s}      n/a")
            continue
        if unit:
            rows.append(
                f"  {label:<14s} {mean:>9.0f} {p50:>9.0f} {p95:>9.0f}  {unit}"
            )
        else:
            rows.append(
                f"  {label:<14s} {mean:>9.1f} {p50:>9.1f} {p95:>9.1f}"
            )
    return "\n".join(rows)


def _build_config_snapshot(
    config: AppConfig, eval_dataset_config: ProviderConfig
) -> dict[str, Any]:
    """Extract a compact config snapshot for experiment logging.

    Args:
        config: Full application config.
        eval_dataset_config: Eval dataset provider config.

    Returns:
        Dict with the key settings that affect eval results.
    """
    return {
        "pipeline": config.pipeline.name,
        "chunker": config.chunker.provider,
        "chunker_options": config.chunker.options,
        "embedding": (config.embedding.provider if config.embedding else "openai"),
        "embedding_options": (config.embedding.options if config.embedding else {}),
        "vector_store": (config.vector_store.provider if config.vector_store else "chroma"),
        "vector_store_options": (config.vector_store.options if config.vector_store else {}),
        "retrieval": (config.retrieval.provider if config.retrieval else "simple"),
        "retrieval_options": (config.retrieval.options if config.retrieval else {}),
        "reranker": (
            config.retrieval.reranker.provider
            if config.retrieval and config.retrieval.reranker
            else None
        ),
        "reranker_options": (
            config.retrieval.reranker.options
            if config.retrieval and config.retrieval.reranker
            else {}
        ),
        "generation": (config.generation.provider if config.generation else "openai"),
        "generation_options": (config.generation.options if config.generation else {}),
        "evaluation": (config.evaluation.provider if config.evaluation else "ragas"),
        "evaluation_options": (config.evaluation.options if config.evaluation else {}),
        "eval_dataset": eval_dataset_config.provider,
        "eval_dataset_options": eval_dataset_config.options,
    }


def _append_experiment(
    run_dir: Path,
    timestamp: str,
    dataset_name: str,
    filter_doc: str | None,
    question_count: int,
    scores: dict[str, float],
    config_snapshot: dict[str, Any],
    results_path: Path,
    per_question_path: Path,
) -> str:
    """Append a single experiment record to the shared experiments log.

    Args:
        run_dir: The eval output directory for this run.
        timestamp: ISO-8601 UTC timestamp string.
        dataset_name: Eval dataset name.
        filter_doc: Optional doc filter.
        question_count: Number of questions evaluated.
        scores: Aggregate scores dict.
        config_snapshot: Config snapshot dict.
        results_path: Path to eval_results.json.
        per_question_path: Path to per_question.jsonl.

    Returns:
        Path to the experiments log file as a string.
    """
    experiments_log = Path("experiments/eval") / "experiments.jsonl"
    experiments_log.parent.mkdir(parents=True, exist_ok=True)
    entry: dict[str, Any] = {
        "timestamp": timestamp,
        "dataset": dataset_name,
        "filter_doc": filter_doc,
        "question_count": question_count,
        "scores": scores,
        "config": config_snapshot,
        "artifacts": {
            "eval_results": str(results_path),
            "per_question": str(per_question_path),
        },
    }
    with experiments_log.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return str(experiments_log)


def _family_key(chunk: dict[str, Any]) -> str:
    """Group key that unifies a parent with its children for redundancy accounting.

    Children map to their parent's chunk_id; standalone/parent chunks map to
    their own chunk_id. Two retrieved chunks with the same family key are
    redundant for top-k budget purposes.
    """
    parent_id = chunk.get("parent_chunk_id")
    if parent_id:
        return str(parent_id)
    return str(chunk.get("chunk_id", ""))


def _compute_deterministic_metrics(
    question: EvalQuestion,
    generated_answer: str,
    retrieved_chunk_ids: list[str],
    retrieved_family_ids: list[str] | None = None,
    retrieved_source_element_ids: list[list[str]] | None = None,
    recall_ks: list[int] | None = None,
) -> dict[str, Any]:
    """Compute deterministic metrics when evidence is known.

    Args:
        question: The gold eval question.
        generated_answer: The RAG-generated answer.
        retrieved_chunk_ids: Chunk IDs retrieved for this question.
        retrieved_family_ids: Per-position family group keys (from
            ``_family_key``). Enables top-k redundancy accounting.
        retrieved_source_element_ids: Per-position list of source
            element IDs carried on each retrieved chunk. Enables
            chunker-agnostic ``element_*`` metrics keyed on the parser's
            element IDs (which are stable across chunkers).
        recall_ks: Cutoffs to compute ``recall_at_<k>`` for. Defaults to
            ``[10]`` — the canonical retrieval KPI. Set to ``[10, 20]``
            (or longer) via ``evaluation_options.recall_ks`` to opt into
            additional cutoffs for headroom analysis.

    Returns:
        Per-question deterministic metrics dict. Empty when no evidence is
        available (typical for FinanceBench).
    """
    metrics: dict[str, Any] = {}
    if recall_ks is None:
        recall_ks = [10]
    if question.evidence_chunk_ids:
        evidence_set = set(question.evidence_chunk_ids)
        # Canonical retrieval KPI: recall@10 (always). Additional cutoffs
        # opt-in via recall_ks. Computed over fixed prefixes so the
        # numbers stay comparable across configs with different top_k.
        # When fewer than k items are retrieved, recall@k naturally caps
        # at recall@len(retrieved).
        for k in recall_ks:
            top_k_set = set(retrieved_chunk_ids[:k])
            metrics[f"recall_at_{k}"] = len(evidence_set & top_k_set) / len(evidence_set)

        # Legacy / debugging metrics — kept in eval_results.json for
        # fail-case analysis but not surfaced in BENCHMARK.md.
        retrieved_set = set(retrieved_chunk_ids)
        hits = evidence_set & retrieved_set
        metrics["retrieval_hit"] = 1.0 if hits else 0.0
        metrics["retrieval_recall"] = len(hits) / len(evidence_set)

        first_rank: int | None = None
        for rank, chunk_id in enumerate(retrieved_chunk_ids[:10], start=1):
            if chunk_id in evidence_set:
                first_rank = rank
                break
        metrics["first_evidence_rank"] = first_rank
        metrics["mrr_at_10"] = (1.0 / first_rank) if first_rank else 0.0

    if question.evidence_element_ids and retrieved_source_element_ids is not None:
        # Element-level metrics are keyed on the parser's stable element
        # IDs, so they compare fairly across chunkers (which produce
        # different chunk_ids for the same source content).
        evidence_elem_set = set(question.evidence_element_ids)
        retrieved_elem_set: set[str] = set()
        first_elem_rank: int | None = None
        for rank, elem_ids in enumerate(retrieved_source_element_ids, start=1):
            chunk_elems = set(elem_ids)
            if first_elem_rank is None and chunk_elems & evidence_elem_set:
                first_elem_rank = rank
            retrieved_elem_set.update(chunk_elems)
        elem_hits = evidence_elem_set & retrieved_elem_set
        metrics["element_hit"] = 1.0 if elem_hits else 0.0
        metrics["element_recall"] = len(elem_hits) / len(evidence_elem_set)
        metrics["element_mrr_at_10"] = (
            1.0 / first_elem_rank if first_elem_rank else 0.0
        )

    if retrieved_family_ids:
        distinct = len({fid for fid in retrieved_family_ids if fid})
        metrics["top_k_redundancy"] = 1.0 - distinct / len(retrieved_family_ids)

    normalized_gold = _normalize_answer(question.ground_truth)
    normalized_pred = _normalize_answer(generated_answer)
    metrics["exact_match"] = 1.0 if normalized_gold and normalized_gold == normalized_pred else 0.0
    metrics["substring_match"] = (
        1.0 if normalized_gold and normalized_gold in normalized_pred else 0.0
    )

    if question.answer_type == "numeric":
        metrics["numeric_match"] = _numeric_match(question.ground_truth, generated_answer)

    return metrics


_RANK_METRICS = {"first_evidence_rank"}


def _aggregate_deterministic_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Average deterministic metrics across records.

    Most metrics are averaged. Rank metrics (``first_evidence_rank``) are
    reported as p50/p95 because the mean is misleading when tails blow up
    (rank=10 on a few questions drags the "average" up but misses the
    per-question shape).
    """
    if not records:
        return {}
    keys: set[str] = set()
    for record in records:
        keys.update(record.get("deterministic", {}).keys())

    aggregated: dict[str, float] = {}
    for key in keys:
        values = [
            float(record["deterministic"][key])
            for record in records
            if key in record.get("deterministic", {})
            and record["deterministic"][key] is not None
        ]
        if not values:
            continue
        if key in _RANK_METRICS:
            aggregated[f"deterministic.{key}.p50"] = round(statistics.median(values), 2)
            aggregated[f"deterministic.{key}.p95"] = round(_percentile(values, 95), 2)
            aggregated[f"deterministic.{key}.mean"] = round(statistics.mean(values), 2)
        else:
            aggregated[f"deterministic.{key}"] = sum(values) / len(values)
    return aggregated


def _aggregate_latency_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute latency percentiles from per-question timing data."""
    if not records:
        return {}

    latency_agg: dict[str, float] = {}
    for key in ("retrieval_ms", "generation_ms", "e2e_ms"):
        values = [
            r["latency"][key] for r in records
            if "latency" in r and key in r["latency"]
        ]
        if not values:
            continue
        prefix = f"latency.{key}"
        latency_agg[f"{prefix}.mean"] = round(statistics.mean(values), 1)
        latency_agg[f"{prefix}.p50"] = round(statistics.median(values), 1)
        latency_agg[f"{prefix}.p95"] = round(
            _percentile(values, 95), 1
        )

    return latency_agg


def _aggregate_context_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute mean / p50 / p95 over per-question context-size signals.

    ``chars_total`` is the BENCHMARK headline number — total characters
    across the retrieved chunks per question, averaged over the eval set.
    Tokenizer-free proxy for prompt size; ranks configs the same way
    token-counts would for English-prose corpora. ``chars_mean`` and
    ``chunks_retrieved`` are kept for cross-checks (``chars_total ≈
    chars_mean × chunks_retrieved`` only when chunk sizes are uniform).
    """
    if not records:
        return {}

    context_agg: dict[str, float] = {}
    for key in ("chars_total", "chars_mean", "chunks_retrieved"):
        values = [
            r["context"][key] for r in records
            if "context" in r and key in r["context"]
        ]
        if not values:
            continue
        prefix = f"context.{key}"
        context_agg[f"{prefix}.mean"] = round(statistics.mean(values), 1)
        context_agg[f"{prefix}.p50"] = round(statistics.median(values), 1)
        context_agg[f"{prefix}.p95"] = round(_percentile(values, 95), 1)

    return context_agg


def _percentile(data: list[float], pct: float) -> float:
    """Compute a percentile value from a sorted list."""
    s = sorted(data)
    k = (len(s) - 1) * pct / 100.0
    f = int(k)
    c = f + 1
    if c >= len(s):
        return s[-1]
    return s[f] + (k - f) * (s[c] - s[f])


_NORMALIZE_STRIP = re.compile(r"[\s]+")


def _normalize_answer(text: str) -> str:
    """Lowercase and collapse whitespace for string comparison."""
    return _NORMALIZE_STRIP.sub(" ", str(text).lower()).strip()


def _numeric_match(gold: str, pred: str) -> float:
    """Return 1.0 if a numeric value from gold appears within pred (normalized)."""
    gold_num = _extract_number(gold)
    pred_numbers = _extract_all_numbers(pred)
    if gold_num is None or not pred_numbers:
        return 0.0
    return 1.0 if any(abs(num - gold_num) < 1e-6 for num in pred_numbers) else 0.0


_NUMBER_PATTERN = re.compile(r"-?\d[\d,]*\.?\d*")


def _extract_number(text: str) -> float | None:
    """Extract the first numeric value from a text string."""
    match = _NUMBER_PATTERN.search(str(text))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def _extract_all_numbers(text: str) -> list[float]:
    """Extract all numeric values from a text string."""
    numbers: list[float] = []
    for match in _NUMBER_PATTERN.finditer(str(text)):
        try:
            numbers.append(float(match.group(0).replace(",", "")))
        except ValueError:
            continue
    return numbers
