from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.config.models import AppConfig, ProviderConfig
from src.core.embedding.factory import build_embedding
from src.core.evaluation.factory import build_evaluator
from src.core.generation.factory import build_generator
from src.core.retrieval.factory import build_retriever
from src.core.tracing.factory import build_tracer
from src.core.vector_store.factory import build_vector_store
from src.models.result import EvalRunResult

logger = logging.getLogger(__name__)


def run_eval_pipeline(
    config: AppConfig,
    dataset_root: Path = Path("data/datasets"),
    dataset_name: str = "financebench",
    filter_doc: str | None = None,
    output_dir: Path | None = None,
) -> EvalRunResult:
    """Run end-to-end RAG evaluation against a benchmark dataset.

    Args:
        config: Application config with embedding, vector_store, retrieval,
            and generation sections populated.
        dataset_root: Root directory containing benchmark datasets.
        dataset_name: Dataset to evaluate against.
        filter_doc: Optional doc_name filter to restrict evaluation scope.
        output_dir: Optional output directory for eval artifacts.

    Returns:
        Structured evaluation result with aggregate scores.
    """
    questions = _load_benchmark_questions(dataset_root, dataset_name, filter_doc)
    logger.info(
        "Loaded %d questions from %s (filter_doc=%s)", len(questions), dataset_name, filter_doc
    )

    embedding_config = config.embedding or ProviderConfig(
        provider="openai", options={"model": "text-embedding-3-small"}
    )
    vs_config = config.vector_store or ProviderConfig(provider="chroma", options={})
    retrieval_config = config.retrieval or ProviderConfig(
        provider="simple", options={"top_k": 5}
    )
    generation_config = config.generation or ProviderConfig(
        provider="openai", options={"model": "gpt-4.1-mini"}
    )

    tracer = build_tracer(config.tracing)
    tracer.setup()

    embedding = build_embedding(embedding_config)
    vector_store = build_vector_store(vs_config)
    retriever = build_retriever(retrieval_config, embedding, vector_store)
    generator = build_generator(generation_config, callbacks=tracer.get_callbacks())

    eval_records: list[dict[str, Any]] = []

    for q in questions:
        query = q["question"]
        ground_truth = q["answer"]

        retrieved = retriever.retrieve(query, retrieval_config.options)
        gen_result = generator.generate(query, retrieved, generation_config.options)

        contexts = [chunk.get("content", "") for chunk in retrieved]

        eval_records.append({
            "query": query,
            "answer": gen_result["answer"],
            "contexts": contexts,
            "ground_truth": ground_truth,
            "retrieved_chunk_ids": gen_result.get("context_chunk_ids", []),
            "benchmark_id": q.get("financebench_id", ""),
        })

    resolved_dir = output_dir or Path("data/artifacts/eval")
    resolved_dir.mkdir(parents=True, exist_ok=True)

    per_question_path = resolved_dir / "per_question.jsonl"
    with per_question_path.open("w") as fh:
        for rec in eval_records:
            fh.write(json.dumps(rec) + "\n")

    evaluator = build_evaluator(ProviderConfig(provider="ragas", options={}))
    eval_output = evaluator.evaluate(eval_records, {})

    results_path = resolved_dir / "eval_results.json"
    results_path.write_text(json.dumps(eval_output, indent=2))

    tracer.shutdown()

    return EvalRunResult(
        dataset_name=dataset_name,
        filter_doc=filter_doc,
        question_count=len(questions),
        scores=eval_output.get("scores", {}),
        results_path=str(results_path),
        per_question_path=str(per_question_path),
    )


def _load_benchmark_questions(
    dataset_root: Path,
    dataset_name: str,
    filter_doc: str | None,
) -> list[dict[str, Any]]:
    """Load and filter benchmark questions from a dataset.

    Args:
        dataset_root: Root directory for datasets.
        dataset_name: Dataset name (e.g., ``financebench``).
        filter_doc: Optional doc_name to filter by.

    Returns:
        List of question dicts from the benchmark.
    """
    if dataset_name != "financebench":
        raise ValueError(f"unsupported eval dataset: {dataset_name}")

    data_path = dataset_root / "financebench" / "financebench_merged.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(f"FinanceBench data not found at {data_path}")

    questions: list[dict[str, Any]] = []
    with data_path.open() as fh:
        for line in fh:
            row = json.loads(line)
            if filter_doc and row.get("doc_name") != filter_doc:
                continue
            questions.append(row)

    return questions
