from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.config.settings import get_settings
from src.core.evaluation.base import BaseEvaluator

_METRIC_REGISTRY = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "context_precision": context_precision,
    "context_recall": context_recall,
}

_DEFAULT_METRICS = ["faithfulness", "answer_relevancy"]


class RagasEvaluator(BaseEvaluator):
    """RAGAS-based RAG evaluation provider."""

    def evaluate(self, results: list[dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
        """Score RAG results using RAGAS metrics.

        Args:
            results: List of dicts with ``query``, ``answer``, ``contexts``,
                and ``ground_truth`` keys.
            options: Optional knobs:
                - ``metrics``: list of metric names. Supported:
                  ``faithfulness``, ``answer_relevancy``, ``context_precision``,
                  ``context_recall``. Defaults to
                  ``[faithfulness, answer_relevancy]``. ``context_precision``
                  is the most expensive (one LLM call per retrieved context)
                  so it is opt-in.
                - ``judge_model`` (default ``gpt-4o-mini``)
                - ``embedding_model`` (default ``text-embedding-3-small``)
                - ``max_workers`` (default 32) — RAGAS async executor workers
                - ``timeout`` (default 60) — per-call timeout seconds
                - ``max_retries`` (default 3) — per-call retry count
                - ``show_progress`` (default False)

        Returns:
            Dict with ``scores`` (aggregate) and ``per_question`` (per-item).
        """
        samples = [
            SingleTurnSample(
                user_input=r["query"],
                response=r["answer"],
                retrieved_contexts=r["contexts"],
                reference=r.get("ground_truth", ""),
            )
            for r in results
        ]

        dataset = EvaluationDataset(samples=samples)

        settings = get_settings()
        judge_model = options.get("judge_model", "gpt-4o-mini")
        embedding_model = options.get("embedding_model", "text-embedding-3-small")

        llm = LangchainLLMWrapper(
            ChatOpenAI(model=judge_model, temperature=0, api_key=settings.openai_api_key)
        )
        embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(model=embedding_model, api_key=settings.openai_api_key)
        )

        metric_names = options.get("metrics") or _DEFAULT_METRICS
        unknown = [m for m in metric_names if m not in _METRIC_REGISTRY]
        if unknown:
            raise ValueError(
                f"unknown ragas metrics: {unknown}. "
                f"Supported: {sorted(_METRIC_REGISTRY)}"
            )
        metrics = [_METRIC_REGISTRY[name] for name in metric_names]

        run_config = RunConfig(
            max_workers=int(options.get("max_workers", 16)),
            timeout=int(options.get("timeout", 180)),
            max_retries=int(options.get("max_retries", 3)),
        )

        eval_result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
            show_progress=bool(options.get("show_progress", False)),
        )
        scores_df = eval_result.to_pandas()

        aggregate: dict[str, float] = {}
        for col in scores_df.columns:
            if col not in ("user_input", "response", "retrieved_contexts", "reference"):
                aggregate[col] = float(scores_df[col].mean())

        per_question: list[dict[str, Any]] = []
        for i, row in scores_df.iterrows():
            entry: dict[str, Any] = {"query": results[int(i)]["query"]}
            for col in scores_df.columns:
                if col not in ("user_input", "response", "retrieved_contexts", "reference"):
                    entry[col] = float(row[col]) if row[col] is not None else None
            per_question.append(entry)

        return {"scores": aggregate, "per_question": per_question}
