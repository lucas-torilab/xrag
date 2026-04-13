from __future__ import annotations

from typing import Any

from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithoutReference,
    Faithfulness,
)

from src.core.evaluation.base import BaseEvaluator


class RagasEvaluator(BaseEvaluator):
    """RAGAS-based RAG evaluation provider."""

    def evaluate(self, results: list[dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
        """Score RAG results using RAGAS metrics.

        Args:
            results: List of dicts with ``query``, ``answer``, ``contexts``,
                and ``ground_truth`` keys.
            options: Provider-specific options (unused).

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

        metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecisionWithoutReference(),
        ]

        eval_result = evaluate(dataset=dataset, metrics=metrics)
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
