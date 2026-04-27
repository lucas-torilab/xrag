from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from xrag.core.eval_dataset.base import BaseEvalDataset, EvalQuestion


class FinanceBenchDataset(BaseEvalDataset):
    """Loader for the FinanceBench benchmark dataset."""

    def load(self, options: dict[str, Any]) -> list[EvalQuestion]:
        """Load FinanceBench questions, optionally filtered by doc_name.

        Args:
            options: Supports ``root`` (dataset root dir) and ``filter_doc``.

        Returns:
            Normalized eval questions.
        """
        root = Path(options.get("root", "data/datasets"))
        filter_doc = options.get("filter_doc")

        data_path = root / "financebench" / "financebench_merged.jsonl"
        if not data_path.exists():
            raise FileNotFoundError(f"FinanceBench data not found at {data_path}")

        questions: list[EvalQuestion] = []
        with data_path.open() as fh:
            for line in fh:
                row = json.loads(line)
                if filter_doc and row.get("doc_name") != filter_doc:
                    continue
                questions.append(
                    EvalQuestion(
                        question_id=str(row.get("financebench_id", "")),
                        question=str(row.get("question", "")),
                        ground_truth=str(row.get("answer", "")),
                        doc_id=row.get("doc_name"),
                        metadata={
                            "company": row.get("company"),
                            "question_type": row.get("question_type"),
                        },
                    )
                )

        return questions
