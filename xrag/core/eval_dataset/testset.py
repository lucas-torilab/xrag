from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from xrag.core.eval_dataset.base import BaseEvalDataset, EvalQuestion


class TestsetDataset(BaseEvalDataset):
    """Loader for testset.jsonl artifacts from the dataset generation pipeline."""

    def load(self, options: dict[str, Any]) -> list[EvalQuestion]:
        """Load a generated testset JSONL file.

        Args:
            options: Supports ``input`` (path to testset JSONL) and
                ``filter_doc`` (optional doc_id filter).

        Returns:
            Normalized eval questions with evidence chunk IDs preserved.
        """
        input_path = options.get("input")
        if not input_path:
            raise ValueError("testset dataset requires an 'input' option with the JSONL path")
        data_path = Path(input_path)
        if not data_path.exists():
            raise FileNotFoundError(f"testset file not found: {data_path}")

        filter_doc = options.get("filter_doc")
        questions: list[EvalQuestion] = []
        with data_path.open() as fh:
            for line in fh:
                row = json.loads(line)
                if filter_doc and row.get("doc_id") != filter_doc:
                    continue
                questions.append(
                    EvalQuestion(
                        question_id=str(row.get("example_id", "")),
                        question=str(row.get("question", "")),
                        ground_truth=str(row.get("answer", "")),
                        doc_id=row.get("doc_id"),
                        evidence_chunk_ids=list(row.get("evidence_chunk_ids", [])),
                        evidence_element_ids=list(row.get("evidence_element_ids", [])),
                        answer_type=row.get("answer_type"),
                        metadata={
                            "reasoning_type": row.get("reasoning_type"),
                            "difficulty": row.get("difficulty"),
                            "chunk_strategy": row.get("chunk_strategy"),
                            "page_numbers": row.get("page_numbers", []),
                            **(row.get("metadata") or {}),
                        },
                    )
                )
        return questions
