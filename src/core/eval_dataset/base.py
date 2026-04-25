from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EvalQuestion(BaseModel):
    """Normalized eval question shape shared across datasets."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    ground_truth: str
    doc_id: str | None = None
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    evidence_element_ids: list[str] = Field(default_factory=list)
    answer_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseEvalDataset(ABC):
    """Abstract eval dataset loader."""

    @abstractmethod
    def load(self, options: dict[str, Any]) -> list[EvalQuestion]:
        """Load questions from the dataset.

        Args:
            options: Provider-specific loading options (paths, filters).

        Returns:
            A list of normalized eval questions.
        """
        raise NotImplementedError
