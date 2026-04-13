from __future__ import annotations

from src.config.models import ProviderConfig
from src.core.evaluation.base import BaseEvaluator
from src.core.evaluation.ragas_eval import RagasEvaluator


def build_evaluator(config: ProviderConfig) -> BaseEvaluator:
    """Build the configured evaluator implementation.

    Args:
        config: Evaluation provider config.

    Returns:
        Concrete evaluator implementation.
    """
    if config.provider == "ragas":
        return RagasEvaluator()
    raise ValueError(f"unsupported evaluation provider: {config.provider}")
