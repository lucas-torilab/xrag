from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.core.evaluation.base import BaseEvaluator
from xrag.core.evaluation.ragas_eval import RagasEvaluator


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
