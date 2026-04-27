from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.core.evaluation.base import BaseEvaluator


def build_evaluator(config: ProviderConfig) -> BaseEvaluator:
    """Build the configured evaluator implementation.

    Provider modules are imported lazily so that core retrieve/RAG paths
    don't require the `[eval]` extra (RAGAS + judge-LLM stack).

    Args:
        config: Evaluation provider config.

    Returns:
        Concrete evaluator implementation.
    """
    if config.provider == "ragas":
        try:
            from xrag.core.evaluation.ragas_eval import RagasEvaluator
        except ImportError as e:  # pragma: no cover — extras-gating
            raise ImportError(
                "RAGAS evaluation support requires the [eval] extra. "
                "Install with `pip install 'xrag[eval]'`."
            ) from e
        return RagasEvaluator()
    raise ValueError(f"unsupported evaluation provider: {config.provider}")
