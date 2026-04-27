from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.core.eval_dataset.base import BaseEvalDataset
from xrag.core.eval_dataset.financebench import FinanceBenchDataset
from xrag.core.eval_dataset.testset import TestsetDataset


def build_eval_dataset(config: ProviderConfig) -> BaseEvalDataset:
    """Build the configured eval dataset loader.

    Args:
        config: Eval dataset provider config.

    Returns:
        Concrete eval dataset implementation.
    """
    if config.provider == "financebench":
        return FinanceBenchDataset()
    if config.provider == "testset":
        return TestsetDataset()
    raise ValueError(f"unsupported eval dataset provider: {config.provider}")
