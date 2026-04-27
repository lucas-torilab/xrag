from __future__ import annotations

from tools.eval_dataset.base import BaseEvalDataset
from tools.eval_dataset.financebench import FinanceBenchDataset
from tools.eval_dataset.testset import TestsetDataset
from xrag.config.models import ProviderConfig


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
