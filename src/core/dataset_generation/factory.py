from __future__ import annotations

from src.config.models import ProviderConfig
from src.core.dataset_generation.base import BaseDatasetGenerator
from src.core.dataset_generation.template import TemplateDatasetGenerator


def build_dataset_generator(config: ProviderConfig) -> BaseDatasetGenerator:
    """Build the configured dataset generator implementation.

    Args:
        config: Dataset generation provider config.

    Returns:
        Concrete dataset generator implementation.
    """
    if config.provider == "template":
        return TemplateDatasetGenerator()
    raise ValueError(f"unsupported dataset_generation provider: {config.provider}")
