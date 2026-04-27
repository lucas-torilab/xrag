from __future__ import annotations

from xrag.config.models import LlmConfig, ProviderConfig
from xrag.core.dataset_generation.base import BaseDatasetGenerator
from xrag.core.dataset_generation.template import TemplateDatasetGenerator


def build_dataset_generator(
    config: ProviderConfig, llm_config: LlmConfig | None = None
) -> BaseDatasetGenerator:
    """Build the configured dataset generator implementation.

    Args:
        config: Dataset generation provider config.
        llm_config: Optional LLM config required by the ``llm`` provider.

    Returns:
        Concrete dataset generator implementation.
    """
    if config.provider == "template":
        return TemplateDatasetGenerator()
    if config.provider == "llm":
        from xrag.core.dataset_generation.llm import LlmDatasetGenerator

        if llm_config is None:
            raise ValueError("llm dataset generator requires an llm config section")
        return LlmDatasetGenerator(llm_config=llm_config)
    raise ValueError(f"unsupported dataset_generation provider: {config.provider}")
