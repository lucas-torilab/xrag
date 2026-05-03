from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.chunker.base import BaseChunker
from xrag.core.chunker.section_table import SectionTableChunker
from xrag.core.chunker.section_token import SectionTokenChunker
from xrag.core.chunker.title_hierarchy import TitleHierarchyChunker


def build_chunker(config: ProviderConfig, *, settings: Settings) -> BaseChunker:
    """Build the configured chunker implementation.

    Args:
        config: Chunker provider config.
        settings: Resolved settings supplied by the caller. Mandatory —
            this factory sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.

    Returns:
        Concrete chunker implementation.
    """
    if config.provider in {"section_table", "current"}:
        return SectionTableChunker(settings=settings)
    if config.provider in {"section_token", "ragflow"}:
        return SectionTokenChunker()
    if config.provider == "title_hierarchy":
        return TitleHierarchyChunker()
    raise ValueError(f"unsupported chunker provider: {config.provider}")
