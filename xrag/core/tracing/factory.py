from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.tracing.base import BaseTracer
from xrag.core.tracing.langfuse import LangFuseTracer
from xrag.core.tracing.langsmith import LangSmithTracer
from xrag.core.tracing.noop import NoopTracer


def build_tracer(config: ProviderConfig | None, *, settings: Settings) -> BaseTracer:
    """Build the configured tracer implementation.

    Args:
        config: Tracing provider config, or None for no tracing.
        settings: Resolved settings supplied by the caller. Mandatory —
            this factory sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.

    Returns:
        Concrete tracer implementation. Returns NoopTracer when config
        is None or provider is ``"none"``.
    """
    if config is None or config.provider in ("none", "noop"):
        return NoopTracer()
    if config.provider == "langsmith":
        return LangSmithTracer(
            settings=settings,
            project=config.options.get("project"),
            session=config.options.get("session"),
        )
    if config.provider == "langfuse":
        return LangFuseTracer(settings=settings, session_name=config.options.get("session_name"))
    raise ValueError(f"unsupported tracing provider: {config.provider}")
