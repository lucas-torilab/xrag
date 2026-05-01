from __future__ import annotations

from collections.abc import Callable

from xrag.config.models import AppConfig
from xrag.config.settings import get_settings

_VALIDATORS: dict[str, Callable[[AppConfig], None]] = {}


def register(command: str) -> Callable[[Callable[[AppConfig], None]], Callable[[AppConfig], None]]:
    """Register a per-command validator under ``command``.

    Args:
        command: CLI command name (e.g. ``"parser"``, ``"query"``).

    Returns:
        Decorator that registers the wrapped function under ``command``
        and returns it unchanged.
    """

    def deco(fn: Callable[[AppConfig], None]) -> Callable[[AppConfig], None]:
        _VALIDATORS[command] = fn
        return fn

    return deco


def validate_config(config: AppConfig, command: str) -> None:
    """Validate config for a specific CLI command.

    Commands without a registered validator are tolerated (no-op) so
    new validators can be wired in command-by-command without breaking
    callers.

    Args:
        config: Parsed application config.
        command: CLI command name being executed.
    """
    validator = _VALIDATORS.get(command)
    if validator is None:
        return
    validator(config)


@register("parser")
def _validate_parser_config(config: AppConfig) -> None:
    """Validate parser command requirements.

    Args:
        config: Parsed application config.
    """
    if not config.sources:
        raise ValueError("at least one source is required")
    for source in config.sources:
        if not source.path.exists():
            raise FileNotFoundError(f"source file not found: {source.path}")
    if not config.parser.provider:
        raise ValueError("parser.provider is required")
    settings = get_settings()
    if config.parser.provider == "unstructured" and not settings.unstructured_api_key:
        raise ValueError("UNSTRUCTURED_API_KEY is required when parser.provider is 'unstructured'")


@register("query")
@register("eval")
def _validate_rag(config: AppConfig) -> None:
    """Validate that a config has every section a RAG run needs.

    Both query and eval call retrieve→generate against an indexed
    collection. They must agree on the embedding model, the vector store,
    the retrieval shape, and the generator — silent defaults here mask
    drift across runs.

    Args:
        config: Parsed application config.
    """
    if config.embedding is None:
        raise ValueError(
            "config.embedding is required for RAG commands: must match the model "
            "used at index time. Silently defaulting would risk drifting against "
            "the indexed vectors."
        )
    if config.vector_store is None:
        raise ValueError(
            "config.vector_store is required for RAG commands: must match the "
            "store written at index time. Silently defaulting would risk querying "
            "a different collection than the one populated."
        )
    if config.retrieval is None:
        raise ValueError(
            "config.retrieval is required for RAG commands: top_k and reranker "
            "shape define the input the generator sees."
        )
    if config.generation is None:
        raise ValueError(
            "config.generation is required for RAG commands: provider+model "
            "decide answer quality and cost."
        )
