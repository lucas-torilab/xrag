"""xrag — RAG ingest + retrieval engine.

Public API surface for v0.1.0 — functional API only. The high-level ``Xrag``
async client (with resource-namespaced ops ``client.documents.*``,
``client.retrievals.*``, ``client.rag.*``), the typed error hierarchy, and
the chunks-validation helpers ship in v0.2 — see
``docs/sub-plans/xrag-public-api.md`` for the full design.

Anything outside ``__all__`` is internal and not SemVer-bound.

The entry-point functions ``run_ingest`` and ``run_rag`` are loaded lazily
(via PEP 562 module ``__getattr__``) so that ``import xrag`` does not pull
optional-extra dependencies like ``unstructured``. Calling the function
triggers the heavy imports — and surfaces a friendly ``ImportError`` if
the required extra (e.g. ``[parser-unstructured]``) is not installed.
"""

from importlib import import_module

from xrag.config.loader import load_config
from xrag.config.models import (
    AppConfig,
    IngestStage,
    ProviderConfig,
    RetrievalConfig,
    SourceConfig,
)
from xrag.models.ingest import (
    IngestEvent,
    IngestRequest,
    IngestResult,
    ProgressTick,
    SourceCompleted,
    SourceError,
    SourceFailed,
    SourceStarted,
    StageCompleted,
    StageStarted,
)
from xrag.models.result import RagQueryResult

__version__ = "0.1.0"

# name -> (module, attribute). Resolved on first access, cached in globals().
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "run_ingest": ("xrag.pipelines.ingest", "run_ingest"),
    "run_rag": ("xrag.pipelines.rag_query", "run_rag"),
}


def __getattr__(name: str):  # PEP 562
    if name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
        value = getattr(import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_ATTRS})


__all__ = [
    # Functional API (lazy)
    "run_ingest",
    "run_rag",
    # Config
    "AppConfig",
    "ProviderConfig",
    "RetrievalConfig",
    "SourceConfig",
    "IngestStage",
    "load_config",
    # Ingest request / result / events
    "IngestRequest",
    "IngestResult",
    "IngestEvent",
    "StageStarted",
    "StageCompleted",
    "SourceStarted",
    "SourceCompleted",
    "SourceFailed",
    "SourceError",
    "ProgressTick",
    # Query result (renamed to RagResult in v0.2)
    "RagQueryResult",
    # Version
    "__version__",
]
