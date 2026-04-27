"""xrag — RAG ingest + retrieval engine.

Public API surface for v0.1.0 — functional API only. The high-level ``Xrag``
async client (with resource-namespaced ops ``client.documents.*``,
``client.retrievals.*``, ``client.rag.*``), the typed error hierarchy, and
the chunks-validation helpers ship in v0.2 — see
``docs/sub-plans/xrag-public-api.md`` for the full design.

Anything outside ``__all__`` is internal and not SemVer-bound.
"""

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
from xrag.pipelines.ingest import run_ingest
from xrag.pipelines.rag_query import run_rag

__version__ = "0.1.0"

__all__ = [
    # Functional API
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
