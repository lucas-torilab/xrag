"""High-level async client for ``xrag``.

``Xrag`` groups the library surface into resource namespaces such as
``documents``, ``retrievals``, and ``rag``. It stores shared defaults,
builds providers lazily, and wraps the lower-level pipeline functions in
an application-friendly API.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xrag.client.providers import parse_provider
from xrag.config.models import (
    AppConfig,
    PipelineConfig,
    ProviderConfig,
    RetrievalConfig,
    SourceConfig,
)
from xrag.errors import XragValidationError

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from xrag.client.resources.documents import DocumentsResource
    from xrag.client.resources.rag import RagResource
    from xrag.client.resources.retrievals import RetrievalsResource
    from xrag.client.tenant import XragTenant
    from xrag.core.embedding.base import BaseEmbedding
    from xrag.core.generation.base import BaseGenerator
    from xrag.core.reranker.base import BaseReranker
    from xrag.core.retrieval.base import BaseRetriever
    from xrag.core.tracing.base import BaseTracer
    from xrag.core.vector_store.base import BaseVectorStore
    from xrag.models.document import Document

logger = logging.getLogger(__name__)


_DEFAULT_EMBEDDING = "openai:text-embedding-3-small"
_DEFAULT_PARSER = "unstructured"
_DEFAULT_CHUNKER = "section_table"
_DEFAULT_ENRICHMENT: tuple[str, ...] = ("auto_keywords", "auto_questions")
_KNOWN_ENRICHMENT_STAGES: frozenset[str] = frozenset(
    {"auto_keywords", "auto_questions", "table_context", "table_summary"}
)


class Xrag:
    """Async client for ingest, retrieval, and RAG operations.

    Create the client directly for explicit control, or use
    :meth:`from_env` or :meth:`from_app_config` as convenience
    constructors.
    """

    def __init__(
        self,
        *,
        qdrant_url: str | None = None,
        qdrant_path: str | Path | None = None,
        embedding: str = _DEFAULT_EMBEDDING,
        generation: str | None = None,
        enrichment: tuple[str, ...] | None = _DEFAULT_ENRICHMENT,
        reranker: str | None = None,
        parser: str = _DEFAULT_PARSER,
        chunker: str = _DEFAULT_CHUNKER,
        retrieval_defaults: RetrievalConfig | None = None,
        upload_dir: str | Path = "/tmp/xrag_uploads",
        artifacts_dir: str | Path | None = None,
        timeout_s: float = 30.0,
        ingest_timeout_s: float = 600.0,
        tracing: str | None = None,
    ) -> None:
        if not qdrant_url and not qdrant_path:
            raise XragValidationError(
                "Xrag requires either qdrant_url (server mode) or qdrant_path (local file mode)",
                code="missing_qdrant",
            )
        if qdrant_url and qdrant_path:
            raise XragValidationError(
                "Xrag accepts qdrant_url XOR qdrant_path, not both",
                code="conflicting_qdrant_modes",
            )
        self._qdrant_url = qdrant_url
        self._qdrant_path = Path(qdrant_path) if qdrant_path else None
        self._embedding_cfg = parse_provider(embedding, role="embedding")
        self._generation_cfg = parse_provider(generation, role="generation")
        self._reranker_cfg = parse_provider(reranker, role="reranker")
        self._tracing_cfg = parse_provider(tracing, role="tracing")

        if enrichment is not None:
            self._validate_enrichment(enrichment)
        self._enrichment = enrichment

        self._parser_cfg = self._parse_parser(parser)
        self._chunker_cfg = self._parse_chunker(chunker)

        self._retrieval_defaults = retrieval_defaults or RetrievalConfig(
            provider="hybrid",
            options={
                "top_k": 10,
                "bm25_candidates": 50,
                "vector_candidates": 50,
                "rrf_k": 60,
                "dedup_family": True,
            },
        )
        self._upload_dir = Path(upload_dir)
        self._artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        self._timeout_s = timeout_s
        self._ingest_timeout_s = ingest_timeout_s

        # In-memory registry — single-process. Persistent registry lives
        # in the wire-API layer (e.g. llm-agent's app/core/rag/registry/).
        self._doc_registry: dict[str, Document] = {}

        # Provider cache — built lazily on first use, reused for the
        # lifetime of the client. Saves the per-call cost of constructing
        # OpenAI / Qdrant / Cohere HTTP clients (~70–300 ms on warm-cache
        # search/ask calls).
        self._embedding: BaseEmbedding | None = None
        self._reranker: BaseReranker | None = None
        self._generator: BaseGenerator | None = None
        self._tracer: BaseTracer | None = None
        # Vector stores are keyed by collection name; they all share the
        # underlying ``QdrantClient`` so one HTTP/connection pool serves
        # every collection in this Xrag instance. Local-mode (file lock
        # per path) only works because of this sharing.
        self._vector_stores: dict[str, BaseVectorStore] = {}
        # QdrantClient cache, keyed by (kind, location) — one entry per
        # Xrag in url-mode or path-mode.
        self._qdrant_clients: dict[tuple[str, str], QdrantClient] = {}
        # Retrievers are cached per (collection, retriever_provider). The
        # hybrid retriever lazily builds a BM25 index over the *whole*
        # collection on its first retrieve() call (reads every chunk,
        # tokenizes, instantiates BM25Okapi) — re-running that per request
        # would dominate latency for any non-trivial corpus. Per-call
        # tunables (top_k, filter, bm25/vector candidate counts) are
        # passed through retrieve()'s options dict and don't require
        # rebuilding the retriever.
        self._retrievers: dict[tuple[str, str], BaseRetriever] = {}

    # -------------------------------------------------------------- factories

    @classmethod
    def from_env(cls) -> Xrag:
        """Build a client from environment variables.

        This constructor reads the standard xrag environment variables
        for Qdrant, default providers, upload location, artifacts
        location, and optional LangSmith tracing.
        """
        qdrant_url = os.environ.get("XRAG_QDRANT_URL") or None
        qdrant_path = os.environ.get("XRAG_QDRANT_PATH") or None
        if not qdrant_url and not qdrant_path:
            raise XragValidationError(
                "Xrag.from_env() requires XRAG_QDRANT_URL or XRAG_QDRANT_PATH to be set",
                code="missing_qdrant",
            )

        tracing: str | None = None
        if os.environ.get("LANGSMITH_API_KEY"):
            project = os.environ.get("LANGSMITH_PROJECT", "xrag")
            tracing = f"langsmith:{project}"

        return cls(
            qdrant_url=qdrant_url,
            qdrant_path=qdrant_path,
            embedding=os.environ.get("XRAG_DEFAULT_EMBEDDING", _DEFAULT_EMBEDDING),
            generation=os.environ.get("XRAG_DEFAULT_GENERATION") or None,
            reranker=os.environ.get("XRAG_DEFAULT_RERANKER") or None,
            upload_dir=os.environ.get("XRAG_UPLOAD_DIR", "/tmp/xrag_uploads"),
            artifacts_dir=os.environ.get("XRAG_ARTIFACTS_DIR") or None,
            tracing=tracing,
        )

    @classmethod
    def from_app_config(cls, cfg: AppConfig) -> Xrag:
        """Build a client from an existing :class:`AppConfig`.

        Forwards every client-level field present on ``cfg``: Qdrant
        location, embedding, generation, reranker, retrieval defaults,
        parser, chunker, enrichment pipeline, ``artifact_dir``, and
        tracing. Per-call args still override these at the resource level.
        """
        vs_options = (cfg.vector_store.options if cfg.vector_store else {}) or {}
        qdrant_url = vs_options.get("url") or os.environ.get("XRAG_QDRANT_URL") or None
        qdrant_path = vs_options.get("path") or os.environ.get("XRAG_QDRANT_PATH") or None
        if not qdrant_url and not qdrant_path:
            raise XragValidationError(
                "Xrag.from_app_config requires cfg.vector_store.options.url or .path "
                "(or XRAG_QDRANT_URL / XRAG_QDRANT_PATH in env)",
                code="missing_qdrant",
            )

        embedding = _provider_to_string(cfg.embedding) or _DEFAULT_EMBEDDING
        generation = _provider_to_string(cfg.generation)
        reranker_cfg = cfg.retrieval.reranker if cfg.retrieval else None
        reranker = _provider_to_string(reranker_cfg) if reranker_cfg else None
        tracing = _provider_to_string(cfg.tracing)

        # Empty pipeline list ⇒ enrichment disabled (three-way semantics).
        # None on cfg ⇒ inherit the client default.
        if cfg.enrichment is None:
            enrichment: tuple[str, ...] | None = _DEFAULT_ENRICHMENT
        else:
            enrichment = tuple(cfg.enrichment.pipeline)

        client = cls(
            qdrant_url=qdrant_url,
            qdrant_path=qdrant_path,
            embedding=embedding,
            generation=generation,
            reranker=reranker,
            retrieval_defaults=cfg.retrieval,
            enrichment=enrichment,
            artifacts_dir=cfg.pipeline.artifact_dir if cfg.pipeline else None,
            tracing=tracing,
        )

        # Parser / chunker can't always round-trip through the v0.2
        # string form (e.g. unstructured_local with non-strategy options),
        # so override the resolved ProviderConfig directly to preserve
        # every option from the YAML.
        if cfg.parser is not None:
            client._parser_cfg = cfg.parser
        if cfg.chunker is not None:
            client._chunker_cfg = cfg.chunker
        return client

    # -------------------------------------------------------------- bindings

    def for_tenant(self, tenant_id: str) -> XragTenant:
        """Return a tenant-bound view of this client."""
        # Lazy import to avoid a circular dependency.
        from xrag.client.tenant import XragTenant as _XragTenant

        return _XragTenant(self, tenant_id)

    # -------------------------------------------------------------- resources

    @property
    def documents(self) -> DocumentsResource:
        from xrag.client.resources.documents import DocumentsResource as _R

        return _R(self)

    @property
    def retrievals(self) -> RetrievalsResource:
        from xrag.client.resources.retrievals import RetrievalsResource as _R

        return _R(self)

    @property
    def rag(self) -> RagResource:
        from xrag.client.resources.rag import RagResource as _R

        return _R(self)

    # -------------------------------------------------------------- provider cache
    #
    # Lazy build-once, reuse-forever. Multi-thread/coroutine safety: a race
    # results in two builds and one leaked instance — no correctness bug,
    # so we skip locks. Add an asyncio.Lock here in v0.2.x if profiling
    # ever shows it matters.

    def _get_embedding(self) -> BaseEmbedding:
        if self._embedding is None:
            from xrag.core.embedding.factory import build_embedding

            if self._embedding_cfg is None:
                raise XragValidationError(
                    "embedding provider is required for retrieve/ask but was not configured",
                    code="missing_embedding",
                )
            logger.debug("xrag client: building embedding provider (cold)")
            self._embedding = build_embedding(self._embedding_cfg)
        return self._embedding

    def _get_vector_store(self, collection: str) -> BaseVectorStore:
        cached = self._vector_stores.get(collection)
        if cached is not None:
            return cached
        from xrag.core.vector_store.qdrant import QdrantVectorStore

        # Per-collection vector store, but the underlying QdrantClient is
        # shared per-Xrag — single HTTP/connection pool serves every
        # collection, and local-file mode (which holds a per-path file
        # lock) can serve more than one collection in the same process.
        client = self._get_qdrant_client()
        logger.debug(
            "xrag client: building vector store for collection %r (cold)",
            collection,
        )
        vs = QdrantVectorStore(
            collection_name=collection,
            client=client,
            distance="cosine",
        )
        self._vector_stores[collection] = vs
        return vs

    def _get_qdrant_client(self) -> QdrantClient:
        """Return the cached :class:`QdrantClient` for this Xrag's location.

        Built lazily on first call, reused for the rest of the client's
        lifetime. One client per Xrag (per ``url`` or ``path``); collections
        ride on top.
        """
        from qdrant_client import QdrantClient

        if self._qdrant_path is not None:
            key: tuple[str, str] = ("path", str(self._qdrant_path))
        else:
            key = ("url", str(self._qdrant_url))

        cached = self._qdrant_clients.get(key)
        if cached is not None:
            return cached

        from xrag.config.settings import get_settings

        settings = get_settings()
        if self._qdrant_path is not None:
            path = str(self._qdrant_path)
            if path == ":memory:":
                client = QdrantClient(location=":memory:")
            else:
                client = QdrantClient(path=path)
        else:
            client = QdrantClient(
                url=self._qdrant_url,
                api_key=settings.qdrant_api_key,
                prefer_grpc=False,
            )
        logger.debug("xrag client: built shared QdrantClient (%s=%s)", *key)
        self._qdrant_clients[key] = client
        return client

    def _get_reranker(self) -> BaseReranker | None:
        """Return the cached reranker, or ``None`` if not configured.

        Per-call ``rerank=True/False`` decides whether retrieval actually
        invokes the reranker; this getter just yields the configured
        instance.
        """
        if self._reranker_cfg is None:
            return None
        if self._reranker is None:
            from xrag.core.reranker.factory import build_reranker

            logger.debug("xrag client: building reranker (cold)")
            self._reranker = build_reranker(self._reranker_cfg)
        return self._reranker

    def _get_generator(self) -> BaseGenerator:
        """Return the cached generator.

        Raises:
            XragValidationError: No generation provider is configured.
        """
        if self._generation_cfg is None:
            raise XragValidationError(
                "generation provider is not configured", code="generation_not_configured"
            )
        if self._generator is None:
            from xrag.core.generation.factory import build_generator

            tracer = self._get_tracer()
            logger.debug("xrag client: building generator (cold)")
            self._generator = build_generator(
                self._generation_cfg, callbacks=tracer.get_callbacks()
            )
        return self._generator

    def _get_tracer(self) -> BaseTracer:
        if self._tracer is None:
            from xrag.core.tracing.factory import build_tracer

            logger.debug("xrag client: building tracer (cold)")
            tracer = build_tracer(self._tracing_cfg)
            tracer.setup()
            self._tracer = tracer
        return self._tracer

    def _get_retriever(self, collection: str, *, hybrid: bool) -> BaseRetriever:
        """Return a cached retriever for a collection and retrieval mode."""
        provider = "hybrid" if hybrid else "simple"
        key = (collection, provider)
        cached = self._retrievers.get(key)
        if cached is not None:
            return cached

        from xrag.core.retrieval.factory import build_retriever

        embedding = self._get_embedding()
        vector_store = self._get_vector_store(collection)
        # Construction-time defaults come from retrieval_defaults; per-call
        # overrides (top_k, filter, ...) flow through retrieve()'s options
        # at query time and don't need a fresh retriever instance.
        ctor_cfg = self._retrieval_defaults.model_copy(deep=True)
        ctor_cfg = ctor_cfg.model_copy(update={"provider": provider})
        logger.debug(
            "xrag client: building retriever for collection %r provider %r (cold)",
            collection,
            provider,
        )
        retriever = build_retriever(ctor_cfg, embedding, vector_store)
        self._retrievers[key] = retriever
        return retriever

    # -------------------------------------------------------------- internals

    def _build_app_config(
        self,
        *,
        tenant_id: str,
        collection: str,
        sources: list[SourceConfig] | None = None,
        doc_ids: list[str] | None = None,
        artifact_dir: str | Path | None = None,
        enrichment_override: tuple[str, ...] | None = None,
    ) -> AppConfig:
        """Build an :class:`AppConfig` for one client operation.

        Args:
            tenant_id: Tenant scope for the operation.
            collection: Qdrant collection name.
            sources: Sources for ingest operations.
            doc_ids: Optional document restriction for retrieval config.
            artifact_dir: Artifacts directory to place on the pipeline config.
            enrichment_override: ``None`` uses the client default, ``()``
                disables enrichment, and a non-empty tuple replaces the
                default stage list.
        """
        # vector store — emit exactly the mode the client was constructed
        # with. The factory accepts either ``url`` or ``path``; mixing them
        # would silently route to the path branch (path-mode wins).
        vs_options: dict[str, object] = {
            "collection_name": collection,
            "distance": "cosine",
        }
        if self._qdrant_path is not None:
            vs_options["path"] = str(self._qdrant_path)
        else:
            vs_options["url"] = self._qdrant_url
        vector_store = ProviderConfig(provider="qdrant", options=vs_options)

        # retrieval — copy defaults, apply doc_ids/tenant filter
        retrieval = self._retrieval_defaults.model_copy(deep=True)
        if self._reranker_cfg and "reranker" not in retrieval.options:
            retrieval = retrieval.model_copy(
                update={
                    "options": {
                        **retrieval.options,
                        "reranker": self._reranker_cfg.model_dump(),
                    }
                }
            )

        # generation — only if the client has it configured
        generation = self._generation_cfg.model_copy(deep=True) if self._generation_cfg else None
        if generation is not None and "temperature" not in generation.options:
            generation = generation.model_copy(
                update={"options": {**generation.options, "temperature": 0.1}}
            )

        # enrichment — three-way override
        if enrichment_override is None:
            stages = self._enrichment
        else:
            stages = enrichment_override
        enrichment_cfg = None
        if stages:
            from xrag.config.models import EnrichmentConfig

            enrichment_cfg = EnrichmentConfig(pipeline=list(stages), options={})

        # pipeline metadata — only pass non-None overrides so PipelineConfig's
        # field defaults (artifact_dir, doc_ids) apply when the caller didn't
        # specify. Passing None directly fails Pydantic validation.
        pipeline_kwargs: dict[str, Any] = {
            "name": "xrag-client",
            "mode": "full",
            "tenant_id": tenant_id,
        }
        if doc_ids:
            pipeline_kwargs["doc_ids"] = list(doc_ids)
        # Caller (documents.ingest) is responsible for resolving the dir
        # via _resolve_artifact_dir before getting here. When called for
        # paths that don't actually use artifacts (retrieve-only AppConfig
        # synthesis), fall back to a fresh ephemeral dir so PipelineConfig
        # has a valid Path.
        if artifact_dir is None:
            artifact_dir, _ = self._resolve_artifact_dir(None)
        pipeline_kwargs["artifact_dir"] = str(artifact_dir)
        pipeline = PipelineConfig(**pipeline_kwargs)

        return AppConfig(
            pipeline=pipeline,
            sources=sources,
            parser=self._parser_cfg,
            chunker=self._chunker_cfg,
            embedding=self._embedding_cfg,
            vector_store=vector_store,
            retrieval=retrieval,
            generation=generation,
            enrichment=enrichment_cfg,
            tracing=self._tracing_cfg,
        )

    def _resolve_artifact_dir(self, per_call: str | Path | None) -> tuple[Path, bool]:
        """Resolve the artifacts directory for one ingest call.

        Returns:
            A ``(path, was_ephemeral)`` tuple.
        """
        if per_call is not None:
            return Path(per_call), False
        if self._artifacts_dir is not None:
            return self._artifacts_dir, False
        import tempfile

        ephemeral = Path(tempfile.mkdtemp(prefix="xrag_ingest_"))
        logger.debug("xrag client: created ephemeral artifacts dir at %s", ephemeral)
        return ephemeral, True

    def _check_external_id_conflict(
        self,
        *,
        tenant_id: str,
        collection: str,
        external_id: str | None,
    ) -> None:
        """Raise on an ``external_id`` collision in this process-local registry."""
        if external_id is None:
            return
        from xrag.errors import XragDocumentConflict

        for existing in self._doc_registry.values():
            if (
                existing.tenant_id == tenant_id
                and existing.collection == collection
                and existing.external_id == external_id
            ):
                raise XragDocumentConflict(
                    f"document with external_id {external_id!r} already exists "
                    f"in collection {collection!r} for tenant {tenant_id!r} "
                    f"(internal id: {existing.id!r})"
                )

    def _invalidate_retrievers(self, collection: str) -> None:
        """Drop cached retrievers for a collection after a write."""
        stale = [key for key in self._retrievers if key[0] == collection]
        for key in stale:
            self._retrievers.pop(key, None)

    def close(self) -> None:
        """Release cached providers and close open connections.

        Safe to call more than once. Vector stores are dropped first
        (they hold borrowed references to the shared QdrantClient), then
        each shared QdrantClient is closed exactly once.
        """
        # Drop borrowed-client vector stores; their close() is a no-op.
        for vs in self._vector_stores.values():
            try:
                vs.close()
            except Exception:
                pass
        self._vector_stores.clear()
        # Now close each shared QdrantClient once.
        for client in self._qdrant_clients.values():
            try:
                client.close()
            except Exception:
                pass
        self._qdrant_clients.clear()
        self._retrievers.clear()
        for provider in (self._embedding, self._reranker, self._generator, self._tracer):
            if provider is not None and hasattr(provider, "close"):
                try:
                    provider.close()
                except Exception:
                    pass
        self._embedding = None
        self._reranker = None
        self._generator = None
        self._tracer = None

    @staticmethod
    def _validate_enrichment(stages: tuple[str, ...]) -> None:
        unknown = sorted(set(stages) - _KNOWN_ENRICHMENT_STAGES)
        if unknown:
            raise XragValidationError(
                f"unknown enrichment stage(s): {unknown}; "
                f"valid stages: {sorted(_KNOWN_ENRICHMENT_STAGES)}",
                code="unknown_enrichment_stage",
            )

    @staticmethod
    def _parse_parser(spec: str) -> ProviderConfig:
        """Parse parser strings like ``"unstructured"`` or ``"unstructured_local:fast"``."""
        if ":" not in spec:
            return ProviderConfig(provider=spec, options={})
        provider, _, strategy = spec.partition(":")
        if provider == "unstructured":
            return ProviderConfig(
                provider="unstructured_local",
                options={
                    "strategy": strategy,
                    "workers": 8,
                    "infer_table_structure": True,
                },
            )
        return ProviderConfig(provider=provider, options={"strategy": strategy})

    @staticmethod
    def _parse_chunker(spec: str) -> ProviderConfig:
        """Parse chunker strings — currently just the provider name."""
        return ProviderConfig(provider=spec, options={})


def _provider_to_string(cfg: ProviderConfig | None) -> str | None:
    """Convert a provider config back into a public provider string.

    Returns ``None`` when the config cannot be represented by the v0.2
    string form.
    """
    if cfg is None:
        return None
    model = cfg.options.get("model") if isinstance(cfg.options, dict) else None
    if not model or not isinstance(model, str):
        return None
    prefix = cfg.provider
    # Map internal provider names back to v0.2 string-prefix names.
    if prefix == "unstructured_local":
        prefix = "unstructured"
    return f"{prefix}:{model}"
