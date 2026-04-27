"""High-level :class:`Xrag` async client (v0.2).

Wraps the functional API (``run_ingest``, ``run_rag``) with:

- resource-namespaced ops (``client.documents.*``, ``client.retrievals.*``,
  ``client.rag.*``)
- string-prefix provider config (``"openai:text-embedding-3-small"``)
- tenant binding via :meth:`Xrag.for_tenant`
- in-memory document registry (single-process; the wire API is the place
  to add a persistent registry — see llm-agent's ``app/core/rag/``)
- typed error hierarchy from :mod:`xrag.errors`

Async-first: every public method is ``async``; the underlying sync
functional API runs on a worker thread via :func:`asyncio.to_thread`.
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
_DEFAULT_PARSER = "unstructured:fast"
_DEFAULT_CHUNKER = "section_table"
_DEFAULT_ENRICHMENT: tuple[str, ...] = ("auto_keywords", "auto_questions")
_KNOWN_ENRICHMENT_STAGES: frozenset[str] = frozenset(
    {"auto_keywords", "auto_questions", "table_context", "table_summary"}
)


class Xrag:
    """High-level async client. See ``docs/sub-plans/xrag-public-api.md``.

    Construct directly for full control, or via
    :meth:`Xrag.from_env` / :meth:`Xrag.from_app_config` for shortcuts.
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
        # search/ask calls). Vector stores are keyed by collection name
        # because the underlying client is per-collection.
        self._embedding: BaseEmbedding | None = None
        self._reranker: BaseReranker | None = None
        self._generator: BaseGenerator | None = None
        self._tracer: BaseTracer | None = None
        self._vector_stores: dict[str, BaseVectorStore] = {}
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

        Honors ``XRAG_QDRANT_URL`` (required), ``XRAG_DEFAULT_EMBEDDING``,
        ``XRAG_DEFAULT_GENERATION``, ``XRAG_DEFAULT_RERANKER``,
        ``XRAG_UPLOAD_DIR``, ``XRAG_ARTIFACTS_DIR``, ``LANGSMITH_API_KEY``
        (auto-enables langsmith tracing if set + ``LANGSMITH_PROJECT``).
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
        """Build a client from an existing AppConfig (e.g. one loaded
        from YAML for an eval run). All client-level fields are mirrored
        from ``cfg``; per-call args still override.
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

        return cls(
            qdrant_url=qdrant_url,
            qdrant_path=qdrant_path,
            embedding=embedding,
            generation=generation,
            reranker=reranker,
            retrieval_defaults=cfg.retrieval,
        )

    # -------------------------------------------------------------- bindings

    def for_tenant(self, tenant_id: str) -> XragTenant:
        """Return a tenant-bound view of this client.

        Methods on the returned :class:`XragTenant` do not accept
        ``tenant_id`` — the value passed here is used for every call.
        """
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
        from xrag.core.vector_store.factory import build_vector_store

        options: dict[str, object] = {
            "collection_name": collection,
            "distance": "cosine",
        }
        if self._qdrant_path is not None:
            options["path"] = str(self._qdrant_path)
        else:
            options["url"] = self._qdrant_url
        cfg = ProviderConfig(provider="qdrant", options=options)
        logger.debug("xrag client: building vector store for collection %r (cold)", collection)
        vs = build_vector_store(cfg)
        self._vector_stores[collection] = vs
        return vs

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
        """Return the cached generator. Caller must check
        ``self._generation_cfg is not None`` first; otherwise this
        raises (resources do that check before calling)."""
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
        """Return a cached retriever for ``(collection, hybrid|simple)``.

        First call for a key triggers ``build_retriever`` (cheap) and on
        first ``retrieve()`` triggers ``HybridRetriever._ensure_bm25``
        (expensive — scrolls the full collection). Subsequent calls
        hit the warm cache and the warm BM25 index.
        """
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
        """Compose an :class:`AppConfig` from stored client settings
        plus per-request overrides.

        Args:
            tenant_id: Required — multi-tenant invariant.
            collection: Qdrant collection name.
            sources: For ingest paths only. None for retrieve/ask.
            doc_ids: Restricts retrieval to these doc_ids.
            artifact_dir: Override the client default artifacts dir.
            enrichment_override: Three-way semantics — None ⇒ client
                default, ``()`` ⇒ disable, ``(stages,)`` ⇒ use these.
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
        """Return ``(artifacts_dir, was_ephemeral)`` for one ingest call.

        Resolution order:
          1. Explicit per-call ``artifacts_dir=`` argument → ``ephemeral=False``.
          2. Client-level ``artifacts_dir=`` from ``__init__`` → ``ephemeral=False``.
          3. Fresh ``tempfile.mkdtemp(prefix="xrag_ingest_")`` → ``ephemeral=True``.

        Per-call temp dirs (rather than a per-client cached one) match
        spec §5.4 — each ingest is isolated, ``keep_artifacts`` cleanup
        applies to that call alone, and parallel calls on a default-config
        client never collide on the lockfile.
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
        """Raise :class:`XragDocumentConflict` if another doc in the same
        ``(tenant_id, collection)`` already has this ``external_id`` in
        the in-process registry.

        Best-effort only — this client's registry is per-process and
        in-memory; persistent uniqueness lives in the wire-API consumer
        (e.g. llm-agent's ``app/core/rag/registry/``). A process restart
        clears the registry and a re-ingest with the same ``external_id``
        would not collide. Use this guard to catch obvious dupes within
        one long-running service rather than as a global primary key.
        """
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
        """Drop cached retrievers whose corpus was just written to.

        ``HybridRetriever`` caches the BM25 corpus in memory for the
        process lifetime — after an ingest, index_chunks, or delete
        against ``collection``, that snapshot is stale and the next
        retrieval would either miss new chunks or return ones that no
        longer exist. Drop the cached entries so the next ``search``
        rebuilds.
        """
        stale = [key for key in self._retrievers if key[0] == collection]
        for key in stale:
            self._retrievers.pop(key, None)

    def close(self) -> None:
        """Release all cached providers and close persistent connections.

        Call when the client is no longer needed (end of a request,
        teardown of a long-running process). Safe to call multiple times.
        Providers that don't expose ``close()`` are skipped silently.
        """
        for vs in self._vector_stores.values():
            try:
                vs.close()
            except Exception:
                pass
        self._vector_stores.clear()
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
        """Parse parser strings like ``"unstructured:fast"``."""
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
    """Reverse parse: ProviderConfig → ``"prefix:identifier"`` for the
    common cases used by ``from_app_config``. Returns ``None`` if the
    config is not representable as a v0.2 string (caller falls back to
    defaults)."""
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
