"""Documents resource — ``client.documents.{ingest, get}``.

Wraps :func:`xrag.pipelines.ingest.run_ingest` for the high-level v0.2
client. The functional API runs synchronously and writes intermediate
artifacts to disk; this resource runs it in a worker thread via
:func:`asyncio.to_thread`, converts the result into a
:class:`xrag.models.document.Document`, and caches it in the client's
in-memory registry so :meth:`get` can resolve it later.

Not yet shipped in v0.2.0 (see follow-ups):

- ``index_chunks`` / ``export_chunks`` — pre-chunked path + envelope
- ``list_chunks`` / ``delete``   — Qdrant scroll + selective delete

These call ``raise NotImplementedError`` with a pointer to the doc.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from xrag.config.models import SourceConfig
from xrag.errors import XragDocumentNotFound, XragError, XragValidationError
from xrag.models.document import Chunk, ChunksPage, Document, DocumentStatus

if TYPE_CHECKING:
    from xrag.client.base import Xrag

logger = logging.getLogger(__name__)

_BACKLOG_HINT = (
    "ships in a follow-up release; see docs/sub-plans/xrag-public-api.md "
    "§5.5.1 / §5.5.4 for the design"
)

# Payload keys that appear on every Qdrant point and must NOT leak back
# into Chunk.metadata (they're already first-class fields on Chunk or
# scoped at the collection level).
_PAYLOAD_FIRST_CLASS = frozenset(
    {"chunk_id", "id", "content", "text", "tenant_id", "document_id", "doc_id"}
)


def _chunk_from_payload(payload: dict[str, Any]) -> Chunk:
    """Map a Qdrant payload (as returned by scroll/query) into the
    public :class:`Chunk` shape."""
    return Chunk(
        id=str(payload.get("chunk_id") or payload.get("id") or ""),
        text=str(payload.get("content") or payload.get("text") or ""),
        metadata={k: v for k, v in payload.items() if k not in _PAYLOAD_FIRST_CLASS},
        parent_id=payload.get("parent_id"),
        chunk_type=payload.get("chunk_type"),
    )


class DocumentsResource:
    def __init__(self, client: Xrag, *, bound_tenant: str | None = None) -> None:
        self._client = client
        self._bound_tenant = bound_tenant

    async def ingest(
        self,
        source: str | Path | bytes | BinaryIO,
        *,
        collection: str,
        tenant_id: str = "default",
        external_id: str | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        enrichment: tuple[str, ...] | None = None,
        artifacts_dir: str | Path | None = None,
        keep_artifacts: bool | None = None,  # noqa: ARG002 — wired in v0.2.x lockfile work
    ) -> Document:
        """Ingest one document end-to-end and return its final state."""
        effective_tenant = self._bound_tenant or tenant_id
        document_id = "doc_" + uuid.uuid4().hex[:24]

        # Validate per-call enrichment override (None ⇒ client default).
        if enrichment is not None:
            self._client._validate_enrichment(enrichment)  # raises XragValidationError

        # Spool the source if needed — run_ingest needs a path on disk.
        source_path = await asyncio.to_thread(
            self._materialize_source,
            source,
            effective_tenant,
            name,
        )

        def _do() -> Document:
            from xrag.models.ingest import IngestRequest
            from xrag.pipelines.ingest import run_ingest

            cfg = self._client._build_app_config(
                tenant_id=effective_tenant,
                collection=collection,
                sources=[SourceConfig(path=source_path, doc_id=document_id)],
                doc_ids=[document_id],
                artifact_dir=artifacts_dir or self._client._artifacts_dir,
                enrichment_override=enrichment,
            )
            try:
                ingest_result = run_ingest(IngestRequest(config=cfg))
            except XragError:
                raise
            except Exception as e:
                raise XragError(f"ingest failed: {e}", code="ingest_failed") from e

            now = datetime.now(UTC)
            chunk_count = (
                ingest_result.indexing.chunk_count if ingest_result.indexing is not None else None
            )
            doc = Document(
                id=document_id,
                tenant_id=effective_tenant,
                collection=collection,
                name=name or source_path.name,
                external_id=external_id,
                status=DocumentStatus.READY,
                chunk_count=chunk_count,
                created_at=now,
                updated_at=now,
                metadata=dict(metadata or {}),
            )
            self._client._doc_registry[document_id] = doc
            return doc

        return await asyncio.to_thread(_do)

    async def get(self, document_id: str, *, tenant_id: str = "default") -> Document:
        """Look up a previously-ingested document.

        v0.2.0 only sees documents ingested via *this* client instance
        (single-process in-memory registry). Persistent registries live
        in the wire-API consumer (e.g. llm-agent's
        ``app/core/rag/registry/``).
        """
        effective_tenant = self._bound_tenant or tenant_id
        doc = self._client._doc_registry.get(document_id)
        if doc is None or doc.tenant_id != effective_tenant:
            raise XragDocumentNotFound(
                f"document {document_id!r} not found for tenant {effective_tenant!r}"
            )
        return doc

    async def list_chunks(
        self,
        document_id: str,
        *,
        tenant_id: str = "default",
        cursor: str | None = None,
        limit: int = 50,
    ) -> ChunksPage:
        """Paginated scroll over chunks belonging to ``document_id``.

        v0.2.0 looks up ``collection`` from this client's in-memory
        registry (i.e. the doc must have been ingested by *this* Xrag
        instance). Persistent registries live in the wire-API consumer.

        Pages of ``limit`` chunks; pass the returned ``next_cursor``
        back as ``cursor=`` to fetch the next page. ``next_cursor=None``
        on the response means no more pages.
        """
        effective_tenant = self._bound_tenant or tenant_id
        if limit < 1 or limit > 1000:
            raise XragValidationError("limit must be in [1, 1000]", code="limit_out_of_range")

        doc = self._client._doc_registry.get(document_id)
        if doc is None or doc.tenant_id != effective_tenant:
            raise XragDocumentNotFound(
                f"document {document_id!r} not found for tenant {effective_tenant!r}"
            )

        vs = self._client._get_vector_store(doc.collection)
        payloads, next_offset = await asyncio.to_thread(
            vs.scroll,
            filter={"tenant_id": effective_tenant, "document_id": document_id},
            limit=limit,
            offset=cursor,
        )
        return ChunksPage(
            chunks=[_chunk_from_payload(p) for p in payloads],
            next_cursor=str(next_offset) if next_offset is not None else None,
            total=None,  # Qdrant scroll doesn't return total — caller iterates
        )

    async def delete(
        self,
        document_id: str,
        *,
        tenant_id: str = "default",
    ) -> None:
        """Delete every chunk belonging to ``document_id`` from its
        collection, then drop the in-memory registry entry.

        Filter-based delete on the cached vector store — single Qdrant
        round trip, no scroll/materialise of points first. Idempotent:
        deleting an already-deleted doc raises XragDocumentNotFound
        (registry is the source of truth).
        """
        effective_tenant = self._bound_tenant or tenant_id
        doc = self._client._doc_registry.get(document_id)
        if doc is None or doc.tenant_id != effective_tenant:
            raise XragDocumentNotFound(
                f"document {document_id!r} not found for tenant {effective_tenant!r}"
            )

        vs = self._client._get_vector_store(doc.collection)
        await asyncio.to_thread(
            vs.delete_by_filter,
            {"tenant_id": effective_tenant, "document_id": document_id},
        )
        # Remove from registry only after the delete succeeds — a half-
        # failed delete keeps the entry so the caller can retry.
        self._client._doc_registry.pop(document_id, None)

    async def index_chunks(
        self,
        chunks: Any,  # noqa: ARG002
        *,
        collection: str,  # noqa: ARG002
        tenant_id: str = "default",  # noqa: ARG002
        document_id: str | None = None,  # noqa: ARG002
        external_id: str | None = None,  # noqa: ARG002
        name: str | None = None,  # noqa: ARG002
        metadata: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> Document:
        raise NotImplementedError(f"documents.index_chunks {_BACKLOG_HINT}")

    async def export_chunks(
        self,
        *,
        collection: str,  # noqa: ARG002
        document_id: str | None = None,  # noqa: ARG002
        tenant_id: str = "default",  # noqa: ARG002
        output: str | Path | None = None,  # noqa: ARG002
        include_embeddings: bool = False,  # noqa: ARG002
    ) -> Any:
        raise NotImplementedError(f"documents.export_chunks {_BACKLOG_HINT}")

    # -------------------------------------------------------------- internals

    def _materialize_source(
        self,
        source: str | Path | bytes | BinaryIO,
        tenant_id: str,
        name: str | None,
    ) -> Path:
        """Return a Path to a file the parser can read. Spool bytes/file-
        like objects to ``upload_dir/<tenant>/`` first."""
        upload_dir = self._client._upload_dir / tenant_id
        upload_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(source, (str, Path)):
            p = Path(source)
            if not p.exists():
                raise XragValidationError(
                    f"source path does not exist: {p}", code="source_not_found"
                )
            return p

        if isinstance(source, (bytes, bytearray)):
            target = upload_dir / (name or f"upload_{uuid.uuid4().hex[:12]}.bin")
            target.write_bytes(bytes(source))
            return target

        # Treat as binary file-like.
        target = upload_dir / (name or f"upload_{uuid.uuid4().hex[:12]}.bin")
        with target.open("wb") as fh:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        return target
