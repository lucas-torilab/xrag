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
import json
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

# Page size for the scroll loop in export_chunks. Small enough to
# bound memory at ~256 chunks at any moment, large enough to amortise
# Qdrant round-trip overhead across pages.
_EXPORT_PAGE_SIZE = 256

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


def _chunk_from_payload(payload: dict[str, Any], *, include_embedding: bool = False) -> Chunk:
    """Map a Qdrant payload (as returned by scroll/query) into the
    public :class:`Chunk` shape.

    When ``include_embedding=True`` and the payload carries an
    ``__embedding__`` key (added by ``scroll(with_vectors=True)``), the
    vector is preserved under ``metadata.__embedding__`` so an
    ``index_chunks`` round trip can re-use it (though re-embedding is
    still cheap and what we recommend — see public-api spec §5.5.1).
    """
    metadata = {
        k: v
        for k, v in payload.items()
        if k not in _PAYLOAD_FIRST_CLASS and k != "__embedding__"
    }
    if include_embedding and "__embedding__" in payload:
        metadata["__embedding__"] = payload["__embedding__"]
    return Chunk(
        id=str(payload.get("chunk_id") or payload.get("id") or ""),
        text=str(payload.get("content") or payload.get("text") or ""),
        metadata=metadata,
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
        collection: str,
        document_id: str | None = None,
        tenant_id: str = "default",
        output: str | Path | None = None,
        include_embeddings: bool = False,
    ) -> list[Chunk] | Path:
        """Export every chunk in a collection (or one document) to memory
        or to a JSON envelope file.

        Performance / memory:
            Scrolls in pages of ``_EXPORT_PAGE_SIZE`` (256) chunks so RAM
            usage is bounded by page size, not by total collection size.
            File output is written to a sibling ``.tmp`` and atomically
            renamed at the end — partial writes leave the destination
            untouched.

        Round-trip safety:
            What this method writes is consumed verbatim by
            ``index_chunks``. Reserved payload keys are stripped from
            ``Chunk.metadata`` (see :func:`_chunk_from_payload`) so
            re-indexing doesn't double-inject ``tenant_id`` /
            ``document_id``.

        Args:
            collection: Required.
            document_id: Restrict export to this doc; ``None`` ⇒ entire
                collection (filtered by tenant_id).
            tenant_id: Multi-tenant filter, applied unconditionally.
            output: ``None`` ⇒ return ``list[Chunk]`` in memory.
                ``Path`` ⇒ write a JSON envelope and return the path.
            include_embeddings: Attach each chunk's embedding under
                ``metadata.__embedding__``. Off by default — vectors are
                large (~6 KB per 1536-dim float32 chunk).
        """
        effective_tenant = self._bound_tenant or tenant_id
        filter_dict: dict[str, Any] = {"tenant_id": effective_tenant}
        if document_id is not None:
            filter_dict["document_id"] = document_id

        vs = self._client._get_vector_store(collection)

        if output is None:
            return await asyncio.to_thread(
                self._scroll_to_list,
                vs,
                filter_dict,
                include_embeddings,
            )

        out_path = Path(output)
        return await asyncio.to_thread(
            self._scroll_to_file,
            vs,
            filter_dict,
            out_path,
            include_embeddings,
        )

    # ----------------------------------------------------------------- export internals

    @staticmethod
    def _scroll_to_list(
        vs: Any, filter_dict: dict[str, Any], include_embeddings: bool
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset: Any = None
        while True:
            payloads, offset = vs.scroll(
                filter=filter_dict,
                limit=_EXPORT_PAGE_SIZE,
                offset=offset,
                with_vectors=include_embeddings,
            )
            for p in payloads:
                chunks.append(_chunk_from_payload(p, include_embedding=include_embeddings))
            if offset is None:
                break
        return chunks

    def _scroll_to_file(
        self,
        vs: Any,
        filter_dict: dict[str, Any],
        out_path: Path,
        include_embeddings: bool,
    ) -> Path:
        """Stream-write the envelope JSON to a sibling ``.tmp`` then
        atomically rename. Memory stays at ~one page (256 chunks)."""
        from xrag import __version__ as xrag_version

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        embedding_model: str | None = None
        if include_embeddings and self._client._embedding_cfg is not None:
            model = self._client._embedding_cfg.options.get("model")
            if isinstance(model, str):
                embedding_model = f"{self._client._embedding_cfg.provider}:{model}"

        try:
            with tmp_path.open("w", encoding="utf-8") as f:
                f.write("{\n")
                f.write('  "schema_version": "1",\n')
                f.write(f'  "generated_by": "xrag@{xrag_version}",\n')
                f.write(f'  "embedding_model": {json.dumps(embedding_model)},\n')
                f.write(
                    f'  "exported_at": "{datetime.now(UTC).isoformat()}",\n'
                )
                f.write('  "chunks": [\n')

                offset: Any = None
                first = True
                count = 0
                while True:
                    payloads, offset = vs.scroll(
                        filter=filter_dict,
                        limit=_EXPORT_PAGE_SIZE,
                        offset=offset,
                        with_vectors=include_embeddings,
                    )
                    for p in payloads:
                        chunk = _chunk_from_payload(p, include_embedding=include_embeddings)
                        prefix = "    " if first else ",\n    "
                        f.write(prefix)
                        # model_dump_json is faster than json.dumps(model_dump())
                        f.write(chunk.model_dump_json())
                        first = False
                        count += 1
                    if offset is None:
                        break

                f.write("\n  ]\n}\n")
        except Exception:
            # Best-effort cleanup of the partial tmp file before re-raising.
            tmp_path.unlink(missing_ok=True)
            raise

        # Atomic rename — on POSIX this replaces the destination in one
        # syscall. Path.replace() is the documented portable form.
        tmp_path.replace(out_path)
        logger.debug("exported %d chunks to %s", count, out_path)
        return out_path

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
