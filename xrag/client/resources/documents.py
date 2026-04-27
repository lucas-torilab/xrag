"""Documents resource — ``client.documents.*``.

Wraps :func:`xrag.pipelines.ingest.run_ingest` plus pre-chunked / scroll
/ delete paths for the high-level v0.2 client. Blocking work runs in a
worker thread via :func:`asyncio.to_thread`; results are converted into
:class:`xrag.models.document.Document` / :class:`Chunk` and cached in the
client's in-memory registry so :meth:`get` can resolve them later.

Methods: ``ingest``, ``get``, ``list_chunks``, ``delete``,
``index_chunks``, ``export_chunks``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import socket
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from xrag.config.models import SourceConfig
from xrag.errors import (
    XragArtifactsError,
    XragChunksInvalid,
    XragDocumentNotFound,
    XragError,
    XragValidationError,
)
from xrag.models.document import Chunk, ChunksPage, Document, DocumentStatus

if TYPE_CHECKING:
    from xrag.client.xrag import Xrag

logger = logging.getLogger(__name__)

# Page size for the scroll loop in export_chunks. Small enough to
# bound memory at ~256 chunks at any moment, large enough to amortise
# Qdrant round-trip overhead across pages.
_EXPORT_PAGE_SIZE = 256

# Batch size for embedding + storing in index_chunks. Matches OpenAI's
# practical safe maximum (2048 max, 100 for balanced throughput/memory).
_INDEX_EMBED_BATCH = 100

# Payload keys that appear on every Qdrant point and must NOT leak back
# into Chunk.metadata (they're already first-class fields on Chunk or
# scoped at the collection level).
_PAYLOAD_FIRST_CLASS = frozenset(
    {"chunk_id", "id", "content", "text", "tenant_id", "document_id", "doc_id"}
)


_LOCK_FILENAME = ".xrag_ingest.lock"


def _should_keep_artifacts(
    *, was_ephemeral: bool, keep: bool | None, success: bool
) -> bool:
    """Apply spec §5.4 cleanup matrix. Returns True if the dir is kept.

    | dir       | keep | success | failure |
    |-----------|------|---------|---------|
    | ephemeral | None | DELETE  | KEEP    |
    | ephemeral | True | KEEP    | KEEP    |
    | ephemeral | False| DELETE  | DELETE  |
    | explicit  | None | KEEP    | KEEP    |
    | explicit  | True | KEEP    | KEEP    |
    | explicit  | False| DELETE  | KEEP    |
    """
    if keep is True:
        return True
    if keep is False:
        if success:
            return False
        # On failure: ephemeral is wiped (caller asked for ephemeral),
        # explicit path is kept (caller owns it; xrag won't blow away
        # state they may want to inspect).
        return not was_ephemeral
    # keep is None — default policy
    if was_ephemeral:
        return not success  # keep on failure (debugging), delete on success
    return True  # explicit path: never auto-delete


@contextlib.contextmanager
def _ingest_lock(
    artifacts_dir: Path | None,
    *,
    document_id: str,
    source_name: str,
) -> Iterator[None]:
    """Per-artifacts-dir mutex for concurrent ingest runs.

    Atomically creates ``{artifacts_dir}/.xrag_ingest.lock`` with a JSON
    payload describing the current holder; raises
    :class:`XragArtifactsError` (``artifacts_path_collision``) if the
    file already exists. The file is removed on context exit (success
    or failure). When ``artifacts_dir`` is ``None``, this is a no-op —
    nothing on disk to collide on.
    """
    if artifacts_dir is None:
        yield
        return

    lock_path = artifacts_dir / _LOCK_FILENAME
    try:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        try:
            holder = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            holder = {}
        raise XragArtifactsError(
            f"another ingest is already running against {artifacts_dir}",
            code="artifacts_path_collision",
            detail=holder,
        ) from exc
    except OSError as exc:
        raise XragArtifactsError(
            f"failed to create lock file at {lock_path}: {exc}",
            code="artifacts_dir_unwritable",
        ) from exc

    try:
        from xrag import __version__ as xrag_version

        payload = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": datetime.now(UTC).isoformat(),
            "document_id": document_id,
            "source_name": source_name,
            "xrag_version": xrag_version,
        }
        os.write(fd, json.dumps(payload).encode("utf-8"))
    finally:
        os.close(fd)

    try:
        yield
    finally:
        # Best-effort cleanup — release on success and failure alike so
        # a crashed run doesn't permanently block the artifacts dir.
        with contextlib.suppress(OSError):
            lock_path.unlink(missing_ok=True)


def _chunk_to_payload(
    chunk: Chunk,
    *,
    tenant_id: str,
    document_id: str,
    model_tag: str | None,
) -> dict[str, Any]:
    """Convert a public :class:`Chunk` into the Qdrant payload dict."""
    payload: dict[str, Any] = {
        "chunk_id": chunk.id,
        "content": chunk.text,
        "tenant_id": tenant_id,
        "document_id": document_id,
    }
    payload.update(chunk.metadata)
    if chunk.chunk_type is not None:
        payload["chunk_type"] = chunk.chunk_type
    if chunk.parent_id is not None:
        payload["parent_chunk_id"] = chunk.parent_id
    if model_tag is not None:
        payload["embedding_model"] = model_tag
    return payload


def _embed_and_store(
    embedding: Any,
    vs: Any,
    chunks: list[Chunk],
    tenant_id: str,
    document_id: str,
    embed_opts: dict[str, Any],
    model_tag: str | None,
) -> int:
    """Batch-embed ``chunks`` then batch-upsert into ``vs``. Returns chunk count.

    Called inside ``asyncio.to_thread`` so blocking I/O (network round trips
    to OpenAI and Qdrant) doesn't stall the event loop.
    """
    texts = [c.text for c in chunks]
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), _INDEX_EMBED_BATCH):
        batch = texts[i : i + _INDEX_EMBED_BATCH]
        all_embeddings.extend(embedding.embed_texts(batch, embed_opts))

    payloads = [
        _chunk_to_payload(c, tenant_id=tenant_id, document_id=document_id, model_tag=model_tag)
        for c in chunks
    ]
    for i in range(0, len(payloads), _INDEX_EMBED_BATCH):
        vs.add_chunks(
            payloads[i : i + _INDEX_EMBED_BATCH],
            all_embeddings[i : i + _INDEX_EMBED_BATCH],
            {},
        )
    return len(chunks)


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
        keep_artifacts: bool | None = None,
    ) -> Document:
        """Ingest one document end-to-end and return its final state.

        Args:
            keep_artifacts: Cleanup-policy override per spec §5.4.
                ``None`` ⇒ default (ephemeral dirs deleted on success,
                kept on failure; explicit paths never auto-deleted).
                ``True`` ⇒ never auto-delete. ``False`` ⇒ delete on
                success (ephemeral dirs are deleted on failure too).
                When the dir is kept, ``Document.metadata['artifacts_dir']``
                holds the path; absent when the dir was cleaned up.
        """
        effective_tenant = self._bound_tenant or tenant_id
        document_id = "doc_" + uuid.uuid4().hex[:24]

        # Validate per-call enrichment override (None ⇒ client default).
        if enrichment is not None:
            self._client._validate_enrichment(enrichment)  # raises XragValidationError

        # Caller-supplied external_id must be unique within (tenant, collection)
        # in this client's in-process registry. Persistent uniqueness lives
        # in the wire-API consumer's registry — this is a best-effort guard.
        self._client._check_external_id_conflict(
            tenant_id=effective_tenant,
            collection=collection,
            external_id=external_id,
        )

        # Spool the source if needed — run_ingest needs a path on disk.
        source_path = await asyncio.to_thread(
            self._materialize_source,
            source,
            effective_tenant,
            name,
        )

        # Resolve once. Per-call temp dir means keep_artifacts cleanup
        # applies to this call alone; explicit path stays as-is.
        effective_artifacts_dir, was_ephemeral = self._client._resolve_artifact_dir(
            artifacts_dir
        )

        def _do() -> Document:
            from xrag.models.ingest import IngestRequest
            from xrag.pipelines.ingest import run_ingest

            cfg = self._client._build_app_config(
                tenant_id=effective_tenant,
                collection=collection,
                sources=[SourceConfig(path=source_path, doc_id=document_id)],
                doc_ids=[document_id],
                artifact_dir=effective_artifacts_dir,
                enrichment_override=enrichment,
            )
            with _ingest_lock(
                effective_artifacts_dir,
                document_id=document_id,
                source_name=source_path.name,
            ):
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

        success = False
        doc: Document | None = None
        try:
            doc = await asyncio.to_thread(_do)
            success = True
        finally:
            keep = _should_keep_artifacts(
                was_ephemeral=was_ephemeral, keep=keep_artifacts, success=success
            )
            if not keep:
                shutil.rmtree(effective_artifacts_dir, ignore_errors=True)
            elif success and doc is not None:
                # Annotate the returned doc so callers can locate the
                # preserved artifacts without remembering their input.
                # Per spec §5.4 — only set when kept.
                doc.metadata = {
                    **doc.metadata,
                    "artifacts_dir": str(effective_artifacts_dir),
                }

        # New chunks landed in the collection — drop the stale BM25 cache.
        self._client._invalidate_retrievers(collection)
        return doc  # type: ignore[return-value]
        # New chunks landed in the collection — drop the stale BM25 cache.
        self._client._invalidate_retrievers(collection)
        return doc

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
        # Cached BM25 corpus still references the deleted points.
        self._client._invalidate_retrievers(doc.collection)

    async def index_chunks(
        self,
        chunks: list[Chunk] | str | Path,
        *,
        collection: str,
        tenant_id: str = "default",
        document_id: str | None = None,
        external_id: str | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        """Index pre-chunked data into a collection.

        Validates the input, batch-embeds texts via the cached embedding
        provider, and batch-upserts into Qdrant. Returns a :class:`Document`
        with ``status=READY`` registered in this client's in-memory registry.

        Args:
            chunks: A list of :class:`Chunk` objects, a list of dicts with
                ``id``/``text`` keys, or a ``str``/``Path`` to a JSON
                envelope written by :meth:`export_chunks`.
            collection: Target collection name.
            tenant_id: Multi-tenant scope tag.
            document_id: Optional fixed id; auto-generated if absent.
            external_id: Caller-supplied external reference.
            name: Human-readable name stored on the returned Document.
            metadata: Additional metadata stored on the returned Document.

        Raises:
            XragChunksInvalid: Validation failed (duplicate ids, reserved
                metadata keys, missing required fields, …).
            XragValidationError: File not found or empty chunk list.
        """
        from xrag.models.chunks import validate_chunks, validate_chunks_file

        effective_tenant = self._bound_tenant or tenant_id

        # external_id collision check (in-process registry only — see
        # Xrag._check_external_id_conflict for caveats).
        self._client._check_external_id_conflict(
            tenant_id=effective_tenant,
            collection=collection,
            external_id=external_id,
        )

        # ---- 1. Load and validate -----------------------------------------
        if isinstance(chunks, (str, Path)):
            p = Path(chunks)
            if not p.exists():
                raise XragValidationError(
                    f"chunks file not found: {p}", code="source_not_found"
                )
            report = validate_chunks_file(p)
            if not report.ok:
                raise XragChunksInvalid(
                    f"chunks file failed validation with {len(report.errors)} error(s)",
                    detail=report.errors,
                )
            raw_payload = json.loads(p.read_text(encoding="utf-8"))
            raw_list = (
                raw_payload.get("chunks", raw_payload)
                if isinstance(raw_payload, dict)
                else raw_payload
            )
            chunk_list: list[Chunk] = [Chunk.model_validate(c) for c in raw_list]
        else:
            report = validate_chunks(chunks)
            if not report.ok:
                raise XragChunksInvalid(
                    f"chunks failed validation with {len(report.errors)} error(s)",
                    detail=report.errors,
                )
            chunk_list = [
                c if isinstance(c, Chunk) else Chunk.model_validate(c)
                for c in chunks
            ]

        if not chunk_list:
            raise XragValidationError("chunk list is empty", code="chunks_empty")

        # ---- 2. Resolve document_id ----------------------------------------
        doc_id = document_id or "doc_" + uuid.uuid4().hex[:24]

        # ---- 3. Cached provider lookup (cheap in event loop) ---------------
        embedding = self._client._get_embedding()
        vs = self._client._get_vector_store(collection)
        embed_cfg = self._client._embedding_cfg
        embed_opts: dict[str, Any] = dict(embed_cfg.options) if embed_cfg else {}
        model_tag: str | None = None
        if embed_cfg:
            raw_model = embed_cfg.options.get("model")
            model_tag = f"{raw_model}" if isinstance(raw_model, str) else embed_cfg.provider

        # ---- 4. Embed + store in worker thread (blocking I/O) --------------
        chunk_count = await asyncio.to_thread(
            _embed_and_store,
            embedding,
            vs,
            chunk_list,
            effective_tenant,
            doc_id,
            embed_opts,
            model_tag,
        )

        # ---- 5. Register and return ----------------------------------------
        now = datetime.now(UTC)
        doc = Document(
            id=doc_id,
            tenant_id=effective_tenant,
            collection=collection,
            name=name or f"chunks_{doc_id[:8]}",
            external_id=external_id,
            status=DocumentStatus.READY,
            chunk_count=chunk_count,
            created_at=now,
            updated_at=now,
            metadata=dict(metadata or {}),
        )
        self._client._doc_registry[doc_id] = doc
        # New chunks landed in the collection — drop the stale BM25 cache.
        self._client._invalidate_retrievers(collection)
        return doc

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
