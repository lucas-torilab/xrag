from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from src.config.models import EnrichmentConfig, ProviderConfig
from src.config.settings import get_settings
from src.core.embedding.base import BaseEmbedding
from src.core.embedding.factory import build_embedding
from src.core.enrichment.pipeline import run_enrichment_pipeline
from src.core.vector_store.base import BaseVectorStore
from src.core.vector_store.factory import build_vector_store
from src.models.result import IndexingResult
from src.pipelines.helpers import flatten_chunks

logger = logging.getLogger(__name__)


def _is_parent(chunk: dict[str, Any]) -> bool:
    """Return True if a chunk has children — i.e. it's a parent section root.

    RAGFlow's upstream skips vectors for parents (`available_int=0`) and serves
    them only as context expansion for child hits. We mirror that by excluding
    parents from the embed + vector-store path; the parent metadata remains in
    the chunks.json artifact for callers that need it.
    """
    child_ids = chunk.get("child_chunk_ids")
    return isinstance(child_ids, list) and len(child_ids) > 0


def _build_embed_text(chunk: dict[str, Any]) -> str:
    """Build the string passed to the embedding model for one chunk.

    Policy (tuned against the IR benchmark — see docs/BENCHMARK.md):
    - Prefer ``question_kwd`` if present (RAGFlow-exact: auto-generated
      questions replace content for embedding)
    - Otherwise use ``content_with_weight`` if set (post-enrichment)
    - Otherwise use raw ``content`` (includes heading, wrapped table
      context, etc. — the chunker already prepared a good embedding text)

    Heading prepend was tested and REVERTED: it diluted short chunks and
    hurt multi_hop faithfulness. The chunker's own ``content`` field
    already includes heading context where useful.
    """
    if chunk.get("question_kwd"):
        return "\n".join(chunk["question_kwd"])
    return chunk.get("content_with_weight") or chunk.get("content", "")


def run_indexing_pipeline(
    input_path: Path,
    embedding_config: ProviderConfig,
    vector_store_config: ProviderConfig,
    enrichment_config: EnrichmentConfig | None = None,
    tenant_id: str = "default",
) -> IndexingResult:
    """Embed and index chunks into a vector store.

    Args:
        input_path: Path to chunks.json from a chunk prepare run.
        embedding_config: Embedding provider config.
        vector_store_config: Vector store provider config.
        enrichment_config: Optional ordered enrichment config.
        tenant_id: Multi-tenant scope tag stamped on every chunk's
            payload. Retrieval filters on this; default ``"default"``
            for single-tenant setups.

    Returns:
        Structured indexing result.
    """
    payload = json.loads(input_path.read_text())
    chunks = flatten_chunks(payload)
    if enrichment_config is not None and enrichment_config.pipeline:
        chunks = run_enrichment_pipeline(chunks, enrichment_config)

    settings = get_settings()

    # Exclude parent chunks from the vector store — RAGFlow's available_int=0
    # pattern. Parents remain in the chunks.json artifact for context expansion.
    if settings.exclude_parents_from_index:
        chunks_for_vector = [c for c in chunks if not _is_parent(c)]
        skipped = len(chunks) - len(chunks_for_vector)
        if skipped:
            logger.info(
                "Excluding %d parent chunks from index (%d → %d)",
                skipped, len(chunks), len(chunks_for_vector),
            )
    else:
        chunks_for_vector = chunks

    embedding = build_embedding(embedding_config)
    vector_store = build_vector_store(vector_store_config)

    # Tag each persisted chunk with the embedding model used, so a later
    # retrieval run can detect index/query model drift and refuse to serve
    # stale vectors. See MVP 3 Gap 2b.
    model_tag = str(
        embedding_config.options.get("model") or embedding_config.provider
    )
    for chunk in chunks_for_vector:
        chunk["embedding_model"] = model_tag
        chunk["tenant_id"] = tenant_id

    texts = [_build_embed_text(chunk) for chunk in chunks_for_vector]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
    ) as progress:
        embeddings = _embed_with_progress(
            embedding, texts, embedding_config, progress, settings.embed_batch_size
        )
        _store_with_progress(
            vector_store, chunks_for_vector, embeddings, vector_store_config, progress,
            settings.store_batch_size,
        )

    collection_name = vector_store_config.options.get("collection_name", "default")

    return IndexingResult(
        input_path=str(input_path),
        chunk_count=len(chunks_for_vector),
        enrichment_steps=list(enrichment_config.pipeline) if enrichment_config is not None else [],
        embedding_provider=embedding_config.provider,
        vector_store_provider=vector_store_config.provider,
        collection_name=collection_name,
    )


def _embed_with_progress(
    embedding: BaseEmbedding,
    texts: list[str],
    config: ProviderConfig,
    progress: Progress,
    batch_size: int,
) -> list[list[float]]:
    """Embed texts in batches with a progress bar."""
    task = progress.add_task("Embedding chunks", total=len(texts))
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        batch_embeddings = embedding.embed_texts(batch, config.options)
        all_embeddings.extend(batch_embeddings)
        progress.update(task, advance=len(batch))

    return all_embeddings


def _store_with_progress(
    vector_store: BaseVectorStore,
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    config: ProviderConfig,
    progress: Progress,
    batch_size: int,
) -> None:
    """Store chunks in batches with a progress bar."""
    task = progress.add_task("Storing chunks", total=len(chunks))

    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_embeddings = embeddings[i : i + batch_size]
        vector_store.add_chunks(batch_chunks, batch_embeddings, config.options)
        progress.update(task, advance=len(batch_chunks))
