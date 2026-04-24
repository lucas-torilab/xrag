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


def run_indexing_pipeline(
    input_path: Path,
    embedding_config: ProviderConfig,
    vector_store_config: ProviderConfig,
    enrichment_config: EnrichmentConfig | None = None,
) -> IndexingResult:
    """Embed and index chunks into a vector store.

    Args:
        input_path: Path to chunks.json from a chunk prepare run.
        embedding_config: Embedding provider config.
        vector_store_config: Vector store provider config.
        enrichment_config: Optional ordered enrichment config.

    Returns:
        Structured indexing result.
    """
    payload = json.loads(input_path.read_text())
    chunks = flatten_chunks(payload)
    if enrichment_config is not None and enrichment_config.pipeline:
        chunks = run_enrichment_pipeline(chunks, enrichment_config)

    embedding = build_embedding(embedding_config)
    vector_store = build_vector_store(vector_store_config)

    texts = [chunk.get("content_with_weight", chunk.get("content", "")) for chunk in chunks]

    settings = get_settings()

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
            vector_store, chunks, embeddings, vector_store_config, progress,
            settings.store_batch_size,
        )

    collection_name = vector_store_config.options.get("collection_name", "default")

    return IndexingResult(
        input_path=str(input_path),
        chunk_count=len(chunks),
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
