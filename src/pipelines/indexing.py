from __future__ import annotations

import json
import logging
from pathlib import Path

from src.config.models import ProviderConfig
from src.core.embedding.factory import build_embedding
from src.core.vector_store.factory import build_vector_store
from src.models.result import IndexingResult
from src.pipelines.helpers import flatten_chunks

logger = logging.getLogger(__name__)


def run_indexing_pipeline(
    input_path: Path,
    embedding_config: ProviderConfig,
    vector_store_config: ProviderConfig,
) -> IndexingResult:
    """Embed and index chunks into a vector store.

    Args:
        input_path: Path to chunks.json from a chunk prepare run.
        embedding_config: Embedding provider config.
        vector_store_config: Vector store provider config.

    Returns:
        Structured indexing result.
    """
    payload = json.loads(input_path.read_text())
    chunks = flatten_chunks(payload)

    embedding = build_embedding(embedding_config)
    vector_store = build_vector_store(vector_store_config)

    texts = [chunk.get("content", "") for chunk in chunks]
    logger.info("Embedding %d chunks with provider=%s", len(texts), embedding_config.provider)
    embeddings = embedding.embed_texts(texts, embedding_config.options)

    logger.info("Storing %d chunks in provider=%s", len(chunks), vector_store_config.provider)
    stored = vector_store.add_chunks(chunks, embeddings, vector_store_config.options)

    collection_name = vector_store_config.options.get("collection_name", "default")

    return IndexingResult(
        input_path=str(input_path),
        chunk_count=stored,
        embedding_provider=embedding_config.provider,
        vector_store_provider=vector_store_config.provider,
        collection_name=collection_name,
    )
