from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config.models import AppConfig, RetrievalConfig
from src.core.common.ids import new_run_id
from src.core.reranker.base import BaseReranker
from src.core.retrieval.base import BaseRetriever

DEFAULT_RERANKER_CANDIDATES = 30
DEFAULT_TOP_K = 5


def resolve_output_dir(config: AppConfig, output_dir: Path | None) -> tuple[str, Path]:
    """Resolve the artifact output directory for a run.

    Args:
        config: Application config.
        output_dir: Optional explicit output directory override.

    Returns:
        Tuple of run id and resolved output directory path.
    """
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = output_dir.name
        return run_id, output_dir

    run_id = new_run_id(prefix=config.pipeline.name)
    resolved = config.pipeline.artifact_dir / run_id
    resolved.mkdir(parents=True, exist_ok=True)
    return run_id, resolved


def flatten_chunks(payload: Any) -> list[dict[str, Any]]:
    """Flatten a chunks.json payload into a single list of chunk dicts.

    Args:
        payload: Either a list of chunks or a doc_id-to-chunks mapping.

    Returns:
        A flat list of chunk dicts.
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        chunks: list[dict[str, Any]] = []
        for doc_chunks in payload.values():
            if isinstance(doc_chunks, list):
                chunks.extend(doc_chunks)
        return chunks
    raise ValueError("chunks.json must be a list of chunks or a doc_id-to-chunks mapping")


def resolve_retrieve_top_k(
    retrieval_config: RetrievalConfig,
) -> tuple[int, int]:
    """Resolve the retriever and final top_k for a (possibly reranked) retrieval stage.

    Args:
        retrieval_config: Retrieval config, optionally carrying a nested
            reranker block.

    Returns:
        Tuple of ``(retrieve_top_k, final_top_k)``. Without a reranker both
        equal ``options.top_k``. With a reranker, ``retrieve_top_k`` pulls
        the reranker's ``candidates`` (default 30) and ``final_top_k``
        trims to ``reranker.options.top_k`` or ``options.top_k``.
    """
    base_top_k = int(retrieval_config.options.get("top_k", DEFAULT_TOP_K))
    if retrieval_config.reranker is None:
        return base_top_k, base_top_k
    rr_opts = retrieval_config.reranker.options
    candidates = int(rr_opts.get("candidates", DEFAULT_RERANKER_CANDIDATES))
    final = int(rr_opts.get("top_k", base_top_k))
    return candidates, final


def run_retrieval(
    retriever: BaseRetriever,
    reranker: BaseReranker | None,
    query: str,
    retrieval_config: RetrievalConfig,
) -> list[dict[str, Any]]:
    """Run retrieve + optional rerank and return the final chunks.

    When ``reranker`` is None this is equivalent to ``retriever.retrieve()``
    with the user's configured options. When a reranker is present the
    retriever is asked for ``candidates`` chunks and the reranker trims to
    the final ``top_k``.
    """
    retrieve_top_k, final_top_k = resolve_retrieve_top_k(retrieval_config)
    if reranker is None:
        return retriever.retrieve(query, retrieval_config.options)
    retrieve_opts = {**retrieval_config.options, "top_k": retrieve_top_k}
    chunks = retriever.retrieve(query, retrieve_opts)
    return reranker.rerank(query, chunks, {"top_k": final_top_k})
