"""Convert internal chunk dicts (as produced by retriever providers)
into the public :class:`xrag.models.retrieval.ScoredChunk` model."""

from __future__ import annotations

from typing import Any, get_args

from xrag.models.retrieval import ScoredChunk, ScoreType

_VALID_SCORE_TYPES = frozenset(get_args(ScoreType))


def to_scored_chunk(payload: dict[str, Any], *, default_score_type: str = "hybrid") -> ScoredChunk:
    """Map a retriever-output dict to a :class:`ScoredChunk`.

    The internal payload schema across retriever providers is loosely
    standardised — keys we care about: ``chunk_id``, ``id``, ``doc_id``,
    ``document_id``, ``content`` / ``text``, ``score``, ``score_type``,
    ``metadata``. Anything not in the public ``ScoredChunk`` shape is
    preserved under ``metadata``.

    Qdrant payloads written by the ingest pipeline use ``content`` as the
    text key; ``text`` is accepted as a fallback so any provider already
    using the public-facing key keeps working.
    """
    chunk_id = str(payload.get("chunk_id") or payload.get("id") or "")
    document_id = str(payload.get("document_id") or payload.get("doc_id") or "")
    text = str(payload.get("content") or payload.get("text") or "")
    score = float(payload.get("score") or 0.0)
    score_type = payload.get("score_type") or default_score_type
    if score_type not in _VALID_SCORE_TYPES:
        score_type = "hybrid"

    base_metadata = dict(payload.get("metadata") or {})
    # Carry through useful sibling fields that aren't first-class on ScoredChunk.
    for k in ("section_title", "page_start", "page_end", "chunk_type", "parent_id"):
        if k in payload and k not in base_metadata:
            base_metadata[k] = payload[k]

    return ScoredChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        text=text,
        score=score,
        score_type=score_type,
        metadata=base_metadata,
    )
