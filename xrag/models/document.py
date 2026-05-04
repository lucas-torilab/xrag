"""Public document and chunk types used by the v0.2 ``Xrag`` client.

These mirror the wire-API shapes in
``docs/sub-plans/api/apis_design.md`` and are designed to round-trip
through the chunks-JSON envelope format used by ``index_chunks`` /
``export_chunks``.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr


class DocumentStatus(StrEnum):
    """Ingest pipeline state machine (matches the wire API)."""

    PENDING = "pending"
    PARSING = "parsing"
    CHUNKING = "chunking"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class Document(BaseModel):
    """Status + metadata for one ingested (or being-ingested) document.

    Returned by ``client.documents.ingest`` / ``client.documents.get``.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    id: str
    tenant_id: str
    collection: str
    name: str
    external_id: str | None = None
    status: DocumentStatus = DocumentStatus.PENDING
    current_stage: str | None = None
    current_stage_progress_pct: int = 0
    chunk_count: int | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkMetadata(BaseModel):
    """Typed chunk metadata with room for provider-specific extras."""

    model_config = ConfigDict(extra="allow")

    heading_path: list[str] | None = None
    page_number: StrictInt | None = None
    source_element_ids: list[StrictStr] | None = None
    chunk_strategy: StrictStr | None = None
    table_html: StrictStr | None = None
    table_text: StrictStr | None = None
    table_text_markdown: StrictStr | None = None
    pre_text: StrictStr | None = None
    post_text: StrictStr | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return metadata as a plain dict without ``None`` values."""
        return self.model_dump(exclude_none=True)

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]

    def __contains__(self, key: object) -> bool:
        return key in self.as_dict()

    def get(self, key: str, default: Any = None) -> Any:
        """Return a metadata value by key, mirroring ``dict.get``."""
        return self.as_dict().get(key, default)

    def keys(self):  # type: ignore[override]
        """Return metadata keys, mirroring ``dict.keys``."""
        return self.as_dict().keys()

    def items(self):  # type: ignore[override]
        """Return metadata items, mirroring ``dict.items``."""
        return self.as_dict().items()

    def __iter__(self):
        return iter(self.as_dict())

    def __len__(self) -> int:
        return len(self.as_dict())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, dict):
            return self.as_dict() == other
        return super().__eq__(other)


class Chunk(BaseModel):
    """Public chunk shape — what ``index_chunks`` accepts and
    ``export_chunks`` writes.

    Reserved metadata keys (auto-injected by xrag if absent):
    ``tenant_id``, ``document_id``, ``chunk_id``.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=128)
    doc_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=32 * 1024)
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    parent_id: str | None = None
    child_ids: list[str] = Field(default_factory=list)
    chunk_type: str | None = None


class ChunksPage(BaseModel):
    """Paginated chunks listing — returned by ``documents.list_chunks``."""

    model_config = ConfigDict(extra="forbid")

    chunks: list[Chunk] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int | None = None
