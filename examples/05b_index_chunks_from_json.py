"""Index a chunks JSON file produced by xrag's functional ingest pipeline.

Companion to ``05_index_chunks.py`` — the only difference is the input
shape. Here we point at the artifact a real MVP 3 ingest run wrote
under ``data/dev/ir_document/rag-ir-mvp3-all-docs_*/chunked/chunks.json``
and feed it into the high-level ``documents.index_chunks`` (which
expects the v0.2 envelope shape).

The functional pipeline writes a per-doc dict
(``{"<doc_id>": [chunks...]}``) with internal field names
(``chunk_id`` / ``content`` / ``parent_chunk_id``); the v0.2 client
expects the public envelope (``{"schema_version": "1", "chunks": [...]}``
with ``id`` / ``text`` / ``parent_id``). ``_to_envelope`` below is the
adapter — small enough to read in one go, and a useful template for
loading chunks from any other pipeline (LangChain, LlamaIndex, custom).

Parents (chunks with non-empty ``child_chunk_ids``) are filtered out to
match MVP 3's ``exclude_parents_from_index=true`` invariant — they're
the section roots used for context expansion, never indexed directly.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from xrag import Xrag, XragChunksInvalid

# A real MVP 3 run artifact. Substitute any chunked/chunks.json from a
# functional ingest run; the converter below handles either single-doc
# or multi-doc files.
MVP3_CHUNKS_FILE = Path(
    "data/dev/ir_document/"
    "rag-ir-mvp3-all-docs_20260426T155109Z_0c6211a1/chunked/chunks.json"
)
COLLECTION = "ir_prechunked_mvp3"

# v0.2 reserves these as first-class fields or auto-injected payload
# keys; metadata containing them fails validation.
_RESERVED = {"chunk_id", "id", "content", "text", "tenant_id", "document_id", "doc_id"}


def _to_envelope(raw: dict[str, list[dict[str, Any]]] | list[dict[str, Any]]) -> dict:
    """Adapt the functional pipeline's per-doc dict (or bare list) into a
    v0.2 envelope, filtering out section parents."""
    if isinstance(raw, dict):
        flat: list[dict[str, Any]] = [c for chunks in raw.values() for c in chunks]
    else:
        flat = list(raw)

    public_chunks: list[dict[str, Any]] = []
    for c in flat:
        # Skip parents — match MVP 3's exclude_parents_from_index=true.
        if c.get("child_chunk_ids"):
            continue
        meta = {k: v for k, v in c.items() if k not in _RESERVED and k not in {
            "chunk_type", "parent_chunk_id", "child_chunk_ids",
        }}
        public_chunks.append({
            "id": c["chunk_id"],
            "text": c["content"],
            "metadata": meta,
            "chunk_type": c.get("chunk_type"),
            "parent_id": c.get("parent_chunk_id"),
        })
    return {"schema_version": "1", "chunks": public_chunks}


async def main() -> None:
    if not MVP3_CHUNKS_FILE.exists():
        raise SystemExit(
            f"chunks file not found: {MVP3_CHUNKS_FILE}\n"
            "Run an MVP 3 ingest first or point this script at any other "
            "chunked/chunks.json under data/dev/ir_document/."
        )

    raw = json.loads(MVP3_CHUNKS_FILE.read_text())
    envelope = _to_envelope(raw)

    scratch_dir = Path("data/dev/xrag_examples/05b_index_chunks_from_json")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    envelope_path = scratch_dir / "envelope.json"
    envelope_path.write_text(json.dumps(envelope))
    print(f"converted {len(envelope['chunks'])} leaf chunks → {envelope_path}")

    client = Xrag(
        qdrant_path=str(scratch_dir / "qdrant"),
        generation="openai:gpt-4.1-nano",
    )
    try:
        try:
            doc = await client.documents.index_chunks(
                envelope_path,
                collection=COLLECTION,
                external_id="mvp3-all-docs-v1",
                name="MVP 3 all-docs (re-indexed from chunks.json)",
            )
        except XragChunksInvalid as exc:
            for err in exc.detail[:10]:
                print(f"  chunk[{err.index}].{err.field}: {err.message}  ({err.code})")
            raise

        print(f"indexed {doc.chunk_count} chunks → {doc.id}")

        result = await client.retrievals.search(
            query="What is the company's revenue and growth outlook?",
            collection=COLLECTION,
            top_k=5,
        )
        for hit in result.chunks:
            section = (hit.metadata.get("heading_path") or [""])[-1] or "?"
            print(f"  {hit.score:.3f}  [{section[:40]}]  {hit.text[:80]}…")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
