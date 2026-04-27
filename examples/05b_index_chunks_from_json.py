"""Index a chunks JSON file produced by xrag's functional ingest pipeline.

Companion to ``05_index_chunks.py`` — the only difference is the input
shape. ``documents.index_chunks`` accepts a path to *any* xrag-flavored
chunks JSON: the v0.2 envelope, a bare list, or the functional pipeline's
multi-doc dict (``{"<doc_id>": [...], ...}``). Internal field names
(``chunk_id`` / ``content`` / ``parent_chunk_id``) are aliased onto the
public ``Chunk`` shape, and section parents are filtered to match
MVP 3's ``exclude_parents_from_index=true`` invariant.

If you need the converted ``list[Chunk]`` for any other reason — pass it
to a custom indexer, inspect it, write your own filter — use
:func:`xrag.chunks_from_internal_json`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xrag import Xrag, XragChunksInvalid

# A real MVP 3 run artifact. Substitute any chunked/chunks.json from a
# functional ingest run; index_chunks handles every supported shape.
MVP3_CHUNKS_FILE = Path(
    "data/dev/ir_document/"
    "rag-ir-mvp3-all-docs_20260426T155109Z_0c6211a1/chunked/chunks.json"
)
COLLECTION = "ir_prechunked_mvp3"
QDRANT_PATH = "data/dev/xrag_examples/05b_index_chunks_from_json"


async def main() -> None:
    if not MVP3_CHUNKS_FILE.exists():
        raise SystemExit(
            f"chunks file not found: {MVP3_CHUNKS_FILE}\n"
            "Run an MVP 3 ingest first or point this script at any other "
            "chunked/chunks.json under data/dev/ir_document/."
        )

    client = Xrag(
        qdrant_path=QDRANT_PATH,
        generation="openai:gpt-4.1-nano",
    )
    try:
        try:
            doc = await client.documents.index_chunks(
                MVP3_CHUNKS_FILE,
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
            heading = (hit.metadata.get("heading_path") or [""])[-1] or "?"
            print(f"  {hit.score:.3f}  [{heading[:40]}]  {hit.text[:80]}…")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
