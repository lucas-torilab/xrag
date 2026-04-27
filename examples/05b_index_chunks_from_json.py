"""Index chunks from a JSON file on disk.

This is the file-based version of `05_index_chunks.py`. Use it when your
chunk data already exists as JSON, including output from xrag's
functional ingest pipeline.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xrag import Xrag, XragChunksInvalid

# Substitute any xrag-compatible chunks JSON file here.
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
            "Point this script at any compatible chunked/chunks.json file."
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
            print("== Validation Errors ==")
            for err in exc.detail[:10]:
                print(f"- chunk[{err.index}].{err.field}: {err.message} ({err.code})")
            raise

        print("== Indexed Chunks ==")
        print(f"document_id: {doc.id}")
        print(f"chunk_count: {doc.chunk_count}")

        result = await client.retrievals.search(
            query="What is the company's revenue and growth outlook?",
            collection=COLLECTION,
            top_k=5,
        )
        print("\n== Top Chunks ==")
        for hit in result.chunks:
            heading = (hit.metadata.get("heading_path") or [""])[-1] or "?"
            print(
                f"- score={hit.score:.3f}  "
                f"heading={heading[:40]!r}  text={hit.text[:80]}…"
            )
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
