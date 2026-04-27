"""Export chunks, validate them, then re-index them.

Use this example when you want to see the round-trip story for xrag's
chunk JSON format.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xrag import Chunk, Xrag, validate_chunks_file

SOURCE_COLLECTION = "ir_prechunked"
TARGET_COLLECTION = "ir_prechunked_v2"
ROOT = Path("data/dev/xrag_examples/06_export_and_validate")
SNAPSHOT = ROOT / "snapshot.json"


def _seed_chunks() -> list[Chunk]:
    return [
        Chunk(id="c1", text="Revenue grew 8% YoY to $12.4M.", metadata={"page": 4}),
        Chunk(id="c2", text="Opex grew 5% to $9.1M.", metadata={"page": 5}),
        Chunk(id="c3", text="Supply chain delays cost ~2 weeks in Q3.", metadata={"page": 11}),
    ]


async def main() -> None:
    client = Xrag(
        qdrant_path=str(ROOT / "qdrant"),
        generation="openai:gpt-4.1-nano",
    )
    try:
        await client.documents.index_chunks(_seed_chunks(), collection=SOURCE_COLLECTION)
        print("== Source Collection ==")
        print(f"collection: {SOURCE_COLLECTION}")

        out = await client.documents.export_chunks(
            collection=SOURCE_COLLECTION,
            output=SNAPSHOT,
        )
        print("\n== Exported Snapshot ==")
        print(f"path: {out}")

        report = validate_chunks_file(SNAPSHOT)
        if not report.ok:
            print("\n== Validation Errors ==")
            for err in report.errors:
                print(f"- chunk[{err.index}].{err.field}: {err.message}")
            raise SystemExit(1)
        print("\n== Validation ==")
        print(f"chunk_count: {report.chunk_count}")
        print(f"warnings: {len(report.warnings)}")

        # Re-index into a different collection in the same Qdrant store.
        doc = await client.documents.index_chunks(SNAPSHOT, collection=TARGET_COLLECTION)
        print("\n== Re-indexed Collection ==")
        print(f"collection: {TARGET_COLLECTION}")
        print(f"document_id: {doc.id}")
        print(f"chunk_count: {doc.chunk_count}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
