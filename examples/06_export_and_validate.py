"""Export → validate → re-index round-trip.

``export_chunks`` writes a versioned JSON envelope; ``index_chunks``
reads the same shape — round-trip safety is part of the contract.
``validate_chunks_file`` is a standalone pre-flight check (no Qdrant or
embedding required), useful in CI lints or custom-chunker test suites.

Self-contained: indexes a small set first, then runs the round-trip
against it. To run against your own data, replace ``_seed_chunks`` with
a path to an existing chunks JSON.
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

        out = await client.documents.export_chunks(
            collection=SOURCE_COLLECTION,
            output=SNAPSHOT,
        )
        print(f"exported snapshot to {out}")

        report = validate_chunks_file(SNAPSHOT)
        if not report.ok:
            for err in report.errors:
                print(f"  invalid chunk[{err.index}].{err.field}: {err.message}")
            raise SystemExit(1)
        print(
            f"validated {report.chunk_count} chunks "
            f"({len(report.warnings)} warnings)"
        )

        # Re-index into a DIFFERENT collection in the same Qdrant store.
        # Works because the underlying QdrantClient is shared per-Xrag —
        # two collections, one client, one local-file lock.
        doc = await client.documents.index_chunks(SNAPSHOT, collection=TARGET_COLLECTION)
        print(f"re-indexed {doc.chunk_count} chunks into {TARGET_COLLECTION}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
