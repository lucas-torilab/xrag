"""Export → validate → re-index round-trip.

``export_chunks`` writes a versioned JSON envelope; ``index_chunks``
reads the same shape — round-trip safety is part of the contract.
``validate_chunks_file`` is a standalone pre-flight check (no Qdrant or
embedding required), useful in CI lints or custom-chunker test suites.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xrag import Xrag, validate_chunks_file

SOURCE_COLLECTION = "ir_prechunked"  # populated by 05_index_chunks.py
TARGET_COLLECTION = "ir_prechunked_v2"
SNAPSHOT = Path("data/dev/xrag_examples/06_export_and_validate/snapshot.json")


async def main() -> None:
    client = Xrag(
        qdrant_path="data/dev/xrag_examples/06_export_and_validate/qdrant",
        generation="openai:gpt-4.1-nano",
    )
    try:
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

        doc = await client.documents.index_chunks(
            SNAPSHOT, collection=TARGET_COLLECTION
        )
        print(f"re-indexed {doc.chunk_count} chunks into {TARGET_COLLECTION}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
