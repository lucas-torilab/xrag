"""Export chunks from a collection to a JSON file.

This example writes a chunk export envelope, then prints it so you can
see the on-disk format.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from xrag import Chunk, Xrag

COLLECTION = "ir_export_demo"
OUT_DIR = Path("data/dev/xrag_examples/06b_export_chunks")
ENVELOPE_PATH = OUT_DIR / "chunks_export.json"


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            id="rev-fy23",
            text="Revenue for FY-23 was $12.4M, up 8% YoY.",
            metadata={"section_title": "Financial Highlights", "page": 4},
            chunk_type="section",
        ),
        Chunk(
            id="opex-fy23",
            text="Operating expenses grew 5% to $9.1M, driven by R&D headcount.",
            metadata={"section_title": "Operating Costs", "page": 5},
            chunk_type="section",
        ),
        Chunk(
            id="risk-supply",
            text="Supply chain disruptions in Q3 caused a 2-week shipping delay.",
            metadata={"section_title": "Risks", "page": 11},
            chunk_type="paragraph",
        ),
    ]


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = Xrag(
        qdrant_path=str(OUT_DIR / "qdrant"),
        generation="openai:gpt-4.1-nano",
    )
    try:
        # Seed a small collection so the example is self-contained.
        doc = await client.documents.index_chunks(
            _sample_chunks(),
            collection=COLLECTION,
            external_id="export-demo-v1",
        )
        print("== Indexed Chunks ==")
        print(f"document_id: {doc.id}")
        print(f"chunk_count: {doc.chunk_count}")

        # Export the whole collection to disk.
        out = await client.documents.export_chunks(
            collection=COLLECTION,
            output=ENVELOPE_PATH,
        )
        print("\n== Exported File ==")
        print(f"path: {out}")
        print(f"size_bytes: {out.stat().st_size}\n")

        # Show what landed on disk.
        print("=" * 60)
        print("Envelope Contents")
        print("=" * 60)
        # Re-pretty-print the stored JSON for readability.
        envelope = json.loads(out.read_text())
        print(json.dumps(envelope, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
