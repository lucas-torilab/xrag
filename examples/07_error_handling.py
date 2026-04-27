"""Typed error hierarchy.

Every ``Xrag`` operation raises from :class:`XragError`. Catch the base
for "any xrag op failed", or specific subclasses for fine-grained
handling (HTTP-status mapping in a wire layer, retry on transient
failures, surface chunk-validation errors to the user, ...).
"""

from __future__ import annotations

import asyncio

from xrag import (
    Chunk,
    Xrag,
    XragChunksInvalid,
    XragCollectionNotFound,
    XragDocumentNotFound,
    XragError,
    XragValidationError,
)


async def main() -> None:
    client = Xrag(
        qdrant_path="data/dev/xrag_examples/07_error_handling",
        generation="openai:gpt-4.1-nano",
    )
    try:
        # 1. Searching a collection that was never created.
        try:
            await client.retrievals.search(
                query="anything", collection="never_existed"
            )
        except XragCollectionNotFound as exc:
            print(f"collection_not_found: {exc}  request_id={exc.request_id}")

        # 2. Looking up a document the registry has never seen.
        try:
            await client.documents.get("doc_does_not_exist")
        except XragDocumentNotFound as exc:
            print(f"document_not_found: {exc}")

        # 3. Chunk validation — duplicate ids, oversize text, etc.
        bad = [
            Chunk(id="dup", text="first"),
            Chunk(id="dup", text="second"),
        ]
        try:
            await client.documents.index_chunks(bad, collection="errs")
        except XragChunksInvalid as exc:
            print(f"chunks_invalid ({len(exc.detail)} issue(s)):")
            for err in exc.detail:
                print(f"  chunk[{err.index}].{err.field}: {err.code}")

        # 4. Catch-all — anything else still inherits from XragError.
        try:
            await client.documents.index_chunks([], collection="errs")
        except XragValidationError as exc:
            print(f"validation_error: {exc.code}: {exc}")
        except XragError as exc:  # pragma: no cover — defensive
            print(f"other xrag error: {type(exc).__name__}: {exc}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
