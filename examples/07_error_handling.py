"""Handle xrag's typed exceptions.

Use this example when you want to map xrag failures into application
errors, HTTP responses, or user-facing validation messages.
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
            print("== Collection Not Found ==")
            print(f"message: {exc}")
            print(f"request_id: {exc.request_id}")

        # 2. Looking up a document the registry has never seen.
        try:
            await client.documents.get("doc_does_not_exist")
        except XragDocumentNotFound as exc:
            print("\n== Document Not Found ==")
            print(f"message: {exc}")

        # 3. Chunk validation — duplicate ids, oversize text, etc.
        bad = [
            Chunk(id="dup", text="first"),
            Chunk(id="dup", text="second"),
        ]
        try:
            await client.documents.index_chunks(bad, collection="errs")
        except XragChunksInvalid as exc:
            print("\n== Chunk Validation Errors ==")
            print(f"count: {len(exc.detail)}")
            for err in exc.detail:
                print(f"- chunk[{err.index}].{err.field}: {err.code}")

        # 4. Catch-all — every client error still inherits from XragError.
        try:
            await client.documents.index_chunks([], collection="errs")
        except XragValidationError as exc:
            print("\n== Validation Error ==")
            print(f"code: {exc.code}")
            print(f"message: {exc}")
        except XragError as exc:  # pragma: no cover — defensive
            print("\n== Other Xrag Error ==")
            print(f"type: {type(exc).__name__}")
            print(f"message: {exc}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
