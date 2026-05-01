"""Verify Xrag supports sync and async context-manager protocols.

Both protocols call close() on exit so callers can drop the
client = Xrag(...); try: ...; finally: client.close() boilerplate.
"""

from __future__ import annotations

import asyncio

from xrag import Xrag


def _client() -> Xrag:
    return Xrag(
        qdrant_url="http://localhost:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
        reranker=None,
        tracing=None,
    )


def test_sync_context_manager_calls_close_on_exit() -> None:
    client = _client()
    closed = {"value": False}
    original_close = client.close

    def tracking_close() -> None:
        closed["value"] = True
        original_close()

    client.close = tracking_close  # type: ignore[method-assign]
    with client as bound:
        assert bound is client
    assert closed["value"] is True


def test_async_context_manager_calls_close_on_exit() -> None:
    client = _client()
    closed = {"value": False}
    original_close = client.close

    def tracking_close() -> None:
        closed["value"] = True
        original_close()

    client.close = tracking_close  # type: ignore[method-assign]

    async def run() -> None:
        async with client as bound:
            assert bound is client

    asyncio.run(run())
    assert closed["value"] is True


def test_async_context_manager_calls_close_on_exception() -> None:
    client = _client()
    closed = {"value": False}
    original_close = client.close

    def tracking_close() -> None:
        closed["value"] = True
        original_close()

    client.close = tracking_close  # type: ignore[method-assign]

    async def run() -> None:
        try:
            async with client:
                raise RuntimeError("boom")
        except RuntimeError:
            pass

    asyncio.run(run())
    assert closed["value"] is True
