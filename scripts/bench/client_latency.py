#!/usr/bin/env python
"""Benchmark the v0.2 :class:`xrag.Xrag` client — retrieval & RAG latency.

Skips ingest. Assumes the mvp3 collection is already indexed at
``data/dev/ir_document/qdrant_db`` (run ``scripts/eval/ir_mvp3_all_docs.sh``
first if not).

Three phases per run:

1. **Cold provider construction** — time each cached-provider getter
   (``_get_embedding``, ``_get_vector_store``, ``_get_retriever``)
   individually. The retriever getter only constructs the wrapper —
   the expensive BM25 corpus build happens on the FIRST retrieve(),
   not at construction.

2. **First search** — runs the first ``client.retrievals.search`` call
   on a fresh collection. Includes the BM25 corpus build (scroll the
   whole collection, tokenize, BM25Okapi), one OpenAI embedding round
   trip for the query, and the actual hybrid search.

3. **Warm searches** — N–1 subsequent ``search`` calls. The retriever
   and BM25 index are now warm; cost ≈ embed(query) + Qdrant search +
   RRF fusion.

Optionally also runs the same cold/warm split for ``client.rag.ask``
(opt-in via ``--rag`` because it spends OpenAI generation tokens).

Usage::

    uv run python scripts/bench/client_latency.py
    uv run python scripts/bench/client_latency.py --n 20 --rag
    uv run python scripts/bench/client_latency.py --rerank

Requires ``OPENAI_API_KEY`` for query embedding (and generation, with
``--rag``). ``--rerank`` additionally requires ``COHERE_API_KEY``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

from xrag import Xrag

# Match xrag/config/settings.py — load credentials from the project .env.
load_dotenv()

QDRANT_PATH = "data/dev/ir_document/qdrant_db"
COLLECTION = "ir_document_mvp3_all_docs"
TENANT_ID = "dev"
TESTSET = Path("data/dev/ir_document/eval-llm-50-multi/testset.jsonl")


def _percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    s = sorted(data)
    k = int(round((len(s) - 1) * p))
    return s[k]


def _fmt_dist(times: list[float]) -> str:
    if not times:
        return "(no samples)"
    return (
        f"p50={statistics.median(times):7.1f} ms  "
        f"p95={_percentile(times, 0.95):7.1f} ms  "
        f"mean={statistics.mean(times):7.1f} ms  "
        f"max={max(times):7.1f} ms"
    )


def _load_queries(n: int) -> list[str]:
    queries: list[str] = []
    with TESTSET.open() as f:
        for line in f:
            queries.append(json.loads(line)["question"])
            if len(queries) >= n:
                break
    return queries


def _build_client(*, with_generation: bool, with_rerank: bool) -> Xrag:
    return Xrag(
        qdrant_path=QDRANT_PATH,
        embedding="openai:text-embedding-3-small",
        generation="openai:gpt-4.1-nano" if with_generation else None,
        reranker="cohere:rerank-v3.5" if with_rerank else None,
    )


async def _bench_search(client: Xrag, queries: list[str], *, top_k: int, rerank: bool) -> None:
    print(f"=== retrievals.search (n={len(queries)}, top_k={top_k}, rerank={rerank}) ===")

    # Phase 1: cold provider construction (excluding the lazy BM25 build).
    t0 = time.perf_counter()
    client._get_embedding()
    t_embed = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    client._get_vector_store(COLLECTION)
    t_vs = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    client._get_retriever(COLLECTION, hybrid=True)
    t_retr = (time.perf_counter() - t0) * 1000

    if rerank:
        t0 = time.perf_counter()
        client._get_reranker()
        t_rr = (time.perf_counter() - t0) * 1000
    else:
        t_rr = 0.0

    print("Cold provider construction:")
    print(f"  build embedding:        {t_embed:7.1f} ms")
    print(f"  build vector_store:     {t_vs:7.1f} ms")
    print(
        f"  build retriever:        {t_retr:7.1f} ms  (BM25 corpus is built on the first retrieve)"
    )
    if rerank:
        print(f"  build reranker:         {t_rr:7.1f} ms")
    cold_construct_total = t_embed + t_vs + t_retr + t_rr
    print(f"  TOTAL provider build:   {cold_construct_total:7.1f} ms")

    # Phase 2: first search — triggers BM25 corpus build (the big one).
    t0 = time.perf_counter()
    first = await client.retrievals.search(
        query=queries[0], collection=COLLECTION, tenant_id=TENANT_ID, top_k=top_k, rerank=rerank
    )
    t_first = (time.perf_counter() - t0) * 1000
    print(
        f"\nFirst search (BM25 corpus build + 1 embed + Qdrant search): "
        f"{t_first:7.1f} ms  ({len(first.chunks)} chunks)"
    )

    # Phase 3: warm searches.
    warm: list[float] = []
    for q in queries[1:]:
        t0 = time.perf_counter()
        await client.retrievals.search(
            query=q, collection=COLLECTION, tenant_id=TENANT_ID, top_k=top_k, rerank=rerank
        )
        warm.append((time.perf_counter() - t0) * 1000)

    if warm:
        print(f"Warm ({len(warm)} subsequent calls): {_fmt_dist(warm)}")
        warm_mean = statistics.mean(warm)
        print(f"\n  Cold-vs-warm ratio (first / warm-mean): {t_first / warm_mean:5.1f}×")
        print(
            f"  Provider-cache savings per call (vs no-cache): "
            f"~{cold_construct_total:.0f} ms (one-time-amortised across {len(warm) + 1} calls)"
        )

    # Phase 4: per-component breakdown of a warm search.
    # Times each leg of HybridRetriever.retrieve directly so we can see
    # where the warm budget actually goes (embed query, Qdrant search,
    # BM25 scoring, RRF fusion).
    print("\n--- Warm-search component breakdown ---")
    embedding = client._get_embedding()
    retriever = client._get_retriever(COLLECTION, hybrid=True)
    vector_store = client._get_vector_store(COLLECTION)

    t_embed_query: list[float] = []
    t_vector_query: list[float] = []
    t_bm25_score: list[float] = []
    t_rrf_fuse: list[float] = []
    t_total: list[float] = []

    from xrag.core.retrieval.hybrid import _rrf_fuse, _tokenize

    for q in queries[1:]:
        t_call = time.perf_counter()

        t0 = time.perf_counter()
        q_vec = embedding.embed_query(q, {})
        t_embed_query.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        vector_results = vector_store.query(
            q_vec, top_k=50, options={"filter": {"tenant_id": TENANT_ID}}
        )
        t_vector_query.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        # BM25 scoring against the warm corpus (already built).
        tokens = _tokenize(q)
        bm25_scores = retriever._bm25.get_scores(tokens) if retriever._bm25 else []
        bm25_top = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:50]
        bm25_ids = [retriever._bm25_chunks[i]["chunk_id"] for i in bm25_top]
        t_bm25_score.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        vector_ids = [c["chunk_id"] for c in vector_results]
        rrf = _rrf_fuse([vector_ids, bm25_ids], k=60)
        sorted(rrf, key=lambda cid: rrf[cid], reverse=True)[:top_k]
        t_rrf_fuse.append((time.perf_counter() - t0) * 1000)

        t_total.append((time.perf_counter() - t_call) * 1000)

    print(f"  embed_query   : {_fmt_dist(t_embed_query)}")
    print(f"  qdrant_query  : {_fmt_dist(t_vector_query)}")
    print(f"  bm25_score    : {_fmt_dist(t_bm25_score)}")
    print(f"  rrf_fuse      : {_fmt_dist(t_rrf_fuse)}")
    print(f"  total (sum)   : {_fmt_dist(t_total)}")


async def _bench_ask(client: Xrag, queries: list[str], *, top_k: int) -> None:
    print(f"\n=== rag.ask (n={len(queries)}, top_k={top_k}) ===")
    t0 = time.perf_counter()
    first = await client.rag.ask(
        query=queries[0], collection=COLLECTION, tenant_id=TENANT_ID, top_k=top_k
    )
    t_first = (time.perf_counter() - t0) * 1000
    print(f"First ask (cold + LLM call): {t_first:7.1f} ms  (model={first.model})")

    warm: list[float] = []
    for q in queries[1:]:
        t0 = time.perf_counter()
        await client.rag.ask(query=q, collection=COLLECTION, tenant_id=TENANT_ID, top_k=top_k)
        warm.append((time.perf_counter() - t0) * 1000)

    if warm:
        print(f"Warm ({len(warm)} subsequent calls): {_fmt_dist(warm)}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10, help="Total queries (1 cold + n-1 warm)")
    parser.add_argument("--rag", action="store_true", help="Also benchmark client.rag.ask")
    parser.add_argument("--rerank", action="store_true", help="Enable rerank=True on each search")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    if not Path(QDRANT_PATH).exists():
        raise SystemExit(f"{QDRANT_PATH} missing — run scripts/eval/ir_mvp3_all_docs.sh first")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY required (used for query embedding)")
    if args.rerank and not os.environ.get("COHERE_API_KEY"):
        raise SystemExit("--rerank requires COHERE_API_KEY")

    queries = _load_queries(args.n)
    if len(queries) < args.n:
        print(f"warn: only {len(queries)} queries available in testset")

    client = _build_client(with_generation=args.rag, with_rerank=args.rerank)
    await _bench_search(client, queries, top_k=args.top_k, rerank=args.rerank)

    if args.rag:
        # Fresh client so the ask phase starts cold rather than reusing
        # the search-phase warm caches.
        ask_client = _build_client(with_generation=True, with_rerank=args.rerank)
        await _bench_ask(ask_client, queries, top_k=args.top_k)


if __name__ == "__main__":
    asyncio.run(main())
