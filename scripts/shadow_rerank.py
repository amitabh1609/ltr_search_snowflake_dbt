"""
Shadow reranking script — production deployment safety pattern.

Behavior:
  1. Run Stage 1 (BM25 + Dense → RRF) → these are the "live" results returned to caller
  2. Run Stage 2 (LambdaMART reranker) → these are "shadow" results logged silently
  3. Return ONLY Stage 1 results
  4. Log Stage 2 results to shadow_log.jsonl for offline analysis

This is how Netflix/LinkedIn safely validate new ranking models before full rollout.
The shadow model runs in parallel with the live system but never affects user-facing results.
Offline, you compare shadow vs live rankings to measure quality before promoting.
"""

import sys
import json
import time
import asyncio
import logging
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LOG_PATH = Path(__file__).parent.parent / "shadow_log.jsonl"


def log_shadow_event(event: dict):
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(event) + "\n")


async def shadow_rank(query: str, top_k: int = 10) -> list:
    """
    Returns Stage 1 (live) results only.
    Logs Stage 2 (shadow) results asynchronously.
    """
    from retrieval.bm25 import get_index
    from retrieval.dense import get_dense_index
    from retrieval.hybrid import reciprocal_rank_fusion
    from app.ranker_service import rerank

    t_start = time.perf_counter()

    bm25_index = get_index()
    dense_index = get_dense_index()

    # Stage 1: parallel retrieval + RRF fusion (live results)
    loop = asyncio.get_event_loop()
    bm25_results, dense_results = await asyncio.gather(
        loop.run_in_executor(None, lambda: bm25_index.search(query, top_k=50)),
        loop.run_in_executor(None, lambda: dense_index.search(query, top_k=50)),
    )
    fused = reciprocal_rank_fusion(bm25_results, dense_results, top_k=50)

    # Stage 1 order (what caller receives)
    stage1_order = [r["doc_id"] for r in fused[:top_k]]

    # Stage 2: shadow reranking (silent)
    t_shadow_start = time.perf_counter()
    try:
        bm25_map = {r["doc_id"]: r for r in bm25_results}
        dense_map = {r["doc_id"]: r for r in dense_results}
        reranked = rerank(query, fused, bm25_map, dense_map)
        stage2_order = [r["doc_id"] for r in reranked[:top_k]]
        shadow_latency_ms = (time.perf_counter() - t_shadow_start) * 1000
        shadow_error = None
    except Exception as e:
        stage2_order = []
        shadow_latency_ms = 0.0
        shadow_error = str(e)
        logger.warning(f"Shadow reranker failed: {e}")

    top1_changed = (stage1_order[:1] != stage2_order[:1]) if stage2_order else False

    # Log silently
    event = {
        "timestamp": datetime.utcnow().isoformat(),
        "query": query,
        "stage1_order": stage1_order,
        "stage2_order": stage2_order,
        "stage2_latency_ms": round(shadow_latency_ms, 2),
        "top1_changed": top1_changed,
        "shadow_error": shadow_error,
    }
    log_shadow_event(event)

    if top1_changed:
        logger.info(f"TOP-1 CHANGED: stage1={stage1_order[0]} → stage2={stage2_order[0]}")

    # Return only Stage 1 results
    return fused[:top_k]


async def main():
    from app.ranker_service import load_all
    load_all()

    test_queries = [
        "dbt incremental model unique key",
        "Snowflake warehouse cost optimization",
        "how to handle NULL values in FLATTEN",
        "dbt snapshot not capturing deletes",
        "Snowflake clustering key performance",
    ]

    logger.info(f"Running shadow rerank for {len(test_queries)} queries...")
    for query in test_queries:
        results = await shadow_rank(query, top_k=5)
        logger.info(f"Query: '{query}' → {len(results)} live results")

    logger.info(f"Shadow log written to {LOG_PATH}")

    # Show summary
    events = []
    with open(LOG_PATH) as f:
        for line in f:
            events.append(json.loads(line))

    top1_changed = sum(1 for e in events if e.get("top1_changed"))
    print(f"\nShadow log summary:")
    print(f"  Total queries logged: {len(events)}")
    print(f"  Top-1 position changed: {top1_changed}/{len(events)}")
    print(f"  Log path: {LOG_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
