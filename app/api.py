"""FastAPI application — search ranking service."""

import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from app.schemas import (
    RankRequest, RankResponse, RankedResult, Stage1Scores, Explanation,
    HealthResponse, MetricsResponse, EvaluateResponse,
)
from app.ranker_service import load_all, rank, get_index, get_dense_index

logger = logging.getLogger(__name__)
DATA_DIR = Path(__file__).parent.parent / "data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all()
    yield


app = FastAPI(
    title="Search Ranking API",
    description="Two-stage BM25+Dense retrieval → LambdaMART reranker for Snowflake/dbt docs",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    bm25_index = get_index()
    dense_index = get_dense_index()

    try:
        qdrant_count = dense_index.client.count(collection_name="docs").count
    except Exception:
        qdrant_count = 0

    return HealthResponse(
        status="ok",
        bm25_docs=len(bm25_index.get_all_docs()),
        qdrant_docs=qdrant_count,
        model_loaded=True,
    )


@app.post("/rank", response_model=RankResponse)
async def rank_endpoint(request: RankRequest):
    result = await rank(
        query=request.query,
        top_k=request.top_k,
        explain=request.explain,
    )

    results = []
    for r in result["results"]:
        explanation = None
        if request.explain and r.get("explanation"):
            explanation = Explanation(
                top_features=r["explanation"]["top_features"],
                feature_importance_weights=r["explanation"]["feature_importance_weights"],
            )
        results.append(RankedResult(
            rank=r["rank"],
            doc_id=r["doc_id"],
            title=r["title"],
            snippet=r["snippet"],
            section_type=r["section_type"],
            source_system=r["source_system"],
            url=r["url"],
            reranker_score=r["reranker_score"],
            stage1_scores=Stage1Scores(**r["stage1_scores"]),
            explanation=explanation,
        ))

    return RankResponse(
        query=result["query"],
        latency_ms=result["latency_ms"],
        results=results,
        fallback_used=result["fallback_used"],
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    baseline_path = DATA_DIR / "baseline_eval.json"
    if not baseline_path.exists():
        raise HTTPException(status_code=503, detail="Baseline eval not computed yet")
    with open(baseline_path) as f:
        data = json.load(f)
    return MetricsResponse(
        ndcg_at_10=data["ndcg_at_10"],
        mrr_at_10=data["mrr_at_10"],
        recall_at_50=data["recall_at_50"],
    )


@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate():
    """Run a mini-benchmark on 10 queries and return current metrics."""
    import csv
    import asyncio

    t0 = time.perf_counter()
    queries = []
    with open(DATA_DIR / "queries.csv") as f:
        for row in csv.DictReader(f):
            queries.append(row)
    queries = queries[:10]

    labels = {}
    with open(DATA_DIR / "relevance_labels.csv") as f:
        for row in csv.DictReader(f):
            qid = row["query_id"]
            if qid not in labels:
                labels[qid] = {}
            labels[qid][row["doc_id"]] = int(row["label"])

    from evaluation.metrics import ndcg_at_k, mrr_at_k, recall_at_k

    ndcg_scores, mrr_scores, recall_scores = [], [], []
    for q in queries:
        qid = q["query_id"]
        if qid not in labels:
            continue
        doc_labels = labels[qid]
        relevant_ids = [did for did, lab in doc_labels.items() if lab >= 2]

        result = await rank(query=q["query_text"], top_k=10)
        retrieved = [r["doc_id"] for r in result["results"]]
        rel_scores = [doc_labels.get(did, 0) for did in retrieved]

        ndcg_scores.append(ndcg_at_k(rel_scores, k=10))
        mrr_scores.append(mrr_at_k(rel_scores, k=10))
        recall_scores.append(recall_at_k(retrieved, relevant_ids, k=50))

    latency_ms = (time.perf_counter() - t0) * 1000

    return EvaluateResponse(
        ndcg_at_10=sum(ndcg_scores) / max(len(ndcg_scores), 1),
        mrr_at_10=sum(mrr_scores) / max(len(mrr_scores), 1),
        recall_at_50=sum(recall_scores) / max(len(recall_scores), 1),
        n_queries_evaluated=len(ndcg_scores),
        latency_ms=round(latency_ms, 2),
    )
