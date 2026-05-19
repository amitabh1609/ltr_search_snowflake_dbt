"""
Orchestrates retrieval + reranking pipeline.
BM25 and Qdrant run concurrently via asyncio.gather().
Falls back to RRF results if LambdaMART raises or times out.
"""

import asyncio
import logging
import time
import pickle
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb

from retrieval.bm25 import BM25Index, get_index
from retrieval.dense import DenseIndex, get_dense_index
from retrieval.hybrid import reciprocal_rank_fusion
from features.build_features import build_feature_row, get_doc_features

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
MODELS_DIR = Path(__file__).parent.parent / "models"

_model: Optional[lgb.Booster] = None
_ce_scores: Optional[Dict] = None
_startup_time: Optional[float] = None


def load_all():
    """Load all indexes and model at startup. Logs startup time."""
    global _model, _ce_scores, _startup_time
    t0 = time.perf_counter()

    logger.info("Loading BM25 index...")
    get_index()

    logger.info("Loading dense index...")
    get_dense_index()

    logger.info("Loading doc features cache...")
    get_doc_features()

    logger.info("Loading LightGBM model...")
    model_path = MODELS_DIR / "lambdamart_best.txt"
    _model = lgb.Booster(model_file=str(model_path))

    ce_path = DATA_DIR / "cross_encoder_scores.pkl"
    if ce_path.exists():
        with open(ce_path, "rb") as f:
            _ce_scores = pickle.load(f)
        logger.info(f"Loaded {len(_ce_scores)} cross-encoder scores (training use only)")

    elapsed = (time.perf_counter() - t0) * 1000
    _startup_time = elapsed
    logger.info(f"Startup complete in {elapsed:.0f}ms")


def get_model() -> lgb.Booster:
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_all() first.")
    return _model


async def _bm25_search_async(query: str, top_k: int) -> List[Dict]:
    """Run BM25 in a thread pool to keep async loop free."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: get_index().search(query, top_k=top_k))


async def _dense_search_async(query: str, top_k: int) -> List[Dict]:
    """Run dense search in a thread pool."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: get_dense_index().search(query, top_k=top_k))


async def retrieve_candidates(query: str, top_k: int = 50) -> tuple:
    """Run BM25 + dense concurrently, then fuse with RRF."""
    try:
        bm25_results, dense_results = await asyncio.wait_for(
            asyncio.gather(
                _bm25_search_async(query, top_k),
                _dense_search_async(query, top_k),
            ),
            timeout=0.5,
        )
    except asyncio.TimeoutError:
        logger.warning("Retrieval timeout — returning partial BM25 results")
        bm25_results = get_index().search(query, top_k=top_k)
        dense_results = []

    fused = reciprocal_rank_fusion(bm25_results, dense_results, top_k=top_k)
    return fused, bm25_results, dense_results


def rerank(query: str, fused: List[Dict], bm25_map: Dict, dense_map: Dict) -> List[Dict]:
    """Apply LambdaMART to fused candidates. Returns reranked list with scores."""
    model = get_model()
    bm25_index = get_index()
    doc_features_cache = get_doc_features()
    doc_map = {d["doc_id"]: d for d in bm25_index.get_all_docs()}

    rows = []
    for cand in fused:
        doc_id = cand["doc_id"]
        doc = doc_map.get(doc_id, {"doc_id": doc_id, "title": "", "content": ""})
        bm25_r = bm25_map.get(doc_id, {"bm25_score": 0.0, "bm25_rank": 50})
        dense_r = dense_map.get(doc_id, {"cosine_similarity": 0.0, "dense_rank": 50})

        row = build_feature_row(
            query=query, doc=doc,
            bm25_score=bm25_r["bm25_score"], bm25_rank=bm25_r["bm25_rank"],
            cosine_similarity=dense_r["cosine_similarity"], dense_rank=dense_r["dense_rank"],
            cross_encoder_score=None,
            doc_features_cache=doc_features_cache,
        )
        row["doc_id"] = doc_id
        rows.append(row)

    df = pd.DataFrame(rows)
    feat_cols = [c for c in model.feature_name() if c in df.columns]
    scores = model.predict(df[feat_cols].values.astype(np.float32))

    order = np.argsort(scores)[::-1]
    result = []
    for new_rank, i in enumerate(order, start=1):
        cand = fused[i].copy()
        cand["reranker_score"] = float(scores[i])
        cand["reranker_rank"] = new_rank
        cand["feature_row"] = rows[i]
        result.append(cand)
    return result


def build_explanation(feature_row: Dict, model: lgb.Booster) -> Dict:
    """Build feature contribution explanation for one result."""
    numeric_feats = {
        k: round(float(v), 4)
        for k, v in feature_row.items()
        if k != "doc_id" and isinstance(v, (int, float))
    }
    top_features = dict(
        sorted(numeric_feats.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
    )

    # Feature importance from model
    importance = model.feature_importance(importance_type="gain")
    feat_names = model.feature_name()
    total = sum(importance) or 1
    importance_weights = {
        feat_names[i]: round(importance[i] / total, 4)
        for i in np.argsort(importance)[::-1][:5]
    }

    return {
        "top_features": dict(list(top_features.items())[:5]),
        "feature_importance_weights": importance_weights,
    }


async def rank(query: str, top_k: int = 10, explain: bool = False, candidate_k: int = 50) -> Dict:
    """
    Full pipeline: retrieve → rerank → (optionally) explain.
    Falls back to RRF if reranker fails or times out.
    """
    t0 = time.perf_counter()
    fallback_used = False

    fused, bm25_results, dense_results = await retrieve_candidates(query, top_k=candidate_k)
    bm25_map = {r["doc_id"]: r for r in bm25_results}
    dense_map = {r["doc_id"]: r for r in dense_results}

    try:
        reranked = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(
                None, lambda: rerank(query, fused, bm25_map, dense_map)
            ),
            timeout=0.2,
        )
    except Exception as e:
        logger.warning(f"Reranker fallback: {e}")
        fallback_used = True
        reranked = [
            {**c, "reranker_score": c.get("rrf_score", 0.0), "reranker_rank": i + 1, "feature_row": {}}
            for i, c in enumerate(fused)
        ]

    bm25_index = get_index()
    doc_map = {d["doc_id"]: d for d in bm25_index.get_all_docs()}
    model = get_model() if not fallback_used else None

    results = []
    for item in reranked[:top_k]:
        doc_id = item["doc_id"]
        doc = doc_map.get(doc_id, {})

        content = doc.get("content", "")
        snippet = content[:200].strip() + ("..." if len(content) > 200 else "")

        result = {
            "rank": item["reranker_rank"],
            "doc_id": doc_id,
            "title": doc.get("title", ""),
            "snippet": snippet,
            "section_type": doc.get("section_type", ""),
            "source_system": doc.get("source_system", ""),
            "url": doc.get("url", ""),
            "reranker_score": item["reranker_score"],
            "stage1_scores": {
                "bm25_score": item.get("bm25_score", 0.0),
                "cosine_similarity": item.get("cosine_similarity", 0.0),
                "rrf_score": item.get("rrf_score", 0.0),
            },
        }

        if explain and model and item.get("feature_row"):
            result["explanation"] = build_explanation(item["feature_row"], model)

        results.append(result)

    latency_ms = (time.perf_counter() - t0) * 1000

    return {
        "query": query,
        "latency_ms": round(latency_ms, 2),
        "results": results,
        "fallback_used": fallback_used,
    }
