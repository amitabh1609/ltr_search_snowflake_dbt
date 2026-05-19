"""Pydantic request/response models for the ranking API."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class RankRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=10, ge=1, le=100)
    explain: bool = False


class Stage1Scores(BaseModel):
    bm25_score: float
    cosine_similarity: float
    rrf_score: float


class Explanation(BaseModel):
    top_features: Dict[str, float]
    feature_importance_weights: Dict[str, float]


class RankedResult(BaseModel):
    rank: int
    doc_id: str
    title: str
    snippet: str
    section_type: str
    source_system: str
    url: str
    reranker_score: float
    stage1_scores: Stage1Scores
    explanation: Optional[Explanation] = None


class RankResponse(BaseModel):
    query: str
    latency_ms: float
    results: List[RankedResult]
    fallback_used: bool = False


class HealthResponse(BaseModel):
    status: str
    bm25_docs: int
    qdrant_docs: int
    model_loaded: bool


class MetricsResponse(BaseModel):
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_50: float
    ndcg_ci: Optional[float] = None


class EvaluateResponse(BaseModel):
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_50: float
    n_queries_evaluated: int
    latency_ms: float
