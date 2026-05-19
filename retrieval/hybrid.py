"""Reciprocal Rank Fusion (RRF) hybrid retrieval."""

from typing import List, Dict

RRF_K = 60


def reciprocal_rank_fusion(
    bm25_results: List[Dict],
    dense_results: List[Dict],
    top_k: int = 50,
) -> List[Dict]:
    """
    Fuse BM25 + dense rankings using RRF.
    rrf_score(doc) = sum(1 / (k + rank_i)) across all ranking systems.
    Preserves individual scores for downstream feature use.
    """
    scores: Dict[str, Dict] = {}

    for result in bm25_results:
        doc_id = result["doc_id"]
        if doc_id not in scores:
            scores[doc_id] = {"doc_id": doc_id, "rrf_score": 0.0}
        scores[doc_id]["rrf_score"] += 1.0 / (RRF_K + result["bm25_rank"])
        scores[doc_id]["bm25_score"] = result["bm25_score"]
        scores[doc_id]["bm25_rank"] = result["bm25_rank"]

    for result in dense_results:
        doc_id = result["doc_id"]
        if doc_id not in scores:
            scores[doc_id] = {"doc_id": doc_id, "rrf_score": 0.0}
        scores[doc_id]["rrf_score"] += 1.0 / (RRF_K + result["dense_rank"])
        scores[doc_id]["cosine_similarity"] = result["cosine_similarity"]
        scores[doc_id]["dense_rank"] = result["dense_rank"]

    # Fill missing fields for docs that only appeared in one ranker
    for doc_id, d in scores.items():
        d.setdefault("bm25_score", 0.0)
        d.setdefault("bm25_rank", len(bm25_results) + 1)
        d.setdefault("cosine_similarity", 0.0)
        d.setdefault("dense_rank", len(dense_results) + 1)

    ranked = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]

    for rrf_rank, item in enumerate(ranked, start=1):
        item["rrf_rank"] = rrf_rank

    return ranked
