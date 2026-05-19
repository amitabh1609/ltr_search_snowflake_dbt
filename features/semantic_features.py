"""Semantic query-doc features computed at query time (cross-encoder OFFLINE only)."""

from typing import Optional


def compute_semantic_features(
    cosine_similarity: float,
    dense_rank: int,
    cross_encoder_score: Optional[float] = None,
) -> dict:
    """
    cosine_similarity: BGE-large cosine score from Qdrant
    dense_rank: rank in dense results
    cross_encoder_score: pre-computed offline; None at serving time (excluded from live features)
    """
    dense_rank_norm = 1.0 / dense_rank if dense_rank > 0 else 0.0

    feats = {
        "bge_cosine_similarity": float(cosine_similarity),
        "dense_rank_norm": dense_rank_norm,
    }
    if cross_encoder_score is not None:
        feats["cross_encoder_score"] = float(cross_encoder_score)
    return feats
