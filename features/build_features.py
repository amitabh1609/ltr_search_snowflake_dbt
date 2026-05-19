"""
Main feature matrix builder.
Combines pre-computed document features with runtime query-doc features.
Guarantees: no NaN values, fixed column order, warns on any imputation.
"""

import logging
import pickle
import warnings
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd

from features.lexical_features import compute_lexical_features
from features.semantic_features import compute_semantic_features
from features.structural_features import compute_structural_features
from features.content_features import compute_content_features

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"

FEATURE_COLUMNS = [
    # Lexical
    "bm25_score",
    "bm25_rank_norm",
    "query_token_overlap",
    "title_token_overlap",
    "exact_phrase_match",
    "query_length_tokens",
    "query_is_question",
    # Semantic
    "bge_cosine_similarity",
    "dense_rank_norm",
    "cross_encoder_score",  # 0.0 at serving time when not available
    # Structural
    "section_type_encoded",
    "heading_depth",
    "chunk_position",
    "url_depth",
    "source_system_encoded",
    # Content
    "has_code_block",
    "has_table",
    "doc_length_tokens",
    "contains_config_keyword",
    "doc_recency_days",
    # Interaction
    "bm25_x_cosine",
    "lexical_semantic_diff",
]

NUMERIC_MEDIANS: Dict[str, float] = {}  # populated on first build


def _load_doc_features(path: Path = DATA_DIR / "doc_features.pkl") -> Dict:
    with open(path, "rb") as f:
        return pickle.load(f)


_doc_features_cache: Optional[Dict] = None


def get_doc_features() -> Dict:
    global _doc_features_cache
    if _doc_features_cache is None:
        _doc_features_cache = _load_doc_features()
    return _doc_features_cache


def build_feature_row(
    query: str,
    doc: Dict,
    bm25_score: float,
    bm25_rank: int,
    cosine_similarity: float,
    dense_rank: int,
    cross_encoder_score: Optional[float] = None,
    doc_features_cache: Optional[Dict] = None,
) -> Dict:
    """Build one feature row for a (query, doc) pair."""
    if doc_features_cache is None:
        doc_features_cache = get_doc_features()

    precomputed = doc_features_cache.get(doc["doc_id"], {})

    lex = compute_lexical_features(
        query, doc.get("title", ""), doc.get("content", ""),
        bm25_score, bm25_rank, 50,
    )
    sem = compute_semantic_features(cosine_similarity, dense_rank, cross_encoder_score)
    struct = compute_structural_features(precomputed)
    content = compute_content_features(precomputed)

    # Use 0.0 for cross_encoder_score if not provided (serving mode)
    ce_score = sem.get("cross_encoder_score", 0.0)

    # Interaction features
    bm25_x_cosine = lex["bm25_score"] * sem["bge_cosine_similarity"]
    lexical_semantic_diff = float(bm25_rank) - float(dense_rank)

    row = {**lex, **sem, **struct, **content,
           "cross_encoder_score": ce_score,
           "bm25_x_cosine": bm25_x_cosine,
           "lexical_semantic_diff": lexical_semantic_diff}
    return row


def build_feature_matrix(
    query: str,
    candidates: List[Dict],
    doc_map: Dict,
    cross_encoder_scores: Optional[Dict] = None,
    doc_features_cache: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Build feature matrix for a list of hybrid candidates.

    candidates: list of dicts with keys doc_id, bm25_score, bm25_rank, cosine_similarity, dense_rank
    doc_map: doc_id → full doc dict
    cross_encoder_scores: (query_id, doc_id) → score, used for training only
    """
    if doc_features_cache is None:
        doc_features_cache = get_doc_features()

    rows = []
    for cand in candidates:
        doc_id = cand["doc_id"]
        doc = doc_map.get(doc_id, {"doc_id": doc_id, "title": "", "content": ""})
        ce_score = None
        if cross_encoder_scores is not None:
            ce_score = cross_encoder_scores.get(doc_id)

        row = build_feature_row(
            query=query,
            doc=doc,
            bm25_score=cand.get("bm25_score", 0.0),
            bm25_rank=cand.get("bm25_rank", 50),
            cosine_similarity=cand.get("cosine_similarity", 0.0),
            dense_rank=cand.get("dense_rank", 50),
            cross_encoder_score=ce_score,
            doc_features_cache=doc_features_cache,
        )
        row["doc_id"] = doc_id
        rows.append(row)

    df = pd.DataFrame(rows)

    # Ensure all expected columns present
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
            logger.warning(f"Missing column '{col}' — imputed with 0.0")

    # Compute medians for imputation from first batch
    global NUMERIC_MEDIANS
    if not NUMERIC_MEDIANS:
        for col in FEATURE_COLUMNS:
            if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                NUMERIC_MEDIANS[col] = float(df[col].median())

    # Impute NaN: numeric → median, boolean-like → 0
    for col in FEATURE_COLUMNS:
        if df[col].isna().any():
            if col in NUMERIC_MEDIANS:
                fill_val = NUMERIC_MEDIANS[col]
            else:
                fill_val = 0.0
            n_imputed = df[col].isna().sum()
            logger.warning(f"Imputed {n_imputed} NaN values in '{col}' with {fill_val:.4f}")
            df[col] = df[col].fillna(fill_val)

    assert df[FEATURE_COLUMNS].isna().sum().sum() == 0, "Feature matrix contains NaN after imputation"
    return df[["doc_id"] + FEATURE_COLUMNS]
