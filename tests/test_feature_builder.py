"""Unit tests for feature builder — no nulls, correct schema, boundary values."""

import sys
import pickle
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np

from features.build_features import build_feature_matrix, FEATURE_COLUMNS, get_doc_features


DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"


def load_sample_docs(n=5):
    docs = []
    for path in sorted(CORPUS_DIR.glob("*.json"))[:n]:
        if path.name == "index.json":
            continue
        with open(path) as f:
            docs.append(json.load(f))
    return docs


def make_candidates(docs, bm25_scores=None, cosine_scores=None):
    candidates = []
    for i, doc in enumerate(docs):
        bm25 = bm25_scores[i] if bm25_scores else float(10 - i)
        cosine = cosine_scores[i] if cosine_scores else float(0.9 - i * 0.1)
        candidates.append({
            "doc_id": doc["doc_id"],
            "bm25_score": bm25,
            "bm25_rank": i + 1,
            "cosine_similarity": cosine,
            "dense_rank": i + 1,
            "rrf_score": 1 / (60 + i + 1),
        })
    return candidates


def test_no_null_features():
    docs = load_sample_docs(5)
    doc_map = {d["doc_id"]: d for d in docs}
    candidates = make_candidates(docs)
    df = build_feature_matrix("test query dbt incremental", candidates, doc_map)
    assert df[FEATURE_COLUMNS].isna().sum().sum() == 0, "Feature matrix has NaN values"


def test_feature_schema_correct():
    docs = load_sample_docs(5)
    doc_map = {d["doc_id"]: d for d in docs}
    candidates = make_candidates(docs)
    df = build_feature_matrix("how to configure dbt", candidates, doc_map)
    for col in FEATURE_COLUMNS:
        assert col in df.columns, f"Missing column: {col}"


def test_bm25_score_preserved():
    docs = load_sample_docs(3)
    doc_map = {d["doc_id"]: d for d in docs}
    custom_bm25 = [15.5, 8.2, 3.1]
    candidates = make_candidates(docs, bm25_scores=custom_bm25)
    df = build_feature_matrix("query", candidates, doc_map)
    for i, score in enumerate(custom_bm25):
        assert df.iloc[i]["bm25_score"] == pytest.approx(score, abs=0.01)


def test_hard_negative_label_check():
    """Hard negatives CSV should exist and contain label=0 only."""
    hn_path = DATA_DIR / "hard_negatives.csv"
    assert hn_path.exists(), "hard_negatives.csv missing"
    import csv
    with open(hn_path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0, "Hard negatives file is empty"
    for row in rows:
        assert int(row["label"]) == 0, f"Hard negative with label={row['label']} found"


def test_doc_features_cache_loaded():
    cache = get_doc_features()
    assert len(cache) > 100, f"Doc features cache too small: {len(cache)}"
    sample_key = next(iter(cache))
    feats = cache[sample_key]
    expected_keys = {"doc_length_tokens", "has_code_block", "section_type_encoded",
                     "heading_depth", "chunk_position", "url_depth", "source_system_encoded",
                     "doc_recency_days", "contains_config_keyword"}
    for k in expected_keys:
        assert k in feats, f"Missing precomputed feature: {k}"


def test_query_length_feature():
    docs = load_sample_docs(3)
    doc_map = {d["doc_id"]: d for d in docs}
    candidates = make_candidates(docs)
    query = "how to configure dbt incremental models"
    df = build_feature_matrix(query, candidates, doc_map)
    expected_tokens = len(query.split())
    assert all(df["query_length_tokens"] == expected_tokens)


def test_interaction_features():
    docs = load_sample_docs(3)
    doc_map = {d["doc_id"]: d for d in docs}
    candidates = make_candidates(docs, bm25_scores=[10.0, 5.0, 2.0], cosine_scores=[0.8, 0.6, 0.3])
    df = build_feature_matrix("query", candidates, doc_map)
    # bm25_x_cosine = bm25_score * bge_cosine_similarity
    assert df.iloc[0]["bm25_x_cosine"] == pytest.approx(10.0 * 0.8, abs=0.01)


def test_boundary_zero_bm25():
    """Zero BM25 score should not cause NaN."""
    docs = load_sample_docs(2)
    doc_map = {d["doc_id"]: d for d in docs}
    candidates = make_candidates(docs, bm25_scores=[0.0, 0.0])
    df = build_feature_matrix("query", candidates, doc_map)
    assert df[FEATURE_COLUMNS].isna().sum().sum() == 0
