"""
LightGBM LambdaMART training with MLflow tracking.
Implements query-stratified splitting (NOT random) — critical for ranking correctness.
Trains v1 through v5 feature sets as specified.
"""

import sys
import csv
import json
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.bm25 import BM25Index
from features.build_features import build_feature_row, FEATURE_COLUMNS, get_doc_features
from training.mlflow_tracking import log_run, setup_mlflow
from evaluation.metrics import ndcg_at_k, mrr_at_k, recall_at_k, bootstrap_ci

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

LGBM_BASE_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [5, 10],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 5,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "label_gain": [0, 1, 3, 7],
}

FEATURE_SETS = {
    "v1_core": [
        "bm25_score", "bm25_rank_norm", "query_token_overlap",
        "bge_cosine_similarity", "dense_rank_norm",
        "doc_length_tokens", "section_type_encoded",
    ],
    "v2_plus_structural": [
        "bm25_score", "bm25_rank_norm", "query_token_overlap",
        "bge_cosine_similarity", "dense_rank_norm",
        "doc_length_tokens", "section_type_encoded",
        "title_token_overlap", "heading_depth", "chunk_position", "url_depth",
    ],
    "v3_plus_content": [
        "bm25_score", "bm25_rank_norm", "query_token_overlap",
        "bge_cosine_similarity", "dense_rank_norm",
        "doc_length_tokens", "section_type_encoded",
        "title_token_overlap", "heading_depth", "chunk_position", "url_depth",
        "has_code_block", "has_table", "contains_config_keyword", "doc_recency_days",
    ],
    "v4_plus_cross_encoder": [
        "bm25_score", "bm25_rank_norm", "query_token_overlap",
        "bge_cosine_similarity", "dense_rank_norm",
        "doc_length_tokens", "section_type_encoded",
        "title_token_overlap", "heading_depth", "chunk_position", "url_depth",
        "has_code_block", "has_table", "contains_config_keyword", "doc_recency_days",
        "cross_encoder_score",
    ],
    "v5_full": [
        "bm25_score", "bm25_rank_norm", "query_token_overlap",
        "bge_cosine_similarity", "dense_rank_norm",
        "doc_length_tokens", "section_type_encoded",
        "title_token_overlap", "heading_depth", "chunk_position", "url_depth",
        "has_code_block", "has_table", "contains_config_keyword", "doc_recency_days",
        "cross_encoder_score",
        "bm25_x_cosine", "lexical_semantic_diff",
        "exact_phrase_match", "query_length_tokens", "query_is_question",
        "source_system_encoded",
    ],
}


def load_labels_and_queries() -> Tuple[List[Dict], List[Dict]]:
    queries = []
    with open(DATA_DIR / "queries.csv") as f:
        for row in csv.DictReader(f):
            queries.append(row)

    labels = []
    with open(DATA_DIR / "relevance_labels.csv") as f:
        for row in csv.DictReader(f):
            labels.append(row)

    # Append hard negatives
    hn_path = DATA_DIR / "hard_negatives.csv"
    if hn_path.exists():
        with open(hn_path) as f:
            for row in csv.DictReader(f):
                labels.append(row)

    return queries, labels


def build_dataset(
    queries: List[Dict],
    labels: List[Dict],
    bm25_index: BM25Index,
    ce_scores: Optional[Dict] = None,
    doc_features_cache: Optional[Dict] = None,
    dense_index=None,
) -> pd.DataFrame:
    """Build the full feature matrix from queries × labeled docs."""
    if doc_features_cache is None:
        doc_features_cache = get_doc_features()

    doc_map = {d["doc_id"]: d for d in bm25_index.get_all_docs()}
    query_map = {q["query_id"]: q["query_text"] for q in queries}

    # Build lookup: query_id → {doc_id → label}
    label_lookup: Dict[str, Dict[str, int]] = {}
    for lab in labels:
        qid = lab["query_id"]
        if qid not in label_lookup:
            label_lookup[qid] = {}
        label_lookup[qid][lab["doc_id"]] = int(lab["label"])

    rows = []
    for qid, doc_labels in label_lookup.items():
        query_text = query_map.get(qid, "")
        if not query_text:
            continue

        bm25_results = bm25_index.search(query_text, top_k=50)
        bm25_map = {r["doc_id"]: r for r in bm25_results}

        # Run dense retrieval if index available
        dense_map: Dict[str, Dict] = {}
        if dense_index is not None:
            try:
                dense_results = dense_index.search(query_text, top_k=50)
                dense_map = {r["doc_id"]: r for r in dense_results}
            except Exception:
                pass

        for doc_id, label in doc_labels.items():
            doc = doc_map.get(doc_id)
            if doc is None:
                continue

            bm25_r = bm25_map.get(doc_id, {"bm25_score": 0.0, "bm25_rank": 50})
            dense_r = dense_map.get(doc_id, {"cosine_similarity": 0.0, "dense_rank": 50})
            ce_score = None
            if ce_scores:
                ce_score = ce_scores.get((qid, doc_id))

            row = build_feature_row(
                query=query_text,
                doc=doc,
                bm25_score=bm25_r["bm25_score"],
                bm25_rank=bm25_r["bm25_rank"],
                cosine_similarity=dense_r["cosine_similarity"],
                dense_rank=dense_r["dense_rank"],
                cross_encoder_score=ce_score,
                doc_features_cache=doc_features_cache,
            )
            row["query_id"] = qid
            row["doc_id"] = doc_id
            row["label"] = label
            rows.append(row)

    return pd.DataFrame(rows)


def evaluate_model(
    model: lgb.Booster,
    df_test: pd.DataFrame,
    feature_cols: List[str],
    queries: List[Dict],
) -> Dict:
    """Compute per-query NDCG@10, MRR@10, Recall@50 on test set."""
    query_map = {q["query_id"]: q for q in queries}
    per_query_ndcg = []
    per_query_mrr = []
    per_type_ndcg: Dict[str, List[float]] = {}

    for qid, group in df_test.groupby("query_id"):
        X = group[feature_cols].values
        scores = model.predict(X)
        order = np.argsort(scores)[::-1]
        rel_scores = group["label"].values[order].tolist()

        ndcg = ndcg_at_k(rel_scores, k=10)
        mrr = mrr_at_k(rel_scores, k=10, threshold=2)
        per_query_ndcg.append(ndcg)
        per_query_mrr.append(mrr)

        qtype = query_map.get(qid, {}).get("query_type", "unknown")
        if qtype not in per_type_ndcg:
            per_type_ndcg[qtype] = []
        per_type_ndcg[qtype].append(ndcg)

    mean_ndcg, lo, hi = bootstrap_ci(per_query_ndcg)
    mean_mrr = sum(per_query_mrr) / max(len(per_query_mrr), 1)

    return {
        "ndcg_at_10": mean_ndcg,
        "ndcg_ci_lo": lo,
        "ndcg_ci_hi": hi,
        "mrr_at_10": mean_mrr,
        "per_type_ndcg": {k: sum(v) / len(v) for k, v in per_type_ndcg.items()},
        "per_query_ndcg": per_query_ndcg,
    }


def train_version(
    version_name: str,
    feature_cols: List[str],
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    queries: List[Dict],
    params: Optional[Dict] = None,
) -> Tuple[lgb.Booster, Dict]:
    if params is None:
        params = LGBM_BASE_PARAMS.copy()

    feat_cols = [c for c in feature_cols if c in df_train.columns]

    # Build LightGBM group arrays (num docs per query, in order)
    train_groups = df_train.groupby("query_id", sort=False).size().values.tolist()
    test_groups = df_test.groupby("query_id", sort=False).size().values.tolist()

    X_train = df_train[feat_cols].values.astype(np.float32)
    y_train = df_train["label"].values.astype(np.int32)
    X_test = df_test[feat_cols].values.astype(np.float32)
    y_test = df_test["label"].values.astype(np.int32)

    dtrain = lgb.Dataset(X_train, label=y_train, group=train_groups,
                         feature_name=feat_cols, free_raw_data=False)
    dval = lgb.Dataset(X_test, label=y_test, group=test_groups,
                       reference=dtrain, free_raw_data=False)

    model = lgb.train(
        params,
        dtrain,
        valid_sets=[dval],
        num_boost_round=500,
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
    )

    results = evaluate_model(model, df_test, feat_cols, queries)
    logger.info(f"{version_name}: NDCG@10={results['ndcg_at_10']:.4f} MRR@10={results['mrr_at_10']:.4f}")

    # Save model
    model_path = MODELS_DIR / f"lambdamart_{version_name}.txt"
    model.save_model(str(model_path))

    # Log to MLflow
    run_name_map = {
        "v1_core": "lambdamart_v1_core_features",
        "v2_plus_structural": "lambdamart_v2_plus_structural",
        "v3_plus_content": "lambdamart_v3_plus_content",
        "v4_plus_cross_encoder": "lambdamart_v4_plus_cross_encoder",
        "v5_full": "lambdamart_v5_full_plus_interaction",
    }
    log_run(
        run_name=run_name_map.get(version_name, version_name),
        params={**params, "version": version_name},
        metrics={
            "ndcg_at_10": results["ndcg_at_10"],
            "mrr_at_10": results["mrr_at_10"],
            "ndcg_ci_lo": results["ndcg_ci_lo"],
            "ndcg_ci_hi": results["ndcg_ci_hi"],
        },
        per_type_metrics={k: {"ndcg_at_10": v} for k, v in results["per_type_ndcg"].items()},
        model_path=str(model_path),
        feature_list=feat_cols,
        n_train_queries=len(df_train["query_id"].unique()),
        n_train_docs=len(df_train),
        n_labeled_pairs=len(df_train) + len(df_test),
    )

    return model, results


def main():
    setup_mlflow()

    queries, labels = load_labels_and_queries()
    logger.info(f"Loaded {len(queries)} queries, {len(labels)} labeled pairs")

    # Load cross-encoder scores if available
    ce_path = DATA_DIR / "cross_encoder_scores.pkl"
    ce_scores = None
    if ce_path.exists():
        with open(ce_path, "rb") as f:
            ce_scores = pickle.load(f)
        logger.info(f"Loaded {len(ce_scores)} cross-encoder scores")

    bm25_index = BM25Index()
    bm25_index.build(CORPUS_DIR)
    doc_features_cache = get_doc_features()

    from retrieval.dense import DenseIndex
    logger.info("Loading dense index...")
    dense_index = DenseIndex()
    dense_index.load_model()

    logger.info("Building feature matrix (with real BM25 + dense scores)...")
    df = build_dataset(queries, labels, bm25_index, ce_scores, doc_features_cache, dense_index)
    logger.info(f"Feature matrix: {df.shape}")

    # Query-stratified split — critical for ranking correctness
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, df["label"], groups=df["query_id"]))
    df_train = df.iloc[train_idx].sort_values("query_id")
    df_test = df.iloc[test_idx].sort_values("query_id")
    logger.info(f"Train queries: {df_train['query_id'].nunique()}, Test queries: {df_test['query_id'].nunique()}")

    results_all = {}
    best_model = None

    for version_name, feature_cols in FEATURE_SETS.items():
        logger.info(f"\n{'='*50}\nTraining {version_name} ({len(feature_cols)} features)")
        model, results = train_version(version_name, feature_cols, df_train, df_test, queries)
        results_all[version_name] = results
        best_model = model

    # Save final model + feature list
    final_model_path = MODELS_DIR / "lambdamart_best.txt"
    if best_model:
        best_model.save_model(str(final_model_path))
        logger.info(f"Best model saved → {final_model_path}")

    # Save test split for CI comparison
    test_qids = df_test["query_id"].unique().tolist()
    with open(DATA_DIR / "test_query_ids.json", "w") as f:
        json.dump(test_qids, f)

    # Print final comparison
    print("\n" + "="*60)
    print(f"{'Version':<25} {'NDCG@10':>10} {'MRR@10':>10}")
    print("-"*60)
    for v, r in results_all.items():
        print(f"{v:<25} {r['ndcg_at_10']:>10.4f} {r['mrr_at_10']:>10.4f}")


if __name__ == "__main__":
    main()
