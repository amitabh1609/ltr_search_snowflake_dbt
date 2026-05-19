"""Feature ablation study — remove feature groups and measure NDCG@10 impact."""

import sys
import csv
import pickle
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.bm25 import BM25Index
from training.train_lambdamart import (
    build_dataset, load_labels_and_queries, FEATURE_SETS, get_doc_features, CORPUS_DIR
)
from evaluation.metrics import ndcg_at_k, bootstrap_ci
from training.mlflow_tracking import setup_mlflow, log_run

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
MODELS_DIR = Path(__file__).parent.parent / "models"

ABLATION_EXPERIMENTS = {
    "full_model": [],
    "no_bm25": ["bm25_score", "bm25_rank_norm", "exact_phrase_match"],
    "no_dense": ["bge_cosine_similarity", "dense_rank_norm"],
    "no_cross_encoder": ["cross_encoder_score"],
    "no_structural": ["heading_depth", "chunk_position", "section_type_encoded", "url_depth"],
    "no_content": ["has_code_block", "has_table", "contains_config_keyword"],
    "no_title": ["title_token_overlap"],
    "no_interactions": ["bm25_x_cosine", "lexical_semantic_diff"],
}


def run_ablation(
    name: str,
    remove_features: List[str],
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    queries: List[Dict],
    base_feature_cols: List[str],
) -> Dict:
    feat_cols = [c for c in base_feature_cols if c not in remove_features and c in df_train.columns]

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 5,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "label_gain": [0, 1, 3, 7],
    }

    train_groups = df_train.groupby("query_id", sort=False).size().values.tolist()
    test_groups = df_test.groupby("query_id", sort=False).size().values.tolist()

    dtrain = lgb.Dataset(
        df_train[feat_cols].values.astype(np.float32),
        label=df_train["label"].values.astype(np.int32),
        group=train_groups, free_raw_data=False,
    )
    dval = lgb.Dataset(
        df_test[feat_cols].values.astype(np.float32),
        label=df_test["label"].values.astype(np.int32),
        group=test_groups, reference=dtrain, free_raw_data=False,
    )

    model = lgb.train(
        params, dtrain, valid_sets=[dval], num_boost_round=300,
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
    )

    per_query_ndcg = []
    query_map = {q["query_id"]: q for q in queries}
    for qid, group in df_test.groupby("query_id"):
        scores = model.predict(group[feat_cols].values.astype(np.float32))
        order = np.argsort(scores)[::-1]
        rel = group["label"].values[order].tolist()
        per_query_ndcg.append(ndcg_at_k(rel, k=10))

    mean_ndcg, lo, hi = bootstrap_ci(per_query_ndcg)
    return {"ndcg_at_10": mean_ndcg, "ndcg_ci": hi - lo, "n_features": len(feat_cols)}


def main():
    setup_mlflow()
    queries, labels = load_labels_and_queries()

    bm25_index = BM25Index()
    bm25_index.build(CORPUS_DIR)

    from retrieval.dense import DenseIndex
    dense_index = DenseIndex()
    dense_index.load_model()

    ce_path = DATA_DIR / "cross_encoder_scores.pkl"
    ce_scores = None
    if ce_path.exists():
        with open(ce_path, "rb") as f:
            ce_scores = pickle.load(f)

    doc_features_cache = get_doc_features()

    logger.info("Building dataset for ablations...")
    df = build_dataset(queries, labels, bm25_index, ce_scores, doc_features_cache, dense_index)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, df["label"], groups=df["query_id"]))
    df_train = df.iloc[train_idx].sort_values("query_id")
    df_test = df.iloc[test_idx].sort_values("query_id")

    base_feature_cols = [c for c in FEATURE_SETS["v5_full"] if c in df.columns]

    results = {}
    full_ndcg = None

    print("\n" + "="*80)
    print(f"{'Experiment':<28} {'Features Removed':<35} {'NDCG@10':>8} {'Delta':>8}")
    print("-"*80)

    for exp_name, remove_feats in ABLATION_EXPERIMENTS.items():
        logger.info(f"Running ablation: {exp_name}")
        r = run_ablation(exp_name, remove_feats, df_train, df_test, queries, base_feature_cols)
        results[exp_name] = r

        if exp_name == "full_model":
            full_ndcg = r["ndcg_at_10"]

        delta_str = ""
        if full_ndcg is not None and exp_name != "full_model":
            delta = r["ndcg_at_10"] - full_ndcg
            delta_str = f"{delta:>+8.4f}"
        else:
            delta_str = "    base"

        removed_str = ", ".join(remove_feats[:2]) + ("..." if len(remove_feats) > 2 else "") if remove_feats else "none"
        print(f"{exp_name:<28} {removed_str:<35} {r['ndcg_at_10']:>8.4f} {delta_str}")

        log_run(
            run_name=f"ablation_{exp_name}",
            params={"removed_features": str(remove_feats), "n_features": r["n_features"]},
            metrics={"ndcg_at_10": r["ndcg_at_10"], "ndcg_ci": r["ndcg_ci"]},
        )

    print("="*80)


if __name__ == "__main__":
    main()
