"""Hyperparameter tuning with Optuna — optimizes NDCG@10 on validation set."""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import lightgbm as lgb
import optuna
from sklearn.model_selection import GroupShuffleSplit

from training.train_lambdamart import (
    load_labels_and_queries, build_dataset, FEATURE_SETS,
    get_doc_features, CORPUS_DIR
)
from training.mlflow_tracking import setup_mlflow
from retrieval.bm25 import BM25Index
from evaluation.metrics import ndcg_at_k

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def objective(trial, df_train, df_val, feature_cols, queries):
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "label_gain": [0, 1, 3, 7],
    }

    feat_cols = [c for c in feature_cols if c in df_train.columns]
    train_groups = df_train.groupby("query_id", sort=False).size().values.tolist()
    val_groups = df_val.groupby("query_id", sort=False).size().values.tolist()

    dtrain = lgb.Dataset(
        df_train[feat_cols].values.astype(np.float32),
        label=df_train["label"].values.astype(np.int32),
        group=train_groups, free_raw_data=False,
    )
    dval = lgb.Dataset(
        df_val[feat_cols].values.astype(np.float32),
        label=df_val["label"].values.astype(np.int32),
        group=val_groups, reference=dtrain, free_raw_data=False,
    )

    model = lgb.train(
        params, dtrain, valid_sets=[dval], num_boost_round=300,
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
    )

    # Evaluate NDCG@10
    per_query_ndcg = []
    for qid, group in df_val.groupby("query_id"):
        scores = model.predict(group[feat_cols].values.astype(np.float32))
        order = np.argsort(scores)[::-1]
        rel = group["label"].values[order].tolist()
        per_query_ndcg.append(ndcg_at_k(rel, k=10))

    return sum(per_query_ndcg) / max(len(per_query_ndcg), 1)


def main():
    setup_mlflow()

    queries, labels = load_labels_and_queries()
    bm25_index = BM25Index()
    bm25_index.build(CORPUS_DIR)
    doc_features_cache = get_doc_features()

    logger.info("Building feature matrix for tuning...")
    df = build_dataset(queries, labels, bm25_index, None, doc_features_cache)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(df, df["label"], groups=df["query_id"]))
    df_train = df.iloc[train_idx].sort_values("query_id")
    df_val = df.iloc[val_idx].sort_values("query_id")

    feature_cols = FEATURE_SETS["v5_full"]

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, df_train, df_val, feature_cols, queries),
        n_trials=30,
        show_progress_bar=True,
    )

    logger.info(f"Best NDCG@10: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    import json
    out = Path(__file__).parent.parent / "models" / "best_hparams.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump({"best_value": study.best_value, "params": study.best_params}, f, indent=2)
    logger.info(f"Saved best hyperparams → {out}")


if __name__ == "__main__":
    main()
