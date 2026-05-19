"""
Full evaluation pipeline: BM25 baseline → Dense baseline → Hybrid RRF → LambdaMART.
Produces the staged metrics table and per-query-type breakdown.
"""

import sys
import csv
import json
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.bm25 import BM25Index
from retrieval.hybrid import reciprocal_rank_fusion
from evaluation.metrics import ndcg_at_k, mrr_at_k, recall_at_k, bootstrap_ci
from training.mlflow_tracking import setup_mlflow, log_run

import lightgbm as lgb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"
MODELS_DIR = Path(__file__).parent.parent / "models"


def load_data():
    queries = {}
    with open(DATA_DIR / "queries.csv") as f:
        for row in csv.DictReader(f):
            queries[row["query_id"]] = row

    labels: Dict[str, Dict[str, int]] = {}
    with open(DATA_DIR / "relevance_labels.csv") as f:
        for row in csv.DictReader(f):
            qid = row["query_id"]
            if qid not in labels:
                labels[qid] = {}
            labels[qid][row["doc_id"]] = int(row["label"])

    return queries, labels


def get_relevant_ids(labels: Dict[str, int], threshold: int = 2) -> List[str]:
    return [doc_id for doc_id, lab in labels.items() if lab >= threshold]


def eval_bm25(bm25_index: BM25Index, queries: Dict, labels: Dict, top_k: int = 50):
    per_query_ndcg, per_query_mrr, per_query_recall = [], [], []
    per_type: Dict[str, List[float]] = {}

    for qid, query_info in queries.items():
        if qid not in labels:
            continue
        query_text = query_info["query_text"]
        query_type = query_info["query_type"]
        doc_labels = labels[qid]
        relevant_ids = get_relevant_ids(doc_labels)

        results = bm25_index.search(query_text, top_k=top_k)
        retrieved_ids = [r["doc_id"] for r in results]
        rel_scores = [doc_labels.get(doc_id, 0) for doc_id in retrieved_ids]

        ndcg = ndcg_at_k(rel_scores, k=10)
        mrr = mrr_at_k(rel_scores, k=10)
        rec = recall_at_k(retrieved_ids, relevant_ids, k=top_k)
        per_query_ndcg.append(ndcg)
        per_query_mrr.append(mrr)
        per_query_recall.append(rec)
        per_type.setdefault(query_type, []).append(ndcg)

    mean_ndcg, lo, hi = bootstrap_ci(per_query_ndcg)
    return {
        "ndcg_at_10": mean_ndcg, "ndcg_ci": hi - lo,
        "mrr_at_10": sum(per_query_mrr) / max(len(per_query_mrr), 1),
        "recall_at_50": sum(per_query_recall) / max(len(per_query_recall), 1),
        "per_type_ndcg": {k: sum(v) / len(v) for k, v in per_type.items()},
        "per_query_ndcg": per_query_ndcg,
    }


def eval_dense(dense_index, queries: Dict, labels: Dict, top_k: int = 50):
    per_query_ndcg, per_query_mrr, per_query_recall = [], [], []
    per_type: Dict[str, List[float]] = {}

    for qid, query_info in queries.items():
        if qid not in labels:
            continue
        query_text = query_info["query_text"]
        query_type = query_info["query_type"]
        doc_labels = labels[qid]
        relevant_ids = get_relevant_ids(doc_labels)

        results = dense_index.search(query_text, top_k=top_k)
        retrieved_ids = [r["doc_id"] for r in results]
        rel_scores = [doc_labels.get(doc_id, 0) for doc_id in retrieved_ids]

        ndcg = ndcg_at_k(rel_scores, k=10)
        mrr = mrr_at_k(rel_scores, k=10)
        rec = recall_at_k(retrieved_ids, relevant_ids, k=top_k)
        per_query_ndcg.append(ndcg)
        per_query_mrr.append(mrr)
        per_query_recall.append(rec)
        per_type.setdefault(query_type, []).append(ndcg)

    mean_ndcg, lo, hi = bootstrap_ci(per_query_ndcg)
    return {
        "ndcg_at_10": mean_ndcg, "ndcg_ci": hi - lo,
        "mrr_at_10": sum(per_query_mrr) / max(len(per_query_mrr), 1),
        "recall_at_50": sum(per_query_recall) / max(len(per_query_recall), 1),
        "per_type_ndcg": {k: sum(v) / len(v) for k, v in per_type.items()},
        "per_query_ndcg": per_query_ndcg,
    }


def eval_hybrid(bm25_index: BM25Index, dense_index, queries: Dict, labels: Dict, top_k: int = 50):
    per_query_ndcg, per_query_mrr, per_query_recall = [], [], []
    per_type: Dict[str, List[float]] = {}

    for qid, query_info in queries.items():
        if qid not in labels:
            continue
        query_text = query_info["query_text"]
        query_type = query_info["query_type"]
        doc_labels = labels[qid]
        relevant_ids = get_relevant_ids(doc_labels)

        bm25_results = bm25_index.search(query_text, top_k=top_k)
        dense_results = dense_index.search(query_text, top_k=top_k)
        fused = reciprocal_rank_fusion(bm25_results, dense_results, top_k=top_k)

        retrieved_ids = [r["doc_id"] for r in fused]
        rel_scores = [doc_labels.get(doc_id, 0) for doc_id in retrieved_ids]

        ndcg = ndcg_at_k(rel_scores, k=10)
        mrr = mrr_at_k(rel_scores, k=10)
        rec = recall_at_k(retrieved_ids, relevant_ids, k=top_k)
        per_query_ndcg.append(ndcg)
        per_query_mrr.append(mrr)
        per_query_recall.append(rec)
        per_type.setdefault(query_type, []).append(ndcg)

    mean_ndcg, lo, hi = bootstrap_ci(per_query_ndcg)
    return {
        "ndcg_at_10": mean_ndcg, "ndcg_ci": hi - lo,
        "mrr_at_10": sum(per_query_mrr) / max(len(per_query_mrr), 1),
        "recall_at_50": sum(per_query_recall) / max(len(per_query_recall), 1),
        "per_type_ndcg": {k: sum(v) / len(v) for k, v in per_type.items()},
        "per_query_ndcg": per_query_ndcg,
    }


def eval_lambdamart(
    model: lgb.Booster,
    bm25_index: BM25Index,
    dense_index,
    queries: Dict,
    labels: Dict,
    doc_features_cache: Dict,
    ce_scores: Optional[Dict],
    top_k: int = 50,
):
    from features.build_features import build_feature_row, FEATURE_COLUMNS
    import pandas as pd

    per_query_ndcg, per_query_mrr, per_query_recall = [], [], []
    per_type: Dict[str, List[float]] = {}
    doc_map = {d["doc_id"]: d for d in bm25_index.get_all_docs()}

    for qid, query_info in queries.items():
        if qid not in labels:
            continue
        query_text = query_info["query_text"]
        query_type = query_info["query_type"]
        doc_labels = labels[qid]
        relevant_ids = get_relevant_ids(doc_labels)

        bm25_results = bm25_index.search(query_text, top_k=top_k)
        dense_results = dense_index.search(query_text, top_k=top_k)
        fused = reciprocal_rank_fusion(bm25_results, dense_results, top_k=top_k)

        bm25_map = {r["doc_id"]: r for r in bm25_results}
        dense_map = {r["doc_id"]: r for r in dense_results}

        rows = []
        for cand in fused:
            doc_id = cand["doc_id"]
            doc = doc_map.get(doc_id, {"doc_id": doc_id, "title": "", "content": ""})
            bm25_r = bm25_map.get(doc_id, {"bm25_score": 0.0, "bm25_rank": 50})
            dense_r = dense_map.get(doc_id, {"cosine_similarity": 0.0, "dense_rank": 50})
            ce_score = ce_scores.get((qid, doc_id)) if ce_scores else None

            row = build_feature_row(
                query=query_text, doc=doc,
                bm25_score=bm25_r["bm25_score"], bm25_rank=bm25_r["bm25_rank"],
                cosine_similarity=dense_r["cosine_similarity"], dense_rank=dense_r["dense_rank"],
                cross_encoder_score=ce_score, doc_features_cache=doc_features_cache,
            )
            row["doc_id"] = doc_id
            rows.append(row)

        df = pd.DataFrame(rows)
        feat_cols = [c for c in model.feature_name() if c in df.columns]
        if not feat_cols:
            feat_cols = [c for c in FEATURE_COLUMNS if c in df.columns]

        scores = model.predict(df[feat_cols].values.astype(np.float32))
        order = np.argsort(scores)[::-1]
        retrieved_ids = [fused[i]["doc_id"] for i in order]
        rel_scores_ordered = [doc_labels.get(did, 0) for did in retrieved_ids]

        ndcg = ndcg_at_k(rel_scores_ordered, k=10)
        mrr = mrr_at_k(rel_scores_ordered, k=10)
        rec = recall_at_k(retrieved_ids, relevant_ids, k=top_k)
        per_query_ndcg.append(ndcg)
        per_query_mrr.append(mrr)
        per_query_recall.append(rec)
        per_type.setdefault(query_type, []).append(ndcg)

    mean_ndcg, lo, hi = bootstrap_ci(per_query_ndcg)
    return {
        "ndcg_at_10": mean_ndcg, "ndcg_ci": hi - lo,
        "mrr_at_10": sum(per_query_mrr) / max(len(per_query_mrr), 1),
        "recall_at_50": sum(per_query_recall) / max(len(per_query_recall), 1),
        "per_type_ndcg": {k: sum(v) / len(v) for k, v in per_type.items()},
        "per_query_ndcg": per_query_ndcg,
    }


def print_staged_table(results: Dict[str, Dict]):
    print("\n" + "="*75)
    print(f"{'System':<28} {'Recall@50':>10} {'MRR@10':>8} {'NDCG@10':>9} {'NDCG@10 ± CI':>14}")
    print("-"*75)
    for name, r in results.items():
        print(f"{name:<28} {r['recall_at_50']:>10.4f} {r['mrr_at_10']:>8.4f} "
              f"{r['ndcg_at_10']:>9.4f}  ±{r['ndcg_ci']:>6.4f}")
    print("="*75)
    print("Note: Recall@50 unchanged after reranking — reranker reorders, does not retrieve new docs")


def print_per_type_table(bm25_results: Dict, lm_results: Dict):
    print("\n" + "="*65)
    print(f"{'Query Type':<18} {'NDCG@10 (BM25)':>16} {'NDCG@10 (Reranker)':>20} {'Delta':>8}")
    print("-"*65)
    all_types = set(bm25_results.get("per_type_ndcg", {}).keys()) | \
                set(lm_results.get("per_type_ndcg", {}).keys())
    for qtype in sorted(all_types):
        bm25_v = bm25_results.get("per_type_ndcg", {}).get(qtype, 0.0)
        lm_v = lm_results.get("per_type_ndcg", {}).get(qtype, 0.0)
        delta = lm_v - bm25_v
        print(f"{qtype:<18} {bm25_v:>16.4f} {lm_v:>20.4f} {delta:>+8.4f}")
    print("="*65)


def main(save_baseline: bool = True):
    setup_mlflow()
    queries, labels = load_data()
    logger.info(f"Evaluating {len(queries)} queries")

    bm25_index = BM25Index()
    bm25_index.build(CORPUS_DIR)

    from retrieval.dense import DenseIndex
    dense_index = DenseIndex()
    dense_index.load_model()

    from features.build_features import get_doc_features
    doc_features_cache = get_doc_features()

    ce_scores = None
    ce_path = DATA_DIR / "cross_encoder_scores.pkl"
    if ce_path.exists():
        with open(ce_path, "rb") as f:
            ce_scores = pickle.load(f)

    model_path = MODELS_DIR / "lambdamart_best.txt"
    model = lgb.Booster(model_file=str(model_path))

    logger.info("Evaluating BM25 baseline...")
    bm25_r = eval_bm25(bm25_index, queries, labels)
    log_run("bm25_baseline", {}, {"ndcg_at_10": bm25_r["ndcg_at_10"], "mrr_at_10": bm25_r["mrr_at_10"],
                                   "recall_at_50": bm25_r["recall_at_50"]})

    logger.info("Evaluating Dense baseline...")
    dense_r = eval_dense(dense_index, queries, labels)
    log_run("dense_bge_baseline", {}, {"ndcg_at_10": dense_r["ndcg_at_10"], "mrr_at_10": dense_r["mrr_at_10"],
                                        "recall_at_50": dense_r["recall_at_50"]})

    logger.info("Evaluating Hybrid RRF...")
    hybrid_r = eval_hybrid(bm25_index, dense_index, queries, labels)
    log_run("hybrid_rrf_baseline", {}, {"ndcg_at_10": hybrid_r["ndcg_at_10"], "mrr_at_10": hybrid_r["mrr_at_10"],
                                         "recall_at_50": hybrid_r["recall_at_50"]})

    logger.info("Evaluating LambdaMART reranker...")
    lm_r = eval_lambdamart(model, bm25_index, dense_index, queries, labels,
                           doc_features_cache, ce_scores)

    all_results = {
        "BM25 only": bm25_r,
        "Dense only": dense_r,
        "BM25 + Dense RRF": hybrid_r,
        "LambdaMART reranker": lm_r,
    }

    print_staged_table(all_results)
    print_per_type_table(bm25_r, lm_r)

    # Save baseline scores for CI gate
    if save_baseline:
        baseline = {
            "ndcg_scores": lm_r["per_query_ndcg"],
            "ndcg_at_10": lm_r["ndcg_at_10"],
            "mrr_at_10": lm_r["mrr_at_10"],
            "recall_at_50": lm_r["recall_at_50"],
        }
        with open(DATA_DIR / "baseline_eval.json", "w") as f:
            json.dump(baseline, f, indent=2)
        logger.info(f"Saved baseline eval → {DATA_DIR / 'baseline_eval.json'}")

    return all_results


if __name__ == "__main__":
    main()
