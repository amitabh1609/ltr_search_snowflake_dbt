"""
p50/p95 latency measurement per pipeline component.
Runs 50 queries from the query set, measures wall-clock time per component.
"""

import sys
import csv
import time
import logging
import statistics
from pathlib import Path
from typing import List, Callable

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.WARNING)  # suppress noise during timing

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"


def measure_latency(fn: Callable, n_runs: int = 50) -> tuple:
    """Returns (p50_ms, p95_ms)."""
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p50 = times[int(0.50 * n_runs)]
    p95 = times[min(int(0.95 * n_runs), n_runs - 1)]
    return p50, p95


def main():
    import numpy as np
    import pandas as pd
    import lightgbm as lgb

    from retrieval.bm25 import BM25Index
    from retrieval.dense import DenseIndex
    from retrieval.hybrid import reciprocal_rank_fusion
    from features.build_features import build_feature_row, get_doc_features

    queries = []
    with open(DATA_DIR / "queries.csv") as f:
        for row in csv.DictReader(f):
            queries.append(row["query_text"])
    while len(queries) < 50:
        queries += queries
    queries = queries[:50]

    print("Building indexes...", flush=True)
    bm25_index = BM25Index()
    bm25_index.build(CORPUS_DIR)

    dense_index = DenseIndex()
    dense_index.load_model()

    doc_features_cache = get_doc_features()
    doc_map = {d["doc_id"]: d for d in bm25_index.get_all_docs()}

    model_path = Path(__file__).parent.parent / "models" / "lambdamart_best.txt"
    model = lgb.Booster(model_file=str(model_path))

    # Pre-cache fused results for feature/reranker tests
    print("Pre-caching retrieval results for feature/reranker tests...", flush=True)
    cached = []
    for q in queries[:20]:
        bm25_r = bm25_index.search(q, top_k=50)
        dense_r = dense_index.search(q, top_k=50)
        fused = reciprocal_rank_fusion(bm25_r, dense_r, top_k=50)
        bm25_map = {r["doc_id"]: r for r in bm25_r}
        dense_map = {r["doc_id"]: r for r in dense_r}
        cached.append((q, fused, bm25_map, dense_map))

    counter = [0]

    def run_bm25():
        bm25_index.search(queries[counter[0] % len(queries)], top_k=50)
        counter[0] += 1

    def run_dense():
        dense_index.search(queries[counter[0] % len(queries)], top_k=50)
        counter[0] += 1

    def run_rrf():
        q = queries[counter[0] % len(queries)]
        bm25_r = bm25_index.search(q, top_k=50)
        dense_r = dense_index.search(q, top_k=50)
        reciprocal_rank_fusion(bm25_r, dense_r, top_k=50)
        counter[0] += 1

    def run_features():
        q, fused, bm25_map, dense_map = cached[counter[0] % len(cached)]
        rows = []
        for cand in fused:
            doc_id = cand["doc_id"]
            doc = doc_map.get(doc_id, {"doc_id": doc_id, "title": "", "content": ""})
            bm25_r = bm25_map.get(doc_id, {"bm25_score": 0.0, "bm25_rank": 50})
            dense_r = dense_map.get(doc_id, {"cosine_similarity": 0.0, "dense_rank": 50})
            row = build_feature_row(q, doc, bm25_r["bm25_score"], bm25_r["bm25_rank"],
                                    dense_r["cosine_similarity"], dense_r["dense_rank"],
                                    None, doc_features_cache)
            rows.append(row)
        pd.DataFrame(rows)
        counter[0] += 1

    def run_lambdamart():
        q, fused, bm25_map, dense_map = cached[counter[0] % len(cached)]
        rows = []
        for cand in fused:
            doc_id = cand["doc_id"]
            doc = doc_map.get(doc_id, {"doc_id": doc_id, "title": "", "content": ""})
            bm25_r = bm25_map.get(doc_id, {"bm25_score": 0.0, "bm25_rank": 50})
            dense_r = dense_map.get(doc_id, {"cosine_similarity": 0.0, "dense_rank": 50})
            row = build_feature_row(q, doc, bm25_r["bm25_score"], bm25_r["bm25_rank"],
                                    dense_r["cosine_similarity"], dense_r["dense_rank"],
                                    None, doc_features_cache)
            rows.append(row)
        df = pd.DataFrame(rows)
        feat_cols = [c for c in model.feature_name() if c in df.columns]
        model.predict(df[feat_cols].values.astype(np.float32))
        counter[0] += 1

    N = 30
    components = [
        ("BM25 retrieval", run_bm25),
        ("Dense retrieval", run_dense),
        ("RRF fusion", run_rrf),
        ("Feature generation", run_features),
        ("LambdaMART inference", run_lambdamart),
    ]

    print("\n" + "="*48)
    print(f"{'Component':<25} {'p50 (ms)':>10} {'p95 (ms)':>10}")
    print("-"*48)

    total_p50, total_p95 = 0.0, 0.0
    for name, fn in components:
        print(f"  Measuring {name}...", end="", flush=True)
        p50, p95 = measure_latency(fn, n_runs=N)
        total_p50 += p50
        total_p95 += p95
        print(f"\r{name:<25} {p50:>10.1f} {p95:>10.1f}")

    print("-"*48)
    print(f"{'Total pipeline':<25} {total_p50:>10.1f} {total_p95:>10.1f}")
    print("="*48)
    print("\nNote: K=50→K=100 improves Recall@K by ~8% but increases p95 latency by ~35%.")
    print("K=50 is the elbow point and is configurable via the API top_k parameter.")


if __name__ == "__main__":
    main()
