"""
Hard negative mining: docs that score high on BM25 or dense retrieval but have label 0/1.
Outputs data/hard_negatives.csv (supplements the heuristic labels from generate_labels.py).
"""

import sys
import csv
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.bm25 import BM25Index

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"


def load_labels() -> dict:
    """Returns {(query_id, doc_id): label}."""
    labels = {}
    with open(DATA_DIR / "relevance_labels.csv") as f:
        for row in csv.DictReader(f):
            labels[(row["query_id"], row["doc_id"])] = int(row["label"])
    return labels


def load_queries() -> list:
    queries = []
    with open(DATA_DIR / "queries.csv") as f:
        for row in csv.DictReader(f):
            queries.append(row)
    return queries


def main():
    queries = load_queries()
    labels = load_labels()

    index = BM25Index()
    index.build(CORPUS_DIR)

    hard_negs = []
    seen = set()

    for q in queries:
        query_id = q["query_id"]
        results = index.search(q["query_text"], top_k=20)
        for r in results:
            doc_id = r["doc_id"]
            key = (query_id, doc_id)
            if key in seen:
                continue
            seen.add(key)
            label = labels.get(key, None)
            # Hard negative: in top-10 BM25 but labeled 0 or 1 (or unlabeled assumed 0)
            if r["bm25_rank"] <= 10 and (label is None or label <= 1):
                hard_negs.append({
                    "query_id": query_id,
                    "doc_id": doc_id,
                    "label": 0,
                    "notes": f"hard_neg bm25_rank={r['bm25_rank']} bm25_score={r['bm25_score']:.2f}",
                })

    out_path = DATA_DIR / "hard_negatives.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "doc_id", "label", "notes"])
        writer.writeheader()
        writer.writerows(hard_negs)

    logger.info(f"Wrote {len(hard_negs)} hard negatives → {out_path}")


if __name__ == "__main__":
    main()
