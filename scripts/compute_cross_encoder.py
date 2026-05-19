"""
Compute cross-encoder scores OFFLINE for all training query-doc pairs.
Stores results in data/cross_encoder_scores.pkl — never called at serving time.
Uses cross-encoder/ms-marco-MiniLM-L-6-v2 for speed.
"""

import sys
import csv
import pickle
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"


def load_corpus() -> dict:
    docs = {}
    for path in sorted(CORPUS_DIR.glob("*.json")):
        if path.name == "index.json":
            continue
        with open(path) as f:
            d = json.load(f)
            docs[d["doc_id"]] = d
    return docs


def main():
    from sentence_transformers import CrossEncoder

    doc_map = load_corpus()
    logger.info(f"Loaded {len(doc_map)} docs")

    queries = {}
    with open(DATA_DIR / "queries.csv") as f:
        for row in csv.DictReader(f):
            queries[row["query_id"]] = row["query_text"]

    labels = []
    with open(DATA_DIR / "relevance_labels.csv") as f:
        for row in csv.DictReader(f):
            labels.append(row)
    hn_path = DATA_DIR / "hard_negatives.csv"
    if hn_path.exists():
        with open(hn_path) as f:
            for row in csv.DictReader(f):
                labels.append(row)

    logger.info(f"Loading cross-encoder model...")
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)

    pairs = []
    pair_keys = []
    for lab in labels:
        qid = lab["query_id"]
        doc_id = lab["doc_id"]
        query = queries.get(qid, "")
        doc = doc_map.get(doc_id)
        if not query or doc is None:
            continue
        text = (doc.get("title", "") + " " + doc.get("content", ""))[:500]
        pairs.append((query, text))
        pair_keys.append((qid, doc_id))

    logger.info(f"Computing cross-encoder scores for {len(pairs)} pairs...")
    BATCH = 64
    scores = {}
    for i in range(0, len(pairs), BATCH):
        batch = pairs[i:i + BATCH]
        batch_scores = ce.predict(batch)
        for key, score in zip(pair_keys[i:i + BATCH], batch_scores):
            scores[key] = float(score)
        if i % (BATCH * 5) == 0:
            logger.info(f"  {i}/{len(pairs)} done")

    out_path = DATA_DIR / "cross_encoder_scores.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(scores, f)
    logger.info(f"Saved {len(scores)} cross-encoder scores → {out_path}")


if __name__ == "__main__":
    main()
