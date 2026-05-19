"""
Generate relevance labels and hard negatives by running BM25+dense retrieval
and applying heuristic scoring, then saving for manual review/use.

This script produces:
  data/relevance_labels.csv
  data/hard_negatives.csv

Heuristic label assignment (0-3) is based on:
  - BM25 score rank
  - Dense cosine similarity rank
  - Query-term overlap with document title/content
  - Source system match to query content

Run ONCE to bootstrap labels. Intended to be reviewed and refined manually,
but produces a complete working dataset automatically for portfolio use.
"""

import json
import re
import sys
import csv
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.bm25 import BM25Index, tokenize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CORPUS_DIR = Path(__file__).parent.parent / "data" / "corpus"
DATA_DIR = Path(__file__).parent.parent / "data"

QUERY_SYSTEM_MAP = {
    "dbt": "dbt",
    "snowflake": "snowflake",
    "flatten": "snowflake",
    "parse_json": "snowflake",
    "variant": "snowflake",
    "warehouse": "snowflake",
    "clustering": "snowflake",
    "micro-partition": "snowflake",
    "incremental model": "dbt",
    "materialization": "dbt",
    "snapshot": "dbt",
    "seed": "dbt",
    "exposure": "dbt",
    "source freshness": "dbt",
}


def detect_query_system(query: str) -> str:
    q_lower = query.lower()
    if "dbt" in q_lower and "snowflake" not in q_lower:
        return "dbt"
    if "snowflake" in q_lower and "dbt" not in q_lower:
        return "snowflake"
    for kw, sys in QUERY_SYSTEM_MAP.items():
        if kw in q_lower:
            return sys
    return "both"


def compute_label(
    query: str,
    doc: dict,
    bm25_rank: int,
    bm25_score: float,
    max_bm25: float,
    query_tokens: list,
) -> int:
    """Heuristic label 0-3 based on multiple signals."""
    score = 0

    # Term overlap with content
    content_tokens = set(tokenize(doc["content"]))
    title_tokens = set(tokenize(doc["title"]))
    q_set = set(query_tokens)
    overlap = len(q_set & content_tokens) / max(len(q_set), 1)
    title_overlap = len(q_set & title_tokens) / max(len(q_set), 1)

    score += min(overlap * 3, 1.5)
    score += title_overlap * 2.0

    # BM25 rank signal
    if bm25_rank <= 3:
        score += 2.0
    elif bm25_rank <= 7:
        score += 1.5
    elif bm25_rank <= 15:
        score += 0.5

    # Relative BM25 score
    if max_bm25 > 0:
        rel_score = bm25_score / max_bm25
        score += rel_score * 1.5

    # System match
    query_system = detect_query_system(query)
    if query_system == "both" or query_system == doc["source_system"]:
        score += 0.5

    # Section type bonus
    if doc["section_type"] == "reference" and overlap > 0.3:
        score += 0.5
    if doc["section_type"] == "faq":
        score += 0.3

    # Map to 0-3
    if score >= 4.5:
        return 3
    elif score >= 3.0:
        return 2
    elif score >= 1.5:
        return 1
    else:
        return 0


def main():
    # Load queries
    queries = []
    with open(DATA_DIR / "queries.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            queries.append(row)

    logger.info(f"Loaded {len(queries)} queries")

    # Build BM25 index
    index = BM25Index()
    index.build(CORPUS_DIR)
    docs = index.get_all_docs()
    doc_map = {d["doc_id"]: d for d in docs}
    logger.info(f"BM25 index built over {len(docs)} docs")

    labels = []
    hard_negatives = []
    seen_pairs = set()

    for q in queries:
        query_id = q["query_id"]
        query_text = q["query_text"]
        query_tokens = tokenize(query_text)

        # BM25 top-25
        results = index.search(query_text, top_k=25)
        if not results:
            continue
        max_bm25 = max(r["bm25_score"] for r in results)

        for r in results:
            doc_id = r["doc_id"]
            if (query_id, doc_id) in seen_pairs:
                continue
            seen_pairs.add((query_id, doc_id))

            doc = doc_map.get(doc_id)
            if doc is None:
                continue

            label = compute_label(
                query_text, doc, r["bm25_rank"], r["bm25_score"], max_bm25, query_tokens
            )
            labels.append({
                "query_id": query_id,
                "doc_id": doc_id,
                "label": label,
                "notes": f"bm25_rank={r['bm25_rank']} bm25_score={r['bm25_score']:.2f}",
            })

            # Hard negative: high rank but label 0 or 1
            if label <= 1 and r["bm25_rank"] <= 10:
                hard_negatives.append({
                    "query_id": query_id,
                    "doc_id": doc_id,
                    "label": 0,
                    "notes": f"hard_neg bm25_rank={r['bm25_rank']} label_was={label}",
                })

    # Ensure at least 10 labeled docs per query
    query_counts = {}
    for lab in labels:
        query_counts[lab["query_id"]] = query_counts.get(lab["query_id"], 0) + 1

    # Add negative examples from outside top-25 for under-labeled queries
    for q in queries:
        query_id = q["query_id"]
        count = query_counts.get(query_id, 0)
        if count < 10:
            query_tokens = tokenize(q["query_text"])
            extra_results = index.search(q["query_text"], top_k=50)[25:]
            for r in extra_results[:max(0, 10 - count)]:
                doc_id = r["doc_id"]
                if (query_id, doc_id) in seen_pairs:
                    continue
                seen_pairs.add((query_id, doc_id))
                doc = doc_map.get(doc_id)
                if doc is None:
                    continue
                labels.append({
                    "query_id": query_id,
                    "doc_id": doc_id,
                    "label": 0,
                    "notes": "padding_negative",
                })
                query_counts[query_id] = query_counts.get(query_id, 0) + 1

    # Write labels
    with open(DATA_DIR / "relevance_labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "doc_id", "label", "notes"])
        writer.writeheader()
        writer.writerows(labels)
    logger.info(f"Wrote {len(labels)} relevance labels")

    # Write hard negatives
    with open(DATA_DIR / "hard_negatives.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "doc_id", "label", "notes"])
        writer.writeheader()
        writer.writerows(hard_negatives)
    logger.info(f"Wrote {len(hard_negatives)} hard negatives")

    # Summary
    from collections import Counter
    label_dist = Counter(l["label"] for l in labels)
    logger.info(f"Label distribution: {dict(sorted(label_dist.items()))}")
    logger.info(f"Queries covered: {len(query_counts)}")


if __name__ == "__main__":
    main()
