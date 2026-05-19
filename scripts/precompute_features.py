"""
Pre-compute document-side features at index time.
Stores a dict keyed by doc_id → feature values in data/doc_features.pkl.
Run once; never re-computed at query time.
"""

import json
import pickle
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CORPUS_DIR = Path(__file__).parent.parent / "data" / "corpus"
DATA_DIR = Path(__file__).parent.parent / "data"

SECTION_TYPE_MAP = {"reference": 0, "guide": 1, "tutorial": 2, "api": 3, "faq": 4}
SOURCE_SYSTEM_MAP = {"dbt": 0, "snowflake": 1}
CONFIG_KEYWORDS = {"config", "settings", "parameter", "option", "flag", "enable", "disable"}

import re
from datetime import datetime, timezone


def count_tokens(text: str) -> int:
    return len(text.split())


def has_code_block(content: str) -> bool:
    return "```" in content or bool(re.search(r"<code>|<pre>", content))


def has_table(content: str) -> bool:
    return bool(re.search(r"\|[-|]+\|", content)) or "<table" in content


def contains_config_keyword(content: str) -> bool:
    tokens = set(content.lower().split())
    return bool(tokens & CONFIG_KEYWORDS)


def compute_recency_days(last_updated: str | None) -> float | None:
    if not last_updated:
        return None
    try:
        dt = datetime.fromisoformat(last_updated)
        now = datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (now - dt).days
    except Exception:
        return None


def main():
    docs = []
    for path in sorted(CORPUS_DIR.glob("*.json")):
        if path.name == "index.json":
            continue
        with open(path) as f:
            docs.append(json.load(f))

    logger.info(f"Processing {len(docs)} documents...")

    # Compute recency; collect valid values for median imputation
    recency_values = []
    raw_recency = {}
    for doc in docs:
        r = compute_recency_days(doc.get("last_updated"))
        raw_recency[doc["doc_id"]] = r
        if r is not None:
            recency_values.append(r)

    if recency_values:
        import statistics
        median_recency = statistics.median(recency_values)
    else:
        median_recency = 365  # assume 1-year-old docs

    features = {}
    for doc in docs:
        doc_id = doc["doc_id"]
        content = doc.get("content", "")

        recency = raw_recency[doc_id]
        if recency is None:
            recency = median_recency

        features[doc_id] = {
            "doc_length_tokens": count_tokens(content),
            "has_code_block": int(has_code_block(content)),
            "has_table": int(has_table(content)),
            "section_type_encoded": SECTION_TYPE_MAP.get(doc.get("section_type", "guide"), 1),
            "heading_depth": doc.get("heading_depth", 2),
            "chunk_position": doc.get("chunk_position", 0.5),
            "url_depth": doc.get("url_depth", 3),
            "source_system_encoded": SOURCE_SYSTEM_MAP.get(doc.get("source_system", "dbt"), 0),
            "doc_recency_days": float(recency),
            "contains_config_keyword": int(contains_config_keyword(content)),
        }

    out_path = DATA_DIR / "doc_features.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(features, f)

    logger.info(f"Saved {len(features)} document feature vectors → {out_path}")
    # Quick sanity check
    sample_id = next(iter(features))
    logger.info(f"Sample ({sample_id}): {features[sample_id]}")


if __name__ == "__main__":
    main()
