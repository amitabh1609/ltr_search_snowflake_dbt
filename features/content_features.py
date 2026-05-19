"""Content document features — looked up from pre-computed cache."""


def compute_content_features(precomputed: dict) -> dict:
    return {
        "has_code_block": precomputed.get("has_code_block", 0),
        "has_table": precomputed.get("has_table", 0),
        "doc_length_tokens": precomputed.get("doc_length_tokens", 100),
        "contains_config_keyword": precomputed.get("contains_config_keyword", 0),
        "doc_recency_days": precomputed.get("doc_recency_days", 365.0),
    }
