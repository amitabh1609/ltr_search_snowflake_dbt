"""Lexical query-doc features computed at query time."""

import re
from typing import List, Set


def _tokenize(text: str) -> Set[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9_\-\.]", " ", text)
    return set(t for t in text.split() if t)


def compute_lexical_features(
    query: str,
    doc_title: str,
    doc_content: str,
    bm25_score: float,
    bm25_rank: int,
    total_bm25_results: int,
) -> dict:
    q_tokens = _tokenize(query)
    c_tokens = _tokenize(doc_content)
    t_tokens = _tokenize(doc_title)

    query_token_overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
    title_token_overlap = len(q_tokens & t_tokens) / max(len(q_tokens), 1)
    exact_phrase_match = int(query.lower() in doc_content.lower())

    q_words = query.lower().split()
    query_is_question = int(
        (q_words[0] in {"how", "what", "why", "when", "where", "which", "who"} if q_words else False)
        or query.strip().endswith("?")
    )

    bm25_rank_norm = 1.0 / bm25_rank if bm25_rank > 0 else 0.0

    return {
        "bm25_score": float(bm25_score),
        "bm25_rank_norm": bm25_rank_norm,
        "query_token_overlap": query_token_overlap,
        "title_token_overlap": title_token_overlap,
        "exact_phrase_match": float(exact_phrase_match),
        "query_length_tokens": len(q_words),
        "query_is_question": float(query_is_question),
    }
