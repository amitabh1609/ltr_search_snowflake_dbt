"""BM25 index and search over the document corpus."""

import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi

CORPUS_DIR = Path(__file__).parent.parent / "data" / "corpus"


def tokenize(text: str) -> List[str]:
    """Whitespace + lowercase tokenization — preserves technical terms."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9_\-\.]", " ", text)
    return [t for t in text.split() if t]


class BM25Index:
    def __init__(self):
        self.docs: List[Dict] = []
        self.doc_ids: List[str] = []
        self.bm25: Optional[BM25Okapi] = None

    def build(self, corpus_dir: Path = CORPUS_DIR):
        """Load corpus and build BM25 index."""
        self.docs = []
        for path in sorted(corpus_dir.glob("*.json")):
            if path.name == "index.json":
                continue
            with open(path) as f:
                self.docs.append(json.load(f))

        self.doc_ids = [d["doc_id"] for d in self.docs]
        corpus_tokens = [
            tokenize(d["title"] + " " + d["content"])
            for d in self.docs
        ]
        self.bm25 = BM25Okapi(corpus_tokens)

    def search(self, query: str, top_k: int = 50) -> List[Dict]:
        """Return top_k results as [{'doc_id', 'bm25_score', 'bm25_rank'}]."""
        if self.bm25 is None:
            raise RuntimeError("Index not built. Call build() first.")

        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for rank, (idx, score) in enumerate(indexed, start=1):
            results.append({
                "doc_id": self.doc_ids[idx],
                "bm25_score": float(score),
                "bm25_rank": rank,
            })
        return results

    def get_doc(self, doc_id: str) -> Optional[Dict]:
        for d in self.docs:
            if d["doc_id"] == doc_id:
                return d
        return None

    def get_all_docs(self) -> List[Dict]:
        return self.docs


_index: Optional[BM25Index] = None


def get_index(corpus_dir: Path = CORPUS_DIR) -> BM25Index:
    global _index
    if _index is None:
        _index = BM25Index()
        _index.build(corpus_dir)
    return _index
