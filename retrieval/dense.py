"""BGE-large dense retrieval backed by Qdrant."""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client.models import PointStruct

from retrieval.qdrant_client import get_qdrant_client, ensure_collection, COLLECTION_NAME

logger = logging.getLogger(__name__)

CORPUS_DIR = Path(__file__).parent.parent / "data" / "corpus"
MODEL_NAME = "BAAI/bge-large-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseIndex:
    def __init__(self):
        self.model: Optional[SentenceTransformer] = None
        self.client = None
        self._doc_meta: Dict[str, Dict] = {}

    def load_model(self):
        import os
        # Disable tokenizer parallelism before loading to avoid fork conflicts with Qdrant portalocker
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        logger.info(f"Loading {MODEL_NAME}...")
        self.model = SentenceTransformer(MODEL_NAME)
        # Wait for tokenizer workers to settle before opening Qdrant file lock
        import time; time.sleep(0.5)
        self.client = get_qdrant_client()
        ensure_collection(self.client)

    def build(self, corpus_dir: Path = CORPUS_DIR, batch_size: int = 32):
        """Embed all documents and upsert into Qdrant."""
        if self.model is None:
            self.load_model()

        docs = []
        for path in sorted(corpus_dir.glob("*.json")):
            if path.name == "index.json":
                continue
            with open(path) as f:
                docs.append(json.load(f))

        self._doc_meta = {d["doc_id"]: d for d in docs}

        logger.info(f"Embedding {len(docs)} documents...")
        texts = [d["title"] + " " + d["content"] for d in docs]

        points = []
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i : i + batch_size]
            batch_texts = texts[i : i + batch_size]
            embeddings = self.model.encode(batch_texts, normalize_embeddings=True)
            for doc, emb in zip(batch_docs, embeddings):
                # Use integer ID derived from doc_id for Qdrant
                points.append(PointStruct(
                    id=abs(hash(doc["doc_id"])) % (2**31),
                    vector=emb.tolist(),
                    payload={"doc_id": doc["doc_id"]},
                ))
            if (i // batch_size) % 5 == 0:
                logger.info(f"  Embedded {min(i + batch_size, len(docs))}/{len(docs)}")

        # Upsert in batches
        for i in range(0, len(points), 100):
            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points[i : i + 100],
            )
        logger.info("Dense index built.")

    def search(self, query: str, top_k: int = 50) -> List[Dict]:
        """Return top_k results as [{'doc_id', 'cosine_similarity', 'dense_rank'}]."""
        if self.model is None:
            self.load_model()

        query_emb = self.model.encode(
            [QUERY_PREFIX + query], normalize_embeddings=True
        )[0]

        response = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_emb.tolist(),
            limit=top_k,
            with_payload=True,
        )
        hits = response.points
        results = []
        for rank, hit in enumerate(hits, start=1):
            results.append({
                "doc_id": hit.payload["doc_id"],
                "cosine_similarity": float(hit.score),
                "dense_rank": rank,
            })
        return results

    def encode_query(self, query: str) -> np.ndarray:
        if self.model is None:
            self.load_model()
        return self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]

    def get_doc(self, doc_id: str) -> Optional[Dict]:
        return self._doc_meta.get(doc_id)


_dense_index: Optional[DenseIndex] = None


def get_dense_index() -> DenseIndex:
    global _dense_index
    if _dense_index is None:
        _dense_index = DenseIndex()
        _dense_index.load_model()
    return _dense_index
