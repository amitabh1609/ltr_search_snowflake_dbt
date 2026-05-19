"""Qdrant connection and collection management."""

from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from pathlib import Path
import os

COLLECTION_NAME = "docs"
VECTOR_SIZE = 1024  # BGE-large-en-v1.5 output dim
QDRANT_PATH = str(Path(__file__).parent.parent / "data" / "qdrant_storage")


def get_qdrant_client() -> _QdrantClient:
    host = os.getenv("QDRANT_HOST", "localhost")
    port = int(os.getenv("QDRANT_PORT", "6333"))
    # Prefer in-process local mode for dev; use remote for Docker
    if host == "localhost" and not os.getenv("QDRANT_USE_REMOTE"):
        return _QdrantClient(path=QDRANT_PATH)
    return _QdrantClient(host=host, port=port)


def ensure_collection(client: _QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
