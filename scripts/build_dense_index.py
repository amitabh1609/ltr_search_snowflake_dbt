"""Build and persist the Qdrant dense index with BGE-large embeddings."""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.dense import DenseIndex

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    index = DenseIndex()
    index.load_model()
    index.build()
    print("Dense index built successfully.")
