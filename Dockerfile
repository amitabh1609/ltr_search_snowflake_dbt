FROM python:3.11-slim

WORKDIR /app

# System deps for LightGBM (libomp) and building wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ make curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-load BGE model weights at build time to keep startup fast
RUN python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-en-v1.5')" || true

EXPOSE 8000

ENV QDRANT_USE_REMOTE=1
ENV QDRANT_HOST=qdrant
ENV QDRANT_PORT=6333

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
