FROM python:3.13-slim

WORKDIR /app

# Install system deps for chromadb (grpcio) and fastembed
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project
COPY pyproject.toml requirements.txt README.md ./
COPY ragine/ ./ragine/

# Install Python deps
RUN pip install --no-cache-dir -e . uvicorn[standard] loguru prometheus-client

# Pre-download embedding model (bge-small-zh-v1.5)
RUN python3 -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-zh-v1.5')" 2>/dev/null || true

# Volume for persistence
VOLUME ["/data"]

ENV RAGINE_CHROMA_PATH=/data \
    RAGINE_ES_HOST=http://elasticsearch:9200 \
    PYTHONUNBUFFERED=1

EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
    CMD curl -sf http://localhost:8090/health | python3 -c "import sys,json; d=json.load(sys.stdin); sys.exit(0 if d.get('status')=='ok' else 1)"

CMD ["uvicorn", "ragine.server:app", "--host", "0.0.0.0", "--port", "8090"]
