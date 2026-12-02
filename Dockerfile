FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/opt/torch_cache \
    DATA_DIR=/app/data \
    PORT=8000

WORKDIR /app

# System audio codecs & healthcheck utility (ffmpeg + libsndfile1 for MP3/FLAC/WAV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first to avoid ~2.5 GB CUDA bloat in deployment
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio && \
    pip install -r requirements.txt

# Pre-download Beat This! checkpoint into TORCH_HOME so cold starts work immediately
RUN mkdir -p /opt/torch_cache && \
    python -c "from beat_this.inference import load_checkpoint; load_checkpoint('final0', 'cpu')"

# Copy application source
COPY app ./app
COPY evals ./evals
COPY tests ./tests
COPY .env.example ./.env.example

# Non-root user & writable runtime directories
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/data/uploads /app/data/outputs /app/data/processed /app/data/sessions && \
    chown -R appuser:appuser /app /opt/torch_cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1

# Single worker (--workers 1) preserves in-memory EditSession state across requests
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
