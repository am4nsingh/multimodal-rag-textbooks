FROM python:3.11-slim

# libgl1 replaces libgl1-mesa-glx, which no longer exists in current Debian images.
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
COPY configs/ configs/

RUN pip install --no-cache-dir "."

# Ollama runs on the host, not in this container. On Docker Desktop the host is
# reachable as host.docker.internal; on Linux add --add-host=host.docker.internal:host-gateway.
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434

# Persist indexes, caches and uploads across container restarts:
#   docker run -p 8501:8501 -v rag-data:/app/data multimodal-rag
VOLUME ["/app/data"]

EXPOSE 8501

CMD ["streamlit", "run", "src/ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
