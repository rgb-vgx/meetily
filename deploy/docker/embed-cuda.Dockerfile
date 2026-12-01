# GPU variant of the speaker-embedding service (CUDA torch).
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libsndfile1 curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
        torch torchaudio \
 && pip install --no-cache-dir "pyannote.audio>=3.1" "numpy>=1.26"

COPY tools/diar-web/embed_helper.py /app/tools/diar-web/embed_helper.py
COPY tools/diar-web/conf.py /app/tools/diar-web/conf.py
COPY deploy/services/embed_service.py /app/deploy/services/embed_service.py

ENV PYTHONUNBUFFERED=1 \
    DIAR_WEB_DIR=/app/tools/diar-web

EXPOSE 8080
CMD ["python3", "/app/deploy/services/embed_service.py"]
