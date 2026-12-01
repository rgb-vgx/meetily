# Speaker-embedding service: pyannote/wespeaker ResNet34.
# CPU torch build keeps the image small; set EMBEDDING_DEVICE=cuda with a GPU
# torch base if you need it.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libsndfile1 curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch torchaudio \
 && pip install --no-cache-dir "pyannote.audio>=3.1" "numpy>=1.26"

COPY tools/diar-web/embed_helper.py /app/tools/diar-web/embed_helper.py
COPY deploy/services/embed_service.py /app/deploy/services/embed_service.py

ENV PYTHONUNBUFFERED=1 \
    DIAR_WEB_DIR=/app/tools/diar-web \
    HF_HOME=/hf \
    EMBEDDING_DEVICE=cpu \
    EMBEDDING_PORT=8080

EXPOSE 8080
CMD ["python3", "/app/deploy/services/embed_service.py"]
