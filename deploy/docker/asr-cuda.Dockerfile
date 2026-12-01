# GPU variant of the offline ASR service.
# ctranslate2 needs cuBLAS + cuDNN from the NVIDIA pip wheels; the driver
# (libcuda) comes from the GPU-enabled runtime / host mount.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir "faster-whisper>=1.1" "numpy>=1.26" \
        nvidia-cublas-cu12 nvidia-cudnn-cu12

COPY tools/diar-web /app/tools/diar-web
COPY deploy/services/asr_service.py /app/deploy/services/asr_service.py

ENV PYTHONUNBUFFERED=1 \
    DIAR_WEB_DIR=/app/tools/diar-web \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib

EXPOSE 8080
CMD ["python3", "/app/deploy/services/asr_service.py"]
