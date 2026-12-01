# Meeting-note web service (CPU only): WebSocket/HTTPS server + static UI.
# Model inference runs in the asr/embed/diar services over HTTP/WS.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# websockets 10.4 is the API server.py is written against (the 14+
# ServerConnection process_request signature breaks it).
RUN pip install --no-cache-dir "numpy>=1.26" "websockets==10.4"

COPY tools/diar-web /app/tools/diar-web
COPY deploy/services /app/deploy/services

ENV PYTHONUNBUFFERED=1 \
    DIAR_WEB_HOST=0.0.0.0 \
    DIAR_WEB_PORT=8443 \
    LLM_NAMING=0 \
    AUTO_SUMMARY_AFTER_STOP=0

EXPOSE 8443
CMD ["python3", "/app/tools/diar-web/server.py"]
