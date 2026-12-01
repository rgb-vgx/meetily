# pyannote diarization service (GPU). Reuses the embed image because it
# already ships torch cu128 + pyannote.audio 4.x; only the entrypoint differs.
FROM meetily/embed:cuda

COPY deploy/services/pyannote_service.py /app/deploy/services/pyannote_service.py

ENV PYTHONUNBUFFERED=1 \
    PYANNOTE_DEVICE=cuda \
    HF_HOME=/hf

EXPOSE 8080
CMD ["python3", "/app/deploy/services/pyannote_service.py"]
