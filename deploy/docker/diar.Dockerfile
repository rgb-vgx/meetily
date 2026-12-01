# Streaming diarization + live ASR service (nemo-speech serve).
# The nemo-speech prefix and GGUF models are mounted at run time:
#   /opt/nemo-speech          -> ~/.local/share/nemo-speech
#   /models/...               -> GGUF files
# nemo-speech links libcuda at load time even for --device cpu. The image
# ships a tiny stub at the default loader path so CPU clusters work; on GPU
# nodes the NVIDIA container runtime mounts the real driver over the same
# path, so CUDA is used normally.
FROM ubuntu:22.04 AS cudastub

RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
RUN printf 'int cuda_stub_marker = 0;\n' > /stub.c \
 && mkdir -p /stub \
 && gcc -shared -fPIC -o /stub/libcuda.so.1 /stub.c

FROM ubuntu:22.04

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libstdc++6 ca-certificates curl python3 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=cudastub /stub/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1
COPY tools/diar-web/conf.py /app/tools/diar-web/conf.py
COPY deploy/services/run_diar.py /app/deploy/services/run_diar.py

# Only non-configuration environment lives in the image; everything else comes
# from /etc/meetily/conf.json (or explicit -e overrides).
ENV LD_LIBRARY_PATH=/opt/nemo-speech/lib \
    DIAR_WEB_DIR=/app/tools/diar-web

EXPOSE 8080
ENTRYPOINT ["python3", "/app/deploy/services/run_diar.py"]
