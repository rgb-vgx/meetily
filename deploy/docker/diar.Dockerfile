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
 && apt-get install -y --no-install-recommends libgomp1 libstdc++6 ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

COPY --from=cudastub /stub/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1
COPY deploy/services/run_diar.sh /usr/local/bin/run_diar.sh
RUN chmod +x /usr/local/bin/run_diar.sh

ENV LD_LIBRARY_PATH=/opt/nemo-speech/lib \
    ASR_MODEL=/models/nemo/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf \
    DIAR_MODEL=/models/nemo/Nemotron-3-Diarization.q8_0.gguf \
    DIAR_DEVICE=cpu \
    DIAR_PORT=8080

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/run_diar.sh"]
