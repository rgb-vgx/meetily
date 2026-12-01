#!/usr/bin/env bash
# Start nemo-speech serve as the diarization/live-ASR microservice.
set -euo pipefail

args=(
  serve
  --host 0.0.0.0
  --port "${DIAR_PORT:-8080}"
  --no-ui
  --asr-model "${ASR_MODEL}"
  --diar-model "${DIAR_MODEL}"
  --device "${DIAR_DEVICE:-cpu}"
)
if [[ -n "${NEMO_API_KEY:-}" ]]; then
  args+=(--api-key "${NEMO_API_KEY}")
fi
if [[ -n "${NEMO_VAD_MODEL:-}" ]]; then
  args+=(--vad-model "${NEMO_VAD_MODEL}")
fi
exec /opt/nemo-speech/bin/nemo-speech "${args[@]}"
