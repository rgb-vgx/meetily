#!/usr/bin/env bash
# One-command setup + start for the local meeting-note web service.
#
# Usage:
#   ./running.sh                 # setup and run in foreground
#   PORT=8443 ./running.sh       # override port
#   SUMMARY_PROVIDER=ollama ./running.sh
#
# Optional secret file (never commit):
#   running.env                  # HF_TOKEN=..., ENDPOINT_LLM=..., API_KEY=..., OLLAMA_*
#
# The service records audio locally and runs models on this machine.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEB="$ROOT/tools/diar-web"
# Optional local secrets/config. Do not commit this file.
if [[ -f "$ROOT/running.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/running.env"
  set +a
fi

NEMO_PREFIX="${NEMO_PREFIX:-$HOME/.local/share/nemo-speech}"
DIAR_MODEL="${DIAR_MODEL:-$HOME/.local/share/com.meetily.ai/models/diarization/Nemotron-3-Diarization.q8_0.gguf}"
WHISPER_MODEL="${WHISPER_MODEL:-$HOME/.local/share/com.meetily.ai/models/ggml-large-v3-turbo.bin}"
PORT="${DIAR_WEB_PORT:-${PORT:-8443}}"

log() { printf '[running] %s\n' "$*"; }
die() { printf '[running] ERROR: %s\n' "$*" >&2; exit 1; }

need() {
  command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

need python3
need ffmpeg
need openssl

[[ -f "$WEB/server.py" ]] || die "missing $WEB/server.py"
[[ -f "$WEB/run.sh" ]] || die "missing $WEB/run.sh"

# ---- pick a Python environment that has pyannote/torch for speaker embedding
if [[ -z "${SPEAKER_PYTHON:-}" ]]; then
  for candidate in \
    "$HOME/.local/share/meetily-speaker-venv/bin/python" \
    "/tmp/pyannote-venv/bin/python"; do
    if [[ -x "$candidate" ]]; then
      SPEAKER_PYTHON="$candidate"
      break
    fi
  done
fi
if [[ -z "${SPEAKER_PYTHON:-}" ]]; then
  log "WARNING: no speaker-embedding venv found; linker/enrollment will be disabled."
  log "         Set SPEAKER_PYTHON=/path/to/venv/bin/python (pyannote.audio + torch)."
  export SPEAKER_LINKER=0
else
  export SPEAKER_PYTHON
  log "speaker python: $SPEAKER_PYTHON"
fi

# ---- model files
[[ -s "$DIAR_MODEL" ]] || die "missing diarization model: $DIAR_MODEL"
if [[ ! -s "$WHISPER_MODEL" ]]; then
  log "WARNING: fallback whisper model missing: $WHISPER_MODEL (fw-helper may still download its own model)"
fi

# ---- build the NeMo diarization helper if needed
if [[ ! -x "$ROOT/tools/nemo-diar-helper/nemo-diar-helper" ]]; then
  need make
  need cc
  log "building nemo-diar-helper..."
  make -C "$ROOT/tools/nemo-diar-helper" NEMO_PREFIX="$NEMO_PREFIX"
fi

# ---- sidecars
[[ -x "$ROOT/tools/fw-helper/fw-whisper-helper" ]] || die "missing ASR sidecar: tools/fw-helper/fw-whisper-helper"
export WHISPER_BIN="${WHISPER_BIN:-$ROOT/tools/fw-helper/fw-whisper-helper}"
export DIAR_BIN="${DIAR_BIN:-$ROOT/tools/nemo-diar-helper/nemo-diar-helper}"

# ---- optional nemo-speech realtime ASR for live draft text
# Nemotron 3.5 speech-LLM recognizes complete audio only, so the SDK cannot
# stream it; the HTTP server exposes a realtime WebSocket that does chunked
# streaming and is fast enough for drafts (~0.4 s to first partial).
NEMO_BIN="${NEMO_SPEECH_BIN:-$HOME/.local/share/nemo-speech/bin/nemo-speech}"
LIVE_DIAR_MODE="${LIVE_DIAR_MODE:-http}"
LIVE_DIAR_HTTP_READY="${LIVE_DIAR_HTTP_READY:-0}"
if [[ -z "${NEMO_ASR_GGUF:-}" ]]; then
  NEMO_ASR_GGUF="$(ls "$HOME"/.cache/nemo-speech/models/nvidia/nemotron-3.5-asr-streaming-0.6b/*/*.q8_0.gguf 2>/dev/null | head -1 || true)"
fi
if [[ "${NEMO_ASR_STREAM:-0}" == "1" && -x "$NEMO_BIN" && -n "${NEMO_ASR_GGUF:-}" ]]; then
  NEMO_ASR_PORT="${NEMO_ASR_PORT:-8092}"
  NEMO_SERVE_ARGS=(serve --asr-model "$NEMO_ASR_GGUF" --host 127.0.0.1 --port "$NEMO_ASR_PORT" --no-ui)
  if [[ "$LIVE_DIAR_MODE" == "http" && -s "$DIAR_MODEL" ]]; then
    NEMO_SERVE_ARGS+=(--diar-model "$DIAR_MODEL")
    log "live diarization: HTTP (nemo-speech speaker tags)"
  else
    log "live diarization: local helper"
  fi
  if ! ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${NEMO_ASR_PORT}$"; then
    log "starting nemo-speech ASR stream on 127.0.0.1:$NEMO_ASR_PORT"
    nohup "$NEMO_BIN" "${NEMO_SERVE_ARGS[@]}" \
      > /tmp/meetily-nemo-asr.log 2>&1 &
    for _ in $(seq 1 30); do
      sleep 1
      if curl -fsS "http://127.0.0.1:$NEMO_ASR_PORT/health" >/dev/null 2>&1; then
        break
      fi
    done
  fi
  if curl -fsS "http://127.0.0.1:$NEMO_ASR_PORT/health" >/dev/null 2>&1; then
    export ASR_STREAM_URL="ws://127.0.0.1:$NEMO_ASR_PORT/v1/audio/transcriptions/realtime"
    READY_JSON="$(curl -fsS "http://127.0.0.1:$NEMO_ASR_PORT/ready" 2>/dev/null || true)"
    if [[ "$LIVE_DIAR_MODE" == "http" ]] && [[ "$READY_JSON" == *'"diarization"'* ]]; then
      LIVE_DIAR_HTTP_READY=1
      log "live speaker tags: $ASR_STREAM_URL"
    else
      LIVE_DIAR_HTTP_READY=0
      log "live speaker tags unavailable; live path falls back to nemo-diar-helper"
    fi
    export LIVE_DIAR_HTTP_READY
    log "streaming ASR drafts: $ASR_STREAM_URL"
  else
    log "WARNING: nemo-speech ASR stream did not become ready; drafts fall back to whisper partials"
  fi
else
  log "streaming ASR drafts disabled (NEMO_ASR_STREAM=0 or model missing)"
fi
export LIVE_DIAR_MODE
export DIARIZATION_MODE="${DIARIZATION_MODE:-streaming}"

# ---- network / runtime
if [[ -z "${DIAR_WEB_HOST:-}" ]]; then
  DIAR_WEB_HOST="$(tailscale ip -4 2>/dev/null | head -1 || true)"
  DIAR_WEB_HOST="${DIAR_WEB_HOST:-0.0.0.0}"
fi
export DIAR_WEB_HOST DIAR_WEB_PORT="$PORT"
export SPEAKER_LINKER="${SPEAKER_LINKER:-1}"
export RECORD_AUDIO="${RECORD_AUDIO:-1}"
export OFFLINE_REFINE="${OFFLINE_REFINE:-1}"
# Final offline diarization backend. auto prefers MSDD, then HTTP, then pyannote.
export REFINE_DIARIZER="${REFINE_DIARIZER:-auto}"
export MSDD_PYTHON="${MSDD_PYTHON:-$HOME/.local/share/meetily-msdd-venv/bin/python}"
export MSDD_SCRIPT="${MSDD_SCRIPT:-$WEB/msdd_diarize.py}"
export MSDD_MODEL="${MSDD_MODEL:-diar_msdd_telephonic}"
export MSDD_VAD_MODEL="${MSDD_VAD_MODEL:-vad_multilingual_marblenet}"
export MSDD_DEVICE="${MSDD_DEVICE:-cuda}"
export MSDD_MAX_SPEAKERS="${MSDD_MAX_SPEAKERS:-20}"
export MSDD_TIMEOUT="${MSDD_TIMEOUT:-7200}"
export MSDD_AUTO_ALWAYS="${MSDD_AUTO_ALWAYS:-0}"
export MSDD_AUTO_MIN_SPEAKERS="${MSDD_AUTO_MIN_SPEAKERS:-8}"
export MSDD_AUTO_MIN_SECONDS="${MSDD_AUTO_MIN_SECONDS:-600}"
# Full-file Nemotron final pass (REFINE_DIARIZER=nemotron). Same GGUF as live.
export NEMO_SPEECH_BIN="${NEMO_SPEECH_BIN:-$NEMO_BIN}"
export NEMO_DEVICE="${NEMO_DEVICE:-cuda}"
export NEMO_FINAL_PRESET="${NEMO_FINAL_PRESET:-v3-offline}"
export NEMO_FINAL_TIMEOUT="${NEMO_FINAL_TIMEOUT:-1800}"
# Offline global identity merge after stop (long-meeting speaker drift).
export GLOBAL_RECLUSTER="${GLOBAL_RECLUSTER:-1}"
export RECLUSTER_MODE="${RECLUSTER_MODE:-auto}"
export RECLUSTER_MERGE_THRESHOLD="${RECLUSTER_MERGE_THRESHOLD:-0.68}"
export RECLUSTER_PYANNOTE_THRESHOLD="${RECLUSTER_PYANNOTE_THRESHOLD:-0.78}"
export RECLUSTER_KMEANS_EXTRA="${RECLUSTER_KMEANS_EXTRA:-2}"
export RECLUSTER_PARTITION_CONSENSUS="${RECLUSTER_PARTITION_CONSENSUS:-0.6}"
export RECLUSTER_KMEANS_MIN_SECONDS="${RECLUSTER_KMEANS_MIN_SECONDS:-900}"
# Optional evidence-constrained LLM speaker naming.
export LLM_NAMING="${LLM_NAMING:-0}"
export WORD_AMBIGUOUS_MIN_PROB="${WORD_AMBIGUOUS_MIN_PROB:-0.4}"
export ENROLL_ASNORM="${ENROLL_ASNORM:-0}"
export ENROLL_ASNORM_THRESHOLD="${ENROLL_ASNORM_THRESHOLD:-1.0}"
export ENROLL_MIN_SPEECH_S="${ENROLL_MIN_SPEECH_S:-2.0}"
export FW_MODEL="${FW_MODEL:-Systran/faster-whisper-large-v3}"
export FW_NORMALIZE_LEVEL="${FW_NORMALIZE_LEVEL:-1}"
export FW_VAD_GATE="${FW_VAD_GATE:-1}"
export FW_MIN_GATE_RMS="${FW_MIN_GATE_RMS:-0.001}"
export OFFLINE_DENOISE="${OFFLINE_DENOISE:-}"
export OFFLINE_DENOISE_NR="${OFFLINE_DENOISE_NR:-12}"
export OFFLINE_DENOISE_NF="${OFFLINE_DENOISE_NF:--25}"
export OFFLINE_HOTWORDS="${OFFLINE_HOTWORDS:-0}"
export LLM_HOTWORDS="${LLM_HOTWORDS:-0}"
export OFFLINE_HOTWORDS_MAX="${OFFLINE_HOTWORDS_MAX:-15}"
export OFFLINE_ACTIVITY_GATE="${OFFLINE_ACTIVITY_GATE:-0}"
export OFFLINE_ACTIVITY_PAD_S="${OFFLINE_ACTIVITY_PAD_S:-0.5}"
export FW_NO_SPEECH_THRESHOLD="${FW_NO_SPEECH_THRESHOLD:-0.6}"
export FW_LOGPROB_FLOOR="${FW_LOGPROB_FLOOR:--1.0}"
export FW_COMPRESSION_MAX="${FW_COMPRESSION_MAX:-2.4}"
export FW_WORD_CONF_FLOOR="${FW_WORD_CONF_FLOOR:-0.45}"
export FW_PROMPT="${FW_PROMPT:-}"
export SUMMARY_PROVIDER="${SUMMARY_PROVIDER:-opencode}"

# Auto-summary needs a configured provider. Without a key, keep the service up
# but skip the automatic summary (manual summary shows the provider error).
if [[ "$SUMMARY_PROVIDER" == "opencode" && -z "${OPENCODE_API_KEY:-}${API_KEY:-}" ]]; then
  log "WARNING: API_KEY/OPENCODE_API_KEY not set; AUTO_SUMMARY_AFTER_STOP disabled."
  export AUTO_SUMMARY_AFTER_STOP="${AUTO_SUMMARY_AFTER_STOP:-0}"
fi

# ---- already listening?
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${PORT}$"; then
  log "port $PORT already listening; service may already be running."
  log "open https://$DIAR_WEB_HOST:$PORT/ (token in $WEB/.token)"
  exit 0
fi

log "starting web service on https://$DIAR_WEB_HOST:$PORT"
log "press Ctrl+C to stop"
exec "$WEB/run.sh"
