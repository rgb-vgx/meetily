#!/usr/bin/env bash
# One-command setup + start for the local meeting-note web service.
#
# Usage:
#   ./running.sh                 # setup and run in foreground
#   PORT=8443 ./running.sh       # override port
#   SUMMARY_PROVIDER=ollama ./running.sh
#
# Optional secret file (never commit):
#   running.env                  # OPENCODE_API_KEY=..., OLLAMA_*, ...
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

# ---- network / runtime
if [[ -z "${DIAR_WEB_HOST:-}" ]]; then
  DIAR_WEB_HOST="$(tailscale ip -4 2>/dev/null | head -1 || true)"
  DIAR_WEB_HOST="${DIAR_WEB_HOST:-0.0.0.0}"
fi
export DIAR_WEB_HOST DIAR_WEB_PORT="$PORT"
export SPEAKER_LINKER="${SPEAKER_LINKER:-1}"
export RECORD_AUDIO="${RECORD_AUDIO:-1}"
export OFFLINE_REFINE="${OFFLINE_REFINE:-1}"
export FW_MODEL="${FW_MODEL:-Systran/faster-whisper-large-v3}"
export FW_PROMPT="${FW_PROMPT:-}"
export SUMMARY_PROVIDER="${SUMMARY_PROVIDER:-opencode}"

# Auto-summary needs a configured provider. Without a key, keep the service up
# but skip the automatic summary (manual summary shows the provider error).
if [[ "$SUMMARY_PROVIDER" == "opencode" && -z "${OPENCODE_API_KEY:-}" ]]; then
  log "WARNING: OPENCODE_API_KEY not set; AUTO_SUMMARY_AFTER_STOP disabled."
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
