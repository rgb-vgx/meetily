#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WEB="$ROOT/tools/diar-web"
NEMO_PREFIX="${NEMO_PREFIX:-$HOME/.local/share/nemo-speech}"

DIAR_BIN="${DIAR_BIN:-$ROOT/tools/nemo-diar-helper/nemo-diar-helper}"
if [ -z "${WHISPER_BIN:-}" ]; then
  if [ -x "$ROOT/tools/fw-helper/fw-whisper-helper" ]; then
    WHISPER_BIN="$ROOT/tools/fw-helper/fw-whisper-helper"
  else
    WHISPER_BIN="$ROOT/target/release/whisper-helper"
  fi
fi
DIAR_MODEL="${DIAR_MODEL:-$HOME/.local/share/com.meetily.ai/models/diarization/Nemotron-3-Diarization.q8_0.gguf}"
WHISPER_MODEL="${WHISPER_MODEL:-$HOME/.local/share/com.meetily.ai/models/ggml-large-v3-turbo.bin}"

if [ ! -x "$DIAR_BIN" ]; then
  echo "[run] building nemo-diar-helper"
  make -C "$ROOT/tools/nemo-diar-helper" NEMO_PREFIX="$NEMO_PREFIX"
fi

if [ ! -x "$WHISPER_BIN" ]; then
  echo "[run] building whisper-helper (CUDA, sm_86)"
  CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-86}" \
    cargo build --manifest-path "$ROOT/Cargo.toml" -p whisper-helper --release --features cuda
fi

mkdir -p "$WEB/certs"
if [ ! -f "$WEB/certs/cert.pem" ] || [ ! -f "$WEB/certs/key.pem" ]; then
  echo "[run] generating self-signed certificate"
  openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
    -keyout "$WEB/certs/key.pem" -out "$WEB/certs/cert.pem" \
    -subj "/CN=meetily-diar" >/dev/null 2>&1
fi

if [ -z "${DIAR_WEB_TOKEN:-}" ]; then
  if [ ! -f "$WEB/.token" ]; then
    openssl rand -hex 8 > "$WEB/.token"
  fi
  DIAR_WEB_TOKEN="$(tr -d '[:space:]' < "$WEB/.token")"
fi

if [ -z "${DIAR_WEB_HOST:-}" ]; then
  DIAR_WEB_HOST="$(tailscale ip -4 2>/dev/null | head -1 || true)"
  DIAR_WEB_HOST="${DIAR_WEB_HOST:-0.0.0.0}"
fi

export DIAR_BIN WHISPER_BIN DIAR_MODEL WHISPER_MODEL
export DIAR_WEB_TOKEN DIAR_WEB_HOST
export DIAR_WEB_PORT="${DIAR_WEB_PORT:-8443}"
export DIAR_TLS_CERT="$WEB/certs/cert.pem"
export DIAR_TLS_KEY="$WEB/certs/key.pem"
# The speaker linker needs pyannote.audio + torch. Point SPEAKER_PYTHON at a
# persistent venv for deployment; the server falls back to raw diarization
# slots when no embedding environment is available.
export SPEAKER_LINKER="${SPEAKER_LINKER:-1}"
# ResNet293-LM is optional and was worse on the real-voice A/B, so the
# default stays WeSpeaker ResNet34. Enable it explicitly with:
#   SPEAKER_MODEL=$HOME/.local/share/meetily-speaker-models/wespeaker-voxceleb-resnet293-LM.onnx \
#   SPEAKER_BACKEND=onnx ./tools/diar-web/run.sh

# A/B on the demo clips: large-v3 gives better punctuation/entity recall than
# PhoWhisper-large; keep it switchable with FW_MODEL=... for noisy domains.
export FW_MODEL="${FW_MODEL:-Systran/faster-whisper-large-v3}"
export FW_NORMALIZE_LEVEL="${FW_NORMALIZE_LEVEL:-1}"
export FW_VAD_GATE="${FW_VAD_GATE:-1}"
export FW_MIN_GATE_RMS="${FW_MIN_GATE_RMS:-0.001}"
# The Diarization check page can also run pyannote speaker-diarization-3.1.
# That pipeline is gated: put HF_TOKEN=... in running.env (or the environment)
# after accepting the model terms on Hugging Face.
export HF_TOKEN="${HF_TOKEN:-}"
# Match the desktop app's longer ASR context; smaller values reduce latency.
export FW_WINDOW_SECONDS="${FW_WINDOW_SECONDS:-20}"
# Provisional draft pass stays on; the UI shows drafts as completed chunks,
# not as a live stream (set FW_PARTIAL=0 to skip the extra pass).
export FW_PARTIAL="${FW_PARTIAL:-1}"
export FW_PARTIAL_MODEL="${FW_PARTIAL_MODEL:-Systran/faster-whisper-small}"
# After stop, re-diarize the recording with pyannote (known speaker count from
# the page improves role separation on real meeting audio). Set to "none" to
# keep the live Nemotron segments in the refined transcript.
export REFINE_DIARIZER="${REFINE_DIARIZER:-auto}"
# Offline MSDD/TS-VAD backend. Point MSDD_PYTHON at a NeMo 2.6 venv; `auto`
# prefers MSDD, then HTTP diarization, then pyannote.
export MSDD_PYTHON="${MSDD_PYTHON:-$HOME/.local/share/meetily-msdd-venv/bin/python}"
export MSDD_SCRIPT="${MSDD_SCRIPT:-$WEB/msdd_diarize.py}"
export MSDD_MODEL="${MSDD_MODEL:-diar_msdd_telephonic}"
export MSDD_VAD_MODEL="${MSDD_VAD_MODEL:-vad_multilingual_marblenet}"
export MSDD_DEVICE="${MSDD_DEVICE:-cuda}"
export MSDD_MAX_SPEAKERS="${MSDD_MAX_SPEAKERS:-20}"
export MSDD_TIMEOUT="${MSDD_TIMEOUT:-7200}"
# auto policy: MSDD for >8 expected speakers or sessions >= 10 minutes.
export MSDD_AUTO_ALWAYS="${MSDD_AUTO_ALWAYS:-0}"
export MSDD_AUTO_MIN_SPEAKERS="${MSDD_AUTO_MIN_SPEAKERS:-8}"
export MSDD_AUTO_MIN_SECONDS="${MSDD_AUTO_MIN_SECONDS:-600}"
# Optional live shadow correction: a warm pyannote worker relabels older
# utterances when it disagrees with the streaming diarization. Off by default
# until it has been validated on real recordings.
export PYANNOTE_LIVE="${PYANNOTE_LIVE:-0}"
# Live diarization source: http (nemo-speech WebSocket speaker tags) or helper
# (local nemo-diar-helper C SDK). running.sh sets LIVE_DIAR_HTTP_READY=1 only
# when the HTTP server actually loaded a diarization model.
export LIVE_DIAR_MODE="${LIVE_DIAR_MODE:-http}"
export LIVE_DIAR_HTTP_READY="${LIVE_DIAR_HTTP_READY:-0}"
export DIARIZATION_MODE="${DIARIZATION_MODE:-streaming}"
# After stop, revisit the whole session and merge identities the live linker
# split (long-meeting drift). Speech activity is never changed; only speaker
# labels are merged, and concurrent voices are never merged.
export GLOBAL_RECLUSTER="${GLOBAL_RECLUSTER:-1}"
export RECLUSTER_MODE="${RECLUSTER_MODE:-auto}"
export RECLUSTER_MERGE_THRESHOLD="${RECLUSTER_MERGE_THRESHOLD:-0.68}"
export RECLUSTER_PYANNOTE_THRESHOLD="${RECLUSTER_PYANNOTE_THRESHOLD:-0.78}"
export RECLUSTER_KMEANS_EXTRA="${RECLUSTER_KMEANS_EXTRA:-2}"
export RECLUSTER_PARTITION_CONSENSUS="${RECLUSTER_PARTITION_CONSENSUS:-0.6}"
export RECLUSTER_KMEANS_MIN_SECONDS="${RECLUSTER_KMEANS_MIN_SECONDS:-900}"
export RECLUSTER_ASSIGN_UNKNOWN="${RECLUSTER_ASSIGN_UNKNOWN:-0}"
export WORD_AMBIGUOUS_MIN_PROB="${WORD_AMBIGUOUS_MIN_PROB:-0.4}"
export ENROLL_ASNORM="${ENROLL_ASNORM:-0}"
export ENROLL_ASNORM_THRESHOLD="${ENROLL_ASNORM_THRESHOLD:-1.0}"
export ENROLL_MIN_SPEECH_S="${ENROLL_MIN_SPEECH_S:-2.0}"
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
# Optional: let the configured LLM propose speaker names from the meeting
# context and explicit transcript evidence. It never edits transcript text.
export LLM_NAMING="${LLM_NAMING:-0}"
# Applied only to the NeMo helper (it bundles an older libstdc++ that must not
# leak into whisper-helper).
export DIAR_LD_LIBRARY_PATH="$NEMO_PREFIX/lib"

echo "[run] diar:    $DIAR_BIN"
echo "[run] whisper: $WHISPER_BIN"
echo "[run] asr:     $FW_MODEL"
echo "[run] speaker: ${SPEAKER_PYTHON:-auto-detect} (linker=$SPEAKER_LINKER, backend=${SPEAKER_BACKEND:-auto}, model=${SPEAKER_MODEL:-default})"
echo "[run] models:  $DIAR_MODEL"
echo "[run]          $WHISPER_MODEL"

exec python3 "$WEB/server.py"
