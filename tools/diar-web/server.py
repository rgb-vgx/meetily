#!/usr/bin/env python3
"""Live mic diarization + Whisper transcript web test page.

Serves a self-contained HTTPS page and a WebSocket that pipes 16 kHz float32
PCM into two local helpers:

  nemo-diar-helper  -> Nemotron-3-Diarization streaming segments (JSONL)
  whisper-helper    -> utterances transcribed by whisper.cpp (JSONL)

Audio never leaves this machine: the browser streams to this process over the
tailnet, and this process only writes to the helpers' stdin.
"""

import asyncio
import base64
import json
import mimetypes
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

from conf import apply_conf

_CONF_APPLIED = apply_conf("web")
if _CONF_APPLIED:
    print(
        f"[conf] loaded {len(_CONF_APPLIED)} settings from "
        f"{os.environ.get('MEETILY_CONF', '/etc/meetily/conf.json')}",
        flush=True,
    )

from audio_ring import AudioRing
from embedding_client import EmbeddingClient
from embedding_http import HttpEmbeddingClient
from enrollment import EnrollmentStore
from global_recluster import (
    ReclusterConfig,
    load_wav_16k,
    recluster_segments,
    unit,
)
from glossary import Glossary
import llm_enrich
from speaker_linker import SpeakerLinker
from wav_recorder import WavRecorder

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
STATIC = ROOT / "static"

DIAR_BIN = os.environ.get(
    "DIAR_BIN", str(REPO / "tools" / "nemo-diar-helper" / "nemo-diar-helper")
)
DIAR_MODEL = os.environ.get(
    "DIAR_MODEL",
    str(
        Path.home()
        / ".local/share/com.meetily.ai/models/diarization/Nemotron-3-Diarization.q8_0.gguf"
    ),
)
WHISPER_BIN = os.environ.get("WHISPER_BIN", str(REPO / "target" / "release" / "whisper-helper"))
WHISPER_MODEL = os.environ.get(
    "WHISPER_MODEL",
    str(Path.home() / ".local/share/com.meetily.ai/models/ggml-large-v3-turbo.bin"),
)

TOKEN = os.environ.get("DIAR_WEB_TOKEN", "").strip()
HOST = os.environ.get("DIAR_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("DIAR_WEB_PORT", "8443"))
GPU = os.environ.get("DIAR_GPU", "0")
DIAR_LD_LIBRARY_PATH = os.environ.get("DIAR_LD_LIBRARY_PATH", "")

SPEAKER_LINKER = os.environ.get("SPEAKER_LINKER", "1").lower() not in ("0", "false", "no")

# Offline identity resolution: merge identities the live linker split across a
# long meeting. It never changes speech activity; it only relabels speakers.
GLOBAL_RECLUSTER = os.environ.get("GLOBAL_RECLUSTER", "1").lower() not in (
    "0",
    "false",
    "no",
)
# Linker identities are merged at this cosine similarity. Pyannote already
# performs global clustering, so only near-duplicate clusters are merged.
RECLUSTER_MERGE_THRESHOLD = float(
    os.environ.get("RECLUSTER_MERGE_THRESHOLD", "0.68")
)
RECLUSTER_PYANNOTE_THRESHOLD = float(
    os.environ.get("RECLUSTER_PYANNOTE_THRESHOLD", "0.78")
)
RECLUSTER_SHORT_IDENTITY_BONUS = float(
    os.environ.get("RECLUSTER_SHORT_IDENTITY_BONUS", "0.06")
)
RECLUSTER_MIN_IDENTITY_SPEECH = float(
    os.environ.get("RECLUSTER_MIN_IDENTITY_SPEECH_SECONDS", "2.0")
)
RECLUSTER_MIN_SEGMENT = float(
    os.environ.get("RECLUSTER_MIN_SEGMENT_SECONDS", "0.35")
)
RECLUSTER_CANNOT_LINK_OVERLAP = float(
    os.environ.get("RECLUSTER_CANNOT_LINK_OVERLAP_SECONDS", "0.5")
)
RECLUSTER_ASSIGN_UNKNOWN = os.environ.get(
    "RECLUSTER_ASSIGN_UNKNOWN", "0"
).lower() not in ("0", "false", "no")
RECLUSTER_ASSIGN_THRESHOLD = float(
    os.environ.get("RECLUSTER_ASSIGN_THRESHOLD", "0.72")
)
RECLUSTER_MIN_SEGMENTS = int(os.environ.get("RECLUSTER_MIN_SEGMENTS", "8"))
# auto: merge for short sessions, global k-means for sessions >= 15 minutes.
# Short-meeting k-means slightly reduced DER in the benchmark, so it is gated.
RECLUSTER_MODE = os.environ.get("RECLUSTER_MODE", "auto").strip().lower()
if RECLUSTER_MODE not in ("auto", "merge", "kmeans", "partition"):
    RECLUSTER_MODE = "auto"
RECLUSTER_KMEANS_EXTRA = int(os.environ.get("RECLUSTER_KMEANS_EXTRA", "2"))
RECLUSTER_PARTITION_CONSENSUS = float(
    os.environ.get("RECLUSTER_PARTITION_CONSENSUS", "0.6")
)
RECLUSTER_KMEANS_MIN_SECONDS = float(
    os.environ.get("RECLUSTER_KMEANS_MIN_SECONDS", "900")
)

# Optional LLM stage: propose speaker names/roles from the meeting context and
# explicit transcript evidence. Off by default; it never edits transcript text.
LLM_NAMING = os.environ.get("LLM_NAMING", "0").lower() not in ("0", "false", "no")
LLM_NAMING_MAX_SPEAKERS = int(os.environ.get("LLM_NAMING_MAX_SPEAKERS", "12"))


def _default_speaker_python() -> str:
    explicit = os.environ.get("SPEAKER_PYTHON")
    if explicit:
        return explicit
    # The app image should provide a persistent venv; the /tmp fallback keeps
    # the local demo working without changing the ASR environment.
    for candidate in (
        Path.home() / ".local/share/meetily-speaker-venv/bin/python",
        Path("/tmp/pyannote-venv/bin/python"),
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


SPEAKER_PYTHON = _default_speaker_python()
SPEAKER_HELPER = os.environ.get("SPEAKER_HELPER", str(ROOT / "embed_helper.py"))
SPEAKER_MODEL = os.environ.get(
    "SPEAKER_MODEL", "pyannote/wespeaker-voxceleb-resnet34-LM"
)
SPEAKER_DEVICE = os.environ.get("SPEAKER_DEVICE", "cpu")
SPEAKER_BACKEND = os.environ.get("SPEAKER_BACKEND", "auto")
# Optional nemo-speech realtime endpoint for live draft text, e.g.
# ws://127.0.0.1:8092/v1/audio/transcriptions/realtime (Nemotron 3.5 streaming).
ASR_STREAM_URL = os.environ.get("ASR_STREAM_URL", "").strip()
# Live diarization source:
#   helper = local nemo-diar-helper C SDK (default fallback)
#   http   = speaker tags from the nemo-speech realtime WebSocket, with final
#            diarization through POST /v1/audio/diarizations.
LIVE_DIAR_MODE = os.environ.get("LIVE_DIAR_MODE", "http").strip().lower()
if LIVE_DIAR_MODE not in ("helper", "http"):
    LIVE_DIAR_MODE = "http"
# Base URL of `nemo-speech serve` (health/ready, file diarization). Derived
# from ASR_STREAM_URL when not set explicitly.
DIARIZATION_URL = os.environ.get("DIARIZATION_URL", "").strip()
if not DIARIZATION_URL and ASR_STREAM_URL:
    _parsed_asr = urlparse(ASR_STREAM_URL)
    if _parsed_asr.netloc:
        _scheme = "https" if _parsed_asr.scheme == "wss" else "http"
        DIARIZATION_URL = f"{_scheme}://{_parsed_asr.netloc}"
DIARIZATION_API_KEY = (
    os.environ.get("DIARIZATION_API_KEY")
    or os.environ.get("NEMO_SPEECH_HTTP_API_KEY", "")
)
DIARIZATION_MODE = os.environ.get("DIARIZATION_MODE", "streaming").strip().lower()
if DIARIZATION_MODE not in ("streaming", "offline"):
    DIARIZATION_MODE = "streaming"
# Set by running.sh after checking /ready; 1 only when the HTTP server loaded
# the diarization model. When false the live path falls back to the C helper.
LIVE_DIAR_HTTP_READY_VALUE = os.environ.get("LIVE_DIAR_HTTP_READY")
if LIVE_DIAR_HTTP_READY_VALUE is None:
    LIVE_DIAR_HTTP_READY_VALUE = "1" if os.environ.get("DIARIZATION_URL") else "0"
LIVE_DIAR_HTTP_READY = LIVE_DIAR_HTTP_READY_VALUE.lower() not in ("0", "false", "no")
# Final offline diarization backend:
#   auto     = MSDD if its venv exists, then HTTP diarization, then pyannote
#   msdd     = NeMo MSDD/TS-VAD (best for >8 speakers, slow)
#   http     = POST /v1/audio/diarizations on nemo-speech serve
#   pyannote = local pyannote 3.1 worker
#   none     = keep the live diarization snapshot
REFINE_DIARIZER = os.environ.get("REFINE_DIARIZER", "auto").strip().lower()
if REFINE_DIARIZER not in (
    "auto",
    "msdd",
    "http",
    "pyannote",
    "nemotron",
    "none",
):
    REFINE_DIARIZER = "auto"
MSDD_PYTHON = os.environ.get(
    "MSDD_PYTHON",
    str(Path.home() / ".local/share/meetily-msdd-venv/bin/python"),
)
MSDD_SCRIPT = os.environ.get("MSDD_SCRIPT", str(ROOT / "msdd_diarize.py"))
MSDD_MODEL = os.environ.get("MSDD_MODEL", "diar_msdd_telephonic")
MSDD_VAD_MODEL = os.environ.get(
    "MSDD_VAD_MODEL", "vad_multilingual_marblenet"
)
MSDD_DEVICE = os.environ.get("MSDD_DEVICE", "cuda")
MSDD_MAX_SPEAKERS = int(os.environ.get("MSDD_MAX_SPEAKERS", "20"))
MSDD_TIMEOUT = int(os.environ.get("MSDD_TIMEOUT", "7200"))
# auto policy: MSDD is accurate but slow. Use it when the speaker count is
# known to exceed the base cap, or for meetings long enough to amortize the
# cost. MSDD_AUTO_ALWAYS=1 forces it for every session.
MSDD_AUTO_ALWAYS = os.environ.get("MSDD_AUTO_ALWAYS", "0").lower() not in (
    "0",
    "false",
    "no",
)
MSDD_AUTO_MIN_SPEAKERS = int(os.environ.get("MSDD_AUTO_MIN_SPEAKERS", "8"))
MSDD_AUTO_MIN_SECONDS = float(os.environ.get("MSDD_AUTO_MIN_SECONDS", "600"))
# Final Nemotron-3 backend: same GGUF, full-file streaming with offline
# geometry. Useful as the P1.3 A/B against MSDD and pyannote.
NEMO_BIN = os.environ.get(
    "NEMO_SPEECH_BIN",
    str(Path.home() / ".local/share/nemo-speech/bin/nemo-speech"),
)
NEMO_DEVICE = os.environ.get("NEMO_DEVICE", "cuda")
NEMO_FINAL_PRESET = os.environ.get("NEMO_FINAL_PRESET", "v3-offline")
NEMO_FINAL_TIMEOUT = int(os.environ.get("NEMO_FINAL_TIMEOUT", "1800"))
# Live shadow correction: a warm pyannote worker re-checks the last window and
# relabels older utterances when it disagrees with the streaming diarization.
PYANNOTE_LIVE = os.environ.get("PYANNOTE_LIVE", "0").lower() not in ("0", "false", "no")
# Draft chunks are emitted at most this often instead of streaming every delta.
ASR_DRAFT_INTERVAL_S = float(os.environ.get("ASR_DRAFT_INTERVAL_SECONDS", "2"))
# The nemo-speech realtime endpoint never emits completed utterances on its
# own (endpointing_ms is ignored for this RNNT stream), so the relay performs
# local energy endpointing and sends input_audio_buffer.commit on silence.
# Speaker tags only arrive with a completed utterance.
ASR_ENDPOINT_SILENCE_S = float(os.environ.get("ASR_ENDPOINT_SILENCE_SECONDS", "0.6"))
ASR_ENDPOINT_MIN_SPEECH_S = float(os.environ.get("ASR_ENDPOINT_MIN_SPEECH_SECONDS", "1.0"))
ASR_ENDPOINT_MIN_GAP_S = float(os.environ.get("ASR_ENDPOINT_MIN_GAP_SECONDS", "1.0"))
ASR_ENDPOINT_RMS = float(os.environ.get("ASR_ENDPOINT_RMS", "0.01"))
PYANNOTE_LIVE_SCRIPT = str(ROOT / "pyannote_live.py")
# Optional pyannote microservice (POST /diarize); used by both the live shadow
# pass and the final re-diarization when set.
PYANNOTE_URL = (os.environ.get("PYANNOTE_URL") or "").strip().rstrip("/")
PYANNOTE_LIVE_WINDOW_S = float(os.environ.get("PYANNOTE_LIVE_WINDOW_SECONDS", "40"))
PYANNOTE_LIVE_INTERVAL_S = float(os.environ.get("PYANNOTE_LIVE_INTERVAL_SECONDS", "10"))
PYANNOTE_LIVE_MIN_AGE_S = float(os.environ.get("PYANNOTE_LIVE_MIN_AGE_SECONDS", "15"))
PYANNOTE_LIVE_MIN_COVERAGE = float(os.environ.get("PYANNOTE_LIVE_MIN_COVERAGE", "0.6"))
PYANNOTE_LIVE_MIN_MAP = float(os.environ.get("PYANNOTE_LIVE_MIN_MAP", "0.3"))


def _default_diarizen_python() -> str:
    explicit = os.environ.get("DIARIZEN_PYTHON")
    if explicit:
        return explicit
    for candidate in (
        Path.home() / ".local/share/diarizen-venv/bin/python",
        Path("/tmp/diarizen-venv/bin/python"),
    ):
        if candidate.is_file():
            return str(candidate)
    return ""


DIARIZEN_PYTHON = _default_diarizen_python()
PYANNOTE_DIARIZATION_SCRIPT = str(ROOT / "diarize_pyannote.py")
DIARIZEN_SCRIPT = str(ROOT / "diarize_diarizen.py")
PYANNOTE_DIARIZATION_MODEL = os.environ.get(
    "PYANNOTE_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1"
)
DIARIZEN_MODEL = os.environ.get("DIARIZEN_MODEL", "BUT-FIT/diarizen-meeting-base")
HF_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
DIARIZE_MODEL_TIMEOUT_S = int(os.environ.get("DIARIZE_MODEL_TIMEOUT_S", "1800"))

DIARIZE_MODELS = (
    {
        "id": "nemotron",
        "label": "Nemotron 3 Diarization",
        "note": "streaming, tối đa 8 speaker slot",
    },
    {
        "id": "pyannote",
        "label": "pyannote speaker-diarization-3.1",
        "note": "pipeline chuẩn pyannote.audio",
    },
    {
        "id": "diarizen",
        "label": "DiariZen (BUT-FIT meeting-base)",
        "note": "chậm hơn, nặng GPU",
    },
)


def _hf_model_cached(model_id: str) -> bool:
    return (HF_CACHE / ("models--" + model_id.replace("/", "--"))).is_dir()


def _hf_token_present() -> bool:
    return bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"))


def diarize_model_catalog():
    catalog = []
    for entry in DIARIZE_MODELS:
        available = True
        reason = ""
        if entry["id"] == "nemotron":
            if not Path(DIAR_BIN).is_file():
                available, reason = False, "thiếu nemo-diar-helper"
            elif not Path(DIAR_MODEL).is_file():
                available, reason = False, "thiếu model GGUF"
        elif entry["id"] == "pyannote":
            if not Path(SPEAKER_PYTHON).is_file() or not Path(
                PYANNOTE_DIARIZATION_SCRIPT
            ).is_file():
                available, reason = False, "thiếu venv pyannote.audio"
            elif not _hf_model_cached(PYANNOTE_DIARIZATION_MODEL) and not _hf_token_present():
                available, reason = False, "cần HF_TOKEN (model gated) hoặc model đã cache"
        elif entry["id"] == "diarizen":
            if not DIARIZEN_PYTHON or not Path(DIARIZEN_PYTHON).is_file():
                available, reason = False, "thiếu venv diarizen"
            elif not Path(DIARIZEN_SCRIPT).is_file():
                available, reason = False, "thiếu script diarizen"
        catalog.append({**entry, "available": available, "reason": reason})
    return catalog


def diarize_models_response():
    body = json.dumps({"models": diarize_model_catalog()}).encode()
    return (
        HTTPStatus.OK,
        [
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
        ],
        body,
    )
SUMMARY_INCLUDE_LOW_CONF = os.environ.get("SUMMARY_INCLUDE_LOW_CONF", "0").lower() in (
    "1",
    "true",
    "yes",
)
WORD_MIN_OVERLAP = float(os.environ.get("WORD_MIN_OVERLAP", "0.30"))
WORD_AMBIGUOUS_SECOND = float(os.environ.get("WORD_AMBIGUOUS_SECOND", "0.25"))
# P1.13: an ambiguous word (overlap/boundary) with low ASR confidence is left
# unattributed instead of being forced onto a speaker.
WORD_AMBIGUOUS_MIN_PROB = float(
    os.environ.get("WORD_AMBIGUOUS_MIN_PROB", "0.4")
)

GLOSSARY_FILE = os.environ.get("GLOSSARY_FILE", str(ROOT / "glossary.json"))
GLOSSARY = Glossary.load(GLOSSARY_FILE)
RECORD_AUDIO = os.environ.get("RECORD_AUDIO", "1").lower() not in ("0", "false", "no")
RECORD_DIR = Path(os.environ.get("RECORD_DIR", str(ROOT / "recordings")))
OFFLINE_REFINE = os.environ.get("OFFLINE_REFINE", "1").lower() not in (
    "0",
    "false",
    "no",
)
OFFLINE_PYTHON = os.environ.get(
    "OFFLINE_PYTHON",
    str(Path.home() / ".local/share/meetily-fw-venv/bin/python"),
)
OFFLINE_SCRIPT = os.environ.get("OFFLINE_SCRIPT", str(ROOT / "offline_refine.py"))
# Microservice mode: when these are set the service talks HTTP instead of
# spawning local model processes. Empty values keep the local stdio path.
OFFLINE_ASR_URL = os.environ.get("OFFLINE_ASR_URL", "").strip()
EMBEDDING_URL = os.environ.get("EMBEDDING_URL", "").strip()
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", "").strip()


def make_embedding_client():
    """HTTP embedding service when configured, else the local sidecar."""
    if EMBEDDING_URL:
        return HttpEmbeddingClient(EMBEDDING_URL, EMBEDDING_API_KEY)
    return EmbeddingClient(
        SPEAKER_PYTHON,
        SPEAKER_HELPER,
        SPEAKER_MODEL,
        SPEAKER_DEVICE,
        SPEAKER_BACKEND,
    )
# P1.15/P1.16: optional offline denoise before the final ASR pass only.
# Diarization and embeddings always use the original audio. ffmpeg's afftdn is
# a spectral denoiser; nr is the noise-reduction amount in dB (the alpha knob),
# nf the noise floor in dB. Off by default: the research shows enhancement can
# raise Whisper WER, so it must be calibrated per domain.
OFFLINE_DENOISE = os.environ.get("OFFLINE_DENOISE", "").strip().lower()
if OFFLINE_DENOISE not in ("", "afftdn"):
    OFFLINE_DENOISE = ""
OFFLINE_DENOISE_NR = float(os.environ.get("OFFLINE_DENOISE_NR", "12"))
OFFLINE_DENOISE_NF = float(os.environ.get("OFFLINE_DENOISE_NF", "-25"))
OFFLINE_MODEL = os.environ.get("OFFLINE_MODEL", "Systran/faster-whisper-large-v3")
OFFLINE_DEVICE = os.environ.get("OFFLINE_DEVICE", "cuda")
OFFLINE_COMPUTE = os.environ.get("OFFLINE_COMPUTE", "float16")
OFFLINE_TIMEOUT = int(os.environ.get("OFFLINE_TIMEOUT", "600"))
ENROLLMENTS_FILE = os.environ.get(
    "ENROLLMENTS_FILE", str(ROOT / "enrollments.json")
)
ENROLL_THRESHOLD = float(os.environ.get("ENROLL_THRESHOLD", "0.50"))
ENROLL_MARGIN = float(os.environ.get("ENROLL_MARGIN", "0.08"))
ENROLLMENTS = EnrollmentStore(ENROLLMENTS_FILE)
# P1.7/P1.8: AS-Norm scoring with a session cohort and multi-sample matching.
# Both are opt-in: the private cross-session set has one sample per speaker and
# two speakers, so they cannot be A/B measured here yet.
ENROLL_ASNORM = os.environ.get("ENROLL_ASNORM", "0").lower() not in (
    "0",
    "false",
    "no",
)
ENROLL_ASNORM_THRESHOLD = float(os.environ.get("ENROLL_ASNORM_THRESHOLD", "1.0"))
ENROLL_MIN_SPEECH_S = float(os.environ.get("ENROLL_MIN_SPEECH_S", "2.0"))


def build_session_prompt(context: str) -> str:
    """Return the optional meeting context typed by the user.

    Automatic word lists (glossary terms, enrolled names) were measured to hurt
    real recordings: Whisper echoes them instead of transcribing, both through
    ``hotwords`` (only 2-5 rows survived) and through a long initial prompt.
    Keep the live prompt short and opt-in; glossary corrections still run on
    the produced text.
    """
    context = (context or "").strip()
    return f"Cuộc họp: {context}." if context else ""


def session_hotwords() -> str:
    """Kept for callers that explicitly opt into hotwords; empty by default."""
    return os.environ.get("FW_HOTWORDS", "").strip()
# P1.18: optional decoder biasing for the offline ASR pass. Off by default:
# earlier measurements showed faster-whisper echoing a hotword list instead of
# transcribing, so this stays an opt-in experiment with evidence validation.
OFFLINE_HOTWORDS = os.environ.get("OFFLINE_HOTWORDS", "0").lower() not in (
    "0",
    "false",
    "no",
)
LLM_HOTWORDS = os.environ.get("LLM_HOTWORDS", "0").lower() not in (
    "0",
    "false",
    "no",
)
OFFLINE_HOTWORDS_MAX = int(os.environ.get("OFFLINE_HOTWORDS_MAX", "15"))
# P1.11: do not let the ASR alone decide that a region is speech. When enabled,
# a low-confidence offline entry with no diarization activity nearby is dropped
# instead of being shown as an unattributed turn. High-confidence text is never
# dropped: diarization can miss real speech.
OFFLINE_ACTIVITY_GATE = os.environ.get("OFFLINE_ACTIVITY_GATE", "0").lower() not in (
    "0",
    "false",
    "no",
)
OFFLINE_ACTIVITY_PAD_S = float(os.environ.get("OFFLINE_ACTIVITY_PAD_S", "0.5"))
AUTO_SUMMARY_AFTER_STOP = os.environ.get("AUTO_SUMMARY_AFTER_STOP", "1").lower() not in (
    "0",
    "false",
    "no",
)

OPENCODE_BASE_URL = (
    os.environ.get("OPENCODE_BASE_URL")
    or os.environ.get("ENDPOINT_LLM")
    or "https://opencode.ai/inference/openai/v1"
)
OPENCODE_API_KEY = os.environ.get("OPENCODE_API_KEY") or os.environ.get("API_KEY", "")
OPENCODE_MODEL = (
    os.environ.get("OPENCODE_MODEL")
    or os.environ.get("LLM_MODEL")
    or "deepseek-v4.1-flash"
)
OPENCODE_REASONING_EFFORT = os.environ.get("OPENCODE_REASONING_EFFORT", "none")
SUMMARY_MAX_TOKENS = int(os.environ.get("SUMMARY_MAX_TOKENS", "2000"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")
SUMMARY_PROVIDER = os.environ.get(
    "SUMMARY_PROVIDER", "opencode" if OPENCODE_API_KEY else "ollama"
)
SUMMARY_SYSTEM_PROMPT = (
    "Bạn là thư ký cuộc họp chuyên nghiệp. Từ transcript có timestamp và nhãn người nói, "
    "hãy tạo biên bản bằng tiếng Việt gồm: 1) Tóm tắt 3-5 câu; 2) Quyết định đã chốt; "
    "3) Action items (người phụ trách, việc, thời hạn nếu có); 4) Rủi ro/điểm cần theo dõi. "
    "Chỉ dùng thông tin trong transcript; nếu thiếu thì ghi 'chưa rõ'. Không bịa."
)
TLS_CERT = os.environ.get("DIAR_TLS_CERT", "")
TLS_KEY = os.environ.get("DIAR_TLS_KEY", "")

# Ready-made clips for the Diarization check page. Paths are relative to
# DIAR_DEMO_DIR and the reference RTTM is only used to report the true speaker
# count; nothing is uploaded anywhere.
DEMO_DIR = Path(os.environ.get("DIAR_DEMO_DIR", str(REPO / "test" / "synthetic")))
DEMO_CLIPS = (
    ("vi_2spk_60", "2 người · hội thoại ngắn",
     "diar-bench/clips/vi_2spk_60.wav", "diar-bench/clips/vi_2spk_60.rttm"),
    ("vi_3spk_90", "3 người · hội thoại",
     "diar-bench/clips/vi_3spk_90.wav", "diar-bench/clips/vi_3spk_90.rttm"),
    ("vi_4spk_fast_70", "4 người · chuyển lượt nhanh",
     "diar-bench/clips/vi_4spk_fast_70.wav", "diar-bench/clips/vi_4spk_fast_70.rttm"),
    ("vi_4spk_noisy_90", "4 người · có nhiễu",
     "diar-bench/clips/vi_4spk_noisy_90.wav", "diar-bench/clips/vi_4spk_noisy_90.rttm"),
    ("vi_5spk_overlap_100", "5 người · nói chồng tiếng",
     "diar-bench/clips/vi_5spk_overlap_100.wav", "diar-bench/clips/vi_5spk_overlap_100.rttm"),
    ("vi_94", "5 người · clip 94 giây",
     "diar-bench/clips/vi_94.wav", "diar-bench/clips/vi_94.rttm"),
    ("stress10", "10 người · stress test",
     "diar-bench/clips/stress10.wav", "diar-bench/clips/stress10.rttm"),
    ("ES2011a_300", "AMI meeting tiếng Anh · 4 người",
     "diar-bench/clips/ES2011a_300.wav", "diar-bench/clips/ES2011a_300.rttm"),
)


def _clip_duration(path: Path) -> float:
    try:
        with wave.open(str(path)) as handle:
            return handle.getnframes() / handle.getframerate()
    except (wave.Error, OSError):
        return 0.0


def _clip_speakers(path: Path) -> int:
    try:
        labels = {
            line.split()[7]
            for line in path.read_text().splitlines()
            if line.startswith("SPEAKER") and len(line.split()) >= 8
        }
        return len(labels)
    except OSError:
        return 0


def demo_clip_catalog():
    catalog = []
    for clip_id, label, audio_rel, rttm_rel in DEMO_CLIPS:
        audio = DEMO_DIR / audio_rel
        if not audio.is_file():
            continue
        catalog.append(
            {
                "id": clip_id,
                "label": label,
                "duration_s": round(_clip_duration(audio), 1),
                "speakers": _clip_speakers(DEMO_DIR / rttm_rel),
                "size_bytes": audio.stat().st_size,
            }
        )
    return catalog


def demo_response(path: str):
    if path == "/demo/clips":
        body = json.dumps({"clips": demo_clip_catalog()}).encode()
        return (
            HTTPStatus.OK,
            [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
            ],
            body,
        )
    clip_id = path.rsplit("/", 1)[-1]
    for entry in DEMO_CLIPS:
        if entry[0] != clip_id:
            continue
        audio = DEMO_DIR / entry[2]
        if audio.is_file():
            body = audio.read_bytes()
            return (
                HTTPStatus.OK,
                [
                    ("Content-Type", "audio/wav"),
                    ("Content-Length", str(len(body))),
                    ("Cache-Control", "no-store"),
                ],
                body,
            )
    return (HTTPStatus.NOT_FOUND, [("Content-Type", "text/plain")], b"unknown demo clip")


def static_response(rel_path: str):
    rel_path = rel_path.lstrip("/") or "index.html"
    path = (STATIC / rel_path).resolve()
    try:
        path.relative_to(STATIC.resolve())
    except ValueError:
        return (HTTPStatus.NOT_FOUND, [("Content-Type", "text/plain")], b"not found")

    if not path.is_file():
        return (HTTPStatus.NOT_FOUND, [("Content-Type", "text/plain")], b"not found")

    body = path.read_bytes()
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if path.suffix == ".js":
        content_type = "text/javascript"
    headers = [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ]
    return (HTTPStatus.OK, headers, body)


async def process_request(path, request_headers):
    parsed = urlparse(path)
    protected = (
        parsed.path in ("/ws", "/enroll", "/diarize", "/diarize/models")
        or parsed.path == "/demo/clips"
        or parsed.path.startswith("/demo/audio/")
    )
    if protected:
        if TOKEN and parse_qs(parsed.query).get("token", [""])[0] != TOKEN:
            return (HTTPStatus.FORBIDDEN, [("Content-Type", "text/plain")], b"invalid token")
        if parsed.path == "/diarize/models":
            return diarize_models_response()
        if parsed.path == "/demo/clips" or parsed.path.startswith("/demo/audio/"):
            return demo_response(parsed.path)
        return None
    return static_response(parsed.path)


def _transcript_text(entries) -> str:
    usable = list(entries)
    if not SUMMARY_INCLUDE_LOW_CONF:
        confident = [entry for entry in usable if not entry.get("low_confidence")]
        if confident:
            usable = confident
    lines = []
    for entry in usable:
        start = float(entry.get("start", 0.0))
        minutes = int(start // 60)
        seconds = int(start % 60)
        speaker = entry.get("speaker")
        name = entry.get("speaker_name")
        label = name or (f"Speaker {speaker}" if speaker else "Speaker ?")
        if entry.get("low_confidence"):
            label += " [low-confidence]"
        lines.append(f"[{minutes:02d}:{seconds:02d}] {label}: {entry.get('text', '')}")
    text = "\n".join(lines)
    if len(text) > 24000:
        text = text[-24000:]
    return text


def _chat(
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int | None = None,
) -> str:
    if SUMMARY_PROVIDER == "ollama":
        url = OLLAMA_URL.rstrip("/") + "/api/chat"
        body = {
            "model": OLLAMA_MODEL,
            "stream": False,
            "messages": messages,
            "options": {"temperature": temperature},
        }
        headers = {"Content-Type": "application/json"}
    else:
        if not OPENCODE_API_KEY:
            raise RuntimeError("API_KEY (hoặc OPENCODE_API_KEY) chưa cấu hình")
        url = OPENCODE_BASE_URL.rstrip("/") + "/chat/completions"
        body = {
            "model": OPENCODE_MODEL,
            "temperature": temperature,
            "max_tokens": max_tokens or SUMMARY_MAX_TOKENS,
            # deepseek-v4.1-flash is a reasoning model; without this it spends the
            # whole budget on reasoning_content and returns empty content.
            "reasoning_effort": OPENCODE_REASONING_EFFORT,
            "messages": messages,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Cloudflare in front of the endpoint rejects Python's default UA (error 1010).
            "User-Agent": "curl/8.5.0",
            "Authorization": f"Bearer {OPENCODE_API_KEY}",
            "x-opencode-session": "meeting-note-demo",
        }

    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"LLM HTTP {error.code}: {detail}") from error
    except Exception as error:  # noqa: BLE001 - surface the provider failure
        raise RuntimeError(f"LLM request failed: {error}") from error

    if SUMMARY_PROVIDER == "ollama":
        return str(payload.get("message", {}).get("content", "")).strip()

    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("LLM trả về rỗng")
    return str(choices[0].get("message", {}).get("content", "")).strip()


def _call_llm(transcript: str) -> str:
    return _chat(
        [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ]
    )


async def summarize_transcript(entries) -> str:
    if not entries:
        raise RuntimeError("Chưa có transcript để tóm tắt")
    transcript = _transcript_text(entries)
    return await asyncio.to_thread(_call_llm, transcript)


async def name_speakers(entries: list[dict], context: str) -> dict[str, str]:
    """Ask the LLM for evidence-backed speaker names and validate them.

    Only ``speaker_name`` is written; the transcript text and speaker ids are
    untouched, so a bad LLM answer cannot corrupt the meeting note.
    """
    if not LLM_NAMING or not entries:
        return {}
    profiles = llm_enrich.speaker_profiles(
        entries, max_speakers=LLM_NAMING_MAX_SPEAKERS
    )
    if len(profiles) < 2:
        return {}
    messages = llm_enrich.build_naming_messages(profiles, context or "")
    try:
        raw = await asyncio.to_thread(_chat, messages, 0.0, 800)
    except Exception as error:  # noqa: BLE001 - naming is optional
        print(f"[llm] speaker naming unavailable: {error}", flush=True)
        return {}
    proposed = llm_enrich.parse_naming_response(raw)
    valid = llm_enrich.validate_names(proposed, profiles, context or "")
    # Enrollment names are authoritative; the LLM must not overwrite a name the
    # user already confirmed.
    named_speakers = {
        str(entry.get("speaker"))
        for entry in entries
        if entry.get("speaker_name")
    }
    applied = {
        speaker_id: name
        for speaker_id, name in valid.items()
        if speaker_id not in named_speakers
    }
    if not applied:
        print("[llm] no evidence-backed speaker names", flush=True)
        return {}
    for entry in entries:
        name = applied.get(str(entry.get("speaker")))
        if name:
            entry["speaker_name"] = name
    print(f"[llm] speaker names applied={len(applied)}", flush=True)
    return applied


def _gap_seconds(segment: dict, start: float, end: float) -> float:
    if float(segment["end"]) < start:
        return start - float(segment["end"])
    if float(segment["start"]) > end:
        return float(segment["start"]) - end
    return 0.0


def _speaker_span(start: float, end: float, diar: list[dict]):
    """Return (speaker, ambiguous, best_overlap_ratio) for one word.

    A word that only touches the edge of a diarization turn is not forced into
    that speaker; it stays unknown instead. A word genuinely covered by two
    speakers is marked ambiguous rather than silently assigned to one.
    """
    duration = max(0.01, float(end) - float(start))
    overlaps = []
    for segment in diar:
        overlap = min(end, float(segment["end"])) - max(start, float(segment["start"]))
        if overlap > 0:
            overlaps.append((overlap, segment.get("speaker")))
    overlaps.sort(key=lambda item: item[0], reverse=True)

    if overlaps and overlaps[0][0] / duration >= WORD_MIN_OVERLAP:
        best_overlap, speaker = overlaps[0]
        second_overlap, second_speaker = overlaps[1] if len(overlaps) > 1 else (0.0, None)
        ambiguous = (
            second_overlap / duration >= WORD_AMBIGUOUS_SECOND
            and second_speaker != speaker
        )
        return speaker, ambiguous, best_overlap / duration

    # Diarization finalizes a little later than ASR. Borrow the nearest speaker
    # within one second, but mark it ambiguous because there is no overlap.
    if diar:
        nearest = min(diar, key=lambda segment: _gap_seconds(segment, start, end))
        if _gap_seconds(nearest, start, end) <= 1.0:
            return nearest.get("speaker"), True, 0.0
    return None, True, 0.0


def _speaker_for_span(start: float, end: float, diar: list[dict]):
    return _speaker_span(start, end, diar)[0]


_UNKNOWN_TOKEN = re.compile(
    r"(?:<\s*unk\s*>|\[\s*unk\s*\]|\u2039\s*unk\s*\u203a|\u2047)", re.IGNORECASE
)


def _strip_unknown(text: str) -> str:
    """Drop the ASR unknown token; it is an artefact, not meeting content."""
    if not text:
        return text
    return " ".join(_UNKNOWN_TOKEN.sub(" ", text).split())


def _join_words(words: list[dict]) -> str:
    raw = [
        str(word.get("word", ""))
        for word in words
        if not _UNKNOWN_TOKEN.search(str(word.get("word", "")))
    ]
    if any(text[:1].isspace() for text in raw):
        return "".join(raw).strip()
    return " ".join(text.strip() for text in raw).strip()


def _has_diar_activity(start: float, end: float, diar: list[dict], pad: float) -> bool:
    """True when a diarization turn overlaps the span or sits within ``pad`` s."""
    for segment in diar:
        seg_start = float(segment.get("start", 0.0))
        seg_end = float(segment.get("end", 0.0))
        if seg_end + pad < start or seg_start - pad > end:
            continue
        return True
    return False


def _drop_inactive_entries(
    entries: list[dict], diar: list[dict], pad: float = 0.5
) -> tuple[list[dict], int]:
    """Drop low-confidence ASR entries far from any diarization activity."""
    kept: list[dict] = []
    dropped = 0
    for entry in entries:
        if entry.get("low_confidence") and not _has_diar_activity(
            float(entry.get("start", 0.0)),
            float(entry.get("end", 0.0)),
            diar,
            pad,
        ):
            dropped += 1
            continue
        kept.append(entry)
    return kept, dropped


def _merge_words(item: dict, diar: list[dict]) -> list[dict]:
    """Split one ASR segment into speaker turns using word timestamps."""
    raw_words = item.get("words") or []
    if not raw_words:
        return []

    def word_start(word):
        try:
            return float(word.get("start", item["start"]))
        except (TypeError, ValueError):
            return float(item["start"])

    words = sorted(raw_words, key=lambda word: word_start(word))
    groups: list[dict] = []
    for raw_word in words:
        try:
            start = float(raw_word.get("start", item["start"]))
            end = float(raw_word.get("end", start))
        except (TypeError, ValueError):
            continue
        if end <= start:
            end = start + 0.01
        text = str(raw_word.get("word", "")).strip()
        if not text:
            continue
        speaker, ambiguous, _ = _speaker_span(start, end, diar)
        probability = raw_word.get("probability")
        dropped = False
        if (
            speaker is not None
            and ambiguous
            and probability is not None
            and float(probability) < WORD_AMBIGUOUS_MIN_PROB
        ):
            # Ambiguous boundary/overlap word with low confidence: leave it
            # unattributed rather than guessing a speaker.
            speaker = None
            dropped = True
        if speaker is None and groups and not dropped:
            # Keep a sentence together when a word falls just outside the
            # diarization coverage (common at utterance edges).
            if start - groups[-1]["end"] <= 0.6:
                speaker = groups[-1]["speaker"]
                ambiguous = True
        if groups and groups[-1]["speaker"] == speaker:
            groups[-1]["ambiguous"] = groups[-1].get("ambiguous", False) or ambiguous
            groups[-1]["words"].append(
                {"word": raw_word.get("word", ""), "start": start, "end": end,
                 "probability": raw_word.get("probability")}
            )
            groups[-1]["end"] = max(groups[-1]["end"], end)
        else:
            groups.append(
                {
                    "speaker": speaker,
                    "ambiguous": ambiguous,
                    "start": start,
                    "end": end,
                    "words": [
                        {"word": raw_word.get("word", ""), "start": start, "end": end,
                         "probability": raw_word.get("probability")}
                    ],
                }
            )

    merged: list[dict] = []
    for index, group in enumerate(groups):
        text = _join_words(group["words"])
        if not text:
            continue
        entry = dict(item)
        entry["id"] = item.get("id") if len(groups) == 1 else f"{item.get('id')}.{index + 1}"
        entry["start"] = group["start"]
        entry["end"] = max(group["end"], group["start"] + 0.05)
        entry["text"] = text
        entry["speaker"] = group["speaker"]
        entry["speaker_ambiguous"] = bool(group.get("ambiguous"))
        entry["words"] = group["words"]
        probabilities = [
            float(word["probability"])
            for word in group["words"]
            if word.get("probability") is not None
        ]
        if probabilities:
            entry["word_confidence"] = sum(probabilities) / len(probabilities)
        merged.append(entry)
    return merged


def merge_speakers(state: dict) -> dict:
    names = {
        segment.get("speaker"): segment.get("speaker_name")
        for segment in state.get("diar", [])
        if segment.get("speaker") is not None
    }
    merged = []
    for item in sorted(state["asr"], key=lambda entry: entry["start"]):
        parts = _merge_words(item, state["diar"])
        if parts:
            for part in parts:
                part["speaker_name"] = names.get(part["speaker"])
            merged.extend(parts)
            continue

        # Fallback for helpers that do not emit word timestamps.
        entry = dict(item)
        entry["speaker"] = _speaker_for_span(
            float(item["start"]), float(item["end"]), state["diar"]
        )
        entry["speaker_name"] = names.get(entry["speaker"])
        merged.append(entry)

    merged.sort(key=lambda entry: (float(entry["start"]), float(entry["end"])))

    # Overlapping VAD utterances can produce adjacent pieces with the same
    # speaker. Join them so the UI shows one turn instead of fragments.
    combined: list[dict] = []
    for entry in merged:
        if combined:
            previous = combined[-1]
            if (
                previous.get("speaker") == entry.get("speaker")
                and bool(previous.get("low_confidence")) == bool(entry.get("low_confidence"))
                and float(entry["start"]) <= float(previous["end"]) + 0.05
            ):
                previous["end"] = max(float(previous["end"]), float(entry["end"]))
                previous["text"] = f"{previous['text']} {entry['text']}".strip()
                previous["low_confidence"] = bool(
                    previous.get("low_confidence") or entry.get("low_confidence")
                )
                previous["speaker_ambiguous"] = bool(
                    previous.get("speaker_ambiguous") or entry.get("speaker_ambiguous")
                )
                previous["words"] = list(previous.get("words") or []) + list(
                    entry.get("words") or []
                )
                continue
        combined.append(entry)

    cleaned: list[dict] = []
    for entry in combined:
        text = GLOSSARY.apply(_strip_unknown(entry.get("text", "")))
        if not text:
            continue
        entry["text"] = text
        cleaned.append(entry)

    return {"type": "snapshot", "diar": state["diar"], "asr": cleaned}


async def pump_audio(proc, queue):
    while True:
        data = await queue.get()
        if data is None:
            return
        if proc.stdin is None or proc.stdin.is_closing():
            return
        try:
            proc.stdin.write(data)
            await proc.stdin.drain()
        except Exception:
            return


async def read_helper(proc, component, state, on_change, ws, ready, linker=None, audio=None):
    try:
        async for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue

            message_type = message.get("type")
            if message_type == "diar":
                segments = message.get("segments")
                if isinstance(segments, list):
                    raw_ids = sorted(
                        {
                            segment.get("speaker")
                            for segment in segments
                            if segment.get("speaker") is not None
                        }
                    )
                    if raw_ids != state.get("_raw_ids"):
                        state["_raw_ids"] = raw_ids
                        print(f"[diar-raw] identities={raw_ids} segments={len(segments)}",
                              flush=True)
                    if linker is not None and audio is not None and segments:
                        try:
                            segments = await linker.label(
                                segments, audio, final=bool(message.get("final"))
                            )
                        except Exception as error:  # noqa: BLE001 - keep streaming
                            print(f"[linker] relabel failed: {error}", flush=True)
                        identities = sorted(
                            {
                                segment.get("speaker")
                                for segment in segments
                                if segment.get("speaker") is not None
                            }
                        )
                        if identities != state.get("_linker_ids"):
                            state["_linker_ids"] = identities
                            print(
                                f"[linker] identities={identities} segments={len(segments)}",
                                flush=True,
                            )
                        _apply_enrollment_names(linker, state, segments)
                    previous = len(state["diar"])
                    state["diar"] = segments
                    if len(segments) != previous:
                        last = f" last={segments[-1]['start']:.1f}-{segments[-1]['end']:.1f}" if segments else ""
                        print(f"[diar] {len(segments)} segments{last}", flush=True)
                    on_change()
            elif message_type == "partial":
                await send(
                    ws,
                    {
                        "type": "partial",
                        "start": float(message.get("start", 0.0)),
                        "end": float(message.get("end", 0.0)),
                        "text": message.get("text", ""),
                    },
                )
            elif message_type == "asr":
                state["asr"].append(
                    {
                        "id": message.get("id"),
                        "start": float(message.get("start", 0.0)),
                        "end": float(message.get("end", 0.0)),
                        "text": message.get("text", ""),
                        "words": message.get("words") or [],
                        "avg_logprob": message.get("avg_logprob"),
                        "no_speech_prob": message.get("no_speech_prob"),
                        "compression_ratio": message.get("compression_ratio"),
                        "word_confidence": message.get("word_confidence"),
                        "low_confidence": bool(message.get("low_confidence")),
                    }
                )
                print(
                    f"[whisper] {message.get('start', 0):.1f}-{message.get('end', 0):.1f} "
                    f"{str(message.get('text', ''))[:70]}",
                    flush=True,
                )
                on_change()
            elif message_type == "ready":
                ready.add(component)
                await send(ws, {"type": "status", "stage": "ready", "component": component})
            elif message_type == "error":
                await send(ws, {"type": "error", "component": component, "message": message.get("message", "")})
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - surface helper failures to the browser
        await send(ws, {"type": "error", "component": component, "message": str(error)})
    finally:
        print(f"[session] {component} helper stopped rc={proc.returncode}", flush=True)


async def drain_stderr(proc, name):
    try:
        async for raw in proc.stderr:
            text = raw.decode("utf-8", "replace").rstrip()
            if text:
                print(f"[{name}] {text}", flush=True)
    except asyncio.CancelledError:
        raise
    except Exception:
        pass


async def send(ws, payload):
    try:
        await ws.send(json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


async def snapshot_loop(ws, state, dirty, stopped):
    while not stopped.is_set():
        try:
            await asyncio.wait_for(dirty.wait(), timeout=0.2)
        except asyncio.TimeoutError:
            continue
        dirty.clear()
        await send(ws, merge_speakers(state))


async def terminate_helper(proc):
    if proc.stdin:
        try:
            proc.stdin.close()
        except Exception:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except asyncio.TimeoutError:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=3)
        except asyncio.TimeoutError:
            proc.kill()


def _should_use_msdd(expected_speakers, duration_s: float) -> bool:
    """Decide whether auto mode should run the slow MSDD final pass."""
    if REFINE_DIARIZER == "msdd":
        return True
    if REFINE_DIARIZER != "auto":
        return False
    if MSDD_AUTO_ALWAYS:
        return True
    if expected_speakers and int(expected_speakers) > MSDD_AUTO_MIN_SPEAKERS:
        return True
    return duration_s >= MSDD_AUTO_MIN_SECONDS


def _http_offline_asr(
    wav_path: str,
    language: str,
    prompt: str,
    hotwords: str,
    timeout: float,
) -> dict:
    """Run the offline ASR pass through the standalone whisper service."""
    if not OFFLINE_ASR_URL:
        raise RuntimeError("OFFLINE_ASR_URL chưa cấu hình")
    with open(wav_path, "rb") as handle:
        audio = handle.read()
    query = urllib.parse.urlencode({"language": language})
    headers = {
        "Content-Type": "audio/wav",
        "Accept": "application/json",
    }
    if prompt:
        headers["X-Prompt-B64"] = base64.b64encode(
            prompt.encode("utf-8")
        ).decode("ascii")
    if hotwords:
        headers["X-Hotwords-B64"] = base64.b64encode(
            hotwords.encode("utf-8")
        ).decode("ascii")
    request = urllib.request.Request(
        OFFLINE_ASR_URL.rstrip("/") + "/v1/transcribe?" + query,
        data=audio,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP ASR {error.code}: {detail}") from error
    except Exception as error:  # noqa: BLE001 - surface to refine status
        raise RuntimeError(f"HTTP ASR failed: {error}") from error
    if not isinstance(payload.get("entries"), list):
        raise RuntimeError("HTTP ASR returned no entries")
    return payload


def _parse_rttm_segments(text: str) -> list[dict]:
    """Convert RTTM lines to time-ordered segments with integer 1-based ids."""
    raw = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[0].upper() != "SPEAKER":
            continue
        start = float(fields[3])
        duration = float(fields[4])
        if duration > 0:
            raw.append((start, start + duration, fields[7]))
    labels = sorted({label for _, _, label in raw})
    identity = {label: index + 1 for index, label in enumerate(labels)}
    segments = [
        {
            "start": round(start, 3),
            "end": round(end, 3),
            "speaker": identity[label],
        }
        for start, end, label in raw
    ]
    segments.sort(key=lambda item: (item["start"], item["end"]))
    return segments


def _nemotron_diarize_wav(wav_path: str, timeout: float) -> list[dict]:
    """Run full-file Nemotron-3 diarization through the nemo-speech CLI."""
    if not Path(NEMO_BIN).is_file():
        raise RuntimeError(f"nemo-speech not found: {NEMO_BIN}")
    if not Path(DIAR_MODEL).is_file():
        raise RuntimeError(f"diarization model not found: {DIAR_MODEL}")
    cmd = [
        NEMO_BIN,
        "diarize",
        wav_path,
        "--model",
        DIAR_MODEL,
        "--device",
        NEMO_DEVICE,
        "--format",
        "rttm",
        "--recording-id",
        Path(wav_path).stem,
    ]
    if NEMO_FINAL_PRESET:
        cmd += ["--preset", NEMO_FINAL_PRESET]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-800:] or "nemotron diarization failed")
    segments = _parse_rttm_segments(proc.stdout)
    if not segments:
        raise RuntimeError("nemotron diarization returned no segments")
    return segments


def _msdd_diarize_wav(
    wav_path: str,
    num_speakers,
    max_speakers: int,
    timeout: float,
) -> list[dict]:
    """Run NeMo MSDD/TS-VAD offline through msdd_diarize.py."""
    if not Path(MSDD_PYTHON).is_file():
        raise RuntimeError(f"MSDD python not found: {MSDD_PYTHON}")
    if not Path(MSDD_SCRIPT).is_file():
        raise RuntimeError(f"MSDD worker not found: {MSDD_SCRIPT}")
    cmd = [
        MSDD_PYTHON,
        MSDD_SCRIPT,
        "--audio",
        wav_path,
        "--model",
        MSDD_MODEL,
        "--vad-model",
        MSDD_VAD_MODEL,
        "--device",
        MSDD_DEVICE,
        "--max-speakers",
        str(int(max_speakers)),
    ]
    if num_speakers:
        cmd += ["--num-speakers", str(int(num_speakers))]
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    segments = None
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        if not line.startswith("RESULT "):
            continue
        try:
            payload = json.loads(line[len("RESULT ") :])
        except json.JSONDecodeError:
            continue
        if isinstance(payload.get("segments"), list):
            segments = payload["segments"]
    if segments is None:
        detail = proc.stderr.decode("utf-8", "replace")[-800:]
        raise RuntimeError(f"MSDD returned no RESULT: {detail}")
    output = []
    for segment in segments:
        try:
            start = float(segment["start"])
            end = float(segment["end"])
            speaker = int(segment["speaker"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            output.append(
                {"start": round(start, 3), "end": round(end, 3), "speaker": speaker}
            )
    if not output:
        raise RuntimeError("MSDD returned empty segments")
    return output


def _pyannote_http_diarize(wav_path: str, num_speakers=None) -> list[dict]:
    """POST the recording to the pyannote service and return its segments."""
    if not PYANNOTE_URL:
        raise RuntimeError("PYANNOTE_URL not configured")
    with wave.open(wav_path, "rb") as handle:
        if handle.getnchannels() != 1 or handle.getframerate() != 16000:
            raise RuntimeError("pyannote service needs 16 kHz mono audio")
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype("<f4") / 32768.0
    headers = {"Content-Type": "application/octet-stream", "X-Sample-Rate": "16000"}
    if num_speakers:
        headers["X-Num-Speakers"] = str(int(num_speakers))
    request = urllib.request.Request(
        f"{PYANNOTE_URL}/diarize", data=samples.tobytes(), headers=headers, method="POST"
    )
    with urllib.request.urlopen(request, timeout=DIARIZE_MODEL_TIMEOUT_S) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("segments") or []


def _pyannote_http_diarize_window(wav_path: str, offset: float, num_speakers=None):
    with wave.open(wav_path, "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype("<f4") / 32768.0
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Sample-Rate": "16000",
        "X-Offset": f"{float(offset):.3f}",
    }
    if num_speakers:
        headers["X-Num-Speakers"] = str(int(num_speakers))
    request = urllib.request.Request(
        f"{PYANNOTE_URL}/diarize", data=samples.tobytes(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as error:  # noqa: BLE001 - live correction is best effort
        print(f"[pyannote-live] service failed: {error}", flush=True)
        return None
    return payload.get("segments")


def _pyannote_diarize_wav(wav_path: str, num_speakers=None) -> list[dict]:
    """Run pyannote on a 16 kHz WAV and return merged speaker segments."""
    cmd = [SPEAKER_PYTHON, PYANNOTE_DIARIZATION_SCRIPT, "--audio", wav_path]
    if num_speakers:
        cmd += ["--num-speakers", str(int(num_speakers))]
    proc = subprocess.run(cmd, capture_output=True, timeout=DIARIZE_MODEL_TIMEOUT_S)
    payload = None
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("RESULT "):
            try:
                payload = json.loads(line[len("RESULT "):])
            except json.JSONDecodeError:
                payload = None
    if payload is None:
        detail = proc.stderr.decode("utf-8", "replace") or proc.stdout.decode("utf-8", "replace")
        raise RuntimeError(detail[-400:] or "pyannote returned no result")
    return payload.get("segments") or []


def _write_slice_wav(samples, path: str) -> None:
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        clipped = np.clip(np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        out.writeframes((clipped * 32767).astype("<i2").tobytes())


def _overlap(a_start, a_end, b_start, b_end) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _apply_pyannote_correction(state, window_segments, window_start, window_end,
                               min_age_end, min_coverage, min_map) -> int:
    """Relabel utterances the pyannote window disagrees with."""
    diar = state.get("diar") or []
    identities = sorted(
        {seg.get("speaker") for seg in diar if seg.get("speaker") is not None},
        key=str,
    )
    if not identities or not window_segments:
        return 0

    clusters: dict[str, list[dict]] = {}
    for seg in window_segments:
        clusters.setdefault(seg["speaker"], []).append(seg)

    mapping: dict[str, object] = {}
    for cluster, segs in clusters.items():
        cluster_duration = sum(seg["end"] - seg["start"] for seg in segs)
        if cluster_duration <= 0:
            continue
        best_identity = None
        best_overlap = 0.0
        for identity in identities:
            total = 0.0
            for seg in segs:
                for ref in diar:
                    if ref.get("speaker") != identity:
                        continue
                    total += _overlap(seg["start"], seg["end"], ref["start"], ref["end"])
            if total > best_overlap:
                best_overlap = total
                best_identity = identity
        if best_identity is not None and best_overlap / cluster_duration >= min_map:
            mapping[cluster] = best_identity

    if not mapping:
        return 0

    names = {
        seg.get("speaker"): seg.get("speaker_name")
        for seg in diar
        if seg.get("speaker") is not None
    }
    changed = 0
    for entry in state.get("asr", []):
        if float(entry["end"]) > min_age_end:
            continue
        if float(entry["end"]) <= window_start or float(entry["start"]) >= window_end:
            continue
        duration = float(entry["end"]) - float(entry["start"])
        if duration <= 0:
            continue
        weights: dict[object, float] = {}
        for seg in window_segments:
            identity = mapping.get(seg["speaker"])
            if identity is None:
                continue
            overlap = _overlap(entry["start"], entry["end"], seg["start"], seg["end"])
            if overlap > 0:
                weights[identity] = weights.get(identity, 0.0) + overlap
        if not weights:
            continue
        identity, covered = max(weights.items(), key=lambda item: item[1])
        if covered / duration >= min_coverage and identity != entry.get("speaker"):
            entry["speaker"] = identity
            entry["speaker_name"] = names.get(identity)
            entry["pyannote_fixed"] = True
            changed += 1
    return changed


class PyannoteLiveWorker:
    def __init__(self, python: str, script: str) -> None:
        self.python = python
        self.script = script
        self.proc = None
        self._last_id = 0

    async def start(self) -> bool:
        if PYANNOTE_URL:
            return True
        if not Path(self.python).is_file() or not Path(self.script).is_file():
            return False
        self.proc = await asyncio.create_subprocess_exec(
            self.python,
            self.script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            line = await asyncio.wait_for(self.proc.stdout.readline(), timeout=120)
        except asyncio.TimeoutError:
            return False
        return b"ready" in line

    async def segment(self, wav_path: str, offset: float, num_speakers=None):
        if PYANNOTE_URL:
            return await asyncio.to_thread(
                _pyannote_http_diarize_window, wav_path, offset, num_speakers
            )
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            return None
        self._last_id += 1
        request = {"id": self._last_id, "audio": wav_path, "offset": offset}
        if num_speakers:
            request["num_speakers"] = int(num_speakers)
        self.proc.stdin.write((json.dumps(request) + "\n").encode())
        await self.proc.stdin.drain()
        while True:
            line = await asyncio.wait_for(self.proc.stdout.readline(), timeout=180)
            if not line:
                return None
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("id") != self._last_id:
                continue
            if payload.get("error"):
                print(f"[pyannote-live] {payload['error']}", flush=True)
                return None
            return payload.get("segments")

    async def close(self) -> None:
        if self.proc is None:
            return
        try:
            self.proc.terminate()
            await asyncio.wait_for(self.proc.wait(), timeout=5)
        except Exception:  # noqa: BLE001
            try:
                self.proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self.proc = None


async def pyannote_live_loop(state, audio, dirty, stopped):
    worker = PyannoteLiveWorker(SPEAKER_PYTHON, PYANNOTE_LIVE_SCRIPT)
    if not await worker.start():
        print("[pyannote-live] worker unavailable", flush=True)
        return
    print("[pyannote-live] worker ready", flush=True)
    import tempfile

    try:
        while not stopped.is_set():
            try:
                await asyncio.wait_for(stopped.wait(), timeout=PYANNOTE_LIVE_INTERVAL_S)
                break
            except asyncio.TimeoutError:
                pass
            now = audio.latest_time
            if now < PYANNOTE_LIVE_WINDOW_S * 0.5:
                continue
            start = max(0.0, now - PYANNOTE_LIVE_WINDOW_S)
            samples = audio.slice(start, now)
            if samples is None or samples.size < 16000 * 5:
                continue
            fd, path = tempfile.mkstemp(prefix="pyannote-live-", suffix=".wav")
            os.close(fd)
            try:
                _write_slice_wav(samples, path)
                segments = await worker.segment(path, start)
            except Exception as error:  # noqa: BLE001
                print(f"[pyannote-live] window failed: {error}", flush=True)
                segments = None
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            if not segments:
                continue
            changed = _apply_pyannote_correction(
                state,
                segments,
                start,
                now,
                now - PYANNOTE_LIVE_MIN_AGE_S,
                PYANNOTE_LIVE_MIN_COVERAGE,
                PYANNOTE_LIVE_MIN_MAP,
            )
            if changed:
                print(f"[pyannote-live] relabeled {changed} rows "
                      f"({start:.0f}-{now:.0f}s)", flush=True)
                dirty.set()
    finally:
        await worker.close()


async def _offline_hotwords(session_context: str) -> str:
    """Glossary terms plus LLM-selected, evidence-validated session terms."""
    terms: list[str] = list(GLOSSARY.terms)
    if LLM_HOTWORDS and session_context.strip():
        messages = llm_enrich.build_hotword_messages(
            session_context, session_context, OFFLINE_HOTWORDS_MAX
        )
        try:
            raw = await asyncio.to_thread(_chat, messages, 0.0, 400)
        except Exception as error:  # noqa: BLE001 - hotwords are optional
            print(f"[hotwords] LLM selection unavailable: {error}", flush=True)
            raw = ""
        terms.extend(
            llm_enrich.validate_hotwords(
                llm_enrich.parse_hotword_response(raw),
                session_context,
                session_context,
                OFFLINE_HOTWORDS_MAX,
            )
        )
    seen: set[str] = set()
    kept: list[str] = []
    for term in terms:
        key = " ".join(str(term).split()).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(" ".join(str(term).split()))
        if len(kept) >= OFFLINE_HOTWORDS_MAX:
            break
    return " ".join(kept)


async def refine_session(
    ws,
    state,
    audio_path,
    language,
    prompt="",
    expected_speakers=None,
    session_context="",
    embed_client=None,
):
    """Run a slower offline ASR pass on the recorded audio."""
    if not OFFLINE_REFINE or audio_path is None or not Path(audio_path).is_file():
        return
    if not OFFLINE_ASR_URL and (
        not Path(OFFLINE_PYTHON).is_file() or not Path(OFFLINE_SCRIPT).is_file()
    ):
        await send(
            ws,
            {
                "type": "status",
                "stage": "warning",
                "component": "offline",
                "message": f"offline refine unavailable ({OFFLINE_PYTHON})",
            },
        )
        return

    # A fixed 600 s timeout is too short for long meetings: large-v3 needed
    # ~300 s for 20 minutes of audio. Scale with the recording duration so the
    # offline pass (and the re-clustering after it) can finish.
    offline_timeout = OFFLINE_TIMEOUT
    try:
        with wave.open(str(audio_path), "rb") as handle:
            duration_s = handle.getnframes() / float(handle.getframerate() or 16000)
        offline_timeout = max(OFFLINE_TIMEOUT, int(duration_s * 1.5 + 120))
    except Exception:  # noqa: BLE001 - fall back to the configured timeout
        duration_s = 0.0
    print(
        f"[offline] audio={duration_s:.0f}s timeout={offline_timeout}s",
        flush=True,
    )

    await send(
        ws,
        {
            "type": "status",
            "stage": "refining",
            "component": "offline",
            "model": OFFLINE_MODEL,
        },
    )
    asr_audio_path = Path(audio_path)
    denoised_path = None
    if OFFLINE_DENOISE == "afftdn":
        try:
            denoised_path = Path(
                tempfile.mkdtemp(prefix="diar-denoise-")
            ) / f"{Path(audio_path).stem}.afftdn.wav"
            filter_spec = (
                f"afftdn=nr={OFFLINE_DENOISE_NR}:nf={OFFLINE_DENOISE_NF}"
            )
            ffmpeg = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(audio_path), "-af", filter_spec,
                "-ar", "16000", "-ac", "1", str(denoised_path),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, ffmpeg_err = await ffmpeg.communicate()
            if ffmpeg.returncode == 0 and denoised_path.is_file():
                asr_audio_path = denoised_path
                await send(
                    ws,
                    {"type": "status", "stage": "refining",
                     "component": "denoise",
                     "message": f"afftdn nr={OFFLINE_DENOISE_NR:g} dB"},
                )
            else:
                print(
                    f"[denoise] ffmpeg failed: "
                    f"{ffmpeg_err.decode('utf-8', 'replace')[-300:]}",
                    flush=True,
                )
                denoised_path = None
        except Exception as error:  # noqa: BLE001 - denoise is optional
            print(f"[denoise] skipped: {error}", flush=True)
            denoised_path = None

    hotwords = ""
    if OFFLINE_HOTWORDS:
        hotwords = await _offline_hotwords(session_context)
        if hotwords:
            await send(
                ws,
                {"type": "status", "stage": "refining",
                 "component": "hotwords",
                 "message": f"{len(hotwords.split())} hotwords"},
            )

    entries: list[dict] = []
    done = None
    error = None
    if OFFLINE_ASR_URL:
        await send(
            ws,
            {"type": "status", "stage": "refining", "component": "offline",
             "message": "offline ASR service"},
        )
        try:
            payload = await asyncio.to_thread(
                _http_offline_asr,
                str(asr_audio_path),
                language,
                prompt or "",
                hotwords,
                float(offline_timeout),
            )
            entries = payload.get("entries") or []
            done = {
                "segments": len(entries),
                "elapsed_s": payload.get("elapsed_s"),
            }
        except Exception as exc:  # noqa: BLE001 - fall back to live diarization
            error = f"offline ASR service failed: {exc}"
    else:
        proc = await asyncio.create_subprocess_exec(
            OFFLINE_PYTHON,
            OFFLINE_SCRIPT,
            "--audio",
            str(asr_audio_path),
            "--language",
            language,
            "--model",
            OFFLINE_MODEL,
            "--device",
            OFFLINE_DEVICE,
            "--compute",
            OFFLINE_COMPUTE,
            "--prompt",
            prompt or "",
            "--hotwords",
            hotwords,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        entries = []
        done = None
        error = None

        async def consume():
            nonlocal done, error
            assert proc.stdout is not None
            async for raw in proc.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                message_type = message.get("type")
                if message_type == "asr":
                    entries.append(
                        {
                            "id": message.get("id"),
                            "start": float(message.get("start", 0.0)),
                            "end": float(message.get("end", 0.0)),
                            "text": message.get("text", ""),
                            "words": message.get("words") or [],
                            "avg_logprob": message.get("avg_logprob"),
                            "no_speech_prob": message.get("no_speech_prob"),
                            "compression_ratio": message.get("compression_ratio"),
                            "word_confidence": message.get("word_confidence"),
                            "low_confidence": bool(message.get("low_confidence")),
                        }
                    )
                elif message_type == "done":
                    done = message
                elif message_type == "error":
                    error = message.get("message", "offline refine failed")
            await proc.wait()

        stderr_task = asyncio.create_task(drain_stderr(proc, "offline"))
        try:
            await asyncio.wait_for(consume(), timeout=offline_timeout)
        except asyncio.TimeoutError:
            error = f"offline refine timeout ({offline_timeout}s)"
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                proc.kill()
        finally:
            stderr_task.cancel()
    if denoised_path is not None:
        shutil.rmtree(denoised_path.parent, ignore_errors=True)

    if error or not entries:
        await send(
            ws,
            {
                "type": "status",
                "stage": "warning",
                "component": "offline",
                "message": error or "offline refine returned no transcript",
            },
        )
        return

    diar_for_merge = state["diar"]
    used_second_pass = False
    used_http = False
    used_msdd = False
    used_nemotron = False
    msdd_available = Path(MSDD_PYTHON).is_file() and Path(MSDD_SCRIPT).is_file()
    use_msdd = msdd_available and _should_use_msdd(expected_speakers, duration_s)
    if REFINE_DIARIZER == "auto" and msdd_available and not use_msdd:
        print(
            f"[refine] auto: skipping MSDD "
            f"(speakers={expected_speakers}, duration={duration_s:.0f}s)",
            flush=True,
        )
    if REFINE_DIARIZER == "msdd" and not msdd_available:
        await send(
            ws,
            {
                "type": "status",
                "stage": "warning",
                "component": "rediarize",
                "message": f"MSDD unavailable ({MSDD_PYTHON}); keeping live diarization",
            },
        )
    if use_msdd:
        msdd_timeout = max(MSDD_TIMEOUT, int(duration_s * 4 + 300))
        await send(
            ws,
            {"type": "status", "stage": "refining", "component": "rediarize",
             "message": "re-diarizing with NeMo MSDD/TS-VAD"},
        )
        msdd_task = asyncio.create_task(
            asyncio.to_thread(
                _msdd_diarize_wav,
                str(audio_path),
                expected_speakers,
                MSDD_MAX_SPEAKERS,
                float(msdd_timeout),
            )
        )
        started = time.monotonic()
        try:
            while not msdd_task.done():
                await asyncio.wait({msdd_task}, timeout=10)
                if msdd_task.done():
                    break
                elapsed = int(time.monotonic() - started)
                target = max(1.0, duration_s * 1.8)
                percent = min(95, int(elapsed / target * 100)) if duration_s else 0
                await send(
                    ws,
                    {
                        "type": "status",
                        "stage": "refining",
                        "component": "rediarize",
                        "message": f"MSDD đang chạy… {elapsed}s (~{percent}%)",
                    },
                )
            second_pass = await msdd_task
            if second_pass:
                diar_for_merge = second_pass
                state["diar"] = second_pass
                used_second_pass = True
                used_msdd = True
        except Exception as error:  # noqa: BLE001 - auto falls back below
            msdd_task.cancel()
            await send(
                ws,
                {"type": "status", "stage": "warning", "component": "rediarize",
                 "message": f"MSDD re-diarization failed: {error}"},
            )
    if (
        not used_second_pass
        and REFINE_DIARIZER in ("auto", "http")
        and LIVE_DIAR_MODE == "http"
        and DIARIZATION_URL
        and LIVE_DIAR_HTTP_READY
    ):
        await send(
            ws,
            {"type": "status", "stage": "refining", "component": "rediarize",
             "message": "re-diarizing via nemo-speech HTTP"},
        )
        try:
            second_pass = await asyncio.to_thread(
                _http_diarize_wav,
                str(audio_path),
                DIARIZATION_MODE,
                float(offline_timeout),
            )
            if second_pass:
                diar_for_merge = second_pass
                state["diar"] = second_pass
                used_second_pass = True
                used_http = True
        except Exception as error:  # noqa: BLE001 - fall back to pyannote/state
            await send(
                ws,
                {"type": "status", "stage": "warning", "component": "rediarize",
                 "message": f"HTTP re-diarization failed: {error}"},
            )
    if (
        not used_second_pass
        and REFINE_DIARIZER == "nemotron"
        and Path(NEMO_BIN).is_file()
        and Path(DIAR_MODEL).is_file()
    ):
        nemotron_timeout = max(
            NEMO_FINAL_TIMEOUT, int(duration_s * 3 + 300)
        )
        await send(
            ws,
            {"type": "status", "stage": "refining", "component": "rediarize",
             "message": "re-diarizing with Nemotron-3 full file"},
        )
        try:
            second_pass = await asyncio.to_thread(
                _nemotron_diarize_wav,
                str(audio_path),
                float(nemotron_timeout),
            )
            if second_pass:
                diar_for_merge = second_pass
                state["diar"] = second_pass
                used_second_pass = True
                used_nemotron = True
        except Exception as error:  # noqa: BLE001 - keep live diarization
            await send(
                ws,
                {"type": "status", "stage": "warning", "component": "rediarize",
                 "message": f"Nemotron re-diarization failed: {error}"},
            )
    if (
        not used_second_pass
        and REFINE_DIARIZER in ("auto", "pyannote")
        and (
            PYANNOTE_URL
            or (
                Path(SPEAKER_PYTHON).is_file()
                and Path(PYANNOTE_DIARIZATION_SCRIPT).is_file()
            )
        )
    ):
        await send(
            ws,
            {"type": "status", "stage": "refining", "component": "rediarize",
             "message": "re-diarizing with pyannote" + (" service" if PYANNOTE_URL else "")},
        )
        try:
            if PYANNOTE_URL:
                second_pass = await asyncio.to_thread(
                    _pyannote_http_diarize, str(audio_path), expected_speakers
                )
            else:
                second_pass = await asyncio.to_thread(
                    _pyannote_diarize_wav, str(audio_path), expected_speakers
                )
            if second_pass:
                diar_for_merge = second_pass
                state["diar"] = second_pass
                used_second_pass = True
        except Exception as error:  # noqa: BLE001 - keep the live diarization
            await send(
                ws,
                {"type": "status", "stage": "warning", "component": "rediarize",
                 "message": f"pyannote re-diarization failed: {error}"},
            )

    recluster_stats = None
    # MSDD is already a trained global/overlap-aware pass; re-clustering its
    # output with the generic merge/k-means would be redundant and can degrade
    # it. Keep the live/HTTP/pyannote paths re-clustered as before.
    if GLOBAL_RECLUSTER and embed_client is not None and not used_msdd:
        source = (
            "msdd"
            if used_msdd
            else (
                "nemotron"
                if used_nemotron
                else ("http" if used_http else ("pyannote" if used_second_pass else "linker"))
            )
        )
        threshold = (
            RECLUSTER_PYANNOTE_THRESHOLD
            if used_second_pass
            else RECLUSTER_MERGE_THRESHOLD
        )
        config = ReclusterConfig(
            mode=RECLUSTER_MODE,
            merge_threshold=threshold,
            short_identity_bonus=RECLUSTER_SHORT_IDENTITY_BONUS,
            min_identity_speech_s=RECLUSTER_MIN_IDENTITY_SPEECH,
            min_segment_s=RECLUSTER_MIN_SEGMENT,
            cannot_link_overlap_s=RECLUSTER_CANNOT_LINK_OVERLAP,
            assign_unknown=RECLUSTER_ASSIGN_UNKNOWN,
            assign_threshold=RECLUSTER_ASSIGN_THRESHOLD,
            min_segments=RECLUSTER_MIN_SEGMENTS,
            expected_speakers=expected_speakers,
            kmeans_extra=RECLUSTER_KMEANS_EXTRA,
            kmeans_min_seconds=RECLUSTER_KMEANS_MIN_SECONDS,
            partition_consensus=RECLUSTER_PARTITION_CONSENSUS,
        )
        await send(
            ws,
            {
                "type": "status",
                "stage": "refining",
                "component": "recluster",
                "message": f"global re-clustering ({source})",
            },
        )
        try:
            diar_for_merge, stats = await recluster_segments(
                str(audio_path), diar_for_merge, embed_client.embed, config
            )
            state["diar"] = diar_for_merge
            recluster_stats = stats.as_dict()
            print(
                "[recluster] source={} mode={} k={} segments={}/{} identities={}->{} merges={} reason={}".format(
                    source,
                    stats.mode,
                    stats.k,
                    stats.segments_used,
                    stats.segments_total,
                    stats.identities_before,
                    stats.identities_after,
                    len(stats.merges),
                    stats.reason,
                ),
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - keep the unmerged diarization
            print(f"[recluster] failed: {error}", flush=True)
            await send(
                ws,
                {
                    "type": "status",
                    "stage": "warning",
                    "component": "recluster",
                    "message": f"global re-clustering failed: {error}",
                },
            )

    if diar_for_merge and embed_client is not None:
        try:
            await _rematch_enrollment_names(
                diar_for_merge, str(audio_path), embed_client
            )
        except Exception as error:  # noqa: BLE001 - names are optional
            print(f"[enroll] final rematch failed: {error}", flush=True)

    if OFFLINE_ACTIVITY_GATE and diar_for_merge:
        entries, dropped = _drop_inactive_entries(
            entries, diar_for_merge, OFFLINE_ACTIVITY_PAD_S
        )
        if dropped:
            print(f"[refine] activity gate dropped {dropped} entries", flush=True)
            await send(
                ws,
                {"type": "status", "stage": "refining", "component": "gate",
                 "message": f"bỏ {dropped} đoạn ASR ngoài vùng có tiếng nói"},
            )

    refined = merge_speakers({"diar": diar_for_merge, "asr": entries})["asr"]
    speaker_names = {}
    if LLM_NAMING:
        await send(
            ws,
            {
                "type": "status",
                "stage": "refining",
                "component": "llm_names",
                "message": "proposing speaker names from meeting context",
            },
        )
        try:
            speaker_names = await name_speakers(refined, session_context)
            for segment in diar_for_merge:
                name = speaker_names.get(str(segment.get("speaker")))
                if name:
                    segment["speaker_name"] = name
        except Exception as error:  # noqa: BLE001 - names are optional
            print(f"[llm] speaker naming failed: {error}", flush=True)
            await send(
                ws,
                {
                    "type": "status",
                    "stage": "warning",
                    "component": "llm_names",
                    "message": f"speaker naming failed: {error}",
                },
            )
    state["refined"] = refined
    await send(
        ws,
        {
            "type": "refined",
            "asr": refined,
            "diar": diar_for_merge,
            "backend": f"faster-whisper:{OFFLINE_MODEL}",
            "rediarizer": (
                "msdd"
                if used_msdd
                else (
                    "nemotron"
                    if used_nemotron
                    else ("http" if used_http else ("pyannote" if used_second_pass else ""))
                )
            ),
            "recluster": recluster_stats,
            "speaker_names": speaker_names,
            "elapsed_s": (done or {}).get("elapsed_s"),
        },
    )

    if AUTO_SUMMARY_AFTER_STOP:
        await send(ws, {"type": "status", "stage": "summarizing"})
        try:
            summary = await summarize_transcript(refined)
            await send(
                ws,
                {
                    "type": "summary",
                    "content": summary,
                    "provider": SUMMARY_PROVIDER,
                    "model": OPENCODE_MODEL
                    if SUMMARY_PROVIDER != "ollama"
                    else OLLAMA_MODEL,
                },
            )
        except Exception as error:  # noqa: BLE001 - refinement still succeeded
            await send(
                ws,
                {
                    "type": "status",
                    "stage": "warning",
                    "component": "summary",
                    "message": str(error),
                },
            )


async def enroll_handler(ws):
    """Enroll a speaker from raw 16 kHz float32 frames sent over WebSocket."""
    store = EnrollmentStore(ENROLLMENTS_FILE)
    await send(
        ws,
        {
            "type": "enrollments",
            "names": store.names(),
            "model": SPEAKER_MODEL,
            "threshold": ENROLL_THRESHOLD,
        },
    )
    client = None

    async def ensure_client():
        nonlocal client
        if client is None:
            client = make_embedding_client()
            if not await client.start():
                client = None
                await send(
                    ws,
                    {
                        "type": "error",
                        "component": "enrollment",
                        "message": "embedding helper unavailable",
                    },
                )
        return client

    buffer = np.zeros(0, dtype=np.float32)
    name = ""
    try:
        async for message in ws:
            if isinstance(message, (bytes, bytearray, memoryview)):
                frames = np.frombuffer(bytes(message), dtype="<f4").astype(np.float32)
                frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0)
                buffer = np.concatenate([buffer, frames])[-30 * 16000 :]
                continue
            try:
                control = json.loads(message)
            except json.JSONDecodeError:
                continue
            kind = control.get("type")
            if kind == "start":
                name = str(control.get("name") or "").strip()
                buffer = np.zeros(0, dtype=np.float32)
                await send(ws, {"type": "status", "stage": "recording", "name": name})
            elif kind == "list":
                await send(ws, {"type": "enrollments", "names": store.names()})
            elif kind == "delete":
                target = str(control.get("name") or "").strip()
                if target in store.speakers:
                    del store.speakers[target]
                    store.save()
                    ENROLLMENTS.reload()
                await send(ws, {"type": "enrollments", "names": store.names()})
            elif kind == "stop":
                if not name:
                    await send(ws, {"type": "error", "component": "enrollment",
                                    "message": "missing name"})
                    continue
                if buffer.size < 16000:
                    await send(ws, {"type": "error", "component": "enrollment",
                                    "message": "need at least 1 second of audio"})
                    continue
                active_client = await ensure_client()
                if active_client is None:
                    continue
                embedding = await active_client.embed(buffer)
                if embedding is None:
                    await send(ws, {"type": "error", "component": "enrollment",
                                    "message": "embedding failed"})
                    continue
                if not store.add(name, embedding):
                    await send(ws, {"type": "error", "component": "enrollment",
                                    "message": "invalid enrollment"})
                    continue
                ENROLLMENTS.reload()
                matched_name, score = store.match(embedding, ENROLL_THRESHOLD, ENROLL_MARGIN)
                await send(
                    ws,
                    {
                        "type": "enrolled",
                        "name": name,
                        "matched_name": matched_name,
                        "score": round(float(score), 3),
                        "seconds": round(buffer.size / 16000, 1),
                        "names": store.names(),
                    },
                )
    except (ConnectionClosed, asyncio.TimeoutError):
        pass
    finally:
        if client is not None:
            await client.close()


def _f32_to_wav(f32_path: str) -> str:
    """Stream a raw f32 mono 16 kHz file into a 16-bit WAV on disk."""
    import tempfile

    fd, wav_path = tempfile.mkstemp(prefix="diarize-", suffix=".wav")
    os.close(fd)
    try:
        with wave.open(wav_path, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            with open(f32_path, "rb") as src:
                while True:
                    chunk = src.read(16000 * 4)  # one second at a time
                    if not chunk:
                        break
                    usable = len(chunk) // 4 * 4
                    samples = np.frombuffer(chunk[:usable], dtype="<f4")
                    samples = np.nan_to_num(
                        samples, nan=0.0, posinf=0.0, neginf=0.0
                    )
                    out.writeframes(
                        (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
                    )
    except Exception:
        try:
            os.unlink(wav_path)
        except OSError:
            pass
        raise
    return wav_path


def _run_script_diarizer(model_id: str, python: str, script: str, wav_path: str) -> dict:
    proc = subprocess.run(
        [python, script, "--audio", wav_path],
        capture_output=True,
        timeout=DIARIZE_MODEL_TIMEOUT_S,
    )

    payload = None
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        if not line.startswith("RESULT "):
            continue
        try:
            payload = json.loads(line[len("RESULT "):])
        except json.JSONDecodeError:
            payload = None
    if payload is None:
        detail = proc.stderr.decode("utf-8", "replace") or proc.stdout.decode("utf-8", "replace")
        raise RuntimeError(detail[-600:] or f"{model_id} returned no result")
    return payload


def run_diarization_file(f32_path: str, duration_s: float, model: str = "nemotron") -> dict:
    """Diarize a raw f32 file on disk; no duration limit, memory stays flat."""
    segments = None
    if model == "nemotron" and DIARIZATION_URL and not Path(DIAR_BIN).exists():
        # Microservice mode: the web container has no local diar helper, so
        # the Diarization check page uses the diar service instead.
        wav_path = _f32_to_wav(f32_path)
        try:
            timeout = max(600.0, float(duration_s) * 1.5 + 300.0)
            print(f"[diarize] http final diarization {duration_s:.1f}s", flush=True)
            segments = _http_diarize_wav(wav_path, DIARIZATION_MODE, timeout)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
    elif model == "nemotron":
        env = dict(os.environ)
        if DIAR_LD_LIBRARY_PATH:
            env["LD_LIBRARY_PATH"] = DIAR_LD_LIBRARY_PATH
        timeout = max(600.0, float(duration_s) * 1.5 + 300.0)
        with open(f32_path, "rb") as source:
            proc = subprocess.run(
                [DIAR_BIN, "--model", DIAR_MODEL, "--gpu", GPU],
                stdin=source,
                capture_output=True,
                env=env,
                timeout=timeout,
            )
        for raw in proc.stdout.decode("utf-8", "replace").splitlines():
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if message.get("type") == "diar" and isinstance(message.get("segments"), list):
                segments = message["segments"]
        if segments is None:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-500:])
    elif model == "pyannote":
        wav_path = _f32_to_wav(f32_path)
        try:
            payload = _run_script_diarizer(
                model, SPEAKER_PYTHON, PYANNOTE_DIARIZATION_SCRIPT, wav_path
            )
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
        segments = payload.get("segments", [])
    elif model == "diarizen":
        if not DIARIZEN_PYTHON:
            raise RuntimeError("diarizen venv not found; set DIARIZEN_PYTHON")
        wav_path = _f32_to_wav(f32_path)
        try:
            payload = _run_script_diarizer(model, DIARIZEN_PYTHON, DIARIZEN_SCRIPT, wav_path)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
        segments = payload.get("segments", [])
    else:
        raise RuntimeError(f"unknown diarization model: {model}")

    label = next(
        (entry["label"] for entry in DIARIZE_MODELS if entry["id"] == model), model
    )
    return {
        "type": "diarization",
        "model": model,
        "model_label": label,
        "duration_s": round(float(duration_s), 2),
        "segments": segments,
        "speakers": len({s.get("speaker") for s in segments if s.get("speaker") is not None}),
    }


async def diarize_handler(ws):
    """Offline diarization for the Diarization check page.

    Audio is spooled to a temp f32 file, so upload size is bounded by disk
    rather than RAM and long meetings are supported.
    """
    import tempfile

    model = "nemotron"
    f32_path = None
    handle = None
    sample_count = 0

    def reset_audio(remove=True):
        nonlocal f32_path, handle, sample_count
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
            handle = None
        if f32_path and remove:
            try:
                os.unlink(f32_path)
            except OSError:
                pass
        f32_path = None
        sample_count = 0

    try:
        async for message in ws:
            if isinstance(message, (bytes, bytearray, memoryview)):
                if handle is None:
                    continue
                frames = np.frombuffer(bytes(message), dtype="<f4").astype(np.float32)
                frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0)
                handle.write(frames.astype("<f4").tobytes())
                sample_count += frames.size
                continue
            try:
                control = json.loads(message)
            except json.JSONDecodeError:
                continue
            if control.get("type") == "start":
                requested = str(control.get("model") or "nemotron")
                known = {entry["id"] for entry in DIARIZE_MODELS}
                if requested not in known:
                    await send(ws, {"type": "error", "component": "diarization",
                                    "message": f"unknown model: {requested}"})
                    continue
                model = requested
                reset_audio()
                fd, f32_path = tempfile.mkstemp(prefix="diarize-", suffix=".f32")
                handle = os.fdopen(fd, "wb")
                await send(ws, {"type": "status", "stage": "processing", "model": model})
            elif control.get("type") == "stop":
                if handle is not None:
                    handle.close()
                    handle = None
                if f32_path is None or sample_count < int(0.5 * 16000):
                    await send(ws, {"type": "error", "component": "diarization",
                                    "message": "need at least 0.5 s audio"})
                    reset_audio()
                    continue
                duration_s = sample_count / 16000
                await send(ws, {"type": "status", "stage": "processing", "model": model,
                                "duration_s": round(duration_s, 1)})
                try:
                    result = await asyncio.to_thread(
                        run_diarization_file, f32_path, duration_s, model
                    )
                    await send(ws, result)
                except Exception as error:  # noqa: BLE001
                    await send(ws, {"type": "error", "component": "diarization",
                                    "model": model, "message": str(error)})
                reset_audio()
    except (ConnectionClosed, asyncio.TimeoutError):
        pass
    finally:
        reset_audio()


def _speaker_turns_from_words(
    words: list[dict], max_gap_s: float = 0.5
) -> list[dict]:
    """Convert realtime ASR words with speaker tags into speaker turns."""
    turns: list[dict] = []
    for word in words or []:
        try:
            speaker = int(word.get("speaker"))
            start = float(word.get("start"))
            end = float(word.get("end"))
        except (TypeError, ValueError):
            continue
        if speaker <= 0 or end <= start:
            continue
        if (
            turns
            and turns[-1]["speaker"] == speaker
            and start - turns[-1]["end"] <= max_gap_s
        ):
            turns[-1]["end"] = round(max(turns[-1]["end"], end), 3)
        else:
            turns.append(
                {"start": round(start, 3), "end": round(end, 3), "speaker": speaker}
            )
    return turns


def _apply_enrollment_names(linker, state: dict, segments: list[dict]) -> None:
    """Attach enrollment names to linked identities, retrying noisy centroids."""
    if linker is None:
        return
    name_cache = state.setdefault("_name_cache", {})
    name_log = state.setdefault("_name_log", {})
    for segment in segments:
        identity = segment.get("speaker")
        if identity is None:
            continue
        cached = name_cache.get(identity)
        # Retry while unnamed: the identity centroid is noisy at the first
        # snapshots and improves later.
        if cached is None or cached[0] is None:
            centroid = linker.bank.get(identity)
            weight = linker.bank_weights.get(identity, 0.0)
            if centroid is not None and weight >= ENROLL_MIN_SPEECH_S:
                cohort = [
                    vector
                    for other, vector in linker.bank.items()
                    if other != identity
                ]
                matched = ENROLLMENTS.match(
                    centroid,
                    ENROLL_THRESHOLD,
                    ENROLL_MARGIN,
                    asnorm=ENROLL_ASNORM,
                    cohort=cohort,
                    asnorm_threshold=ENROLL_ASNORM_THRESHOLD,
                )
                if matched[0] is not None or cached is None:
                    cached = matched
                name_cache[identity] = cached
                if cached[0] is not None and name_log.get(identity) != cached[0]:
                    name_log[identity] = cached[0]
                    print(
                        f"[enroll] identity={identity} "
                        f"name={cached[0]} score={cached[1]:.3f}",
                        flush=True,
                    )
        segment["speaker_name"] = cached[0] if cached else None
        if cached and cached[0] is not None:
            segment["speaker_name_score"] = round(float(cached[1]), 3)


async def _rematch_enrollment_names(
    diar: list[dict],
    audio_path: str,
    embed_client,
) -> int:
    """Restore enrollment names on final diarization identities.

    MSDD/HTTP/pyannote produce new identity ids without speaker_name, so the
    live names are lost. Embed a few of the longest turns per final identity,
    match the centroid against the enrollment store, and attach the name before
    word merge.
    """
    if embed_client is None or not diar or not ENROLLMENTS.speakers:
        return 0
    try:
        audio = load_wav_16k(audio_path)
    except Exception as error:  # noqa: BLE001 - naming is optional
        print(f"[enroll] cannot load final audio: {error}", flush=True)
        return 0
    by_speaker: dict[object, list[dict]] = {}
    for segment in diar:
        speaker = segment.get("speaker")
        if speaker is None:
            continue
        segment.pop("speaker_name", None)
        by_speaker.setdefault(speaker, []).append(segment)
    centroids: dict[object, np.ndarray] = {}
    speech_s: dict[object, float] = {}
    for speaker, segments in by_speaker.items():
        segments.sort(
            key=lambda item: float(item.get("end", 0.0))
            - float(item.get("start", 0.0)),
            reverse=True,
        )
        speech_s[speaker] = sum(
            max(0.0, float(item.get("end", 0.0)) - float(item.get("start", 0.0)))
            for item in segments
        )
        vectors = []
        for segment in segments[:3]:
            start = max(0.0, float(segment.get("start", 0.0)))
            end = min(len(audio) / 16000.0, float(segment.get("end", 0.0)))
            if end - start < 0.3:
                continue
            end = min(end, start + 10.0)
            samples = audio[int(start * 16000) : int(end * 16000)]
            if samples.size < int(0.2 * 16000):
                continue
            vector = unit(await embed_client.embed(samples))
            if vector is not None:
                vectors.append(vector)
        if not vectors:
            continue
        centroid = unit(np.mean(np.stack(vectors), axis=0))
        if centroid is not None:
            centroids[speaker] = centroid

    matched_count = 0
    for speaker, centroid in centroids.items():
        if speech_s.get(speaker, 0.0) < ENROLL_MIN_SPEECH_S:
            continue
        cohort = [
            vector for other, vector in centroids.items() if other != speaker
        ]
        name, score = ENROLLMENTS.match(
            centroid,
            ENROLL_THRESHOLD,
            ENROLL_MARGIN,
            asnorm=ENROLL_ASNORM,
            cohort=cohort,
            asnorm_threshold=ENROLL_ASNORM_THRESHOLD,
        )
        if name is None:
            continue
        matched_count += 1
        for segment in by_speaker[speaker]:
            segment["speaker_name"] = name
            segment["speaker_name_score"] = round(float(score), 3)
        print(
            f"[enroll] final identity={speaker} name={name} score={score:.3f}",
            flush=True,
        )
    return matched_count


def _merge_live_turns(state: dict, turns: list[dict]) -> list[dict]:
    """Append/replace HTTP speaker turns in the session diarization state."""
    if not turns:
        return []
    diar = state.setdefault("diar", [])
    seen = {
        (
            round(float(segment.get("start", 0.0)), 2),
            round(float(segment.get("end", 0.0)), 2),
            segment.get("speaker"),
        )
        for segment in diar
    }
    added = []
    for turn in turns:
        live_id = turn.get("live_id")
        if live_id:
            # A revised completion for the same ASR utterance replaces its
            # previous provisional turns.
            stale = [
                segment
                for segment in diar
                if segment.get("live_id") == live_id
            ]
            if stale:
                diar[:] = [
                    segment
                    for segment in diar
                    if segment.get("live_id") != live_id
                ]
                for segment in stale:
                    seen.discard(
                        (
                            round(float(segment.get("start", 0.0)), 2),
                            round(float(segment.get("end", 0.0)), 2),
                            segment.get("speaker"),
                        )
                    )
        key = (
            round(float(turn["start"]), 2),
            round(float(turn["end"]), 2),
            turn.get("speaker"),
        )
        if key in seen:
            continue
        diar.append(dict(turn))
        seen.add(key)
        added.append(turn)
    if added:
        diar.sort(key=lambda segment: (float(segment["start"]), float(segment["end"])))
    return added


def _http_diarize_wav(wav_path: str, mode: str, timeout: float) -> list[dict]:
    """Run final diarization through `nemo-speech serve` HTTP API."""
    if not DIARIZATION_URL:
        raise RuntimeError("DIARIZATION_URL chưa cấu hình")
    boundary = f"----meetily{time.time_ns()}"
    with open(wav_path, "rb") as handle:
        audio = handle.read()
    body = bytearray()
    body.extend(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="mode"\r\n\r\n'
            f"{mode}\r\n"
        ).encode("utf-8")
    )
    body.extend(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{Path(wav_path).name}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
    )
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
    }
    if DIARIZATION_API_KEY:
        headers["Authorization"] = f"Bearer {DIARIZATION_API_KEY}"
    request = urllib.request.Request(
        DIARIZATION_URL.rstrip("/") + "/v1/audio/diarizations",
        data=bytes(body),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP diarization {error.code}: {detail}") from error
    except Exception as error:  # noqa: BLE001 - surface to refine status
        raise RuntimeError(f"HTTP diarization failed: {error}") from error

    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise RuntimeError("HTTP diarization returned no segments")
    output = []
    for segment in segments:
        try:
            start = float(segment["start"])
            end = float(segment["end"])
            speaker = int(segment["speaker"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            output.append(
                {"start": round(start, 3), "end": round(end, 3), "speaker": speaker}
            )
    if not output:
        raise RuntimeError("HTTP diarization returned empty segments")
    return output


async def relay_streaming_asr(
    client_ws,
    queue,
    language,
    prompt,
    session_state=None,
    dirty=None,
    speaker_tags=False,
    linker=None,
    audio=None,
):
    """Mirror session audio to a nemo-speech realtime endpoint for draft text."""
    try:
        remote = await websockets.connect(ASR_STREAM_URL, max_size=16 * 1024 * 1024)
    except Exception as error:  # noqa: BLE001
        await send(
            client_ws,
            {
                "type": "status",
                "stage": "warning",
                "component": "stream_asr",
                "message": f"streaming ASR unavailable: {error}",
            },
        )
        return

    session = {"endpointing_ms": 600}
    if language and language != "auto":
        session["language"] = language
    if prompt:
        session["prompt"] = prompt
    if speaker_tags:
        session["word_timestamps"] = True
        session["speaker_diarization"] = True
    await send(remote, {"type": "session.update", "session": session})
    if speaker_tags:
        await send(
            client_ws,
            {"type": "status", "stage": "ready", "component": "diar"},
        )

    started = time.time()
    state = {
        "text": "",
        "start": 0.0,
        "id": 0,
        "sent_at_s": 0.0,
        "audio_s": 0.0,
        "completed": 0,
        "speech_s": 0.0,
        "silence_s": 0.0,
        "last_commit_s": 0.0,
        "utt_start_s": 0.0,
        "pending_offsets": [],
    }

    async def reader():
        async for raw in remote:
            try:
                event = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            kind = str(event.get("type", ""))
            if kind.endswith("delta"):
                delta = event.get("delta") or ""
                if not delta:
                    continue
                if not state["text"]:
                    state["start"] = max(0.0, time.time() - started)
                state["text"] += delta
                now = time.time()
                # Throttle by audio time, not wall time: uploads stream faster
                # than realtime and would otherwise produce a single burst.
                first_draft = state["sent_at_s"] <= 0.0 and len(state["text"]) >= 20
                if (
                    state["audio_s"] - state["sent_at_s"] >= ASR_DRAFT_INTERVAL_S
                    or first_draft
                ):
                    state["sent_at_s"] = state["audio_s"]
                    print(f"[stream_asr] draft id={state['id']} audio={state['audio_s']:.1f}s "
                          f"chars={len(state['text'])}", flush=True)
                    await send(
                        client_ws,
                        {
                            "type": "draft",
                            "id": state["id"],
                            "source": "nemotron",
                            "start": round(state["start"], 2),
                            "end": round(now - started, 2),
                            "text": state["text"].strip(),
                            "final": False,
                        },
                    )
                    # Keep the main transcript in sync while the utterance is
                    # still open: upsert one provisional entry per stream id.
                    if session_state is not None and state["text"].strip():
                        provisional_id = f"draft-{state['id']}"
                        provisional = {
                            "id": provisional_id,
                            "start": round(max(0.0, state["start"]), 2),
                            "end": round(max(state["start"] + 0.1, state["audio_s"]), 2),
                            "text": state["text"].strip(),
                            "words": [],
                            "low_confidence": False,
                            "streaming": True,
                        }
                        entries = session_state.setdefault("asr", [])
                        for index, existing in enumerate(entries):
                            if existing.get("id") == provisional_id:
                                entries[index] = provisional
                                break
                        else:
                            entries.append(provisional)
                        if dirty is not None:
                            dirty.set()
            elif kind.endswith("completed"):
                text = _strip_unknown((event.get("transcript") or state["text"]).strip())
                offset = (
                    state["pending_offsets"].pop(0)
                    if state["pending_offsets"]
                    else state["utt_start_s"]
                )
                if event.get("words"):
                    event["words"] = [
                        {
                            **word,
                            "start": float(word.get("start", 0.0)) + offset,
                            "end": float(word.get("end", 0.0)) + offset,
                        }
                        for word in event["words"]
                    ]
                state["text"] = ""
                print(f"[stream_asr] completed id={state['id']} audio={state['audio_s']:.1f}s "
                      f"chars={len(text)}", flush=True)
                state["completed"] += 1
                # Live transcript: the local whisper helper used to fill
                # session_state["asr"]; with the remote stream, append each
                # completed utterance so snapshots (and therefore the main
                # transcript pane) show text while recording. The offline
                # refine replaces these entries after stop.
                if session_state is not None and text:
                    entries = session_state.setdefault("asr", [])
                    entries[:] = [
                        entry for entry in entries
                        if entry.get("id") != f"draft-{state['id']}"
                    ]
                    words = event.get("words") or []
                    starts = [float(w.get("start", 0.0)) for w in words if w.get("start") is not None]
                    ends = [float(w.get("end", 0.0)) for w in words if w.get("end") is not None]
                    entry_start = min(starts) if starts else float(state.get("start", 0.0))
                    entry_end = max(ends) if ends else float(state["audio_s"])
                    session_state.setdefault("asr", []).append(
                        {
                            "id": f"live-{state['completed']}",
                            "start": round(entry_start, 2),
                            "end": round(max(entry_end, entry_start + 0.05), 2),
                            "text": text,
                            "words": words,
                            "low_confidence": False,
                            "streaming": True,
                        }
                    )
                    if dirty is not None:
                        dirty.set()
                if speaker_tags and session_state is not None:
                    raw_turns = _speaker_turns_from_words(event.get("words") or [])
                    turns = raw_turns
                    if linker is not None and audio is not None and turns:
                        try:
                            linked = await linker.label(turns, audio, final=False)
                            # If the linker cannot embed a turn, keep the raw
                            # local tag rather than dropping the speaker.
                            for index, turn in enumerate(linked):
                                if (
                                    turn.get("speaker") is None
                                    and index < len(raw_turns)
                                ):
                                    turn["speaker"] = raw_turns[index].get("speaker")
                            turns = linked
                        except Exception as error:  # noqa: BLE001 - keep raw tags
                            print(f"[linker] HTTP relabel failed: {error}", flush=True)
                    _apply_enrollment_names(linker, session_state, turns)
                    for turn in turns:
                        # Revision key is per turn interval, not per completion:
                        # several turns can belong to one ASR completion.
                        turn["live_id"] = (
                            f"http-{round(float(turn['start']), 2)}-"
                            f"{round(float(turn['end']), 2)}"
                        )
                    added = _merge_live_turns(session_state, turns)
                    if added and dirty is not None:
                        dirty.set()
                    if added:
                        await send(
                            client_ws,
                            {
                                "type": "diar-live",
                                "source": "nemotron",
                                "segments": added,
                                "final": True,
                            },
                        )
                        print(
                            f"[stream_asr] speaker turns={len(added)} "
                            f"speakers={sorted({turn['speaker'] for turn in added})}",
                            flush=True,
                        )
                if text:
                    await send(
                        client_ws,
                        {
                            "type": "draft",
                            "id": state["id"],
                            "source": "nemotron",
                            "start": round(state["start"], 2),
                            "end": round(max(0.0, time.time() - started), 2),
                            "text": text,
                            "final": True,
                        },
                    )
                state["id"] += 1
                state["sent_at_s"] = state["audio_s"]
                state["start"] = max(0.0, time.time() - started)
            elif kind == "error":
                print(
                    f"[stream_asr] {event.get('code')}: {event.get('message')}",
                    flush=True,
                )

    reader_task = asyncio.create_task(reader())
    completed_before = state["completed"]
    try:
        while True:
            frames = await queue.get()
            if frames is None:
                break
            duration = float(frames.size) / 16000.0
            state["audio_s"] += duration
            rms = float(np.sqrt(np.mean(np.square(frames, dtype=np.float64)))) if frames.size else 0.0
            if rms >= ASR_ENDPOINT_RMS:
                state["speech_s"] += duration
                state["silence_s"] = 0.0
            else:
                state["silence_s"] += duration
            if (
                state["speech_s"] >= ASR_ENDPOINT_MIN_SPEECH_S
                and state["silence_s"] >= ASR_ENDPOINT_SILENCE_S
                and state["audio_s"] - state["last_commit_s"] >= ASR_ENDPOINT_MIN_GAP_S
            ):
                try:
                    await send(remote, {"type": "input_audio_buffer.commit"})
                    print(f"[stream_asr] endpoint commit audio={state['audio_s']:.1f}s "
                          f"speech={state['speech_s']:.1f}s", flush=True)
                except ConnectionClosed:
                    break
                state["pending_offsets"].append(state["utt_start_s"])
                state["utt_start_s"] = state["audio_s"]
                state["last_commit_s"] = state["audio_s"]
                state["speech_s"] = 0.0
                state["silence_s"] = 0.0
            pcm16 = (np.clip(frames, -1.0, 1.0) * 32767).astype("<i2").tobytes()
            try:
                await remote.send(pcm16)
            except ConnectionClosed:
                break
        try:
            await send(remote, {"type": "input_audio_buffer.commit"})
        except ConnectionClosed:
            pass
    finally:
        if speaker_tags:
            # Let the server flush the final utterance and deliver its words
            # (with speaker tags) before closing the socket.
            deadline = asyncio.get_event_loop().time() + 5.0
            while (
                asyncio.get_event_loop().time() < deadline
                and state["completed"] <= completed_before
            ):
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.3)
        reader_task.cancel()
        await asyncio.gather(reader_task, return_exceptions=True)
        try:
            await remote.close()
        except Exception:  # noqa: BLE001
            pass


async def handler(ws, path=None):
    path = path or getattr(ws, "path", "/ws")
    if path.startswith("/enroll"):
        await enroll_handler(ws)
        return
    if path.startswith("/diarize"):
        await diarize_handler(ws)
        return

    state = {"diar": [], "asr": [], "refined": []}
    audio = AudioRing(max_seconds=180.0)
    dirty = asyncio.Event()
    stopped = asyncio.Event()
    ready = set()
    procs = []
    tasks = []
    read_tasks = []
    embed_client = None
    linker = None
    recorder = None
    recording_path = None
    language = "vi"
    # Initialised before the try block so the shutdown path can always call
    # refine_session, even if the client disconnects before sending config.
    session_context = ""
    session_prompt = ""
    expected_speakers = None
    stop_requested = False
    stream_queue = None
    stream_task = None

    try:
        first = await asyncio.wait_for(ws.recv(), timeout=30)
        config = json.loads(first) if isinstance(first, str) else {}
        language = str(config.get("language") or "auto").strip() or "auto"
        session_context = str(config.get("context") or "").strip()
        session_prompt = build_session_prompt(session_context)
        expected_speakers = None
        try:
            raw_speakers = config.get("expected_speakers")
            if raw_speakers not in (None, "", "auto"):
                expected_speakers = max(1, int(raw_speakers))
        except (TypeError, ValueError):
            expected_speakers = None

        await send(ws, {"type": "status", "stage": "starting"})

        use_http_live = bool(
            LIVE_DIAR_MODE == "http" and ASR_STREAM_URL and LIVE_DIAR_HTTP_READY
        )
        if ASR_STREAM_URL:
            stream_queue = asyncio.Queue(maxsize=200)

        if RECORD_AUDIO:
            try:
                RECORD_DIR.mkdir(parents=True, exist_ok=True)
                recording_path = RECORD_DIR / (
                    f"session-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
                    f"-{os.urandom(2).hex()}.wav"
                )
                recorder = WavRecorder(recording_path)
                print(f"[session] recording {recording_path}", flush=True)
            except Exception as error:  # noqa: BLE001
                recorder = None
                await send(
                    ws,
                    {
                        "type": "status",
                        "stage": "warning",
                        "component": "recording",
                        "message": f"audio recording disabled: {error}",
                    },
                )

        procs = []
        diar = None
        whisper = None

        if use_http_live:
            print(
                "[session] live diarization via nemo-speech WebSocket speaker tags",
                flush=True,
            )
        elif Path(DIAR_BIN).exists():
            diar_env = dict(os.environ)
            if DIAR_LD_LIBRARY_PATH:
                # Only the NeMo helper needs the bundled runtime libraries. The
                # prefix also ships an older libstdc++, so it must never leak
                # into whisper-helper's environment.
                diar_env["LD_LIBRARY_PATH"] = DIAR_LD_LIBRARY_PATH
            diar = await asyncio.create_subprocess_exec(
                DIAR_BIN,
                "--model",
                DIAR_MODEL,
                "--gpu",
                GPU,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=diar_env,
            )
            procs.append(diar)
        elif not ASR_STREAM_URL:
            await send(ws, {"type": "error", "component": "diar", "message": f"missing {DIAR_BIN}"})

        if Path(WHISPER_BIN).exists():
            whisper_env = dict(os.environ)
            if session_prompt and not whisper_env.get("FW_PROMPT"):
                whisper_env["FW_PROMPT"] = session_prompt
            if ASR_STREAM_URL:
                # Streaming drafts come from nemo-speech; keep whisper for finals.
                whisper_env["FW_PARTIAL"] = "0"
            whisper = await asyncio.create_subprocess_exec(
                WHISPER_BIN,
                "--model",
                WHISPER_MODEL,
                "--language",
                language,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=whisper_env,
            )
            procs.append(whisper)
        elif not ASR_STREAM_URL and not OFFLINE_ASR_URL:
            # Only a real problem when no other ASR path exists: microservice
            # mode streams drafts from nemo-speech and refines through the ASR
            # service, so the local helper is not needed.
            await send(
                ws,
                {
                    "type": "status",
                    "stage": "warning",
                    "component": "whisper",
                    "message": f"whisper helper missing ({WHISPER_BIN}); transcript disabled",
                },
            )

        # Remote services replace the local helpers' ready handshake; the UI
        # waits for two components before it starts sending audio.
        if use_http_live:
            await send(ws, {"type": "status", "stage": "ready", "component": "diar"})
        if ASR_STREAM_URL or OFFLINE_ASR_URL:
            await send(ws, {"type": "status", "stage": "ready", "component": "whisper"})

        if not procs and not use_http_live:
            raise RuntimeError("no helpers available; build them with tools/diar-web/run.sh")

        if PYANNOTE_LIVE and Path(SPEAKER_PYTHON).is_file() and Path(PYANNOTE_LIVE_SCRIPT).is_file():
            tasks.append(
                asyncio.create_task(
                    pyannote_live_loop(state, audio, dirty, stopped)
                )
            )

        if SPEAKER_LINKER:
            embed_client = make_embedding_client()
            if await embed_client.start():
                linker = SpeakerLinker(embed_client.embed, trust_raw_slots=(LIVE_DIAR_MODE != "http"))
            else:
                embed_client = None
                await send(
                    ws,
                    {
                        "type": "status",
                        "stage": "warning",
                        "component": "linker",
                        "message": "speaker linker unavailable; using raw diarization slots",
                    },
                )
                print("[session] speaker linker unavailable", flush=True)

        # Start the HTTP ASR relay after the linker exists so live speaker
        # tags can reuse the same linker + enrollment path as helper mode.
        if stream_queue is not None:
            stream_task = asyncio.create_task(
                relay_streaming_asr(
                    ws,
                    stream_queue,
                    language,
                    session_prompt,
                    session_state=state,
                    dirty=dirty,
                    speaker_tags=use_http_live,
                    linker=linker,
                    audio=audio,
                )
            )
            tasks.append(stream_task)

        if diar is not None:
            reader = asyncio.create_task(
                read_helper(diar, "diar", state, dirty.set, ws, ready, linker, audio)
            )
            tasks.append(reader)
            read_tasks.append(reader)
            tasks.append(asyncio.create_task(drain_stderr(diar, "diar")))
        if whisper is not None:
            reader = asyncio.create_task(
                read_helper(whisper, "whisper", state, dirty.set, ws, ready)
            )
            tasks.append(reader)
            read_tasks.append(reader)
            tasks.append(asyncio.create_task(drain_stderr(whisper, "whisper")))

        tasks.append(asyncio.create_task(snapshot_loop(ws, state, dirty, stopped)))

        # Feed each helper from its own queue so a slow transcription cannot
        # starve the diarization stream (and vice versa).
        write_queues = {}
        for proc, name in ((diar, "diar"), (whisper, "whisper")):
            if proc is not None:
                queue = asyncio.Queue(maxsize=300)
                write_queues[proc] = queue
                tasks.append(asyncio.create_task(pump_audio(proc, queue)))
                print(f"[session] audio pump started for {name}", flush=True)

        print(
            f"[session] start diar={diar is not None} "
            f"diar_mode={'http' if use_http_live else 'helper'} "
            f"whisper={whisper is not None} linker={linker is not None} "
            f"language={language}",
            flush=True,
        )

        audio_bytes = 0
        audio_chunks = 0
        audio_sq = 0.0
        audio_samples = 0
        non_finite_total = 0
        async for message in ws:
            if isinstance(message, (bytes, bytearray, memoryview)):
                if not message:
                    continue
                data = bytes(message)
                audio_chunks += 1
                audio_bytes += len(data)

                # A buggy resampler can emit NaN/inf; sanitize before both the
                # RMS diagnostics and the helpers, otherwise NaN poisons the
                # models and they produce no segments.
                frames = np.frombuffer(data, dtype="<f4").copy()
                if frames.size:
                    bad = int(frames.size - np.count_nonzero(np.isfinite(frames)))
                    if bad:
                        non_finite_total += bad
                        if non_finite_total == bad:
                            print(f"[session] replaced {bad} non-finite samples", flush=True)
                        frames = np.nan_to_num(
                            frames, nan=0.0, posinf=0.0, neginf=0.0
                        ).astype("<f4")
                        data = frames.tobytes()

                audio_sq += float(np.square(frames, dtype=np.float64).sum())
                audio_samples += int(frames.size)
                if audio_chunks == 1:
                    rms = float(np.sqrt(np.mean(np.square(frames, dtype=np.float64)))) if frames.size else 0.0
                    print(f"[session] first audio chunk {len(data)} bytes rms={rms:.5f}", flush=True)
                elif audio_chunks % 50 == 0:
                    rms = (audio_sq / audio_samples) ** 0.5 if audio_samples else 0.0
                    print(
                        f"[session] audio {audio_bytes / 1024:.0f} KB in {audio_chunks} chunks "
                        f"rms={rms:.5f} nonfinite={non_finite_total}",
                        flush=True,
                    )
                audio.append(frames)
                if recorder is not None:
                    try:
                        recorder.append(frames)
                    except Exception as error:  # noqa: BLE001
                        print(f"[session] recorder failed: {error}", flush=True)
                        recorder = None
                for proc, queue in write_queues.items():
                    try:
                        queue.put_nowait(data)
                    except asyncio.QueueFull:
                        print(f"[session] audio queue full for {proc.pid}; dropping chunk", flush=True)
                if stream_queue is not None:
                    try:
                        stream_queue.put_nowait(frames)
                    except asyncio.QueueFull:
                        pass
            else:
                try:
                    control = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if control.get("type") == "summarize":
                    await send(ws, {"type": "status", "stage": "summarizing"})
                    try:
                        summary = await summarize_transcript(
                            state["refined"] or state["asr"]
                        )
                        await send(
                            ws,
                            {
                                "type": "summary",
                                "content": summary,
                                "provider": SUMMARY_PROVIDER,
                                "model": OPENCODE_MODEL if SUMMARY_PROVIDER != "ollama" else OLLAMA_MODEL,
                            },
                        )
                    except Exception as error:  # noqa: BLE001
                        await send(
                            ws,
                            {"type": "error", "component": "summary", "message": str(error)},
                        )
                    continue

                if control.get("type") == "stop":
                    stop_requested = True
                    break
    except (ConnectionClosed, asyncio.TimeoutError):
        pass
    except Exception as error:  # noqa: BLE001 - report any session failure
        await send(ws, {"type": "error", "message": str(error)})
    finally:
        # Ask the helpers to flush their final utterance before cancelling the
        # reader tasks; otherwise the last transcript segment is lost on Stop.
        for proc in procs:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
        # Finish the HTTP ASR stream first: its .completed event carries the
        # final speaker tags, which the offline merge/refine below must see.
        if stream_queue is not None and stream_task is not None:
            try:
                stream_queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
            try:
                await asyncio.wait_for(stream_task, timeout=8)
            except Exception:  # noqa: BLE001 - draft relay is best effort
                pass
        if read_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*read_tasks, return_exceptions=True), timeout=8
                )
            except asyncio.TimeoutError:
                pass
        if recorder is not None:
            recorder.close()
        if state["asr"] or state["diar"]:
            await send(ws, merge_speakers(state))

        stopped.set()
        if (
            stop_requested
            and recorder is not None
            and recording_path is not None
            and recorder.samples >= 16000
        ):
            try:
                await refine_session(
                    ws,
                    state,
                    recording_path,
                    language,
                    session_prompt,
                    expected_speakers,
                    session_context=session_context,
                    embed_client=embed_client,
                )
            except Exception as error:  # noqa: BLE001 - refinement is optional
                print(f"[offline] refinement failed: {error}", flush=True)
                await send(
                    ws,
                    {
                        "type": "status",
                        "stage": "warning",
                        "component": "offline",
                        "message": str(error),
                    },
                )

        if embed_client is not None:
            await embed_client.close()
        for proc in procs:
            await terminate_helper(proc)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await ws.close()
        except Exception:
            pass


async def main():
    ssl_context = None
    if TLS_CERT and TLS_KEY:
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(TLS_CERT, TLS_KEY)

    # Microservice mode does not need the local binaries/models, so only warn
    # about files the configured path actually uses.
    required = []
    if not OFFLINE_ASR_URL and not ASR_STREAM_URL:
        required += [WHISPER_BIN, WHISPER_MODEL]
    if not (LIVE_DIAR_MODE == "http" and DIARIZATION_URL):
        required += [DIAR_BIN, DIAR_MODEL]
    missing = [path for path in required if not Path(path).exists()]
    if missing:
        print("missing required files:")
        for path in missing:
            print(f"  {path}")
        print("build helpers with tools/diar-web/run.sh, or set DIAR_BIN/WHISPER_BIN/DIAR_MODEL/WHISPER_MODEL")

    async with websockets.serve(
        handler,
        HOST,
        PORT,
        ssl=ssl_context,
        process_request=process_request,
        max_size=64 * 1024 * 1024,
        ping_interval=20,
        ping_timeout=20,
    ):
        scheme = "https" if ssl_context else "http"
        print(f"listening on {scheme}://{HOST}:{PORT}")
        if TOKEN:
            print(f"open {scheme}://{HOST}:{PORT}/?token={TOKEN}")
        else:
            print(f"open {scheme}://{HOST}:{PORT}/")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
