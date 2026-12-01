#!/usr/bin/env python3
"""Offline ASR microservice (faster-whisper over HTTP).

The web service records a WAV and POSTs it here after stop; the response has
the same entry shape the JSONL offline_refine.py used to stream, so the word
merge and speaker attribution code is unchanged.

Endpoints:
  GET  /health          -> {"status": "ok", "model": ..., "device": ...}
  POST /v1/transcribe   body: 16 kHz mono WAV
                        query: language=vi
                        headers: X-Prompt-B64, X-Hotwords-B64 (base64 UTF-8)
                        -> {"entries": [...], "elapsed_s": 12.3}

Audio is processed in memory/temp files only; nothing is stored.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("DIAR_WEB_DIR", "/app/tools/diar-web"))))

from conf import apply_conf  # noqa: E402

CONF_APPLIED = apply_conf("asr")

from offline_refine import transcribe_file  # noqa: E402

MODEL = None
MODEL_ID = ""
DEVICE = ""
MAX_BODY = 512 * 1024 * 1024


def _decode_header(value: str) -> str:
    if not value:
        return ""
    try:
        return base64.b64decode(value).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - bad header means no prompt
        return ""


class Handler(BaseHTTPRequestHandler):
    server_version = "meetily-asr/1.0"

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler naming
        if self.path.split("?", 1)[0] == "/health":
            self._json(200, {"status": "ok", "model": MODEL_ID, "device": DEVICE})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler naming
        parsed = urlparse(self.path)
        if parsed.path != "/v1/transcribe":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "invalid content length"})
            return
        audio = self.rfile.read(length)
        query = parse_qs(parsed.query)
        language = (query.get("language") or ["vi"])[0]
        prompt = _decode_header(self.headers.get("X-Prompt-B64", ""))
        hotwords = _decode_header(self.headers.get("X-Hotwords-B64", ""))

        started = time.time()
        try:
            # Decode in-process: faster-whisper's file decoder depends on a
            # PyAV kwarg that newer PyAV releases removed, and the body is
            # already a WAV.
            with wave.open(io.BytesIO(audio), "rb") as handle:
                if handle.getnchannels() != 1 or handle.getframerate() != 16000:
                    self._json(400, {"error": "expected mono 16 kHz WAV"})
                    return
                frames = handle.readframes(handle.getnframes())
            samples = (
                np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            )
            entries = transcribe_file(
                MODEL, samples, language, prompt, hotwords
            )
        except Exception as error:  # noqa: BLE001 - report, keep serving
            self._json(500, {"error": str(error)})
            return
        self._json(
            200,
            {
                "entries": entries,
                "elapsed_s": round(time.time() - started, 2),
            },
        )

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("[asr-svc] " + fmt % args + "\n")


def main() -> int:
    global MODEL, MODEL_ID, DEVICE
    from faster_whisper import WhisperModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get(
        "OFFLINE_MODEL", "Systran/faster-whisper-large-v3"))
    parser.add_argument("--device", default=os.environ.get("OFFLINE_DEVICE", "cpu"))
    parser.add_argument("--compute", default=os.environ.get("OFFLINE_COMPUTE", "int8"))
    parser.add_argument("--host", default=os.environ.get("ASR_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ASR_PORT", "8080")))
    args = parser.parse_args()

    print(f"[asr-svc] loading {args.model} ({args.device}/{args.compute})", flush=True)
    MODEL = WhisperModel(args.model, device=args.device, compute_type=args.compute)
    MODEL_ID, DEVICE = args.model, args.device
    print("[asr-svc] ready", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
