#!/usr/bin/env python3
"""Speaker-embedding microservice (HTTP).

Wraps the same WeSpeaker/pyannote backends as tools/diar-web/embed_helper.py
so the meeting service can call it over the network instead of spawning a
stdio sidecar.

Endpoints:
  GET  /health   -> {"status": "ok", "model": ..., "backend": ...}
  POST /embed    body: raw little-endian float32 mono samples,
                 header X-Sample-Rate: 16000 (default)
                 -> {"embedding": [...], "dim": N}

The service is read-only and stateless; it never stores audio.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

# embed_helper.py lives with the web service code in the image.
sys.path.insert(0, str(Path(os.environ.get("DIAR_WEB_DIR", "/app/tools/diar-web"))))

from conf import apply_conf  # noqa: E402

CONF_APPLIED = apply_conf("embed")

from embed_helper import build_backend  # noqa: E402

BACKEND = None
BACKEND_NAME = ""
MODEL = ""
LOCK = threading.Lock()
MAX_BODY = 32 * 1024 * 1024  # 32 MB of float32 ~ 8 minutes of 16 kHz audio


class Handler(BaseHTTPRequestHandler):
    server_version = "meetily-embed/1.0"

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler naming
        if self.path.split("?", 1)[0] == "/health":
            self._json(200, {"status": "ok", "model": MODEL, "backend": BACKEND_NAME})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler naming
        if self.path.split("?", 1)[0] != "/embed":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "invalid content length"})
            return
        try:
            sample_rate = int(self.headers.get("X-Sample-Rate", "16000"))
        except ValueError:
            sample_rate = 16000
        raw = self.rfile.read(length)
        if len(raw) % 4:
            self._json(400, {"error": "body must be float32 samples"})
            return
        audio = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        if audio.size < int(0.20 * sample_rate):
            self._json(400, {"error": "audio too short"})
            return
        try:
            with LOCK:
                vector = BACKEND.embed(audio, sample_rate)
        except Exception as error:  # noqa: BLE001 - report, keep serving
            self._json(500, {"error": str(error)})
            return
        values = np.asarray(vector, dtype=np.float32).reshape(-1)
        self._json(200, {"embedding": values.tolist(), "dim": int(values.size)})

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("[embed-svc] " + fmt % args + "\n")


def main() -> int:
    global BACKEND, BACKEND_NAME, MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get(
        "EMBEDDING_MODEL", "pyannote/wespeaker-voxceleb-resnet34-LM"))
    parser.add_argument("--backend", choices=("auto", "pyannote", "onnx", "onnx-waveform"),
                        default=os.environ.get("EMBEDDING_BACKEND", "auto"))
    parser.add_argument("--device", default=os.environ.get("EMBEDDING_DEVICE", "cpu"))
    parser.add_argument("--host", default=os.environ.get("EMBEDDING_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("EMBEDDING_PORT", "8080")))
    args = parser.parse_args()

    print(f"[embed-svc] loading {args.model} ({args.backend}, {args.device})", flush=True)
    BACKEND, BACKEND_NAME = build_backend(args)
    MODEL = args.model
    print(f"[embed-svc] ready backend={BACKEND_NAME}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
