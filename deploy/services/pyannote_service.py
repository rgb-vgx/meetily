#!/usr/bin/env python3
"""pyannote diarization microservice (HTTP).

POST /diarize
  body: raw little-endian float32 mono samples at X-Sample-Rate (default 16000)
  headers: X-Num-Speakers (optional), X-Offset (seconds, optional)
  -> {"segments": [{"start", "end", "speaker"}], "speakers": N}

GET /health -> {"status": "ok", "model": ...}

Times are absolute: X-Offset is added to every segment, so a live window can
reuse the same session timeline as the streaming pipeline.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MODEL = os.environ.get("PYANNOTE_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
DEVICE = os.environ.get("PYANNOTE_DEVICE", "cuda")
LOCK = threading.Lock()
PIPELINE = None
MAX_BODY = 512 * 1024 * 1024  # 512 MB float32 ~ 2 hours at 16 kHz


def load_pipeline():
    global PIPELINE
    from pyannote.audio import Pipeline

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
    pipeline = Pipeline.from_pretrained(MODEL, token=token)
    import torch

    if DEVICE and DEVICE != "cpu":
        if not torch.cuda.is_available():
            print("[pyannote-svc] cuda unavailable, falling back to cpu", file=sys.stderr)
        else:
            pipeline.to(torch.device(DEVICE))
    PIPELINE = pipeline


def diarize(samples: np.ndarray, sample_rate: int, offset: float, num_speakers):
    if PIPELINE is None:
        raise RuntimeError("pipeline not loaded")
    import torch

    clipped = np.clip(np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    # Pass the waveform directly: decoding a WAV path needs libtorchcodec and
    # an FFmpeg build, which this image does not ship.
    waveform = torch.from_numpy(clipped.astype(np.float32)).unsqueeze(0)
    with LOCK:
        result = PIPELINE(
            {"waveform": waveform, "sample_rate": sample_rate},
            num_speakers=num_speakers,
        )
        annotation = getattr(result, "speaker_diarization", None)
        if annotation is None:
            annotation = getattr(result, "exclusive_speaker_diarization", None)
        if annotation is None:
            annotation = result
        labels: dict[str, int] = {}
        segments = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            start = float(turn.start) + offset
            end = float(turn.end) + offset
            if end <= start:
                continue
            labels.setdefault(str(speaker), len(labels) + 1)
            segments.append(
                {"start": round(start, 3), "end": round(end, 3), "speaker": labels[str(speaker)]}
            )
    segments.sort(key=lambda item: (item["start"], item["end"]))
    return segments, len(labels)


class Handler(BaseHTTPRequestHandler):
    server_version = "meetily-pyannote/1.0"

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler naming
        if self.path.split("?", 1)[0] == "/health":
            self._json(200, {"status": "ok", "model": MODEL, "device": DEVICE})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler naming
        if self.path.split("?", 1)[0] != "/diarize":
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
        try:
            offset = float(self.headers.get("X-Offset", "0"))
        except ValueError:
            offset = 0.0
        num_speakers = None
        raw_speakers = self.headers.get("X-Num-Speakers")
        if raw_speakers:
            try:
                num_speakers = max(1, int(raw_speakers))
            except ValueError:
                num_speakers = None
        raw = self.rfile.read(length)
        if len(raw) % 4:
            self._json(400, {"error": "body must be float32 samples"})
            return
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        if samples.size < int(0.5 * sample_rate):
            self._json(400, {"error": "audio too short"})
            return
        try:
            segments, speakers = diarize(samples, sample_rate, offset, num_speakers)
        except Exception as error:  # noqa: BLE001 - report, keep serving
            self._json(500, {"error": str(error)[:400]})
            return
        self._json(200, {"segments": segments, "speakers": speakers})

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("[pyannote-svc] " + fmt % args + "\n")


def main() -> int:
    parser_port = int(os.environ.get("PYANNOTE_PORT", "8080"))
    host = os.environ.get("PYANNOTE_HOST", "0.0.0.0")
    print(f"[pyannote-svc] loading {MODEL} ({DEVICE})", flush=True)
    load_pipeline()
    print("[pyannote-svc] ready", flush=True)
    server = ThreadingHTTPServer((host, parser_port), Handler)
    server.daemon_threads = True
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
