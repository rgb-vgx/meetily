#!/usr/bin/env python3
"""Compare the diarization models exposed by the diar-web page.

Runs every clip through the real server WebSocket (Nemotron helper, pyannote
pipeline, DiariZen pipeline), stores RTTM hypotheses plus timings so the DER
tool can score them afterwards:

    python3 benchmark/scripts/compare_diarize_models.py
    /tmp/pyannote-venv/bin/python benchmark/scripts/eval_compare_der.py

The server must be running with the clips' demo directory available. Audio
never leaves the machine: the WS origin is the local server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import ssl
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets

ROOT = Path("/mnt/data/work/test/meetily")
CLIP_DIR = ROOT / "test/synthetic/diar-bench/clips"
OUT_DIR = ROOT / "benchmark/results/diarization/compare"
TOKEN_FILE = ROOT / "tools/diar-web/.token"
DEFAULT_ORIGIN = os.environ.get("DIAR_WEB_ORIGIN", "wss://100.64.96.30:8443")

CLIPS = (
    "vi_3spk_90",
    "vi_4spk_fast_70",
    "vi_4spk_noisy_90",
    "vi_5spk_overlap_100",
    "vi_94",
    "stress10",
    "ES2011a_300",
)
MODELS = ("nemotron", "pyannote", "diarizen")


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as handle:
        if handle.getnchannels() != 1 or handle.getframerate() != 16000:
            raise RuntimeError(f"{path} must be 16 kHz mono")
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def write_rttm(path: Path, clip: str, segments) -> None:
    lines = []
    for segment in segments:
        start = float(segment["start"])
        duration = float(segment["end"]) - start
        if duration <= 0:
            continue
        lines.append(
            f"SPEAKER {clip} 1 {start:.3f} {duration:.3f} <NA> <NA> {segment['speaker']} <NA> <NA>"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


async def run_clip(origin: str, token: str, model: str, clip: str, samples: np.ndarray) -> dict:
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
    url = f"{origin}/diarize?token={token}"
    started = time.time()
    ws = await asyncio.wait_for(
        websockets.connect(url, ssl=ssl_context, max_size=64 * 1024 * 1024), timeout=30
    )
    try:
        await ws.send(json.dumps({"type": "start", "model": model}))
        for offset in range(0, samples.size, 3200):
            await ws.send(samples[offset:offset + 3200].astype("<f4").tobytes())
        await ws.send(json.dumps({"type": "stop"}))
        while True:
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=1800))
            if message.get("type") == "diarization":
                return {
                    "model": model,
                    "clip": clip,
                    "duration_s": message.get("duration_s"),
                    "speakers": message.get("speakers"),
                    "segments": message.get("segments", []),
                    "wall_s": round(time.time() - started, 2),
                }
            if message.get("type") == "error":
                raise RuntimeError(str(message.get("message"))[:400])
    finally:
        await ws.close()


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", default=DEFAULT_ORIGIN)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--clips", default=",".join(CLIPS))
    parser.add_argument("--token-file", default=str(TOKEN_FILE))
    args = parser.parse_args()

    token = Path(args.token_file).read_text().strip()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    clips = [c.strip() for c in args.clips.split(",") if c.strip()]

    for model in models:
        (OUT_DIR / model).mkdir(parents=True, exist_ok=True)

    rows = []
    for clip in clips:
        samples = load_wav(CLIP_DIR / f"{clip}.wav")
        for model in models:
            try:
                result = await run_clip(args.origin, token, model, clip, samples)
            except Exception as error:  # noqa: BLE001
                print(f"{model:10} {clip:22} FAILED: {str(error)[:160]}", flush=True)
                rows.append({"model": model, "clip": clip, "error": str(error)[:400]})
                continue
            write_rttm(OUT_DIR / model / f"{clip}.rttm", clip, result["segments"])
            (OUT_DIR / model / f"{clip}.json").write_text(
                json.dumps({k: v for k, v in result.items() if k != "segments"},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            rows.append({k: v for k, v in result.items() if k != "segments"})
            print(
                f"{model:10} {clip:22} {result['speakers']:2} spk "
                f"{len(result['segments']):3} seg  {result['wall_s']:7.1f}s",
                flush=True,
            )

    (OUT_DIR / "timings.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
