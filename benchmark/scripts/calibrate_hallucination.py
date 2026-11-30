#!/usr/bin/env python3
"""Sweep ASR hallucination thresholds on non-speech clips.

Runs the faster-whisper helper on each clip with different
FW_NO_SPEECH_THRESHOLD / FW_LOGPROB_FLOOR / FW_COMPRESSION_MAX /
FW_WORD_CONF_FLOOR values and counts how many ASR events survive. A clip with
no speech should produce zero events at every setting; a setting that still
lets text through is a false-accept operating point.

Example:
  python3 benchmark/scripts/calibrate_hallucination.py \
      --clip /tmp/silence.wav --clip /tmp/noise.wav \
      --model Systran/faster-whisper-large-v3 \
      --out benchmark/results/asr/hallucination_calibration.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "tools/fw-helper/fw-whisper-helper"

DEFAULT_GRID = [
    # no_speech, logprob, compression, word_confidence
    (0.6, -1.0, 2.4, 0.45),  # current defaults
    (0.5, -0.8, 2.2, 0.50),
    (0.4, -0.6, 2.0, 0.55),
    (0.6, -1.0, 2.4, 0.00),  # word confidence disabled
]


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16-bit PCM")
        frames = handle.readframes(handle.getnframes())
        channels = handle.getnchannels()
        rate = handle.getframerate()
    if channels == 1 and rate == 16000:
        return frames
    raise SystemExit(f"{path}: expected mono 16 kHz, got {channels}ch {rate}Hz")


def run_helper(
    pcm: bytes,
    clip: Path,
    model: str,
    grid: tuple[float, ...],
    vad_gate: bool = True,
) -> dict:
    no_speech, logprob, compression, word_conf = grid
    env = dict(os.environ)
    env.update(
        {
            "FW_MODEL": model,
            "FW_PROMPT": "",
            "FW_HOTWORDS": "",
            "FW_VAD_GATE": "1" if vad_gate else "0",
            "FW_NO_SPEECH_THRESHOLD": str(no_speech),
            "FW_LOGPROB_FLOOR": str(logprob),
            "FW_COMPRESSION_MAX": str(compression),
            "FW_WORD_CONF_FLOOR": str(word_conf),
        }
    )
    proc = subprocess.run(
        [str(HELPER), "--language", "vi"],
        input=pcm,
        capture_output=True,
        env=env,
        timeout=1800,
    )
    events = []
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("type") == "asr":
            events.append(message)
    return {
        "clip": clip.name,
        "grid": {
            "no_speech": no_speech,
            "logprob": logprob,
            "compression": compression,
            "word_confidence": word_conf,
        },
        "events": len(events),
        # Length only; never store the hallucinated text itself.
        "chars": sum(len(event.get("text", "")) for event in events),
        "durations": [
            round(float(event.get("end", 0)) - float(event.get("start", 0)), 2)
            for event in events[:10]
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="append", required=True, type=Path)
    parser.add_argument("--model", default="Systran/faster-whisper-large-v3")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--no-vad-gate",
        action="store_true",
        help="disable FW_VAD_GATE so the Whisper thresholds are exercised",
    )
    parser.add_argument(
        "--grid",
        help="JSON list of [no_speech, logprob, compression, word_confidence]",
    )
    args = parser.parse_args()
    if not HELPER.is_file():
        raise SystemExit(f"missing helper binary: {HELPER}")

    grid = DEFAULT_GRID
    if args.grid:
        grid = [tuple(float(value) for value in row) for row in json.loads(args.grid)]

    results = []
    for clip in args.clip:
        pcm = read_pcm(clip)
        for row in grid:
            result = run_helper(
                pcm, clip, args.model, row, vad_gate=not args.no_vad_gate
            )
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"model": args.model, "results": results}, indent=2),
            encoding="utf-8",
        )
    false_accept = any(item["events"] for item in results)
    print(f"false_accept={'yes' if false_accept else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
