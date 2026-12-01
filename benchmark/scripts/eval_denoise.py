#!/usr/bin/env python3
"""A/B ffmpeg ``afftdn`` denoise before Whisper on a noisy reference clip.

P1.15/P1.16 of the pipeline research: speech enhancement can improve
perceptual metrics while raising Whisper WER, and the best strength depends on
the recognizer. This script sweeps ``nr`` (dB of noise reduction, the alpha
knob) and reports WER against a reference transcript so the operating point is
measured instead of assumed.

The service applies the same filter only in the offline refine path
(``OFFLINE_DENOISE=afftdn``), never on the live path.

Example:
  python3 benchmark/scripts/eval_denoise.py \
      --audio test/synthetic/diar-bench/clips/vi_4spk_noisy_90.wav \
      --ref test/synthetic/diar-bench/gt_noisy.txt \
      --model Systran/faster-whisper-large-v3 \
      --nr 0,6,12,18 \
      --out benchmark/results/asr/denoise_ab.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "tools/fw-helper/fw-whisper-helper"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_vi_asr import tokens  # noqa: E402
from eval_wordspeaker import edit_distance  # noqa: E402


def read_pcm(path: Path) -> bytes:
    """Float32 little-endian mono PCM, the helper's stdin protocol."""
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise SystemExit(f"{path}: expected mono 16-bit PCM")
        frames = handle.readframes(handle.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples.astype("<f4").tobytes()


def denoise(source: Path, nr: float, nf: float, out: Path) -> bool:
    spec = f"afftdn=nr={nr}:nf={nf}"
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-af", spec, "-ar", "16000", "-ac", "1",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"ffmpeg failed for nr={nr}: {proc.stderr[-300:]}", flush=True)
        return False
    return True


def transcribe(pcm: bytes, model: str) -> str:
    env = dict(os.environ)
    env.update({"FW_MODEL": model, "FW_PROMPT": "", "FW_HOTWORDS": ""})
    proc = subprocess.run(
        [str(HELPER), "--language", "vi"],
        input=pcm,
        capture_output=True,
        env=env,
        timeout=1800,
    )
    pieces = []
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("type") == "asr":
            pieces.append(message.get("text", "").strip())
    return " ".join(piece for piece in pieces if piece)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--model", default="Systran/faster-whisper-large-v3")
    parser.add_argument("--nr", default="0,6,12,18")
    parser.add_argument("--nf", type=float, default=-25.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not HELPER.is_file():
        raise SystemExit(f"missing helper binary: {HELPER}")

    reference = tokens(args.ref.read_text(encoding="utf-8"))
    rows = []
    with tempfile.TemporaryDirectory(prefix="denoise-ab-") as directory:
        for value in args.nr.split(","):
            nr = float(value)
            if nr <= 0:
                pcm = read_pcm(args.audio)
                hypothesis = transcribe(pcm, args.model)
                source = "original"
            else:
                target = Path(directory) / f"nr{nr:g}.wav"
                if not denoise(args.audio, nr, args.nf, target):
                    continue
                hypothesis = transcribe(read_pcm(target), args.model)
                source = f"afftdn nr={nr:g}"
            errors = edit_distance(reference, tokens(hypothesis))
            row = {
                "source": source,
                "nr": nr,
                "nf": args.nf,
                "wer": round(errors / len(reference), 4) if reference else None,
                "errors": errors,
                "ref_tokens": len(reference),
                "hyp_tokens": len(tokens(hypothesis)),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"audio": str(args.audio), "model": args.model,
                        "rows": rows}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
