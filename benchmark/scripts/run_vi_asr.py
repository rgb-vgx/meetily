#!/usr/bin/env python3
"""Benchmark a Vietnamese-specific ASR (sherpa-onnx zipformer) against Whisper.

P1.17 of the pipeline research. The official VietASR-68M checkpoint ships as
an icefall training pipeline; this uses the released sherpa-onnx export of a
Vietnamese zipformer transducer (86M params, int8, Apache-2.0) as the practical
open Vietnamese-specialist baseline. It has no word timestamps as reliable as
Whisper's, so this measures text quality only.

Run it inside a venv that has ``sherpa-onnx`` and ``numpy``:

  python3 benchmark/scripts/run_vi_asr.py \
      --engine sherpa \
      --model-dir ~/.local/share/vi-asr-sherpa \
      --audio test/synthetic/diar-bench/clips/stress10.wav \
      --ref-json test/synthetic/diar-bench/clips/stress10.json \
      --out benchmark/results/asr/sherpa_vi_stress10.txt

  python3 benchmark/scripts/run_vi_asr.py \
      --engine text --hyp benchmark/results/asr/largev3_stress10.txt \
      --ref-json test/synthetic/diar-bench/clips/stress10.json

The transcript text is written to ``--out``; only the WER numbers go to stdout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_wordspeaker import edit_distance  # noqa: E402

WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)


def tokens(text: str) -> list[str]:
    return WORD_RE.sub(" ", text.lower()).split()


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise SystemExit(f"{path}: expected 16-bit PCM")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def transcribe_sherpa(model_dir: Path, audio: np.ndarray, rate: int, window_s: float) -> tuple[str, float]:
    import sherpa_onnx  # imported here so --engine text needs no sherpa

    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=4,
        decoding_method="greedy_search",
    )
    started = time.time()
    pieces = []
    step = max(1, int(window_s * rate))
    for offset in range(0, len(audio), step):
        stream = recognizer.create_stream()
        stream.accept_waveform(rate, audio[offset : offset + step])
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        if text:
            pieces.append(text)
    elapsed = time.time() - started
    return " ".join(pieces), elapsed


def reference_text(path: Path) -> str:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return " ".join(line.get("text", "") for line in payload.get("lines", []))
    return path.read_text(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("sherpa", "text"), required=True)
    parser.add_argument("--model-dir", type=Path,
                        default=Path.home() / ".local/share/vi-asr-sherpa")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--hyp", type=Path, help="transcript for --engine text")
    parser.add_argument("--ref-json", type=Path, help="reference text or dataset JSON")
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    rtf = None
    if args.engine == "sherpa":
        if args.audio is None:
            parser.error("--audio is required with --engine sherpa")
        audio, rate = read_wav(args.audio)
        hypothesis, elapsed = transcribe_sherpa(
            args.model_dir, audio, rate, args.window_seconds
        )
        rtf = elapsed / (len(audio) / rate)
    else:
        if args.hyp is None:
            parser.error("--hyp is required with --engine text")
        hypothesis = args.hyp.read_text(encoding="utf-8").strip()

    result = {"engine": args.engine, "hypothesis_chars": len(hypothesis)}
    if rtf is not None:
        result["rtf"] = round(rtf, 3)
    if args.ref_json is not None:
        reference = reference_text(args.ref_json)
        errors = edit_distance(tokens(reference), tokens(hypothesis))
        total = len(tokens(reference))
        result["wer"] = round(errors / total, 4) if total else None
        result["ref_tokens"] = total
        result["errors"] = errors
    print(json.dumps(result, ensure_ascii=False))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(hypothesis + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
