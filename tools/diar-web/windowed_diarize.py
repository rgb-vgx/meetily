#!/usr/bin/env python3
"""Windowed Nemotron orchestrator prototype.

Split a meeting into short windows, diarize each window with NeMo-Speech
(Nemotron), embed every local segment with ResNet34, then link local speaker
labels across windows with constrained centroid merging.

This is a research prototype for meetings where each window contains at most
the model's 8 concurrent speakers. It does not make Nemotron able to represent
more than 8 concurrent speakers inside one window.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from embedding_client import EmbeddingClient
from global_recluster import (
    ReclusterConfig,
    SegmentVector,
    merge_identity_vectors,
    unit,
)
from test_complex import frame_metrics, purity_metrics, read_rttm

SAMPLE_RATE = 16000
DEFAULT_NEMO = str(Path.home() / ".local/share/nemo-speech/bin/nemo-speech")
DEFAULT_MODEL = str(
    Path.home()
    / ".local/share/com.meetily.ai/models/diarization/Nemotron-3-Diarization.q8_0.gguf"
)
DEFAULT_SPEAKER_PYTHON = "/tmp/pyannote-venv/bin/python"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(
            (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        )


def parse_rttm(text: str) -> list[dict]:
    segments = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[0].upper() != "SPEAKER":
            continue
        start = float(fields[3])
        duration = float(fields[4])
        segments.append(
            {
                "start": start,
                "end": start + max(0.0, duration),
                "label": fields[7],
            }
        )
    return segments


def diarize_window(
    nemo: str,
    model: str,
    audio_path: Path,
    device: str,
    preset: str,
    timeout: float,
) -> list[dict]:
    cmd = [
        nemo,
        "diarize",
        str(audio_path),
        "--model",
        model,
        "--device",
        device,
        "--format",
        "rttm",
        "--recording-id",
        audio_path.stem,
    ]
    if preset:
        cmd += ["--preset", preset]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-500:] or "diarize failed")
    return parse_rttm(proc.stdout)


async def embed_window_segments(
    client: EmbeddingClient,
    audio: np.ndarray,
    rate: int,
    window_index: int,
    window_start: float,
    segments: list[dict],
    max_embed_seconds: float,
) -> list[SegmentVector]:
    vectors: list[SegmentVector] = []
    for local_index, segment in enumerate(segments):
        start = max(0.0, float(segment["start"]))
        end = min(len(audio) / rate, float(segment["end"]))
        if end - start < 0.25:
            continue
        end = min(end, start + max_embed_seconds)
        left = int(start * rate)
        right = int(end * rate)
        samples = audio[left:right]
        if samples.size < int(0.2 * rate):
            continue
        embedding = await client.embed(samples)
        embedding = unit(embedding)
        if embedding is None:
            continue
        vectors.append(
            SegmentVector(
                index=window_index * 1000 + local_index,
                speaker=(window_index, segment["label"]),
                start=window_start + start,
                end=window_start + end,
                duration=end - start,
                embedding=embedding,
            )
        )
    return vectors


def assign_global_ids(vectors: list[SegmentVector], mapping: dict) -> dict:
    canonical = []
    for vector in vectors:
        canonical.append(mapping.get(vector.speaker, vector.speaker))
    unique = []
    for key in canonical:
        if key not in unique:
            unique.append(key)
    return {key: index + 1 for index, key in enumerate(unique)}


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--truth", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--hop-seconds", type=float, default=20.0)
    parser.add_argument("--merge-threshold", type=float, default=0.68)
    parser.add_argument("--max-embed-seconds", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preset", default="v3-offline")
    parser.add_argument("--nemo", default=os.environ.get("NEMO_BIN", DEFAULT_NEMO))
    parser.add_argument("--model", default=os.environ.get("DIAR_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--speaker-python",
        default=os.environ.get("SPEAKER_PYTHON", DEFAULT_SPEAKER_PYTHON),
    )
    parser.add_argument(
        "--speaker-helper",
        default=str(Path(__file__).resolve().parent / "embed_helper.py"),
    )
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.is_file():
        print(f"audio not found: {audio_path}")
        return 2
    audio, rate = read_wav(audio_path)
    duration = len(audio) / rate
    output = Path(args.out) if args.out else Path("results") / f"{audio_path.stem}_windowed.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    windows = []
    cursor = 0.0
    while cursor < duration:
        end = min(duration, cursor + args.window_seconds)
        if end - cursor >= 1.0:
            windows.append((cursor, end))
        cursor += args.hop_seconds

    client = EmbeddingClient(
        args.speaker_python,
        args.speaker_helper,
        "pyannote/wespeaker-voxceleb-resnet34-LM",
        "cpu",
    )
    if not await client.start(timeout=120):
        print("embedding helper failed to start")
        return 1

    vectors: list[SegmentVector] = []
    raw_segments: list[dict] = []
    try:
        for window_index, (start, end) in enumerate(windows):
            left = int(start * rate)
            right = int(end * rate)
            with tempfile.NamedTemporaryFile(
                prefix="window-", suffix=".wav", delete=False
            ) as handle:
                window_path = Path(handle.name)
            try:
                write_wav(window_path, audio[left:right], rate)
                local = await asyncio.to_thread(
                    diarize_window,
                    args.nemo,
                    args.model,
                    window_path,
                    args.device,
                    args.preset,
                    600.0,
                )
            finally:
                try:
                    window_path.unlink()
                except OSError:
                    pass
            print(
                f"window {window_index} {start:.1f}-{end:.1f}s "
                f"local_speakers={len({segment['label'] for segment in local})}",
                flush=True,
            )
            window_vectors = await embed_window_segments(
                client,
                audio[left:right],
                rate,
                window_index,
                start,
                local,
                args.max_embed_seconds,
            )
            vectors.extend(window_vectors)
            for vector in window_vectors:
                raw_segments.append(
                    {
                        "start": vector.start,
                        "end": vector.end,
                        "local": vector.speaker[1],
                    }
                )
    finally:
        await client.close()

    if not vectors:
        print("no embedded segments")
        return 1
    config = ReclusterConfig(
        merge_threshold=args.merge_threshold,
        min_identity_speech_s=2.0,
        cannot_link_overlap_s=0.5,
    )
    mapping, stats = merge_identity_vectors(vectors, config)
    global_ids = assign_global_ids(vectors, mapping)
    segments = []
    for vector in vectors:
        key = mapping.get(vector.speaker, vector.speaker)
        segments.append(
            {
                "start": round(vector.start, 3),
                "end": round(vector.end, 3),
                "speaker": global_ids[key],
            }
        )
    segments.sort(key=lambda item: (item["start"], item["end"]))

    result = {
        "audio": str(audio_path),
        "windows": len(windows),
        "window_seconds": args.window_seconds,
        "hop_seconds": args.hop_seconds,
        "local_segments": len(vectors),
        "global_speakers": len(set(global_ids.values())),
        "merge_threshold": args.merge_threshold,
        "segments": segments,
        "merge_stats": stats.as_dict(),
    }
    if args.truth:
        truth = read_rttm(Path(args.truth))
        frames = frame_metrics(truth, segments, duration)
        purity = purity_metrics(truth, segments)
        result["der"] = {
            "diarization_error_rate": frames["der"],
            "accuracy": frames["accuracy"],
            "purity": purity["purity"],
            "ids_per_truth": purity["ids_per_truth"],
        }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"windows={len(windows)} local_segments={len(vectors)} "
        f"global_speakers={result['global_speakers']}",
        flush=True,
    )
    if "der" in result:
        print(json.dumps(result["der"], ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
