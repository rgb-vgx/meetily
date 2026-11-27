#!/usr/bin/env python3
"""Complex end-to-end stress test for the meeting pipeline.

Builds a ~3 minute synthetic meeting by concatenating the existing benchmark
clips (same 5 voices, different noise/overlap patterns), inserts 3 s silence
between sections (hallucination trap), then runs:

  Nemotron diarization -> speaker linker -> ASR -> word-level merge

Metrics:
  * speaker count (truth vs linked)
  * frame DER / accuracy after a greedy identity mapping
  * per-truth-speaker purity
  * word-level speaker attribution accuracy
  * ASR words emitted inside inserted silence (hallucination)

Run:
  python3 tools/diar-web/test_complex.py
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
REPO = WEB.parents[1]
sys.path.insert(0, str(WEB))

from audio_ring import AudioRing  # noqa: E402
from embedding_client import EmbeddingClient  # noqa: E402
from server import merge_speakers  # noqa: E402
from speaker_linker import LinkerConfig, SpeakerLinker  # noqa: E402

CLIPS = Path("/tmp/diar-bench/clips")
OUT = Path("/tmp/diar-bench/complex")
SR = 16000
DIAR_BIN = REPO / "tools/nemo-diar-helper/nemo-diar-helper"
DIAR_MODEL = Path.home() / ".local/share/com.meetily.ai/models/diarization/Nemotron-3-Diarization.q8_0.gguf"
WHISPER_BIN = REPO / "tools/fw-helper/fw-whisper-helper"
NEMO_LIB = Path.home() / ".local/share/nemo-speech/lib"
SPEAKER_PYTHON = Path("/tmp/pyannote-venv/bin/python")

SEQUENCE = [
    "vi_2spk_60",
    "vi_3spk_90",
    "vi_4spk_noisy_90",
    "vi_5spk_overlap_100",
    "vi_4spk_fast_70",
]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        assert handle.getframerate() == SR
        assert handle.getnchannels() == 1
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def read_rttm(path: Path) -> list[tuple[str, float, float]]:
    segments = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0].upper() == "SPEAKER":
            start = float(fields[3])
            duration = float(fields[4])
            segments.append((fields[7], start, start + duration))
    return segments


def build_meeting() -> tuple[np.ndarray, list[tuple[str, float, float]], list[tuple[float, float]]]:
    chunks = [np.zeros(int(0.6 * SR), dtype=np.float32)]
    truth: list[tuple[str, float, float]] = []
    silence: list[tuple[float, float]] = []
    cursor = 0.6
    for clip in SEQUENCE:
        audio = read_wav(CLIPS / f"{clip}.wav")
        chunks.append(audio)
        for label, start, end in read_rttm(CLIPS / f"{clip}.rttm"):
            truth.append((label, start + cursor, end + cursor))
        cursor += len(audio) / SR
        gap = 3.0
        chunks.append(np.zeros(int(gap * SR), dtype=np.float32))
        silence.append((cursor, cursor + gap))
        cursor += gap
    audio = np.concatenate(chunks)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.98:
        audio = audio * (0.98 / peak)
    return audio, truth, silence


def run_diar(audio: np.ndarray) -> list[dict]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(NEMO_LIB)
    proc = subprocess.run(
        [str(DIAR_BIN), "--model", str(DIAR_MODEL), "--gpu", "0"],
        input=audio.astype("<f4").tobytes(),
        capture_output=True,
        env=env,
        timeout=600,
    )
    segments = None
    for raw in proc.stdout.decode("utf-8", "replace").splitlines():
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if message.get("type") == "diar" and isinstance(message.get("segments"), list):
            segments = message["segments"]
    if segments is None:
        raise RuntimeError(f"diar helper failed: {proc.stderr.decode('utf-8', 'replace')[-500:]}")
    return segments


def run_asr(audio: np.ndarray) -> list[dict]:
    env = dict(os.environ)
    env["FW_MODEL"] = "Systran/faster-whisper-large-v3"
    env["FW_PROMPT"] = ""
    proc = subprocess.run(
        [str(WHISPER_BIN), "--language", "vi"],
        input=audio.astype("<f4").tobytes(),
        capture_output=True,
        env=env,
        timeout=900,
    )
    segments = []
    for raw in proc.stdout.decode("utf-8", "replace").splitlines():
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if message.get("type") == "asr":
            segments.append(message)
    if not segments:
        raise RuntimeError(f"ASR returned no segments: {proc.stderr.decode('utf-8', 'replace')[-500:]}")
    return segments


def label_at(truth: list[tuple[str, float, float]], t: float) -> str | None:
    for label, start, end in truth:
        if start <= t < end:
            return label
    return None


def frame_metrics(
    truth: list[tuple[str, float, float]],
    predicted: list[dict],
    duration: float,
    step: float = 0.02,
) -> dict:
    times = np.arange(0.0, duration, step)
    truth_labels = []
    pred_labels = []
    for t in times:
        truth_labels.append(label_at(truth, float(t)))
        pred = None
        for segment in predicted:
            if float(segment["start"]) <= t < float(segment["end"]):
                pred = segment.get("speaker")
                break
        pred_labels.append(pred)

    # Greedy mapping predicted id -> truth label by co-occurrence.
    counts: Counter[tuple] = Counter()
    for truth_label, pred_label in zip(truth_labels, pred_labels):
        if truth_label is not None and pred_label is not None:
            counts[(pred_label, truth_label)] += 1
    mapping: dict = {}
    for pred_label in {p for p in pred_labels if p is not None}:
        options = [(count, label) for (pred, label), count in counts.items() if pred == pred_label]
        if options:
            mapping[pred_label] = max(options)[1]

    speech_frames = sum(1 for label in truth_labels if label is not None)
    miss = false_alarm = confusion = correct = 0
    for truth_label, pred_label in zip(truth_labels, pred_labels):
        mapped = mapping.get(pred_label)
        if truth_label is None and pred_label is None:
            continue
        if truth_label is None and pred_label is not None:
            false_alarm += 1
        elif truth_label is not None and pred_label is None:
            miss += 1
        elif mapped == truth_label:
            correct += 1
        else:
            confusion += 1
    der = (miss + false_alarm + confusion) / max(1, speech_frames)
    return {
        "der": der,
        "accuracy": correct / max(1, speech_frames),
        "miss": miss / max(1, speech_frames),
        "false_alarm": false_alarm / max(1, speech_frames),
        "confusion": confusion / max(1, speech_frames),
        "mapping": {str(k): v for k, v in mapping.items()},
        "truth_speakers": len({label for label in truth_labels if label}),
        "pred_speakers": len({label for label in pred_labels if label is not None}),
    }


def purity_metrics(truth: list[tuple[str, float, float]], predicted: list[dict]) -> dict:
    by_truth: dict[str, Counter] = defaultdict(Counter)
    for _, start, end in truth:
        truth_label = _
        for segment in predicted:
            overlap = min(end, float(segment["end"])) - max(start, float(segment["start"]))
            if overlap > 0 and segment.get("speaker") is not None:
                by_truth[truth_label][segment["speaker"]] += overlap
    purities = []
    ids = []
    for truth_label, counter in by_truth.items():
        total = sum(counter.values())
        if total:
            purities.append(max(counter.values()) / total)
            ids.append(len(counter))
    return {
        "purity": sum(purities) / len(purities) if purities else 0.0,
        "ids_per_truth": sum(ids) / len(ids) if ids else 0.0,
    }


def word_attribution(truth: list[tuple[str, float, float]], merged: list[dict]) -> dict:
    pairs = []
    for entry in merged:
        words = entry.get("words") or []
        if not words:
            continue
        for word in words:
            midpoint = (float(word["start"]) + float(word["end"])) / 2
            truth_label = label_at(truth, midpoint)
            if truth_label and entry.get("speaker") is not None:
                pairs.append((entry["speaker"], truth_label))
    counts: Counter[tuple] = Counter(pairs)
    mapping: dict = {}
    for pred in {p for p, _ in pairs}:
        options = [(count, label) for (pred_id, label), count in counts.items() if pred_id == pred]
        if options:
            mapping[pred] = max(options)[1]
    correct = sum(1 for pred, truth_label in pairs if mapping.get(pred) == truth_label)
    return {
        "words": len(pairs),
        "accuracy": correct / len(pairs) if pairs else 0.0,
        "mapping": {str(k): v for k, v in mapping.items()},
    }


async def link(diar: list[dict], audio: np.ndarray, return_linker: bool = False):
    ring = AudioRing(max_seconds=600)
    ring.append(audio)
    client = EmbeddingClient(
        str(SPEAKER_PYTHON),
        str(WEB / "embed_helper.py"),
        "pyannote/wespeaker-voxceleb-resnet34-LM",
        "cpu",
    )
    if not await client.start(timeout=120):
        raise RuntimeError("embedding helper failed")
    try:
        linker = SpeakerLinker(client.embed, LinkerConfig(stable_lag_s=1.5))
        result = await linker.label(diar, ring, final=True)
        return (result, linker) if return_linker else result
    finally:
        await client.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audio, truth, silence = build_meeting()
    duration = len(audio) / SR
    with wave.open(str(OUT / "complex_stress.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes((audio * 32767).astype("<i2").tobytes())
    with open(OUT / "complex_stress.rttm", "w", encoding="utf-8") as handle:
        for label, start, end in truth:
            handle.write(
                f"SPEAKER complex 1 {start:.3f} {end-start:.3f} <NA> <NA> {label} <NA> <NA>\n"
            )

    print(f"built {duration:.1f}s, {len(truth)} turns, {len({t[0] for t in truth})} truth speakers")
    started = time.time()
    diar = run_diar(audio)
    print(f"diar: {len(diar)} segments in {time.time()-started:.1f}s")
    started = time.time()
    linked = asyncio.run(link(diar, audio))
    print(f"link: {len({s['speaker'] for s in linked})} identities in {time.time()-started:.1f}s")
    started = time.time()
    asr = run_asr(audio)
    print(f"asr: {len(asr)} segments in {time.time()-started:.1f}s")
    merged = merge_speakers({"diar": linked, "asr": asr})["asr"]

    frames = frame_metrics(truth, linked, duration)
    purity = purity_metrics(truth, linked)
    words = word_attribution(truth, merged)
    silence_words = 0
    silence_segments = 0
    for entry in merged:
        midpoint = (float(entry["start"]) + float(entry["end"])) / 2
        if any(start <= midpoint < end for start, end in silence):
            silence_segments += 1
            silence_words += len(str(entry.get("text", "")).split())

    summary = {
        "duration_s": round(duration, 1),
        "truth_speakers": frames["truth_speakers"],
        "diar_segments": len(diar),
        "linked_identities": frames["pred_speakers"],
        "der": round(frames["der"] * 100, 1),
        "accuracy": round(frames["accuracy"] * 100, 1),
        "miss": round(frames["miss"] * 100, 1),
        "false_alarm": round(frames["false_alarm"] * 100, 1),
        "confusion": round(frames["confusion"] * 100, 1),
        "purity": round(purity["purity"] * 100, 1),
        "ids_per_truth": round(purity["ids_per_truth"], 2),
        "word_attribution": round(words["accuracy"] * 100, 1),
        "words_checked": words["words"],
        "silence_segments": silence_segments,
        "silence_words": silence_words,
        "mapping": frames["mapping"],
    }
    (OUT / "complex_stress.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n| Metric | Value |")
    print("|---|---|")
    for key in ("truth_speakers", "linked_identities", "der", "accuracy", "purity",
                "word_attribution", "silence_segments", "silence_words"):
        print(f"| {key} | {summary[key]} |")


if __name__ == "__main__":
    main()
