#!/usr/bin/env python3
"""Hard end-to-end test on the generated 10-speaker stress meeting.

Reuses the metric helpers from test_complex.py, but loads stress10.wav/rttm/json
(10 voices, 3-way cross-talk, silence gaps, 8 dB noise section, re-entry).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_complex import (  # noqa: E402
    frame_metrics,
    link,
    purity_metrics,
    run_asr,
    run_diar,
    word_attribution,
)
from server import merge_speakers  # noqa: E402

CLIPS = Path("/tmp/diar-bench/clips")
SR = 16000


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def read_rttm(path: Path) -> list[tuple[str, float, float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0].upper() == "SPEAKER":
            start = float(fields[3])
            rows.append((fields[7], start, start + float(fields[4])))
    return rows


def reentry_stability(truth, merged, mapping):
    """Stability after mapping predicted ids to truth labels.

    Overlap boundaries can make a turn touch two truth speakers; use the
    speaker at the turn midpoint and only score turns whose mapped id is known.
    """
    mapped = {int(key): value for key, value in mapping.items()}
    by_speaker = {}
    for entry in merged:
        predicted = entry.get("speaker")
        if predicted not in mapped:
            continue
        midpoint = (float(entry["start"]) + float(entry["end"])) / 2
        for label, start, end in truth:
            if start <= midpoint < end:
                by_speaker.setdefault(label, []).append(
                    (float(entry["start"]), mapped[predicted])
                )
                break
    stable = 0
    total = 0
    details = {}
    for label, values in by_speaker.items():
        values.sort()
        first = values[0][1]
        last = values[-1][1]
        total += 1
        if first == last:
            stable += 1
        details[label] = {"first": first, "last": last, "turns": len(values)}
    return (stable / total if total else 0.0), details


def main() -> None:
    audio = read_wav(CLIPS / "stress10.wav")
    truth = read_rttm(CLIPS / "stress10.rttm")
    meta = json.loads((CLIPS / "stress10.json").read_text(encoding="utf-8"))
    duration = len(audio) / SR
    print(f"stress10: {duration:.1f}s, {len(truth)} turns, {len(meta['speakers'])} truth speakers")

    started = time.time()
    diar = run_diar(audio)
    print(f"diar: {len(diar)} segments in {time.time()-started:.1f}s")
    started = time.time()
    linked = link_sync(diar, audio)
    print(f"link: {len({s['speaker'] for s in linked if s['speaker'] is not None})} identities in {time.time()-started:.1f}s")
    started = time.time()
    asr = run_asr(audio)
    print(f"asr: {len(asr)} segments in {time.time()-started:.1f}s")
    merged = merge_speakers({"diar": linked, "asr": asr})["asr"]

    frames = frame_metrics(truth, linked, duration)
    purity = purity_metrics(truth, linked)
    words = word_attribution(truth, merged)
    stable, reentry = reentry_stability(truth, merged, frames["mapping"])

    silence_segments = 0
    silence_words = 0
    for entry in merged:
        midpoint = (float(entry["start"]) + float(entry["end"])) / 2
        if any(start <= midpoint < end for start, end in meta["silences"]):
            silence_segments += 1
            silence_words += len(str(entry.get("text", "")).split())

    ambiguous_entries = sum(1 for entry in merged if entry.get("speaker_ambiguous"))
    ambiguous_words = sum(
        len(entry.get("words") or []) for entry in merged
        if entry.get("speaker_ambiguous")
    )
    unknown_words = sum(
        len(entry.get("words") or []) for entry in merged
        if entry.get("speaker") is None
    )
    summary = {
        "duration_s": round(duration, 1),
        "truth_speakers": len(meta["speakers"]),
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
        "ambiguous_entries": ambiguous_entries,
        "ambiguous_words": ambiguous_words,
        "unknown_words": unknown_words,
        "reentry_stability": round(stable * 100, 1),
        "reentry": reentry,
        "silence_segments": silence_segments,
        "silence_words": silence_words,
        "mapping": frames["mapping"],
    }
    out = Path("/tmp/diar-bench/complex")
    out.mkdir(parents=True, exist_ok=True)
    (out / "stress10_result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def link_sync(diar, audio):
    import asyncio
    return asyncio.run(link(diar, audio))


if __name__ == "__main__":
    main()
