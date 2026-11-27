#!/usr/bin/env python3
"""Compare diarization hypotheses against the scripted demo ground truth.

The script creates a frame-level reference from script.json (each line is a
speaker turn), then reports speaker count, approximate DER with 0.25 s collar,
line-level speaker accuracy after optimal cluster mapping, and boundary F1.

Usage:
  python tools/diar-web/demo/compare_diarization.py \
    --hyp Nemotron=/tmp/nemotron.rttm --hyp Pyannote=/tmp/pyannote.rttm
"""

import argparse
import json
from pathlib import Path

import numpy as np

FRAME = 0.01  # 10 ms
COLLAR = 0.25


def load_script(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["lines"]


def load_rttm(path: Path):
    segments = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0].upper() == "SPEAKER":
            start = float(fields[3])
            duration = float(fields[4])
            segments.append((start, start + duration, fields[7]))
    return sorted(segments)


def build_reference(lines):
    speakers = sorted({line["speaker"] for line in lines})
    duration = max(line["end"] for line in lines) + 1.0
    frames = int(np.ceil(duration / FRAME))
    ref = np.full(frames, "", dtype=object)
    boundaries = []
    for line in lines:
        start = int(line["start"] / FRAME)
        end = int(line["end"] / FRAME)
        ref[start:end] = line["speaker"]
        boundaries.extend([line["start"], line["end"]])
    return ref, duration, speakers, boundaries


def build_hypothesis(segments, frames):
    hyp = np.full(frames, "", dtype=object)
    boundaries = []
    for start, end, label in segments:
        a = max(0, int(start / FRAME))
        b = min(frames, int(end / FRAME))
        if b > a:
            hyp[a:b] = label
        boundaries.extend([start, end])
    return hyp, boundaries


def collar_mask(ref, duration):
    keep = np.ones(len(ref), dtype=bool)
    width = int(COLLAR / FRAME)
    for index in range(1, len(ref)):
        if ref[index] != ref[index - 1]:
            keep[max(0, index - width):min(len(ref), index + width)] = False
    return keep


def optimal_mapping(ref, hyp, ref_speakers):
    # Greedy cluster -> reference speaker mapping by overlap counts.
    counts = {}
    for r, h in zip(ref, hyp):
        if r and h:
            counts[(h, r)] = counts.get((h, r), 0) + 1
    mapping = {}
    used = set()
    for (h, r), count in sorted(counts.items(), key=lambda item: -item[1]):
        if h in mapping or r in used:
            continue
        mapping[h] = r
        used.add(r)
    for h in {h for h, _ in counts}:
        mapping.setdefault(h, None)
    return mapping


def evaluate(name, lines, segments):
    ref, duration, ref_speakers, ref_boundaries = build_reference(lines)
    hyp, hyp_boundaries = build_hypothesis(segments, len(ref))
    keep = collar_mask(ref, duration)

    mapping = optimal_mapping(ref[keep], hyp[keep], ref_speakers)
    mapped = np.array([mapping.get(label, None) if label else None for label in hyp], dtype=object)

    ref_speech = (ref != "") & keep
    hyp_speech = (mapped != None) & (mapped != "") & keep  # noqa: E711
    both = ref_speech & hyp_speech
    miss = ref_speech & ~hyp_speech
    false_alarm = hyp_speech & ~ref_speech
    confusion = both & (mapped != ref)

    total = int(ref_speech.sum())
    der = (miss.sum() + false_alarm.sum() + confusion.sum()) / total if total else 1.0

    # Line-level dominant cluster and accuracy after mapping.
    correct = 0
    for line in lines:
        best = None
        best_overlap = 0.0
        for start, end, label in segments:
            overlap = min(line["end"], end) - max(line["start"], start)
            if overlap > best_overlap:
                best_overlap = overlap
                best = label
        if mapping.get(best) == line["speaker"]:
            correct += 1

    # Boundary F1 within 0.5 s.
    tolerance = 0.5
    matched = 0
    used = set()
    for boundary in ref_boundaries:
        for index, candidate in enumerate(hyp_boundaries):
            if index in used:
                continue
            if abs(boundary - candidate) <= tolerance:
                matched += 1
                used.add(index)
                break
    precision = matched / len(hyp_boundaries) if hyp_boundaries else 0.0
    recall = matched / len(ref_boundaries) if ref_boundaries else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "name": name,
        "speakers": len({label for _, _, label in segments}),
        "segments": len(segments),
        "speech_sec": sum(end - start for start, end, _ in segments),
        "der": der,
        "miss": miss.sum() / total if total else 0.0,
        "fa": false_alarm.sum() / total if total else 0.0,
        "confusion": confusion.sum() / total if total else 0.0,
        "line_accuracy": correct / len(lines) if lines else 0.0,
        "boundary_f1": f1,
        "mapping": mapping,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", default="tools/diar-web/static/demo/script.json")
    parser.add_argument("--hyp", action="append", required=True, help="Name=rttm path")
    args = parser.parse_args()

    lines = load_script(Path(args.script))
    print(f"ground truth: {len(lines)} turns, {len({l['speaker'] for l in lines})} speakers")
    print()
    print("| Hypothesis | Speakers | Segments | Speech s | DER | Miss | FA | Conf | Line acc | Boundary F1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for item in args.hyp:
        name, path = item.split("=", 1)
        result = evaluate(name, lines, load_rttm(Path(path)))
        print(
            f"| {result['name']} | {result['speakers']} | {result['segments']} | "
            f"{result['speech_sec']:.1f} | {result['der']*100:.1f}% | "
            f"{result['miss']*100:.1f}% | {result['fa']*100:.1f}% | {result['confusion']*100:.1f}% | "
            f"{result['line_accuracy']*100:.1f}% | {result['boundary_f1']*100:.1f}% |"
        )
        print(f"  mapping: {result['mapping']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
