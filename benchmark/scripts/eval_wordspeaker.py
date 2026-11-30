#!/usr/bin/env python3
"""Word-level speaker metrics without MeetEval: cpWER, windowed tcpWER, SCA/MAE.

cpWER concatenates the words of each speaker and finds the permutation that
minimises the total edit distance (Hungarian assignment). This is the exact
cpWER definition. ``tcpwer`` here is a documented approximation of MeetEval's
time-constrained cpWER: the timeline is cut into fixed windows, cpWER is solved
independently per window, and errors are pooled. It catches speaker swaps that
a global permutation hides, but it is not bit-identical to MeetEval.

Inputs are plain JSON, so the script does not need torch, NeMo or pyannote:

  reference: synthetic dataset JSON with ``lines`` entries that carry
             ``speaker``, ``text``, ``start`` and ``end``.
  hypothesis: either
             - ``--hyp-json``: ``{"segments": [{"start","end","speaker",
               "text"|"words":[...]}]}``, or
             - ``--rttm`` plus ``--asr-json``: predicted diarization and ASR
               segments merged by word midpoint.

Example:
  python3 benchmark/scripts/eval_wordspeaker.py \
      --ref-json test/synthetic/diar-bench/clips/stress10.json \
      --rttm /tmp/nemo_final_stress10.rttm \
      --asr-json /tmp/stress10.asr.json \
      --out benchmark/results/pipeline/stress10_wordspeaker.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

UNKNOWN = "∅"
WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return WORD_RE.sub(" ", text.lower()).split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over token lists."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, ref_token in enumerate(ref, 1):
        current = [i] + [0] * len(hyp)
        for j, hyp_token in enumerate(hyp, 1):
            current[j] = min(
                previous[j] + 1,  # deletion
                current[j - 1] + 1,  # insertion
                previous[j - 1] + (ref_token != hyp_token),  # substitution
            )
        previous = current
    return previous[-1]


def _hungarian(cost: list[list[int]]) -> list[int]:
    """Minimum-cost assignment for a square matrix; returns column per row."""
    size = len(cost)
    infinity = float("inf")
    u = [0] * (size + 1)
    v = [0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [infinity] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = infinity
            j1 = 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                current = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * size
    for j in range(1, size + 1):
        if p[j]:
            assignment[p[j] - 1] = j - 1
    return assignment


def cpwer(
    ref: dict[str, list[str]],
    hyp: dict[str, list[str]],
) -> dict:
    """Exact concatenated minimum-permutation WER.

    MeetEval minimises over bijections of the larger speaker set, padding the
    smaller side with empty streams: an unmatched reference speaker therefore
    costs its deletions and an unmatched hypothesis speaker its insertions.
    """
    ref_speakers = sorted(ref)
    hyp_speakers = sorted(hyp)
    size = max(len(ref_speakers), len(hyp_speakers))
    if size == 0:
        return {"wer": 0.0, "errors": 0, "ref_tokens": 0, "mapping": {}}
    ref_streams = [ref[speaker] for speaker in ref_speakers] + [[]] * (
        size - len(ref_speakers)
    )
    hyp_streams = [hyp[speaker] for speaker in hyp_speakers] + [[]] * (
        size - len(hyp_speakers)
    )
    cost = [
        [edit_distance(ref_stream, hyp_stream) for hyp_stream in hyp_streams]
        for ref_stream in ref_streams
    ]
    assignment = _hungarian(cost)
    errors = sum(cost[i][assignment[i]] for i in range(size))
    ref_tokens = sum(len(words) for words in ref.values())
    mapping = {
        ref_speakers[i]: hyp_speakers[assignment[i]]
        for i in range(len(ref_speakers))
        if assignment[i] < len(hyp_speakers)
    }
    return {
        "wer": errors / ref_tokens if ref_tokens else 0.0,
        "errors": errors,
        "ref_tokens": ref_tokens,
        "mapping": mapping,
    }


def speaker_count_metrics(pairs: list[tuple[int, int]]) -> dict:
    """SCA (exact count match) and MAE over (truth, predicted) speaker counts."""
    if not pairs:
        return {"sca": 0.0, "mae": 0.0, "samples": 0}
    correct = sum(1 for truth, pred in pairs if truth == pred)
    absolute = sum(abs(truth - pred) for truth, pred in pairs)
    return {
        "sca": correct / len(pairs),
        "mae": absolute / len(pairs),
        "samples": len(pairs),
    }


def _ref_words(dataset: dict) -> list[dict]:
    """Words with times from synthetic dataset lines (char-weighted spread)."""
    words = []
    for line in dataset.get("lines", []):
        tokens = tokenize(line.get("text", ""))
        if not tokens:
            continue
        start = float(line.get("start", 0.0))
        end = float(line.get("end", start))
        weights = [len(token) + 1 for token in tokens]
        total = sum(weights)
        cursor = start
        for token, weight in zip(tokens, weights):
            span = (end - start) * weight / total
            words.append(
                {
                    "word": token,
                    "start": cursor,
                    "end": cursor + span,
                    "speaker": line.get("speaker", UNKNOWN),
                }
            )
            cursor += span
    return words


def _merge_words(asr_segments: list[dict], diar: list[dict]) -> list[dict]:
    """Attach the diarization speaker active at each word midpoint."""
    ordered = sorted(diar, key=lambda item: float(item["start"]))

    def speaker_at(moment: float):
        # Linear scan is fine for benchmark sizes; segments are few hundred.
        for segment in ordered:
            if float(segment["start"]) <= moment < float(segment["end"]):
                return segment["speaker"]
        return UNKNOWN

    words = []
    for segment in asr_segments:
        base = float(segment.get("start", 0.0))
        for word in segment.get("words") or []:
            text = tokenize(str(word.get("word", "")))
            if not text:
                continue
            start = float(word.get("start", base))
            end = float(word.get("end", start))
            words.append(
                {
                    "word": text[0],
                    "start": start,
                    "end": end,
                    "speaker": speaker_at((start + end) / 2.0),
                }
            )
        if not segment.get("words"):
            tokens = tokenize(str(segment.get("text", "")))
            if not tokens:
                continue
            end = float(segment.get("end", base))
            step = (end - base) / len(tokens) if end > base else 0.0
            for index, token in enumerate(tokens):
                moment = base + step * (index + 0.5)
                words.append(
                    {
                        "word": token,
                        "start": moment,
                        "end": moment + step,
                        "speaker": speaker_at(moment),
                    }
                )
    return words


def _words_from_segments(segments: list[dict]) -> list[dict]:
    """Words from segments that already carry a speaker."""
    words = []
    for segment in segments:
        speaker = segment.get("speaker", UNKNOWN)
        if segment.get("words"):
            for word in segment["words"]:
                tokens = tokenize(str(word.get("word", "")))
                if not tokens:
                    continue
                start = float(word.get("start", segment.get("start", 0.0)))
                words.append(
                    {
                        "word": tokens[0],
                        "start": start,
                        "end": float(word.get("end", start)),
                        "speaker": speaker,
                    }
                )
            continue
        tokens = tokenize(str(segment.get("text", "")))
        if not tokens:
            continue
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        step = (end - start) / len(tokens)
        for index, token in enumerate(tokens):
            words.append(
                {
                    "word": token,
                    "start": start + step * index,
                    "end": start + step * (index + 1),
                    "speaker": speaker,
                }
            )
    return words


def _by_speaker(words: list[dict]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for word in sorted(words, key=lambda item: float(item["start"])):
        grouped[str(word["speaker"])].append(word["word"])
    return dict(grouped)


def windowed_cpwer(ref_words: list[dict], hyp_words: list[dict], window_s: float) -> dict:
    """Approximate time-constrained cpWER: independent cpWER per time window."""
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    last = max(
        [float(word["end"]) for word in ref_words + hyp_words] or [0.0]
    )
    buckets = max(1, int(last // window_s) + 1)
    errors = ref_tokens = 0
    windows = 0
    for index in range(buckets):
        lo, hi = index * window_s, (index + 1) * window_s
        ref_bucket = [w for w in ref_words if lo <= (float(w["start"]) + float(w["end"])) / 2 < hi]
        hyp_bucket = [w for w in hyp_words if lo <= (float(w["start"]) + float(w["end"])) / 2 < hi]
        if not ref_bucket:
            continue
        windows += 1
        result = cpwer(_by_speaker(ref_bucket), _by_speaker(hyp_bucket))
        errors += result["errors"]
        ref_tokens += result["ref_tokens"]
    return {
        "wer": errors / ref_tokens if ref_tokens else 0.0,
        "errors": errors,
        "ref_tokens": ref_tokens,
        "windows": windows,
        "window_s": window_s,
    }


def evaluate(ref_words: list[dict], hyp_words: list[dict], windows=(30.0, 60.0)) -> dict:
    ref = _by_speaker(ref_words)
    hyp = _by_speaker(hyp_words)
    result = {
        "cpwer": cpwer(ref, hyp),
        "speaker_count": speaker_count_metrics(
            [(len(ref), len({s for s in hyp if s != UNKNOWN}))]
        ),
        "ref_speakers": len(ref),
        "hyp_speakers": len(hyp),
        "ref_tokens": sum(len(words) for words in ref.values()),
        "hyp_tokens": sum(len(words) for words in hyp.values()),
        "unknown_tokens": len(hyp.get(UNKNOWN, [])),
    }
    for window_s in windows:
        key = f"tcpwer_w{int(window_s)}"
        result[key] = windowed_cpwer(ref_words, hyp_words, window_s)
    return result


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 3)
    if isinstance(obj, dict):
        return {key: _round(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_round(value) for value in obj]
    return obj


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-json", required=True, help="synthetic dataset JSON with lines")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--hyp-json", help="word-speaker JSON with segments")
    group.add_argument("--rttm", help="predicted diarization RTTM")
    parser.add_argument("--asr-json", help="ASR segments JSON (required with --rttm)")
    parser.add_argument("--window", action="append", type=float, default=[],
                        help="tcpWER window seconds (default 30 and 60)")
    parser.add_argument("--out", help="write the metrics JSON here")
    parser.add_argument(
        "--counts-json",
        help="JSON list of [truth, predicted] speaker counts for SCA/MAE only",
    )
    args = parser.parse_args()

    if args.counts_json:
        pairs = [
            (int(truth), int(pred))
            for truth, pred in json.loads(
                Path(args.counts_json).read_text(encoding="utf-8")
            )
        ]
        print(json.dumps(_round(speaker_count_metrics(pairs)), indent=2))
        return 0

    ref_words = _ref_words(json.loads(Path(args.ref_json).read_text(encoding="utf-8")))
    if args.hyp_json:
        payload = json.loads(Path(args.hyp_json).read_text(encoding="utf-8"))
        segments = payload.get("segments", payload) if isinstance(payload, dict) else payload
        hyp_words = _words_from_segments(segments)
    else:
        if not args.asr_json:
            parser.error("--asr-json is required with --rttm")
        diar = []
        for line in Path(args.rttm).read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) >= 8 and fields[0].upper() == "SPEAKER":
                start = float(fields[3])
                diar.append(
                    {
                        "start": start,
                        "end": start + float(fields[4]),
                        "speaker": fields[7],
                    }
                )
        asr = json.loads(Path(args.asr_json).read_text(encoding="utf-8"))
        if isinstance(asr, dict):
            asr = asr.get("segments") or asr.get("asr") or []
        hyp_words = _merge_words(asr, diar)

    windows = args.window or [30.0, 60.0]
    result = _round(evaluate(ref_words, hyp_words, windows))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
