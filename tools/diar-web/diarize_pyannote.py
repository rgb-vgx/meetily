#!/usr/bin/env python3
"""Run pyannote speaker-diarization-3.1 on a 16 kHz mono WAV.

Prints one line ``RESULT {json}`` on stdout so the web server can parse it even
when the pipeline writes progress information elsewhere.

The pipeline checkpoint is gated on Hugging Face: set ``HF_TOKEN`` on the
machine and accept the model terms once. Nothing is downloaded unless missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

MODEL = os.environ.get("PYANNOTE_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default=os.environ.get("PYANNOTE_DIARIZATION_DEVICE", "cuda"))
    parser.add_argument("--num-speakers", type=int, default=None,
                        help="Known speaker count; avoids clustering mistakes")
    parser.add_argument("--clustering-threshold", type=float, default=None,
                        help="Agglomerative clustering threshold (higher splits more)")
    args = parser.parse_args()

    from pyannote.audio import Pipeline

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
    pipeline = Pipeline.from_pretrained(args.model, token=token)
    if args.clustering_threshold is not None:
        pipeline = pipeline.instantiate(
            {"clustering": {"threshold": float(args.clustering_threshold)}}
        )

    import torch

    if args.device:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            print("cuda unavailable, falling back to cpu", file=sys.stderr)
        else:
            pipeline.to(torch.device(args.device))

    result = pipeline(args.audio, num_speakers=args.num_speakers)
    # pyannote.audio 4.x returns DiarizeOutput; 3.x returns an Annotation.
    annotation = getattr(result, "speaker_diarization", None)
    if annotation is None:
        annotation = getattr(result, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = result

    labels = {}
    segments = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        start = float(turn.start)
        end = float(turn.end)
        if end <= start:
            continue
        labels.setdefault(speaker, len(labels) + 1)
        segments.append(
            {"start": round(start, 3), "end": round(end, 3), "speaker": labels[speaker]}
        )
    segments.sort(key=lambda item: (item["start"], item["end"]))
    print("RESULT " + json.dumps({"segments": segments, "speakers": len(labels)}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001
        print(f"ERROR {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
