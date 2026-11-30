#!/usr/bin/env python3
"""Offline NeMo MSDD/TS-VAD diarization worker.

Run with a NeMo 2.6 venv (NeMo 3.0 removed EncDecDiarLabelModel/MSDD):

    ~/.local/share/meetily-msdd-venv/bin/python msdd_diarize.py \
        --audio meeting.wav --num-speakers 10

The worker prints one ``RESULT {"segments": [...]}`` line on stdout so the
Meetily service can parse it like the pyannote/DiariZen workers. NeMo progress
and logging may appear on stdout/stderr; only the RESULT line is consumed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from nemo.collections.asr.models.msdd_models import NeuralDiarizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=20)
    parser.add_argument("--model", default="diar_msdd_telephonic")
    parser.add_argument("--vad-model", default="vad_multilingual_marblenet")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    max_speakers = args.max_speakers or args.num_speakers or 20
    started = time.time()
    diarizer = NeuralDiarizer.from_pretrained(
        args.model,
        vad_model_name=args.vad_model,
        map_location=args.device,
    )
    annotation = diarizer(
        args.audio,
        num_speakers=args.num_speakers,
        max_speakers=max_speakers,
        out_dir=args.out_dir,
        verbose=False,
    )
    if annotation is None:
        raise RuntimeError("MSDD returned no annotation")

    labels = sorted({label for _, _, label in annotation.itertracks(yield_label=True)})
    identity = {label: index + 1 for index, label in enumerate(labels)}
    segments = []
    for segment, _, label in annotation.itertracks(yield_label=True):
        start = float(segment.start)
        end = float(segment.end)
        if end <= start:
            continue
        segments.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "speaker": identity[label],
            }
        )
    segments.sort(key=lambda item: (item["start"], item["end"]))
    payload = {
        "segments": segments,
        "speakers": len(labels),
        "elapsed_s": round(time.time() - started, 1),
        "model": args.model,
    }
    print("RESULT " + json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001 - report to the service
        print(f"ERROR {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
