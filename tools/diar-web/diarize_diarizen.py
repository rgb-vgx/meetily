#!/usr/bin/env python3
"""Run DiariZen (BUT-FIT) on a 16 kHz mono WAV and print ``RESULT {json}``.

Needs the DiariZen environment, e.g. ``/tmp/diarizen-venv`` in the local demo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

MODEL = os.environ.get("DIARIZEN_MODEL", "BUT-FIT/diarizen-meeting-base")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    from diarizen.pipelines.inference import DiariZenPipeline

    pipeline = DiariZenPipeline.from_pretrained(args.model)
    annotation = pipeline(args.audio)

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
