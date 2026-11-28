#!/usr/bin/env python3
"""Persistent pyannote worker for live shadow correction.

Reads one JSON request per line from stdin:
    {"id": 1, "audio": "/tmp/window.wav", "offset": 12.5, "num_speakers": 6}
and answers with one JSON line:
    {"id": 1, "segments": [{"start": 12.9, "end": 15.2, "speaker": "SPEAKER_00"}]}

Times are absolute (offset already applied). The pipeline stays loaded so each
40 s window costs about a second on GPU.
"""

from __future__ import annotations

import json
import os
import sys

MODEL = os.environ.get("PYANNOTE_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
DEVICE = os.environ.get("PYANNOTE_DIARIZATION_DEVICE", "cuda")


def main() -> int:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(MODEL, token=token)
    import torch

    if DEVICE:
        if DEVICE.startswith("cuda") and not torch.cuda.is_available():
            print("cuda unavailable, using cpu", file=sys.stderr)
        else:
            pipeline.to(torch.device(DEVICE))
    print(json.dumps({"type": "ready", "model": MODEL}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        request_id = request.get("id")
        path = request.get("audio")
        offset = float(request.get("offset") or 0.0)
        if not path:
            print(json.dumps({"id": request_id, "error": "missing audio"}), flush=True)
            continue
        try:
            result = pipeline(path, num_speakers=request.get("num_speakers"))
            annotation = getattr(result, "speaker_diarization", None)
            if annotation is None:
                annotation = getattr(result, "exclusive_speaker_diarization", None)
            if annotation is None:
                annotation = result
            segments = []
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                start = offset + float(turn.start)
                end = offset + float(turn.end)
                if end > start:
                    segments.append(
                        {"start": round(start, 3), "end": round(end, 3), "speaker": str(speaker)}
                    )
            print(json.dumps({"id": request_id, "segments": segments}), flush=True)
        except Exception as error:  # noqa: BLE001 - report and keep serving
            print(json.dumps({"id": request_id, "error": str(error)[:300]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
