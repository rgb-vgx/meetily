#!/usr/bin/env python3
"""Score the RTTM files produced by compare_diarize_models.py with pyannote.metrics."""

from __future__ import annotations

import json
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

ROOT = Path("/mnt/data/work/test/meetily")
BASE = ROOT / "benchmark/results/diarization/compare"
REF_DIR = ROOT / "test/synthetic/diar-bench/clips"
MODELS = ("nemotron", "pyannote", "diarizen")


def load_rttm(path: Path) -> Annotation:
    annotation = Annotation(uri="x")
    for line in Path(path).read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0].upper() == "SPEAKER":
            start = float(fields[3])
            duration = float(fields[4])
            if duration > 0:
                annotation[Segment(start, start + duration)] = fields[7]
    return annotation


def main() -> int:
    clips = sorted({p.stem for p in BASE.glob("*/*.rttm")})
    rows = []
    summary = {}
    for model in MODELS:
        per_clip = []
        aggregate = DiarizationErrorRate(collar=0.25, skip_overlap=False)
        for clip in clips:
            hyp_path = BASE / model / f"{clip}.rttm"
            ref_path = REF_DIR / f"{clip}.rttm"
            if not hyp_path.exists() or not ref_path.exists():
                continue
            ref = load_rttm(ref_path)
            pred = load_rttm(hyp_path)
            metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
            der = metric(ref, pred)
            acc = metric.accumulated_
            total = acc["total"] or 1
            rows.append(
                {
                    "model": model,
                    "clip": clip,
                    "ref_speakers": len(ref.labels()),
                    "pred_speakers": len(pred.labels()),
                    "der_pct": round(der * 100, 2),
                    "miss_pct": round(acc["missed detection"] / total * 100, 2),
                    "fa_pct": round(acc["false alarm"] / total * 100, 2),
                    "confusion_pct": round(acc["confusion"] / total * 100, 2),
                }
            )
            aggregate(ref, pred)
            per_clip.append(der)
        if per_clip:
            acc = aggregate.accumulated_
            total = acc["total"] or 1
            summary[model] = {
                "weighted_der_pct": round(
                    (acc["missed detection"] + acc["false alarm"] + acc["confusion"])
                    / total
                    * 100,
                    2,
                ),
                "macro_der_pct": round(sum(per_clip) / len(per_clip) * 100, 2),
                "clips": len(per_clip),
            }

    out = ROOT / "benchmark/results/diarization/compare_der.json"
    out.write_text(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    print("| Model | Weighted DER | Macro DER | Clips |")
    print("|---|---|---|---|")
    for model, stats in summary.items():
        print(f"| {model} | {stats['weighted_der_pct']}% | {stats['macro_der_pct']}% | {stats['clips']} |")

    print("\n| Clip | Ref spk | Model | Pred spk | DER | Miss | FA | Confusion |")
    print("|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['clip']} | {row['ref_speakers']} | {row['model']} | {row['pred_speakers']} | "
            f"{row['der_pct']}% | {row['miss_pct']}% | {row['fa_pct']}% | {row['confusion_pct']}% |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
