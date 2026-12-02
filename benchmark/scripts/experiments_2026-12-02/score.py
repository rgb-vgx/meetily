import json, sys
from pathlib import Path
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

REF = Path("/mnt/data/work/test/meetily/test/synthetic/diar-bench/clips")
OUT = Path("/tmp/exp_diar")
CLIPS = ["vi_5spk_overlap_100", "vi_94", "stress10", "ES2011a_300"]
SYSTEMS = sys.argv[1:] or ["nemo", "pyannote", "fused2"]

def load(path):
    ann = Annotation(uri="x")
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            s = float(f[3]); d = float(f[4])
            if d > 0:
                ann[Segment(s, s+d)] = f[7]
    return ann

rows = []
for system in SYSTEMS:
    per = []
    agg = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    for clip in CLIPS:
        hyp_path = OUT / f"{system}_{clip}.rttm"
        if not hyp_path.exists() or hyp_path.stat().st_size == 0:
            continue
        ref = load(REF / f"{clip}.rttm"); pred = load(hyp_path)
        metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
        der = metric(ref, pred); acc = metric.accumulated_; total = acc["total"] or 1
        rows.append({"system": system, "clip": clip,
                     "ref_speakers": len(ref.labels()), "pred_speakers": len(pred.labels()),
                     "der_pct": round(der*100, 2),
                     "spk_err": len(pred.labels()) - len(ref.labels())})
        agg(ref, pred); per.append(der)
    if per:
        a = agg.accumulated_; total = a["total"] or 1
        print(f"{system:10} weighted DER {((a['missed detection']+a['false alarm']+a['confusion'])/total*100):6.2f}%  "
              f"macro {sum(per)/len(per)*100:6.2f}%  clips={len(per)}  "
              f"spk err total={sum(r['spk_err'] for r in rows if r['system']==system)}")
for r in rows:
    print(f"  {r['system']:10} {r['clip']:22} ref={r['ref_speakers']:2} pred={r['pred_speakers']:2} "
          f"DER={r['der_pct']:6.2f}%  dSpk={r['spk_err']:+d}")
(OUT/"der_results.json").write_text(json.dumps(rows, indent=2))
