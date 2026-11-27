#!/usr/bin/env python3
"""Evaluate diarization RTTM outputs with pyannote.metrics."""
import json, re
from pathlib import Path
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

ROOT=Path('/mnt/data/work/test/meetily')
BASE=ROOT/'benchmark/results/diarization'
REFROOT=ROOT/'test/synthetic'
REFS={
 'vi_94':REFROOT/'diar-bench/clips/vi_94.rttm',
 'vi_3spk_90':REFROOT/'diar-bench/clips/vi_3spk_90.rttm',
 'vi_4spk_noisy_90':REFROOT/'diar-bench/clips/vi_4spk_noisy_90.rttm',
 'vi_4spk_fast_70':REFROOT/'diar-bench/clips/vi_4spk_fast_70.rttm',
 'stress10':REFROOT/'diar-bench/clips/stress10.rttm',
 'complex_stress':REFROOT/'diar-bench/complex/complex_stress.rttm',
 'ES2011a_300':REFROOT/'diar-bench/clips/ES2011a_300.rttm',
 'ES2011b_300':REFROOT/'diar-bench/clips/ES2011b_300.rttm',
 'stress10_reverb':REFROOT/'acoustic/stress10_reverb.rttm',
 'vi_4spk_noisy_reverb':REFROOT/'acoustic/vi_4spk_noisy_reverb.rttm',
}
DURATION={'vi_94':94.1,'vi_3spk_90':48.3,'vi_4spk_noisy_90':38.9,'vi_4spk_fast_70':18.0,'stress10':206.3,'complex_stress':192.8,'ES2011a_300':300.0,'ES2011b_300':300.0,'stress10_reverb':206.3,'vi_4spk_noisy_reverb':38.9}
MODELS=['nemotron','diarizen_meeting','diarizen_large','sortformer','moss','moss_local']

def load(path):
    ann=Annotation(uri='x')
    for line in Path(path).read_text(errors='replace').splitlines():
        f=line.split()
        if len(f)>=8 and f[0].upper()=='SPEAKER':
            start=float(f[3]); dur=float(f[4])
            if dur>0: ann[Segment(start,start+dur)]=f[7]
    return ann

rows=[]; summary={}
for model in MODELS:
    per=[]; agg=DiarizationErrorRate(collar=0.25,skip_overlap=False)
    for cid,refp in REFS.items():
        hyp=BASE/model/f'{cid}.rttm'
        if not hyp.exists() or hyp.stat().st_size==0: continue
        ref=load(refp); pred=load(hyp)
        metric=DiarizationErrorRate(collar=0.25,skip_overlap=False)
        der=metric(ref,pred); acc=metric.accumulated_; total=acc['total'] or 1
        rows.append({'model':model,'clip':cid,'ref_speakers':len(ref.labels()),'pred_speakers':len(pred.labels()),'der_pct':round(der*100,2),'miss_pct':round(acc['missed detection']/total*100,2),'fa_pct':round(acc['false alarm']/total*100,2),'confusion_pct':round(acc['confusion']/total*100,2)})
        agg(ref,pred); per.append(der)
    if per:
        a=agg.accumulated_; total=a['total'] or 1
        summary[model]={'weighted_der_pct':round((a['missed detection']+a['false alarm']+a['confusion'])/total*100,2),'macro_der_pct':round(sum(per)/len(per)*100,2),'clips':len(per),'miss_pct':round(a['missed detection']/total*100,2),'fa_pct':round(a['false alarm']/total*100,2),'confusion_pct':round(a['confusion']/total*100,2)}
out=ROOT/'benchmark/results/diarization/der.json'
out.write_text(json.dumps({'rows':rows,'summary':summary},ensure_ascii=False,indent=2),encoding='utf-8')
print('| Model | Weighted DER | Macro DER | Miss | FA | Confusion |')
print('|---|---|---|---|---|---|')
for m,s in summary.items(): print(f"| {m} | {s['weighted_der_pct']}% | {s['macro_der_pct']}% | {s['miss_pct']}% | {s['fa_pct']}% | {s['confusion_pct']}% |")
print('\nper clip:')
for r in rows: print(r)
