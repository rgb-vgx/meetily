#!/usr/bin/env python3
"""Run DiariZen meeting-base on hard benchmark clips."""
import sys, time
from pathlib import Path
import wave, numpy as np
from diarizen.pipelines.inference import DiariZenPipeline

MODEL='BUT-FIT/diarizen-meeting-base'
ROOT=Path('/mnt/data/work/test/meetily')
OUT=ROOT/'benchmark/results/diarization/diarizen_meeting'
OUT.mkdir(parents=True,exist_ok=True)
CLIPS=[
 ('stress10','test/synthetic/diar-bench/clips/stress10.wav'),
 ('complex_stress','test/synthetic/diar-bench/complex/complex_stress.wav'),
]
print('loading',MODEL,flush=True)
pipeline=DiariZenPipeline.from_pretrained(MODEL)
print('loaded',flush=True)
for cid,rel in CLIPS:
    wav=str(ROOT/rel); t=time.time(); result=pipeline(wav); elapsed=time.time()-t
    lines=[]
    for turn,_,speaker in result.itertracks(yield_label=True):
        dur=float(turn.end)-float(turn.start)
        if dur>0: lines.append(f"SPEAKER {cid} 1 {float(turn.start):.3f} {dur:.3f} <NA> <NA> {speaker} <NA> <NA>")
    (OUT/f'{cid}.rttm').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(cid,len(lines),'segments',len({s for _,_,s in result.itertracks(yield_label=True)}),'speakers',round(elapsed,1),'s',flush=True)
