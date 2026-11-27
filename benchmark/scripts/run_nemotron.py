#!/usr/bin/env python3
"""Run current Nemotron-3 diarization helper on benchmark audio, write RTTM."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, '/mnt/data/work/test/meetily/tools/diar-web')
from test_complex import run_diar

ROOT=Path('/mnt/data/work/test/meetily')
OUT=ROOT/'benchmark/results/diarization/nemotron'
OUT.mkdir(parents=True,exist_ok=True)
CLIPS=[
 ('vi_94','test/synthetic/diar-bench/clips/vi_94.wav'),
 ('vi_3spk_90','test/synthetic/diar-bench/clips/vi_3spk_90.wav'),
 ('vi_4spk_noisy_90','test/synthetic/diar-bench/clips/vi_4spk_noisy_90.wav'),
 ('vi_4spk_fast_70','test/synthetic/diar-bench/clips/vi_4spk_fast_70.wav'),
 ('stress10','test/synthetic/diar-bench/clips/stress10.wav'),
 ('complex_stress','test/synthetic/diar-bench/complex/complex_stress.wav'),
 ('ES2011a_300','test/synthetic/diar-bench/clips/ES2011a_300.wav'),
 ('ES2011b_300','test/synthetic/diar-bench/clips/ES2011b_300.wav'),
]
import wave, numpy as np
meta={}
for cid,rel in CLIPS:
    p=ROOT/rel
    with wave.open(str(p),'rb') as w:
        sr=w.getframerate(); ch=w.getnchannels()
        a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
    if ch>1: a=a.reshape(-1,ch).mean(axis=1)
    t=time.time(); segs=run_diar(a); elapsed=time.time()-t
    lines=[]
    for s in segs:
        dur=float(s['end'])-float(s['start'])
        if dur>0:
            lines.append(f"SPEAKER {cid} 1 {float(s['start']):.3f} {dur:.3f} <NA> <NA> {s['speaker']} <NA> <NA>")
    (OUT/f'{cid}.rttm').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    meta[cid]={'segments':len(segs),'speakers':len({s['speaker'] for s in segs}),'elapsed_s':round(elapsed,2),'duration_s':round(a.size/sr,1)}
    print(cid,meta[cid],flush=True)
(OUT/'timing.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
