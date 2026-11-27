#!/usr/bin/env python3
import asyncio,json,sys,wave
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/data/work/test/meetily')
sys.path.insert(0,str(ROOT/'tools/diar-web'))
from test_complex import run_asr, frame_metrics, purity_metrics, word_attribution
from server import merge_speakers
AUDIO=ROOT/'test/synthetic/diar-bench/clips/stress10.wav'
RTTM=ROOT/'benchmark/results/diarization/moss_local/stress10.rttm'
REF=ROOT/'test/synthetic/diar-bench/clips/stress10.rttm'
def load_rttm(p):
    rows=[]
    for line in Path(p).read_text().splitlines():
        f=line.split()
        if len(f)>=8: rows.append({'start':float(f[3]),'end':float(f[3])+float(f[4]),'speaker':f[7]})
    return rows
truth=load_rttm(REF); diar=load_rttm(RTTM)
with wave.open(str(ROOT/AUDIO),'rb') as w:
    audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
asr=run_asr(audio)
merged=merge_speakers({'diar':diar,'asr':asr})['asr']
frames=frame_metrics([(x['speaker'],x['start'],x['end']) for x in truth],diar,206.3)
purity=purity_metrics([(x['speaker'],x['start'],x['end']) for x in truth],diar)
words=word_attribution([(x['speaker'],x['start'],x['end']) for x in truth],merged)
summary={'diar_segments':len(diar),'pred_speakers':len({x['speaker'] for x in diar}),'der':round(frames['der']*100,1),'purity':round(purity['purity']*100,1),'word_attribution':round(words['accuracy']*100,1),'words_checked':words['words'],'asr_segments':len(asr)}
out=ROOT/'benchmark/results/pipeline/moss_largev3_stress10.json'; out.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
