#!/usr/bin/env python3
import asyncio, json, sys, wave, time
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/data/work/test/meetily')
sys.path.insert(0,str(ROOT/'tools/diar-web'))
from test_complex import run_diar, run_asr, link, frame_metrics, purity_metrics, word_attribution
from test_hard import reentry_stability
from server import merge_speakers
from speaker_linker import SpeakerLinker
import numpy as np

SRC=ROOT/'test/synthetic/diar-bench/clips/stress10.wav'
RTTM=ROOT/'test/synthetic/diar-bench/clips/stress10.rttm'
OUT=ROOT/'test/synthetic/long/stress10_20min.wav'
RESULT=ROOT/'benchmark/results/pipeline/long20_global.json'
with wave.open(str(SRC),'rb') as w:
    sr=w.getframerate(); audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
truth0=[]
for line in RTTM.read_text().splitlines():
    f=line.split()
    if len(f)>=8: truth0.append((f[7],float(f[3]),float(f[3])+float(f[4])))
REPEAT=6; GAP=2.0
chunks=[]; truth=[]; silences=[]; cursor=0.0
for i in range(REPEAT):
    offset=cursor
    chunks.append(audio)
    for label,start,end in truth0: truth.append((label,start+offset,end+offset))
    cursor += len(audio)/sr
    chunks.append(np.zeros(int(GAP*sr),dtype=np.float32)); silences.append((cursor,cursor+GAP)); cursor+=GAP
long_audio=np.concatenate(chunks)
with wave.open(str(OUT),'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((long_audio*32767).astype('<i2').tobytes())
with open(ROOT/'test/synthetic/long/stress10_20min.rttm','w') as h:
    for label,start,end in truth: h.write(f'SPEAKER long 1 {start:.3f} {end-start:.3f} <NA> <NA> {label} <NA> <NA>\n')
print('long audio',round(long_audio.size/sr,1),'s',len(truth),'turns',flush=True)
t=time.time(); diar=run_diar(long_audio); print('diar',len(diar),round(time.time()-t,1),flush=True)
t=time.time(); linked, linker=asyncio.run(link(diar,long_audio,return_linker=True)); print('link',len({s["speaker"] for s in linked if s["speaker"] is not None}),round(time.time()-t,1),flush=True)
t=time.time(); asr=run_asr(long_audio); print('asr',len(asr),round(time.time()-t,1),flush=True)
merged=merge_speakers({'diar':linked,'asr':asr})['asr']
# global offline re-clustering (oracle k=10 for MVP)
span_emb={(round(st,2),round(en,2)):e for slot,st,en,e,dur in linker.segment_embeddings}
items=[]
for s in linked:
    e=span_emb.get((round(float(s['start']),2),round(float(s['end']),2)))
    if e is not None and float(s['end'])-float(s['start'])>=1.0:
        items.append((s,e))
if items:
    X=np.stack([e for _,e in items]); labels,centers=SpeakerLinker._kmeans(X,10,seed=7)
    for (s,_),label in zip(items,labels): s['speaker']=int(label)+1
    merged=merge_speakers({'diar':linked,'asr':asr})['asr']
frames=frame_metrics(truth,linked,len(long_audio)/sr); purity=purity_metrics(truth,linked); words=word_attribution(truth,merged)
# note: metrics below are for global relabel
stable,reentry=reentry_stability(truth,merged,frames['mapping'])
sil_seg=sil_words=0
for e in merged:
    mid=(float(e['start'])+float(e['end']))/2
    if any(a<=mid<b for a,b in silences):
        sil_seg+=1; sil_words+=len(str(e.get('text','')).split())
summary={'duration_s':round(long_audio.size/sr,1),'truth_speakers':len({x[0] for x in truth}),'diar_segments':len(diar),'linked_identities':frames['pred_speakers'],'der':round(frames['der']*100,1),'accuracy':round(frames['accuracy']*100,1),'purity':round(purity['purity']*100,1),'ids_per_truth':round(purity['ids_per_truth'],2),'word_attribution':round(words['accuracy']*100,1),'words_checked':words['words'],'reentry_stability':round(stable*100,1),'silence_segments':sil_seg,'silence_words':sil_words}
RESULT.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
