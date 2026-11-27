#!/usr/bin/env python3
"""Cross-session enrollment score on real session recordings.

Only scores are emitted; no transcripts/audio content.
"""
import asyncio, json, sys, wave
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/data/work/test/meetily')
sys.path.insert(0,str(ROOT/'tools/diar-web'))
from audio_ring import AudioRing
from embedding_client import EmbeddingClient
from speaker_linker import SpeakerLinker, LinkerConfig
from enrollment import EnrollmentStore
from test_complex import run_diar

LIMIT=120
store=EnrollmentStore(str(ROOT/'test/private/enrollments.resnet34.bak.json'))
rows=[]

def read(path):
    with wave.open(str(path),'rb') as w:
        sr=w.getframerate(); ch=w.getnchannels(); n=w.getnframes()
        a=np.frombuffer(w.readframes(min(n,LIMIT*sr)),dtype='<i2').astype(np.float32)/32768.0
    if ch>1: a=a.reshape(-1,ch).mean(axis=1)
    return a,sr

async def main():
    c=EmbeddingClient('/tmp/pyannote-venv/bin/python',str(ROOT/'tools/diar-web/embed_helper.py'),'pyannote/wespeaker-voxceleb-resnet34-LM','cpu','pyannote')
    if not await c.start(timeout=120): raise SystemExit('embedding failed')
    for path in sorted((ROOT/'test/private/recordings').glob('*.wav')):
        if path.stat().st_size < 100_000: continue
        a,sr=read(path)
        if a.size < sr*3: continue
        d=run_diar(a); ring=AudioRing(max_seconds=180); ring.append(a)
        linker=SpeakerLinker(c.embed,LinkerConfig(stable_lag_s=1.5)); out=await linker.label(d,ring,final=True)
        ident_scores=[]
        for identity,centroid in sorted(linker.bank.items()):
            scores=sorted(((max(float(np.dot(centroid,v)) for v in vs),name) for name,vs in store.speakers.items()),reverse=True)
            ident_scores.append({'identity':identity,'best':scores[0][1],'score':round(scores[0][0],3),'second':scores[1][0] if len(scores)>1 else 0})
        rows.append({'file':path.name,'duration_s':round(a.size/sr,1),'identities':len(linker.bank),'identities_scores':ident_scores})
        names=[]
        for x in ident_scores:
            if x['score']>=0.55 and (len(ident_scores)==1 or x['score']-x['second']>=0.08): names.append(x['best'])
        print(path.name,'ids',len(linker.bank),'names',sorted(set(names)),flush=True)
    await c.close()

asyncio.run(main())
out=ROOT/'benchmark/results/pipeline/cross_session.json'; out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print('written',out)
