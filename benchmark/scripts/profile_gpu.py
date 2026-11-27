#!/usr/bin/env python3
import asyncio, json, subprocess, sys, threading, time, wave
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/data/work/test/meetily')
sys.path.insert(0,str(ROOT/'tools/diar-web'))
from test_complex import run_diar, run_asr
from audio_ring import AudioRing
from embedding_client import EmbeddingClient

with wave.open(str(ROOT/'test/synthetic/diar-bench/clips/stress10.wav'),'rb') as w:
    sr=w.getframerate(); audio=np.frombuffer(w.readframes(min(w.getnframes(),20*sr)),dtype='<i2').astype(np.float32)/32768.0

peak={'mem':0,'util':0}; stop=False
def sample():
    global stop
    p=subprocess.Popen(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits','-l','1'],stdout=subprocess.PIPE,text=True)
    for line in p.stdout:
        if stop: break
        try:
            mem,util=[int(x.strip()) for x in line.split(',')[:2]]
            peak['mem']=max(peak['mem'],mem); peak['util']=max(peak['util'],util)
        except Exception: pass
    p.terminate()
threading.Thread(target=sample,daemon=True).start()

async def main():
    t=time.time()
    diar_task=asyncio.to_thread(run_diar,audio)
    asr_task=asyncio.to_thread(run_asr,audio)
    d,w=await asyncio.gather(diar_task,asr_task)
    c=EmbeddingClient('/tmp/pyannote-venv/bin/python',str(ROOT/'tools/diar-web/embed_helper.py'),'pyannote/wespeaker-voxceleb-resnet34-LM','cpu','pyannote')
    await c.start(120)
    ring=AudioRing(max_seconds=30); ring.append(audio)
    for s in d[:5]:
        await c.embed(ring.slice(s['start'],s['end']))
    await c.close()
    print('diar',len(d),'asr',len(w),'wall_s',round(time.time()-t,1))
    print('peak',peak)

asyncio.run(main())
stop=True
out=ROOT/'benchmark/results/pipeline/gpu_profile.json'
out.write_text(json.dumps({'audio_s':20,'peak_memory_mb':peak['mem'],'peak_util_pct':peak['util'],'note':'diar + large-v3 ASR + ResNet34 embeddings; 20 s stress10 clip'},ensure_ascii=False,indent=2),encoding='utf-8')
print('written',out)
