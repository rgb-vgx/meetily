#!/usr/bin/env python3
"""Run local MOSS-Transcribe-Diarize on hard clips."""
import json,sys,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize import parse_transcript
from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription, resolve_device

MODEL='/mnt/data/models/moss-transcribe-diarize'
ROOT=Path('/mnt/data/work/test/meetily')
OUT=ROOT/'benchmark/results/diarization/moss_local'; OUT.mkdir(parents=True,exist_ok=True)
CLIPS=[('stress10','test/synthetic/diar-bench/clips/stress10.wav'),('complex_stress','test/synthetic/diar-bench/complex/complex_stress.wav')]
device=resolve_device('auto'); dtype=torch.bfloat16 if device.type=='cuda' else torch.float32
print('device',device,'dtype',dtype,flush=True)
model=AutoModelForCausalLM.from_pretrained(MODEL,trust_remote_code=True,dtype='auto',attn_implementation='sdpa').to(dtype=dtype).to(device).eval()
processor=AutoProcessor.from_pretrained(MODEL,trust_remote_code=True)
print('loaded',flush=True)
for cid,rel in CLIPS:
    t=time.time(); result=generate_transcription(model,processor,build_transcription_messages(str(ROOT/rel)),max_new_tokens=12000,do_sample=False,device=device,dtype=dtype); elapsed=time.time()-t
    text=result['text']; segs=parse_transcript(text)
    lines=[]
    for s in segs:
        dur=float(s.end)-float(s.start)
        if dur>0: lines.append(f'SPEAKER {cid} 1 {float(s.start):.3f} {dur:.3f} <NA> <NA> {s.speaker} <NA> <NA>')
    (OUT/f'{cid}.rttm').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/f'{cid}.txt').write_text(text,encoding='utf-8')
    print(cid,len(segs),'segments',len({s.speaker for s in segs}),'speakers',round(elapsed,1),'s',flush=True)
