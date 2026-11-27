#!/usr/bin/env python3
import json,re,sys,time,unicodedata
from pathlib import Path
sys.path.insert(0,'/mnt/data/work/test/meetily/tools/diar-web')
import torch
from qwen_asr import Qwen3ASRModel
ROOT=Path('/mnt/data/work/test/meetily')
MODEL=Path('/mnt/data/models/qwen3-asr-0.6b')
OUT=ROOT/'benchmark/results/asr'; OUT.mkdir(parents=True,exist_ok=True)
def norm(t):
 t=unicodedata.normalize('NFC',t).lower(); t=re.sub(r'[^\w\s]',' ',t,flags=re.UNICODE); return re.sub(r'\s+',' ',t).strip()
def wer(r,h):
 r=norm(r).split(); h=norm(h).split(); prev=list(range(len(h)+1))
 for i,rw in enumerate(r,1):
  cur=[i]
  for j,hw in enumerate(h,1): cur.append(min(cur[j-1]+1,prev[j]+1,prev[j-1]+(rw!=hw)))
  prev=cur
 return prev[-1]/max(1,len(r))
ref=' '.join(x['text'] for x in json.loads((ROOT/'test/synthetic/diar-bench/clips/stress10.json').read_text(encoding='utf-8'))['lines'])
t=time.time(); model=Qwen3ASRModel.from_pretrained(str(MODEL),dtype=torch.bfloat16,device_map='cuda:0',max_new_tokens=4096); load=time.time()-t
t=time.time(); results=model.transcribe(audio=str(ROOT/'test/synthetic/diar-bench/clips/stress10.wav'),language=None); elapsed=time.time()-t
text=results[0].text.strip(); (OUT/'qwen3_asr_stress10.txt').write_text(text,encoding='utf-8')
summary={'model':'Qwen3-ASR-0.6B','load_s':round(load,1),'asr_s':round(elapsed,1),'rtf':round(elapsed/206.3,3),'chars':len(text),'wer_pct':round(wer(ref,text)*100,1),'language':getattr(results[0],'language',None)}
(OUT/'qwen3_asr.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(summary); print(text[:300])
