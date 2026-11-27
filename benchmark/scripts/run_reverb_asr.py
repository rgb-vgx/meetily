#!/usr/bin/env python3
import json, re, subprocess, sys, time, unicodedata, wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
sys.path.insert(0,'/mnt/data/work/test/meetily/tools/diar-web')
from glossary import Glossary
ROOT=Path('/mnt/data/work/test/meetily'); OUT=ROOT/'benchmark/results/asr'
CLIPS=[('stress10_reverb','test/synthetic/acoustic/stress10_reverb.wav','test/synthetic/acoustic/stress10_reverb.json'),('vi_4spk_noisy_reverb','test/synthetic/acoustic/vi_4spk_noisy_reverb.wav','test/synthetic/diar-bench/gt_noisy.txt')]
def norm(t):
 t=unicodedata.normalize('NFC',t).lower(); t=re.sub(r'[^\w\s]',' ',t,flags=re.UNICODE); return re.sub(r'\s+',' ',t).strip()
def wer(r,h):
 r=norm(r).split(); h=norm(h).split(); prev=list(range(len(h)+1))
 for i,rw in enumerate(r,1):
  cur=[i]
  for j,hw in enumerate(h,1): cur.append(min(cur[j-1]+1,prev[j]+1,prev[j-1]+(rw!=hw)))
  prev=cur
 return prev[-1]/max(1,len(r))
def ref(rel):
 if rel.endswith('.json'): return ' '.join(x['text'] for x in json.loads((ROOT/rel).read_text(encoding='utf-8'))['lines'])
 return (ROOT/rel).read_text(encoding='utf-8')
def read(rel):
 with wave.open(str(ROOT/rel),'rb') as w: sr=w.getframerate(); ch=w.getnchannels(); a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
 if ch>1: a=a.reshape(-1,ch).mean(axis=1)
 return a,sr
g=Glossary.load(str(ROOT/'tools/diar-web/glossary.json')); rows=[]
for cid,arel,rrel in CLIPS:
 a,sr=read(arel); r=ref(rrel); dur=a.size/sr
 for name,mid in [('large-v3','Systran/faster-whisper-large-v3'),('PhoWhisper-large','kiendt/PhoWhisper-large-ct2')]:
  m=WhisperModel(mid,device='cuda',compute_type='float16'); t=time.time(); segs,_=m.transcribe(a,language='vi',vad_filter=True,beam_size=5,condition_on_previous_text=False); text=' '.join(s.text.strip() for s in segs).strip(); el=time.time()-t
  corr=g.apply(text); rows.append({'clip':cid,'model':name,'duration_s':round(dur,1),'asr_s':round(el,1),'rtf':round(el/dur,3),'wer_raw_pct':round(wer(r,text)*100,1),'wer_glossary_pct':round(wer(r,corr)*100,1),'chars':len(corr)})
  print(rows[-1],flush=True)
 p=subprocess.run(['/home/thuyetmt/.local/share/nemo-speech/bin/nemo-speech','transcribe',str(ROOT/arel),'--model','nemotron-3.5','--language','vi-VN','--format','json','--device','cuda'],capture_output=True,text=True,timeout=600)
 if p.returncode==0:
  text=json.loads(p.stdout).get('text',''); corr=g.apply(text); rows.append({'clip':cid,'model':'Nemotron-3.5-ASR-0.6B','duration_s':round(dur,1),'wer_raw_pct':round(wer(r,text)*100,1),'wer_glossary_pct':round(wer(r,corr)*100,1),'chars':len(corr)})
  print(rows[-1],flush=True)
(OUT/'reverb.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
