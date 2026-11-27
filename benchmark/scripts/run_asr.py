#!/usr/bin/env python3
"""ASR benchmark: large-v3, PhoWhisper, Nemotron-3.5 (CLI)."""
import json, re, subprocess, sys, time, unicodedata, wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel

ROOT=Path('/mnt/data/work/test/meetily')
sys.path.insert(0,str(ROOT/'tools/diar-web'))
from glossary import Glossary

OUT=ROOT/'benchmark/results/asr'; OUT.mkdir(parents=True,exist_ok=True)
CLIPS={
 'vi_94':('test/synthetic/diar-bench/clips/vi_94.wav','/tmp/vi_94_gt.txt'),
 'vi_3spk_90':('test/synthetic/diar-bench/clips/vi_3spk_90.wav','test/synthetic/diar-bench/gt_clean.txt'),
 'vi_4spk_noisy_90':('test/synthetic/diar-bench/clips/vi_4spk_noisy_90.wav','test/synthetic/diar-bench/gt_noisy.txt'),
 'stress10':('test/synthetic/diar-bench/clips/stress10.wav','test/synthetic/diar-bench/clips/stress10.json'),
}
SILENCE=[('silence','test/synthetic/extras/silence.wav'),('noise','test/synthetic/extras/noise.wav')]
MODELS={
 'large-v3':'Systran/faster-whisper-large-v3',
 'PhoWhisper-large':'kiendt/PhoWhisper-large-ct2',
}
TERMS=['meeting note','Nemotron','Whisper','LiteLLM','Ollama','Meetily','GPU','API','diarization','transcript','service']

def norm(t):
    t=unicodedata.normalize('NFC',t).lower(); t=re.sub(r'[^\w\s]',' ',t,flags=re.UNICODE); return re.sub(r'\s+',' ',t).strip()
def wer(r,h):
    r=norm(r).split(); h=norm(h).split(); prev=list(range(len(h)+1))
    for i,rw in enumerate(r,1):
        cur=[i]
        for j,hw in enumerate(h,1): cur.append(min(cur[j-1]+1,prev[j]+1,prev[j-1]+(rw!=hw)))
        prev=cur
    return prev[-1]/max(1,len(r))
def term_recall(ref,hyp):
    r=norm(ref); h=norm(hyp); exp=[t for t in TERMS if norm(t) in r]
    if not exp: return 0,0,1.0
    found=sum(1 for t in exp if norm(t) in h); return found,len(exp),found/len(exp)
def read_wav(rel):
    with wave.open(str(ROOT/rel),'rb') as w:
        sr=w.getframerate(); ch=w.getnchannels(); a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
    if ch>1: a=a.reshape(-1,ch).mean(axis=1)
    return a,sr
def reference(rel):
    if rel.endswith('.json'):
        d=json.loads((ROOT/rel).read_text(encoding='utf-8')); return ' '.join(x['text'] for x in d['lines'])
    return (ROOT/rel).read_text(encoding='utf-8')
def nemo_transcribe(path, language='vi-VN'):
    out=OUT/f'nemo35_{Path(path).stem}.json'
    t=time.time()
    p=subprocess.run(['/home/thuyetmt/.local/share/nemo-speech/bin/nemo-speech','transcribe',str(ROOT/path),'--model','nemotron-3.5','--language',language,'--format','json','--device','cuda'],capture_output=True,text=True,timeout=600)
    elapsed=time.time()-t
    if p.returncode!=0: raise RuntimeError(p.stderr[-500:])
    d=json.loads(p.stdout); out.write_text(p.stdout,encoding='utf-8')
    return d.get('text',''),elapsed

glossary=Glossary.load(str(ROOT/'tools/diar-web/glossary.json'))
results=[]
for cid,(audio_rel,ref_rel) in CLIPS.items():
    audio,sr=read_wav(audio_rel); ref=reference(ref_rel); dur=audio.size/sr
    for name,mid in MODELS.items():
        t=time.time(); model=WhisperModel(mid,device='cuda',compute_type='float16'); load=time.time()-t
        t=time.time(); segs,_=model.transcribe(audio,language='vi',vad_filter=True,beam_size=5,condition_on_previous_text=False); text=' '.join(s.text.strip() for s in segs).strip(); asr_t=time.time()-t
        corr=glossary.apply(text); found,exp,rec=term_recall(ref,corr)
        results.append({'clip':cid,'model':name,'duration_s':round(dur,1),'load_s':round(load,1),'asr_s':round(asr_t,1),'rtf':round(asr_t/dur,3),'wer_raw_pct':round(wer(ref,text)*100,1),'wer_glossary_pct':round(wer(ref,corr)*100,1),'term_recall':f'{found}/{exp}','term_recall_pct':round(rec*100,1),'chars':len(corr)})
        print(cid,name,results[-1],flush=True)
    text,elapsed=nemo_transcribe(audio_rel); corr=glossary.apply(text); found,exp,rec=term_recall(ref,corr)
    results.append({'clip':cid,'model':'Nemotron-3.5-ASR-0.6B','duration_s':round(dur,1),'asr_s':round(elapsed,1),'rtf':round(elapsed/dur,3),'wer_raw_pct':round(wer(ref,text)*100,1),'wer_glossary_pct':round(wer(ref,corr)*100,1),'term_recall':f'{found}/{exp}','term_recall_pct':round(rec*100,1),'chars':len(corr)})
    print(cid,'Nemotron-3.5',results[-1],flush=True)
# hallucination
for cid,rel in SILENCE:
    audio,sr=read_wav(rel); dur=audio.size/sr
    for name,mid in MODELS.items():
        model=WhisperModel(mid,device='cuda',compute_type='float16')
        segs,_=model.transcribe(audio,language='vi',vad_filter=True,beam_size=5,condition_on_previous_text=False)
        text=' '.join(s.text.strip() for s in segs).strip()
        results.append({'clip':cid,'model':name,'duration_s':round(dur,1),'chars':len(text),'text':text[:120]})
    text,_=nemo_transcribe(rel); results.append({'clip':cid,'model':'Nemotron-3.5-ASR-0.6B','duration_s':round(dur,1),'chars':len(text),'text':text[:120]})
(OUT/'asr.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
print('written',OUT/'asr.json')
