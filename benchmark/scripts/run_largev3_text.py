#!/usr/bin/env python3
import json,sys,wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
ROOT=Path('/mnt/data/work/test/meetily')
with wave.open(str(ROOT/'test/synthetic/diar-bench/clips/stress10.wav'),'rb') as w:
    a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
m=WhisperModel('Systran/faster-whisper-large-v3',device='cuda',compute_type='float16')
segs,_=m.transcribe(a,language='vi',vad_filter=True,beam_size=5,condition_on_previous_text=False)
text=' '.join(s.text.strip() for s in segs).strip()
(ROOT/'benchmark/results/asr/largev3_stress10.txt').write_text(text,encoding='utf-8')
print('chars',len(text)); print(text[:400])
