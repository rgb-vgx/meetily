#!/usr/bin/env python3
import json,re,unicodedata
from pathlib import Path
ROOT=Path('/mnt/data/work/test/meetily')
spec=json.loads((ROOT/'benchmark/suites/entities.json').read_text(encoding='utf-8'))
ref=' '.join(x['text'] for x in json.loads((ROOT/spec['reference']).read_text(encoding='utf-8'))['lines'])
hyp=(ROOT/'benchmark/results/asr/largev3_stress10.txt').read_text(encoding='utf-8')
def norm(t):
 t=unicodedata.normalize('NFC',t).lower(); t=re.sub(r'[^\w\s%]',' ',t,flags=re.UNICODE); return re.sub(r'\s+',' ',t).strip()
def has(forms,text):
 text=norm(text); return any(norm(f) in text for f in forms)
rows=[]
for section in ('terms','numbers_dates','action_items'):
    for name,forms in spec[section]:
        exp=has(forms,ref); got=has(forms,hyp)
        rows.append({'section':section,'name':name,'in_reference':exp,'found':got})
out=ROOT/'benchmark/results/asr/entities.json'; out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
for section in ('terms','numbers_dates','action_items'):
    s=[r for r in rows if r['section']==section and r['in_reference']]
    found=sum(1 for r in s if r['found'])
    print(section,found,'/',len(s),round(found/max(1,len(s))*100,1),'%')
print('missed:')
for r in rows:
    if r['in_reference'] and not r['found']: print(' ',r['section'],r['name'])
