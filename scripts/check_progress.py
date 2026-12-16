#!/usr/bin/env python3
"""Inspect stored outputs without importing any model packages."""
import argparse,json
from pathlib import Path
MODELS=['qwen3','deepseek','gptoss','olmo','ministral']
p=argparse.ArgumentParser()
p.add_argument('--mode',choices=['smoke','full'],default='smoke')
a=p.parse_args()
folder=Path('outputs/qs_smoke_v1' if a.mode=='smoke' else 'outputs/qs_v1')
expected=24 if a.mode=='smoke' else 2100
print(f'OUTPUT: {folder}  EXPECTED per model: {expected}')
for model in MODELS:
    path=folder/f'{model}.jsonl'
    if not path.exists():
        print(f'{model:11}  0/{expected}  (not started)');continue
    n=ok=parsed=truncated=0
    ids=set();duplicates=0
    with path.open(encoding='utf8') as f:
        for line in f:
            if not line.strip():continue
            r=json.loads(line);n+=1
            k=(r['sample_id'],r['seed'])
            if k in ids:duplicates+=1
            ids.add(k)
            parsed+=r.get('prediction') is not None
            ok+=r.get('is_correct') is True
            truncated+=bool(r.get('truncated'))
    print(f'{model:11} {n:4}/{expected} parsed={parsed:4} correct={ok:4} truncated={truncated:4} duplicates={duplicates}')
