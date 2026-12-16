#!/usr/bin/env python3
"""Strict and broad glossary-ablation LENGTH SENSITIVITY (observational text editing).
Use model tokenizer for CPU retokenization; no model weights/GPU inference.
Ablations may remove math if broad; retain removed snippets for audit.
"""
import argparse,csv,json,math,re,statistics as st,random
from collections import defaultdict
from pathlib import Path
from analyze import reasoning,gloss_flag,bootstrap_ratio

SENTENCE=re.compile(r'(?<=[.!?])\s+|\n+')
NUMBER=re.compile(r'(?<!\w)-?\d+(?!\w)')
ARITH=re.compile(r'[+×÷=]|\b(?:add|subtract|minus|plus|multiply|divide|left|remaining|total|answer|compute|so|therefore)\b',re.I)

def ablate(text,foreign,english,broad=False):
    """Only independent clause-like spans: conservative. Never rewrite semantic steps."""
    if not foreign:return text,[]
    kept=[];deleted=[]
    for s in SENTENCE.split(text):
        if not s.strip():continue
        g=gloss_flag(s,foreign,english)
        # Strict: explicit gloss AND no numerals or arithmetic statements.
        erase=g if broad else (g and not NUMBER.search(s) and not ARITH.search(s))
        if erase:deleted.append(s)
        else:kept.append(s)
    return ' '.join(kept),deleted

def count(tok,s):
    return len(tok.encode(s,add_special_tokens=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('--indir',default='outputs/qs_v1');p.add_argument('--outdir',default='outputs/qs_v1/annotation');p.add_argument('--models',default='qwen3,deepseek,gptoss,olmo,ministral');p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args();out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    from transformers import AutoTokenizer
    for model in a.models.split(','):
        path=Path(a.indir)/(model+'.jsonl')
        if not path.exists():continue
        cfg_path=Path(a.indir)/(model+'.config.json')
        if not cfg_path.exists():raise SystemExit(f'Missing config for {model}')
        config=json.loads(cfg_path.read_text(encoding='utf-8'))
        tok=AutoTokenizer.from_pretrained(config['model_path'],trust_remote_code=True)
        rows=[]
        for line in path.open(encoding='utf-8'):
            if not line.strip():continue
            r=json.loads(line);text=reasoning(r['raw'])
            strict,strictdel=ablate(text,r['foreign_word'],r['english_word'],False)
            broad,broaddel=ablate(text,r['foreign_word'],r['english_word'],True)
            rows.append({'item_id':r['item_id'],'seed':r['seed'],'order':r['order'],'asked':r['asked'],
             'language':r['language'],'model':model,'original':count(tok,text),
             'strict':count(tok,strict),'broad':count(tok,broad),
             'strict_removed':' || '.join(strictdel),'broad_removed':' || '.join(broaddel)})
        with (out/f'{model}_annotation_records.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        data={ (r['item_id'],r['seed'],r['order'],r['asked'],r['language']):r for r in rows }
        results=[]
        for lang in ('zh','fr'):
            for field in ('original','strict','broad'):
                pairs=[]
                for r in rows:
                    if r['language']!=lang:continue
                    en=data.get((r['item_id'],r['seed'],r['order'],r['asked'],'en'))
                    if not en or min(r[field],en[field])<=0:continue
                    pairs.append({'item_id':r['item_id'],'d':math.log(r[field]/en[field])})
                if not pairs:continue
                val=bootstrap_ratio(lambda q:st.mean(x['d'] for x in q),pairs,a.bootstrap,random.Random(492))
                results.append(dict(model=model,language=lang,variant=field,n_pairs=len(pairs),
                    ratio=math.exp(val[0]),ci_low=math.exp(val[1]),ci_high=math.exp(val[2]),
                    n_strict_removed=sum(bool(x['strict_removed']) for x in rows if x['language']==lang),
                    n_broad_removed=sum(bool(x['broad_removed']) for x in rows if x['language']==lang)))
        with (out/f'{model}_length_ratios.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
        print(f'{model}: saved {len(rows)} annotation rows to {out}. Inspect removed snippets before interpreting ratios.')
if __name__=='__main__':main()
