#!/usr/bin/env python3
"""Offline reparse: write NEW JSONL in outdir, never overwrite raw input files.

Example: python scripts/rescore_saved.py --indir outputs/qs_smoke_v1 \\
          --outdir outputs/qs_smoke_v1/reparsed
"""
import argparse,csv,json
from pathlib import Path
try:
    from .parse_final_robust import parse_final
except ImportError:
    from parse_final_robust import parse_final

MODELS=('qwen3','deepseek','gptoss','olmo','ministral')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--indir',default='outputs/qs_smoke_v1')
    p.add_argument('--outdir',default='outputs/qs_smoke_v1/reparsed')
    args=p.parse_args()
    source=Path(args.indir).resolve();destination=Path(args.outdir).resolve()
    if source==destination or source in destination.parents and destination.name=='':
        raise SystemExit('Refusing same input/output directory')
    destination.mkdir(parents=True,exist_ok=True)
    overview=[];fail=[]
    for model in MODELS:
        f=source/f'{model}.jsonl'
        if not f.exists():
            continue
        dst=destination/f'{model}.jsonl'
        if dst.exists():
            raise SystemExit(f'Refusing to overwrite existing {dst}. Choose a new outdir or explicitly remove OLD reparsed data.')
        n=parsed=correct=previous=0
        with f.open(encoding='utf-8') as fin,dst.open('w',encoding='utf-8') as fout:
            for line in fin:
                if not line.strip():continue
                r=json.loads(line);n+=1
                previous+=r.get('prediction') is not None
                pred,why=parse_final(r.get('raw',''))
                iscorrect=(pred == r.get('answer')) if pred is not None else False
                parsed+=pred is not None;correct+=iscorrect
                out={**r,'prediction':pred,'parse_method':why,'is_correct':bool(iscorrect),
                     'original_prediction':r.get('prediction'),
                     'original_parse_method':r.get('parse_method'),
                     'original_is_correct':r.get('is_correct')}
                fout.write(json.dumps(out,ensure_ascii=False)+'\n')
                if pred is None:
                    fail.append(dict(model=model,sample_id=r.get('sample_id'),seed=r.get('seed'),
                                     parse_method=why,answer=r.get('answer'),
                                     raw_tail=r.get('raw','')[-600:]))
        overview.append(dict(model=model,n=n,old_parsed=previous,new_parsed=parsed,new_correct=correct,
                             parsed_pct=round(100*parsed/n,2) if n else 0))
    if not overview:
        raise SystemExit(f'No model JSONL files found in {source}')
    with (destination/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(overview[0]));w.writeheader();w.writerows(overview)
    with (destination/'manual_review.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['model','sample_id','seed','parse_method','answer','raw_tail']);w.writeheader();w.writerows(fail)
    for row in overview:
        print('{model:10s} {new_parsed:3d}/{n:3d} parsed, {new_correct:3d} correct  (old {old_parsed})'.format(**row))
    print('Unparsed to inspect:',len(fail),'->',destination/'manual_review.csv')
    print('Original JSONL untouched:',source)

if __name__=='__main__': main()
