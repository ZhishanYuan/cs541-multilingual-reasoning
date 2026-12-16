#!/usr/bin/env python3
"""Offline synthetic outputs, for testing analysis only. NEVER use as study results."""
import argparse,json,random
from pathlib import Path

def simulate(inputfile,outdir,model='mock_null',selective=0.0,seed=2026,seeds=(42,123,2027,17,99)):
    rows=[json.loads(l) for l in Path(inputfile).read_text(encoding='utf-8').splitlines() if l.strip()]
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    with (out/f'{model}.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:
            for sd in seeds:
                # per-case stable pseudo independent draws; simulation can be replayed.
                rr=random.Random(f'{seed}-{model}-{sd}-{r["sample_id"]}')
                # Models attend/restate relevant fact far more often, even if glossing conditional is identical.
                engage=(rr.random() < (.90 if r['target_relevant'] else .40))
                p=(0.52 + selective * r['target_relevant']) if r['language']!='en' else 0.0
                gloss=bool(engage and rr.random()<p)
                t=''
                if engage:
                    t=f"{r['anchor']} had {r['anchor_start']} {r['noun']}; {r['anchor']} {r['foreign_word'] or r['english_word']} {r['anchor_delta']} {r['noun']}. "
                else:
                    t=f"For {r['other']}, take the numbers from that person's fact. "
                if gloss:
                    t+=f"The word \"{r['foreign_word']}\" means \"{r['english_word']}\". "
                t+=f"Compute the change for the asked person.\nFINAL: {r['answer']}"
                record={**r,'model':model,'seed':sd,'raw':t,'n_output_tokens':len(t.split()),
                        'prediction':r['answer'],'is_correct':True,'truncated':0}
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/qs_items_unreviewed.jsonl');p.add_argument('--outdir',default='outputs/simulation');a=p.parse_args()
    simulate(a.data,a.outdir,'mock_null',selective=0)
    simulate(a.data,a.outdir,'mock_selective',selective=.28)
    print('SIMULATION ONLY. Not research results. Created mock_null and mock_selective in',a.outdir)
if __name__=='__main__':main()
