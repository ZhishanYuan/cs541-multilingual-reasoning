#!/usr/bin/env python3
"""Stress test item-level sign-flip type-I rate under a simulated null.
Not a power guarantee. No GPU. Simulates both-engaged paired differences.
"""
import argparse,random,statistics as st,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import item_signflip_p,conditional_diff,unconditional_diff

def run(reps=100,perms=700):
 rng=random.Random(74123);bad=0;raw_effect=[];conditional=[]
 for rep in range(reps):
    rows=[]
    for item in range(35):
        # item-specific baseline rates; no target-relevance effect conditional on restatement
        p=.25+.50*rng.random()
        for lang in ('zh',):
            for order in ('anchor_first','other_first'):
                for sd in (42,123,2027,17,99):
                    for asked in ('anchor','other'):
                        eng=int(rng.random() < (.88 if asked=='anchor' else .45))
                        gloss=int(bool(eng and rng.random()<p))
                        rows.append(dict(model='mock',item_id=f'item_{item}',language=lang,order=order,seed=sd,asked=asked,
                         target_relevant=int(asked=='anchor'),target_fact_restatement=eng,gloss=gloss))
    pval,_=item_signflip_p(rows,rng,perms)
    bad+=pval<.05
    raw_effect.append(unconditional_diff(rows));conditional.append(conditional_diff(rows))
 print(f'Null simulation: {bad}/{reps} tests nominal p<.05 ({bad/reps:.1%}); expected near 5% but Monte Carlo noisy.')
 print(f'Unconditional gloss gap mean: {st.mean(raw_effect):+.3f}; conditional gap mean: {st.mean(conditional):+.3f}')
 if bad/reps>.13:raise SystemExit('WARNING: high nominal false positive rate in this simulation; inspect test before use.')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reps',type=int,default=100);ap.add_argument('--perms',type=int,default=700);a=ap.parse_args();run(a.reps,a.perms)
if __name__=='__main__':main()
