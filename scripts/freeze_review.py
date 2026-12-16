#!/usr/bin/env python3
"""Freeze reviewed items. Refuses to proceed unless all 35 approved."""
import argparse,csv,hashlib,json
from pathlib import Path
from build_data import verify

def main():
    p=argparse.ArgumentParser();p.add_argument('--review',default='data/qs_review.csv');p.add_argument('--source',default='data/qs_items_unreviewed.jsonl');p.add_argument('--out',default='data/qs_items_reviewed.jsonl');a=p.parse_args()
    with Path(a.review).open(encoding='utf-8-sig',newline='') as f:rr=list(csv.DictReader(f))
    if len(rr)!=35:raise SystemExit(f'Expected 35 review rows, got {len(rr)}')
    allowed={'approved'}
    rejected=[(x.get('item_id'),x.get('review_status'),x.get('review_notes')) for x in rr if x.get('review_status','').strip().lower() not in allowed]
    if rejected:raise SystemExit(f'REFUSED: {len(rejected)} unapproved items, first 8: {rejected[:8]}. Please review all 35.')
    ids=[x['item_id'] for x in rr]
    if len(set(ids))!=35:raise SystemExit('Review IDs not unique')
    rows=[json.loads(s) for s in Path(a.source).read_text(encoding='utf-8').splitlines() if s.strip()]
    verify(rows)
    if set(ids)!={x['item_id'] for x in rows}:raise SystemExit('Review/source item IDs mismatch')
    # Human edits are NOT silently reflected in frozen dataset; revise build_data.py and re-generate if needed.
    for x in rr:
        r=next(r for r in rows if r['item_id']==x['item_id'])
        for k in ('anchor','other','english_word','zh_word','fr_word','anchor_start','anchor_delta','other_start','other_delta','anchor_answer','other_answer','other_verb','noun'):
            if k not in x:raise SystemExit(f'Missing review column: {k}')
            if str(x[k]).strip()!=str(r.get(k, r.get('foreign_word',''))):
                # zh_word/fr_word not stored in flattened row; check from corresponding language row.
                if k in ('zh_word','fr_word'):
                    target={'zh_word':'zh','fr_word':'fr'}[k]
                    expected=next(y['foreign_word'] for y in rows if y['item_id']==x['item_id'] and y['language']==target)
                    if str(x[k]).strip()==str(expected).strip():continue
                raise SystemExit(f'Review/source mismatch item {x["item_id"]}, field {k}. Edit generator then regenerate, not review CSV values.')
    outfile=Path(a.out);outfile.parent.mkdir(exist_ok=True,parents=True)
    # Append an explicit frozen set marker, no edits to per-record prompt.
    with outfile.open('w',encoding='utf-8') as f:
        for r in rows:
            x={**r,'approved':True,'reviewed_release':'qs_v1'}
            f.write(json.dumps(x,ensure_ascii=False)+'\n')
    print('Frozen',len(rows),'records in',outfile,'sha256',hashlib.sha256(outfile.read_bytes()).hexdigest()[:16])
if __name__=='__main__':main()
