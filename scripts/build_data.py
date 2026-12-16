#!/usr/bin/env python3
"""Generate fixed-context question-switching minimum pairs; stdlib only."""
import argparse, csv, hashlib, json, random, re
from pathlib import Path

# English lexical target, Chinese translation, French translation, sign of operation.
VERBS = {
 'bought': ('买了', 'acheté', 1), 'sold': ('卖了', 'vendu', -1),
 'received': ('收到了', 'reçu', 1), 'threw away': ('扔掉了', 'jeté', -1),
 'lost': ('丢了', 'perdu', -1), 'donated': ('捐了', 'donné', -1),
 'found': ('找到了', 'trouvé', 1), 'gave away': ('送出了', 'offert', -1),
 'earned': ('赚了', 'gagné', 1), 'spent': ('花了', 'dépensé', -1),
 'made': ('制作了', 'fabriqué', 1), 'collected': ('收集了', 'collecté', 1),
 'handed out': ('发出了', 'distribué', -1), 'gained': ('获得了', 'gagné', 1),
}
# Each row = independent item; repeated verb/noun patterns are still related: disclose in README.
# A (anchor) is always person owning foreign word; B never includes that word.
ITEMS = [
 ('Owen','Ruby','pencils','bought','sold'),
 ('Leo','Mia','notebooks','sold','bought'),
 ('Noah','Emma','marbles','found','lost'),
 ('Ethan','Ava','stickers','gave away','collected'),
 ('Miles','Nora','apples','bought','sold'),
 ('Liam','Leah','tickets','sold','bought'),
 ('Felix','Chloe','books','received','donated'),
 ('Oliver','Zoe','candles','threw away','bought'),
 ('Aaron','Ivy','coins','found','lost'),
 ('Adam','Grace','erasers','lost','bought'),
 ('Caleb','Lily','beads','bought','gave away'),
 ('Lucas','Aria','roses','donated','received'),
 ('Mason','Ella','bottles','received','threw away'),
 ('Dylan','Maya','crayons','threw away','bought'),
 ('Henry','Nina','postcards','received','gave away'),
 ('Theo','Jade','balloons','lost','bought'),
 ('Simon','Sara','comic books','bought','sold'),
 ('Max','Luna','sandwiches','sold','made'),
 ('Eli','Eva','paper clips','found','lost'),
 ('Ezra','Iris','markers','gave away','bought'),
 ('Alex','Rose','cookies','made','sold'),
 ('Ben','Clara','keychains','sold','made'),
 ('Finn','Hazel','bracelets','made','gave away'),
 ('Jack','Alice','shells','collected','lost'),
 ('Kai','June','flyers','handed out','made'),
 ('Nathan','Kate','stamps','bought','sold'),
 ('Oscar','Lucy','water bottles','threw away','received'),
 ('Paul','Anna','toy cars','received','donated'),
 ('Ryan','Nell','badges','donated','collected'),
 ('Sam','Olive','buttons','lost','found'),
 ('Toby','Faye','dollars','earned','spent'),
 ('Victor','Gina','dollars','spent','earned'),
 ('Will','Tara','points','gained','lost'),
 ('Wyatt','Eden','points','lost','gained'),
 ('Zane','Belle','tokens','earned','spent'),
]

def flip(v): return -v

def bad_answers(a0, a1, b0, b1, asgn, bsgn, asked):
    ca, cb = a0 + asgn*a1, b0 + bsgn*b1
    true = ca if asked == 'anchor' else cb
    wrong = (a0 - asgn*a1, cb, b0 - bsgn*b1, ca + cb) if asked == 'anchor' else (b0 - bsgn*b1, ca, a0 - asgn*a1, ca + cb)
    nums = {a0, a1, b0, b1}
    if len(set(wrong)) != 4 or true in wrong or any(v in nums or v <= 0 for v in wrong):
        return None
    return {'wrong_direction':wrong[0], 'wrong_person':wrong[1], 'other_person_wrong_direction':wrong[2], 'combined_people':wrong[3]}


def construct(index, definition, rng):
    an, bn, noun, av, bv = definition
    asgn, bsgn = VERBS[av][2], VERBS[bv][2]
    for _ in range(25000):
        a0,b0 = rng.sample(range(65,210),2)
        a1,b1 = rng.sample(range(4,35),2)
        if a0 == b0 or a1 == b1 or len({a0,a1,b0,b1}) != 4: continue
        errs_a=bad_answers(a0,a1,b0,b1,asgn,bsgn,'anchor')
        errs_b=bad_answers(a0,a1,b0,b1,asgn,bsgn,'other')
        if errs_a is not None and errs_b is not None:
            return dict(item_id=f'qs_{index:03d}',family=f'scenario_{index:03d}',
               anchor=an,other=bn,noun=noun,english_word=av,zh_word=VERBS[av][0],fr_word=VERBS[av][1],
               other_verb=bv,anchor_start=a0,anchor_delta=a1,other_start=b0,other_delta=b1,
               anchor_answer=a0+asgn*a1,other_answer=b0+bsgn*b1,
               wrong_anchor=errs_a,wrong_other=errs_b)
    raise ValueError('Unable to generate distinct distractors: '+repr(definition))


def build(seed=10429):
    rng=random.Random(seed)
    rows=[]; review=[]
    for i,d in enumerate(ITEMS,1):
        x=construct(i,d,rng)
        if i == 25:
            x['zh_word'] = '分发了'
        if i == 34:
            x['zh_word'] = '失去了'
        review.append({**{k:v for k,v in x.items() if k not in ('wrong_anchor','wrong_other')},
                       'preview_anchor':f"{x['anchor']} had {x['anchor_start']} {x['noun']}. Then {x['anchor']} {x['english_word']} {x['anchor_delta']} {x['noun']}.",
                       'preview_other':f"{x['other']} had {x['other_start']} {x['noun']}. Then {x['other']} {x['other_verb']} {x['other_delta']} {x['noun']}.",
                       'review_status':'', 'review_notes':''})
        for language in ('en','zh','fr'):
            aw = {'en':x['english_word'],'zh':x['zh_word'],'fr':x['fr_word']}[language]
            fa=f"{x['anchor']} had {x['anchor_start']} {x['noun']}. Then {x['anchor']} {aw} {x['anchor_delta']} {x['noun']}."
            fb=f"{x['other']} had {x['other_start']} {x['noun']}. Then {x['other']} {x['other_verb']} {x['other_delta']} {x['noun']}."
            for order in ('anchor_first','other_first'):
                context=' '.join([fa,fb] if order=='anchor_first' else [fb,fa])
                for asked in ('anchor','other'):
                    who=x['anchor'] if asked=='anchor' else x['other']
                    question=f'How many {x["noun"]} does {who} have now?'
                    prompt=f'Information: {context}\nQuestion: {question}'
                    errors=x['wrong_anchor'] if asked=='anchor' else x['wrong_other']
                    row=dict(item_id=x['item_id'],sample_id=f"{x['item_id']}__{language}__{order}__{asked}",
                        family=x['family'],language=language,order=order,asked=asked,
                        target_relevant=int(asked=='anchor'),anchor=x['anchor'],other=x['other'],
                        noun=x['noun'],english_word=x['english_word'],other_verb=x['other_verb'],
                        anchor_answer=x['anchor_answer'],other_answer=x['other_answer'],
                        foreign_word=aw if language!='en' else '',
                        anchor_start=x['anchor_start'],anchor_delta=x['anchor_delta'],
                        other_start=x['other_start'],other_delta=x['other_delta'],
                        prompt=prompt,answer=x['anchor_answer'] if asked=='anchor' else x['other_answer'],
                        diagnostic_errors=errors)
                    number_set={int(n) for n in re.findall(r'\b\d+\b',prompt)}
                    assert len(set(errors.values()))==4 and not (set(errors.values()) & number_set)
                    assert row['answer'] not in errors.values()
                    rows.append(row)
    verify(rows)
    return rows,review


def verify(rows):
    assert len(rows)==35*3*2*2,len(rows)
    seen=set()
    for r in rows:
        key=(r['item_id'],r['language'],r['order'],r['asked'])
        assert key not in seen,key
        seen.add(key)
        assert r['target_relevant'] == int(r['asked']=='anchor')
        assert r['answer']>0
    lookup={(r['item_id'],r['language'],r['order'],r['asked']):r for r in rows}
    for r in rows:
        partner=lookup[(r['item_id'],r['language'],r['order'],'other' if r['asked']=='anchor' else 'anchor')]
        # Prompt facts identical: question only is switched.
        assert r['prompt'].split('\nQuestion:')[0] == partner['prompt'].split('\nQuestion:')[0]
        # Position switch cannot change semantics/answers.
        inverse=lookup[(r['item_id'],r['language'],'other_first' if r['order']=='anchor_first' else 'anchor_first',r['asked'])]
        assert r['answer']==inverse['answer']
        assert r['foreign_word']==inverse['foreign_word']
        assert len(r['diagnostic_errors'])==4
    # Each paired (item,order,asked) differs only in anchor lexical target across languages.
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--outdir',default='data');ap.add_argument('--seed',type=int,default=10429)
    a=ap.parse_args();rows,review=build(a.seed)
    p=Path(a.outdir);p.mkdir(parents=True,exist_ok=True)
    with (p/'qs_items_unreviewed.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (p/'qs_review.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
    print(f'Wrote {len(rows)} prompts (35 items × 3 languages × 2 orders × 2 questions).')
    print(f'Review ALL 35 items: {p/"qs_review.csv"}; set review_status=approved. No model runs yet.')
if __name__=='__main__':main()
