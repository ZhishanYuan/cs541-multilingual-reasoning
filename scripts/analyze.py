#!/usr/bin/env python3
"""Offline analysis of observable lexical glossing in question switching.

Conservative lexical-match detector, separate engagement measure, item-cluster CI,
and item-level sign-flip p-values with Holm correction. Stdlib only.
This is NOT a measurement of latent reasoning or a causal effect of glossing.
"""
from __future__ import annotations
import argparse,csv,json,math,random,re,statistics as st
try:
    from .parse_final_robust import normalize_visible, parse_final
except ImportError:
    from parse_final_robust import normalize_visible, parse_final
from collections import defaultdict,Counter
from pathlib import Path

MODELS=('qwen3','deepseek','gptoss','olmo','ministral'); LANGS=('zh','fr');ORDERS=('anchor_first','other_first')
FINAL_RE=re.compile(r'(?im)^\s*FINAL\s*:\s*([-+]?\d+)\s*[.!]?\s*$')
HAN=re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
WORD=re.compile(r'[A-Za-z]')
ANNOT_WORDS=re.compile(r'\b(?:means?|meaning|translat(?:e|es|ed|ion)|in english|in chinese|chinese for|french for|equivalent to|i\.e\.|gloss(?:es|ed)?)\b',re.I)
CN_PROSE=re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]{6,}')
LINE_SPLIT=re.compile(r'(?<=[.!?])\s+|[\n;；。！？]+')
SPECIAL=re.compile(r'<\|[^\n<>]{1,100}\|>')

def reasoning(raw):
    # Start with model continuation only; strip *final answer section* before lexical detection.
    # This is not a guarantee of faithful chain-of-thought.
    raw=normalize_visible(raw or '')
    # Exclude explicit final channel when available.
    cm=re.search(r'<\|im_start\|>assistant<\|meta_sep\|>final|<\|channel\|>final',raw,re.I)
    if cm:raw=raw[:cm.start()]
    cm=re.search(r'</think>|\[/THINK\]|</analysis>',raw,re.I)
    if cm:raw=raw[:cm.start()]
    raw=re.sub(r'<think>|\[THINK\]|<analysis>|<\|channel\|>analysis','',raw,flags=re.I)
    return SPECIAL.sub(' ',raw).strip()

def gloss_flag(text, foreign, english):
    """Explicit lexical gloss where BOTH target foreign token and English sense appear.

    'This means he has 54' is *not* a lexical gloss.
    Generic copying of foreign word is *not* a lexical gloss.
    """
    if not foreign or not english:return False
    en=re.escape(english)
    f=re.escape(foreign)
    # Spaces in an English phrasal verb may be flexible.
    en=en.replace(r'\ ',r'\s+')
    # Look at short windows around occurrences of the foreign token; don't
    # match English usage a long distance away in unrelated arithmetic.
    for m in re.finditer(f,text,flags=re.I):
        a=max(0,m.start()-100);b=min(len(text),m.end()+100)
        w=text[a:b]
        left=w[:m.start()-a];right=w[m.end()-a:]
        # Right-side explicit sense: '买了 means bought', '买了 (bought)', '买了 = bought'.
        rx_right=rf'^\s*["\'\)\]`：:]*\s*(?:means?|translates?\s+to|is\s+(?:chinese|french|english)\s+for|=|:|\(|–|—|-)\s*["\'`\s]*\b{en}\b'
        if re.search(rx_right,right[:90],flags=re.I):return True
        # Reverse gloss 'bought (买了)' or 'bought means 买了'.
        rx_left=rf'\b{en}\b\s*(?:\(|=|:|means?|is\s+(?:chinese|french)\s+for|–|—|-)\s*["\'`\s]*$'
        if re.search(rx_left,left[-90:],flags=re.I):return True
        # 'The Chinese word 买了 means to buy' (verb normalization); rely on explicit markers.
        # If another correct inflection is missing, human auditing can extend detector.
    return False

def cn_reasoning_candidate(text,foreign=''):
    """Conservative candidate: long independent Chinese clause, not isolated token."""
    for c in LINE_SPLIT.split(text):
        c=c.strip()
        han=len(HAN.findall(c));latin=len(WORD.findall(c))
        if han>=9 and han/(han+latin+1e-9)>.40 and not ANNOT_WORDS.search(c):
            # Ignore pure quotes from source that repeat foreign token only.
            if foreign and len(c.replace(foreign,''))<8:continue
            return True
    return False

def target_engaged(text,r):
    """Observable TARGET FACT RESTATEMENT (not internal fact processing).

    Requires anchor name AND at least one anchor-specific number within a short
    clause/window. Does NOT classify merely mentioning the word or final answer.
    This is independent of gloss_flag, though both may naturally co-occur.
    """
    name=re.escape(r['anchor']); nums=(r['anchor_start'],r['anchor_delta'])
    for c in LINE_SPLIT.split(text):
        if re.search(r'\b'+name+r'\b',c,re.I) and any(re.search(r'(?<!\d)'+str(v)+r'(?!\d)',c) for v in nums):return True
    # Also capture multi-line thought split across clauses, requiring same 140-char segment.
    for match in re.finditer(r'\b'+name+r'\b',text,re.I):
        nearby=text[max(0,match.start()-70):min(len(text),match.end()+70)]
        if any(re.search(r'(?<!\d)'+str(v)+r'(?!\d)',nearby) for v in nums):return True
    return False

def token_count_proxy(raw):
    """Only used for offline mocked data or if tokenizer count missing. NOT production comparable."""
    return len(re.findall(r'\S+',raw))

def one(r):
    raw=r.get('raw','')
    txt=reasoning(raw)
    fixed_prediction, fixed_method = parse_final(raw)
    fixed_correct = fixed_prediction == r.get('answer') if fixed_prediction is not None else False
    english=r.get('english_word','');foreign=r.get('foreign_word','')
    gloss=int(gloss_flag(txt,foreign,english))
    eng=int(target_engaged(txt,r))
    result=dict(item_id=r['item_id'],family=r.get('family',r['item_id']),
       sample_id=r['sample_id'],model=r['model'],seed=int(r['seed']),
       language=r['language'],order=r['order'],asked=r['asked'],
       target_relevant=int(r['target_relevant']),gloss=gloss,target_fact_restatement=eng,
       target_word_quoted=int(bool(foreign and foreign.lower() in txt.lower())),
       cn_prose_candidate=int(cn_reasoning_candidate(txt,foreign)),
       tokens=int(r.get('n_output_tokens') or 0),
       prediction=fixed_prediction,correct=int(fixed_correct),
       parsed=int(fixed_prediction is not None),
       parse_method=fixed_method,original_prediction=r.get('prediction'),
       text_excerpt=re.sub(r'\s+',' ',txt)[:450],
       raw_excerpt=normalize_visible(raw)[:900],
       foreign_word=foreign,english_word=english,anchor=r.get('anchor',''),
       answer=r.get('answer',''),truncated=int(r.get('truncated') or 0),
    )
    return result

def bootstrap_ratio(values_fn,ids,b,rng):
    """CI by resampling item ids. Function receives selected rows."""
    by=defaultdict(list)
    for r in ids:by[r['item_id']].append(r)
    keys=sorted(by)
    est=values_fn(ids)
    if not keys or not math.isfinite(est):return est,float('nan'),float('nan'),len(keys)
    draws=[]
    for _ in range(b):
        # Distinguish repeated bootstrap draws of the same item when constructing matched pairs.
        draw=[rng.choice(keys) for _ in keys]
        sample=[{**q,'item_id':f'{key}__resample{j}'} for j,key in enumerate(draw) for q in by[key]]
        z=values_fn(sample)
        if math.isfinite(z):draws.append(z)
    if not draws:return est,float('nan'),float('nan'),len(keys)
    draws.sort()
    return est,draws[int(.025*(len(draws)-1))],draws[int(.975*(len(draws)-1))],len(keys)

def conditional_diff(rows):
    rel=[x['gloss'] for x in rows if x['target_relevant'] and x['target_fact_restatement']]
    irr=[x['gloss'] for x in rows if not x['target_relevant'] and x['target_fact_restatement']]
    if not rel or not irr:return float('nan')
    return st.mean(rel)-st.mean(irr)

def pair_values(rows):
    by={}
    for r in rows:
        k=(r['model'],r['item_id'],r['language'],r['order'],r['seed'],r['asked'])
        if k in by:raise ValueError('Duplicate pair key '+repr(k))
        by[k]=r
    pairs=[]
    for (m,i,lang,order,seed,asked),r in by.items():
        if asked!='anchor':continue
        oth=by.get((m,i,lang,order,seed,'other'))
        if oth:pairs.append((r,oth))
    return pairs

def both_engaged_diff(rows):
    both=[(a['gloss']-b['gloss']) for a,b in pair_values(rows) if a['target_fact_restatement'] and b['target_fact_restatement']]
    return st.mean(both) if both else float('nan')

def unconditional_diff(rows):
    ps=pair_values(rows)
    return st.mean([a['gloss']-b['gloss'] for a,b in ps]) if ps else float('nan')

def item_signflip_p(rows,rng,b=5000):
    """Two-sided approximate item-level sign flip on both-engaged paired differences."""
    by=defaultdict(list)
    for a,c in pair_values(rows):
        if a['target_fact_restatement'] and c['target_fact_restatement']:
            by[a['item_id']].append(a['gloss']-c['gloss'])
    xs=[st.mean(v) for v in by.values() if v]
    if len(xs)<8:return float('nan'),len(xs)
    obs=abs(st.mean(xs))
    extreme=0
    for _ in range(b):
        sim=abs(sum(x*rng.choice((-1,1)) for x in xs)/len(xs))
        extreme+=sim>=obs-1e-12
    return (extreme+1)/(b+1),len(xs)

def holm(pvals):
    """Return monotonic Holm adjusted p-values; nan input stays nan."""
    out=[float('nan')]*len(pvals)
    order=sorted([i for i,p in enumerate(pvals) if math.isfinite(p)],key=lambda i:pvals[i])
    current=0.;n=len(order)
    for j,i in enumerate(order):
        current=max(current,min(1.0,(n-j)*pvals[i]));out[i]=current
    return out

def length_did(ours,english):
    """Difference in log foreign-vs-English length, for anchor-asked vs other-asked.
       Pairs same model, item, order, seed, asked. Avoid raw question complexity confound.
    """
    en={(r['item_id'],r['seed'],r['order'],r['asked']):r for r in english}
    lang={(r['item_id'],r['seed'],r['order'],r['asked']):r for r in ours}
    out=[]
    for k,r in lang.items():
        if k[3]!='anchor':continue
        ra=en.get(k)
        q=(k[0],k[1],k[2],'other');rb=lang.get(q);re=en.get(q)
        if not ra or not rb or not re or min(r['tokens'],ra['tokens'],rb['tokens'],re['tokens'])<=0:continue
        d=math.log(r['tokens']/ra['tokens'])-math.log(rb['tokens']/re['tokens'])
        out.append({'item_id':k[0],'d':d})
    return out

def csv_write(p,rows,columns=None):
    if not rows:return
    p.parent.mkdir(parents=True,exist_ok=True)
    keys=columns or list(rows[0].keys())
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)

def analyze(in_dir,outdir,bootstrap=3000,perm=5000,seed=20271027,audit_per_stratum=12,strict=False):
    rng=random.Random(seed)
    paths=sorted(Path(in_dir).glob('*.jsonl'))
    if not paths:raise SystemExit(f'No model JSONL files in {in_dir}')
    raw=[]
    for path in paths:
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():raw.append(json.loads(line))
    if not raw:raise SystemExit('Empty output files')
    checked=[one(r) for r in raw]
    keys=[(r['model'],r['sample_id'],r['seed']) for r in checked]
    if len(keys)!=len(set(keys)):raise SystemExit('Duplicate model+sample+seed rows; stop and audit')
    osum=[]; ptable=[];lengths=[]; ptests=[]; main_stats=[]
    for model in sorted({r['model'] for r in checked}):
        mrows=[r for r in checked if r['model']==model]
        for lang in ('en','zh','fr'):
            for asked in ('anchor','other'):
                s=[r for r in mrows if r['language']==lang and r['asked']==asked]
                if not s:continue
                e=[r for r in s if r['target_fact_restatement']]
                osum.append(dict(model=model,language=lang,asked=asked,n=len(s),
                  gloss_rate=st.mean(r['gloss'] for r in s),restatement_rate=st.mean(r['target_fact_restatement'] for r in s),
                  gloss_given_restatement=(st.mean(r['gloss'] for r in e) if e else ''),n_restatement=len(e),
                  han_prose_candidate_rate=st.mean(r['cn_prose_candidate'] for r in s),
                  median_tokens=st.median(r['tokens'] for r in s),accuracy=st.mean(r['correct'] for r in s),
                  parse_rate=st.mean(r['parsed'] for r in s)))
        en=[r for r in mrows if r['language']=='en']
        for lang in LANGS:
            subset=[r for r in mrows if r['language']==lang]
            if not subset:continue
            pairs=pair_values(subset)
            un=bootstrap_ratio(unconditional_diff,subset,bootstrap,rng)
            con=bootstrap_ratio(conditional_diff,subset,bootstrap,rng)
            both=bootstrap_ratio(both_engaged_diff,subset,bootstrap,rng)
            pvalue,nclusters=item_signflip_p(subset,rng,perm)
            en_di=length_did(subset,en)
            if en_di:
                did=bootstrap_ratio(lambda q:st.mean(r['d'] for r in q),en_di,bootstrap,rng)
                did_ratio=math.exp(did[0]);did_lo=math.exp(did[1]);did_hi=math.exp(did[2])
            else:did_ratio=did_lo=did_hi=float('nan')
            row=dict(model=model,language=lang,n_pairs=len(pairs),n_items=len({r['item_id'] for r in subset}),
              gloss_diff_unconditional=un[0],unconditional_ci_low=un[1],unconditional_ci_high=un[2],
              gloss_diff_given_restatement=con[0],conditional_ci_low=con[1],conditional_ci_high=con[2],
              gloss_diff_both_restate=both[0],both_ci_low=both[1],both_ci_high=both[2],
              n_both_restate_pairs=sum(a['target_fact_restatement'] and b['target_fact_restatement'] for a,b in pairs),
              n_both_restate_clusters=nclusters,signflip_p=pvalue,
              length_did_ratio=did_ratio,length_did_ci_low=did_lo,length_did_ci_high=did_hi)
            ptests.append(row)
    adjusted=holm([r['signflip_p'] for r in ptests])
    for r,adj in zip(ptests,adjusted):r['holm_p_both_restate']=adj
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    csv_write(out/'record_level.csv',checked)
    csv_write(out/'summary_by_condition.csv',osum)
    csv_write(out/'paired_question_switch.csv',ptests)
    # Stratified manual audit: two languages x two asks, prefer mix of positives & negatives.
    sample=[]
    grouped=defaultdict(list)
    for r in checked:
        if r['language'] in LANGS:grouped[(r['model'],r['language'],r['asked'])].append(r)
    for k,rr in sorted(grouped.items()):
        rng.shuffle(rr)
        positives=[r for r in rr if r['gloss']]
        negs=[r for r in rr if not r['gloss']]
        half=audit_per_stratum//2
        picked=positives[:half]+negs[:audit_per_stratum-half]
        if len(picked)<audit_per_stratum:
            used={id(r) for r in picked}
            picked.extend(r for r in rr if id(r) not in used and len(picked)<audit_per_stratum)
        for r in picked:
            sample.append({**r,'human_gloss':'','human_fact_restatement':'','human_cn_reasoning':'','human_notes':''})
    csv_write(out/'audit_sample.csv',sample)
    lines=['QUESTION-SWITCH PILOT — HEURISTIC LANGUAGE AUDIT','='*70,
           f'N={len(checked)}; bootstrap={bootstrap}; item sign-flips={perm}',
           'primary: gloss_diff_given_restatement; paired both-restated + Holm p = robustness',
           'Difference = anchor-asked(relevant) MINUS other-asked(irrelevant).',
           'WARNING: restatement is a post-prompt, observed-text variable; conditional analysis is NOT causal.',
           'Gloss = explicit target foreign-token ↔ correct English lemma; strict precision-oriented heuristic.',
           'Fact restatement = anchor name AND anchor-specific number near each other in visible text.',
           'All outcomes are visible-text proxies; manual audit is mandatory.',
           '', 'Main comparison (raw pp / conditional pp / both-engaged pp [CI] / Holm p / n both):']
    for r in ptests:
        f=lambda n:'NA' if not isinstance(n,(int,float)) or not math.isfinite(n) else f'{n:.3f}'
        lines.append(f"{r['model']:7} {r['language']:2} raw={f(100*r['gloss_diff_unconditional'])} "
                     f"conditional={f(100*r['gloss_diff_given_restatement'])} "
                     f"both={f(100*r['gloss_diff_both_restate'])} "
                     f"CI=[{f(100*r['both_ci_low'])},{f(100*r['both_ci_high'])}] "
                     f"pHolm={f(r['holm_p_both_restate'])} Nboth={r['n_both_restate_pairs']} "
                     f"lengthDiD={f(r['length_did_ratio'])}")
    lines += ['', 'PRE-REGISTERED DECISION RULE (exploratory protocol; verify detector before inference):',
        '(i) difference after observed fact restatement favors relevance and paired-both robustness survives Holm at 0.05 in >=2 models;',
        '(ii) language direction concordant in Chinese and French;',
        '(iii) manual annotation check does not overturn result.',
        'One-language significance alone or unconditional gloss differences alone are NOT sufficient.',
        'Question switching controls input evidence/location, not processing or question-difficulty; English difference-in-differences covers length.',
        'No guarantee of exact type-I error with 35 related synthetic scenarios.']
    (out/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print((out/'report.txt').read_text(encoding='utf-8'))
    return ptests

def main():
    p=argparse.ArgumentParser();p.add_argument('--indir',default='outputs/qs_v1');p.add_argument('--outdir',default='outputs/qs_v1/audit');p.add_argument('--bootstrap',type=int,default=3000);p.add_argument('--perm',type=int,default=5000);p.add_argument('--audit-per-stratum',type=int,default=12)
    a=p.parse_args();analyze(a.indir,a.outdir,a.bootstrap,a.perm,audit_per_stratum=a.audit_per_stratum)
if __name__=='__main__':main()
