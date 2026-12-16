#!/usr/bin/env python3
"""Standalone sequential local Transformers runner (one model / pinned GPU).

Default full runs MUST load frozen reviewed data. Smoke can explicitly use UNREVIEWED.
Resume is keyed by sample_id + seed and guarded by run config hash.
"""
import argparse,hashlib,json,os,random,re,time
from pathlib import Path

MODEL_PATHS={'qwen3':'../models/Qwen3-8B','deepseek':'../models/DeepSeek-R1-Distill-Llama-8B','gptoss':'../models/gpt-oss-20b','olmo':'../models/Olmo-3-7B-Think','ministral':'../models/Ministral-3-8B-Reasoning-2512'}
DEFAULT_TEMPERATURE={'qwen3':0.6,'deepseek':0.6,'gptoss':1.0,'olmo':0.6,'ministral':0.7}
SYS='Solve the math word problem using the information given. Show your steps briefly. End your response with exactly one line in the form FINAL: <integer>.'
try:
    from .parse_final_robust import parse_final
except ImportError:
    from parse_final_robust import parse_final

def args():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=sorted(MODEL_PATHS),required=True)
    p.add_argument('--model-path',default=None)
    p.add_argument('--data',default='data/qs_items_reviewed.jsonl')
    p.add_argument('--outdir',default='outputs/qs_v1')
    p.add_argument('--seeds',default='42,123,2027,17,99')
    p.add_argument('--limit-items',type=int,default=0)
    p.add_argument('--max-new-tokens',type=int,default=8192)
    p.add_argument('--temperature',type=float,default=None)
    p.add_argument('--top-p',type=float,default=0.95)
    p.add_argument('--allow-unreviewed-smoke',action='store_true')
    p.add_argument('--max-jobs',type=int,default=0,help='Optional short debug run, does NOT change dataset; uses separate outdir')
    return p.parse_args()

def main():
    a=args();data=Path(a.data)
    if not data.is_file():raise SystemExit(f'Missing dataset: {data}. First run freeze_review.py after approval.')
    if not a.allow_unreviewed_smoke and 'unreviewed' in data.name.lower():
        raise SystemExit('REFUSING unreviewed data in full run; use --allow-unreviewed-smoke for a separate smoke run.')
    rows=[json.loads(s) for s in data.read_text(encoding='utf-8').splitlines() if s.strip()]
    if not a.allow_unreviewed_smoke and (len(rows)!=420 or any(not r.get('approved') for r in rows)):
        raise SystemExit('REFUSING incomplete/unapproved full dataset (expected 420 approved records).')
    if a.limit_items:
        keep={r['item_id'] for r in rows[:a.limit_items*12]}
        rows=[r for r in rows if r['item_id'] in keep]
    ids={r['sample_id'] for r in rows}
    if len(ids)!=len(rows):raise SystemExit('Duplicate sample IDs in data')
    seeds=[int(s) for s in a.seeds.split(',') if s.strip()]
    if not seeds or len(seeds)!=len(set(seeds)):raise SystemExit('Seeds must be distinct')
    path=str(a.model_path or MODEL_PATHS[a.model]);temp=a.temperature if a.temperature is not None else DEFAULT_TEMPERATURE[a.model]
    cfg=dict(model=a.model,model_path=path,data_path=str(data),dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
             seeds=seeds,limit_items=a.limit_items,max_new_tokens=a.max_new_tokens,temperature=temp,top_p=a.top_p,
             system_prompt=SYS,prompt_version='qs_v1_20261027',runner=('transformers_local_v2_fasttok' if a.model=='deepseek' else 'transformers_local_v1'))
    run_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    file=out/(a.model+'.jsonl');conf=out/(a.model+'.config.json')
    if conf.exists():
        old=json.loads(conf.read_text(encoding='utf-8'))
        if old['run_hash']!=run_hash:raise SystemExit(f'CONFIG MISMATCH for {a.model}; use a new --outdir, do not append incompatible records.')
    else:
        if file.exists():raise SystemExit('JSONL already present but no config file: refusing to mix runs')
        conf.write_text(json.dumps({'run_hash':run_hash,**cfg},indent=2),encoding='utf-8')
    done={}
    if file.exists():
        for line in file.read_text(encoding='utf-8').splitlines():
            if not line.strip():continue
            r=json.loads(line)
            if r.get('run_hash')!=run_hash:raise SystemExit('Existing output has different run hash')
            k=(r['sample_id'],r['seed']);done[k]=done.get(k,0)+1
        if any(v>1 for v in done.values()):raise SystemExit('Duplicate rows found. Audit output before resuming.')
    todo=[(r,s) for s in seeds for r in rows if (r['sample_id'],s) not in done]
    if a.max_jobs:todo=todo[:a.max_jobs]
    print(f'{a.model}: saved={len(done)} remaining_this_invocation={len(todo)} full_expected={len(seeds)*len(rows)} run_hash={run_hash[:12]}',flush=True)
    if not todo:return
    # Delay GPU imports until config has been validated.
    import torch
    from transformers import AutoTokenizer,PreTrainedTokenizerFast,AutoModelForCausalLM
    model_path=Path(path)
    if not model_path.exists():raise SystemExit(f'Model path does not exist: {model_path.resolve()}')

    if a.model == 'deepseek':
        tok = PreTrainedTokenizerFast.from_pretrained(
            path, trust_remote_code=True
        )

        samples = [
            "Owen bought 21 pencils.\nRuby sold 14 pencils.",
            "Leo 卖了 9 notebooks.",
            "Owen acheté 21 pencils."
        ]

        for sample in samples:
            ids = tok.encode(sample, add_special_tokens=False)
            decoded = tok.decode(ids, skip_special_tokens=False)
            if decoded != sample:
                raise RuntimeError(
                    f"DeepSeek tokenizer mismatch: {decoded!r}"
                )

        print("DeepSeek FAST tokenizer: PASS", flush=True)

    else:
        tok = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True
        )
    if tok.pad_token_id is None:
        if tok.eos_token_id is not None:tok.pad_token=tok.eos_token
        else:raise SystemExit('Tokenizer lacks pad/eos token')
    try:
        if a.model == 'ministral':
            # Ministral 3 can use an image-text generation architecture even for text-only prompts.
            try:
                from transformers import AutoModelForImageTextToText
            except ImportError as exc:
                raise RuntimeError('Your ministral_test transformers version lacks AutoModelForImageTextToText; adapt to the known-working backend before full run.') from exc
            model=AutoModelForImageTextToText.from_pretrained(path,device_map='auto',torch_dtype='auto',trust_remote_code=True)
        else:
            model=AutoModelForCausalLM.from_pretrained(path,device_map='auto',torch_dtype='auto',trust_remote_code=True)
    except Exception as e:
        print('Model loading failed. Check the matching conda environment and installed Transformers/accelerate.',flush=True)
        raise
    model.eval()
    try:device=next(model.parameters()).device
    except StopIteration:device='cuda:0'
    if str(device)=='meta':raise SystemExit('Model stayed on meta device; check model-loading environment')
    print(f'Loaded {a.model} first_device={device}',flush=True)
    with file.open('a',encoding='utf-8',buffering=1) as f:
        for j,(r,seed) in enumerate(todo,1):
            q=f'{r["prompt"]}\n\nPlease show brief arithmetic steps and finish with FINAL: <integer>.'
            messages=[{'role':'system','content':SYS},{'role':'user','content':q}]
            try:
                rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            except Exception as e:
                raise RuntimeError('Tokenizer chat template failed. Use the correct model environment/official tokenizer.') from e
            input_tokens=tok(rendered,return_tensors='pt',add_special_tokens=False)
            input_tokens={k:v.to(device) for k,v in input_tokens.items()}
            # Per-job deterministic RNG for robust resume. This is not common-random-numbers sampling across conditions.
            seed_material=f'{seed}|{r["item_id"]}|{r["language"]}|{r["order"]}|{r["asked"]}|{a.model}'
            job_seed=int.from_bytes(hashlib.sha256(seed_material.encode()).digest()[:4],'big')
            random.seed(job_seed);torch.manual_seed(job_seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(job_seed)
            gkw={'max_new_tokens':a.max_new_tokens,'do_sample':temp>0,'pad_token_id':tok.pad_token_id}
            if temp>0:gkw.update(temperature=temp,top_p=a.top_p)
            t0=time.time()
            with torch.inference_mode():generation=model.generate(**input_tokens,**gkw)
            new=generation[0,input_tokens['input_ids'].shape[1]:]
            raw=tok.decode(new,skip_special_tokens=False)
            pred,parse_method=parse_final(raw)
            # Text for downstream analyzes is raw model continuation, not prompt echo.
            outrow={**r,'model':a.model,'seed':seed,'run_hash':run_hash,'raw':raw,
                   'prediction':pred,'parse_method':parse_method,'is_correct':pred==r['answer'] if pred is not None else False,
                   'n_output_tokens':int(new.numel()),'truncated':int(new.numel())>=a.max_new_tokens,
                   'seconds':round(time.time()-t0,2)}
            f.write(json.dumps(outrow,ensure_ascii=False)+'\n');f.flush()
            print(f'[{len(done)+j}/{len(seeds)*len(rows)}] {r["sample_id"]} seed={seed} tokens={new.numel()} pred={pred} correct={outrow["is_correct"]}',flush=True)
    print('DONE',a.model,flush=True)
if __name__=='__main__':main()
