#!/usr/bin/env python3
"""CPU-only diagnostic for local DeepSeek-R1-Distill-Llama-8B tokenizer.
Run from the qs_pilot_5models project root in env torch310.
"""
import argparse
from transformers import AutoConfig, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', default='../models/DeepSeek-R1-Distill-Llama-8B')
    a=ap.parse_args()
    tok=AutoTokenizer.from_pretrained(a.path,trust_remote_code=True)
    cfg=AutoConfig.from_pretrained(a.path,trust_remote_code=True)
    print('Tokenizer class:',type(tok).__name__)
    print('Model type:',cfg.model_type)
    print('Tokenizer len:',len(tok))
    print('Tokenizer vocab_size:',tok.vocab_size)
    print('Model config vocab_size:',cfg.vocab_size)
    print('Special tokens:',tok.special_tokens_map)
    sample='Owen bought 21 pencils.\nRuby sold 14 pencils.'
    ids=tok.encode(sample,add_special_tokens=False)
    decoded=tok.decode(ids,skip_special_tokens=False)
    print('Round-trip input:',repr(sample))
    print('Round-trip decoded:',repr(decoded))
    print('Round-trip exact match:',sample==decoded)
    print('Decoded contains literal Ġ/Ċ:',('Ġ' in decoded or 'Ċ' in decoded))
    print('First token strings:',tok.convert_ids_to_tokens(ids)[:40])
    msgs=[{'role':'system','content':'Solve briefly and end with FINAL: <integer>.'},
          {'role':'user','content':'Owen had 168 pencils. Then Owen bought 21. How many now?'}]
    try:
        s=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        print('Rendered chat template tail:',repr(s[-700:]))
    except Exception as exc:
        print('CHAT TEMPLATE ERROR:',repr(exc))
    if sample!=decoded or len(tok)!=cfg.vocab_size:
        print('WARNING: inspect tokenizer/model compatibility before a full run.')

if __name__=='__main__':main()
