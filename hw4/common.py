import json
import random
import re
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

BASE = 'Qwen/Qwen3.5-0.8B'
REV = '2fc06364715b967f1860aea9cf38778875588b17'
SEED = 42
N = 320
GROUP = 4
LIMIT = 256
SYSTEM = """Solve the math word problem step by step. Be concise. Show the calculations in a few short lines using plain text. Do not use LaTeX. End with a separate line containing #### followed by the final number only, without units or currency. Do not write anything after the number."""


def read(path):
    return [json.loads(line) for line in Path(path).read_text().split('\n') if line.strip()]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    tmp.replace(path)


def subset():
    return random.Random(SEED).sample([r for r in read('data/train.jsonl') if r['id'] != 'tr_0022'], N)


@lru_cache(maxsize=1)
def example():
    row = read('data/train.jsonl')[21]
    assert row['id'] == 'tr_0022'
    return row['question'], re.sub(r'<<.*?>>', '', row['solution'])


def prompt(tokenizer, row, zero_shot=False):
    question, answer = example()
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer},
                {'role': 'user', 'content': row['question']}]
    if zero_shot:
        messages = [messages[0], messages[-1]]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load(adapter='none'):
    set_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, dtype=torch.float32, attn_implementation='sdpa').to('cuda')
    if adapter != 'none':
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).merge_and_unload()
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, rows, sample=False, zero_shot=False):
    prompts = [prompt(tokenizer, row, zero_shot) for row in rows]
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
    options = dict(temperature=0.8, top_p=0.95, top_k=0, num_return_sequences=GROUP) if sample else {}
    with torch.autocast('cuda', dtype=torch.float16):
        ids = model.generate(**inputs, do_sample=sample, max_new_tokens=LIMIT, use_cache=True,
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, **options)
    ids = ids[:, inputs.input_ids.shape[1]:].cpu()
    texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
    lengths = [len(tokens) for tokens in tokenizer(texts, add_special_tokens=False).input_ids]
    return list(zip(texts, lengths))
