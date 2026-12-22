import json
import os
import random
import sys
from pathlib import Path

MODEL_ID = 'Qwen/Qwen3.5-0.8B'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
SYSTEM = '''Select calls to the available tools for the user's request.
Return only a JSON array, for example [{"name":"function_name","arguments":{"parameter":123}}].
Use only names and parameters from the available tools. Preserve argument types: numbers, strings, booleans, arrays and objects are different.
Include all requested calls, including repeated calls when the request needs them. Do not execute tools or answer the underlying question yourself.
Do not invent argument values. Omit optional arguments that the user did not specify.
If the available tools cannot perform the request, return []. Do not explain your answer.'''


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    temporary.replace(path)


def messages(row, examples=()):
    result = [{'role': 'system', 'content': SYSTEM}]
    for example in examples:
        result.append({'role': 'user', 'content': user_text(example)})
        result.append({'role': 'assistant', 'content': json.dumps(example['answers'], ensure_ascii=False, separators=(',', ':'))})
    result.append({'role': 'user', 'content': user_text(row)})
    return result


def user_text(row):
    return 'Available tools:\n' + json.dumps(row['tools'], ensure_ascii=False, separators=(',', ':')) + '\nRequest:\n' + row['query']


def parse_calls(text):
    value = text.strip()
    if value.startswith('```') and value.endswith('```'):
        value = value.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    try:
        calls = json.loads(value)
    except (ValueError, TypeError):
        return None
    if not isinstance(calls, list):
        return None
    if not all(isinstance(call, dict) and isinstance(call.get('name'), str) and isinstance(call.get('arguments', {}), dict) for call in calls):
        return None
    return [{'name': call['name'], 'arguments': call.get('arguments', {})} for call in calls]


def augment_train(rows, seed=42, negative_fraction=.2):
    rng = random.Random(seed)
    candidates = []
    for row in rows:
        names = {call['name'] for call in row['answers']}
        remaining = [tool for tool in row['tools'] if tool['name'] not in names]
        if names and remaining:
            candidates.append((row, remaining, names))
    count = round(len(rows) * negative_fraction / (1 - negative_fraction))
    rng.shuffle(candidates)
    chosen = candidates[:count]
    additions, provenance = [], []
    for row, remaining, names in chosen:
        identity = row['id'] + '_no_tool'
        additions.append({'id': identity, 'query': row['query'], 'tools': remaining, 'answers': []})
        provenance.append({'id': identity, 'source_id': row['id'], 'removed_functions': sorted(names)})
    combined = [*rows, *additions]
    rng.shuffle(combined)
    return combined, provenance


def fewshot_examples(rows):
    augmented, _ = augment_train(rows)
    selected = []
    for condition in (lambda row: len(row['answers']) == 1, lambda row: len(row['answers']) == 2, lambda row: not row['answers']):
        selected.append(next(row for row in augmented if condition(row)))
    return selected


def load_model(adapter='none', quantized=False, training=False):
    compiler = Path(sys.executable).parent / 'x86_64-conda-linux-gnu-cc'
    if compiler.exists():
        os.environ.setdefault('CC', str(compiler))
    driver = Path(sys.executable).parent.parent / 'lib' / 'triton-cuda-driver'
    if driver.exists():
        os.environ.setdefault('TRITON_LIBCUDA_PATH', str(driver))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.padding_side = 'right' if training else 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    options = {'revision': REVISION, 'dtype': torch.float32, 'attn_implementation': 'sdpa'}
    if quantized:
        options['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        options['device_map'] = {'': 0}
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **options)
    if not quantized:
        model = model.to('cuda')
    if adapter != 'none':
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.config.use_cache = not training
    return model, tokenizer
