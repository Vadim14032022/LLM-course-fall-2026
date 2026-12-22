import argparse
import json
import os
import time
from pathlib import Path

from src.common import fewshot_examples, load_model, messages, parse_calls, read_jsonl, write_jsonl


def predict(adapter, rows, batch_size=8, max_new_tokens=512, examples=()):
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = load_model(adapter)
    model.eval()
    encoded = []
    for index, row in enumerate(rows):
        tokens = tokenizer.apply_chat_template(messages(row, examples), tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
        encoded.append((index, row['id'], tokens))
    encoded.sort(key=lambda item: len(item[2]))
    outputs = [None] * len(rows)
    traces = [None] * len(rows)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for offset in range(0, len(encoded), batch_size):
        batch = encoded[offset:offset + batch_size]
        inputs = tokenizer.pad({'input_ids': [item[2] for item in batch]}, padding=True, return_tensors='pt').to('cuda')
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            sequences = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        answers = sequences[:, inputs['input_ids'].shape[1]:]
        for (index, identity, tokens), generated in zip(batch, answers):
            text = tokenizer.decode(generated, skip_special_tokens=True)
            outputs[index] = {'id': identity, 'calls': parse_calls(text)}
            traces[index] = {'id': identity, 'text': text, 'input_tokens': len(tokens), 'output_tokens': int((generated != tokenizer.pad_token_id).sum())}
        print(json.dumps({'completed': min(offset + len(batch), len(encoded)), 'total': len(encoded), 'elapsed_seconds': round(time.monotonic() - started, 2)}), flush=True)
    runtime = {'seconds': time.monotonic() - started, 'peak_memory_gb': torch.cuda.max_memory_allocated() / 2**30, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'adapter': str(adapter), 'examples': len(rows), 'batch_size': batch_size, 'max_new_tokens': max_new_tokens, 'few_shot': len(examples)}
    return outputs, traces, runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--few-shot', type=int, choices=(0, 3), default=0)
    parser.add_argument('--train', type=Path, default=Path('data/train.jsonl'))
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[:args.limit]
    examples = fewshot_examples(read_jsonl(args.train)) if args.few_shot else []
    outputs, traces, runtime = predict(args.adapter, rows, args.batch_size, args.max_new_tokens, examples)
    write_jsonl(args.output, outputs)
    write_jsonl(args.output.with_suffix('.trace.jsonl'), traces)
    args.output.with_suffix('.runtime.json').write_text(json.dumps(runtime, indent=2))
    print(json.dumps(runtime, indent=2))


if __name__ == '__main__':
    main()
