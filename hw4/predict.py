import argparse
import json
import time
from pathlib import Path

import torch

from common import generate, load, read, write
from score import extract_answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--zero-shot', action='store_true')
    args = parser.parse_args()
    model, tokenizer = load(args.adapter)
    model.eval()
    rows = read(args.input)
    results, lengths = [], []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        for row, (text, length) in zip(batch, generate(model, tokenizer, batch, zero_shot=args.zero_shot), strict=True):
            results.append(dict(id=row['id'], text=text, answer=extract_answer(text)))
            lengths.append(length)
        print(len(results), '/', len(rows), round(time.monotonic() - start, 1), flush=True)
    write(args.output, results)
    stats = dict(seconds=time.monotonic() - start, mean_answer_tokens=sum(lengths) / len(rows),
                 peak_gib=torch.cuda.max_memory_allocated() / 2**30, count=len(results),
                 parsed=sum(row['answer'] is not None for row in results))
    print(json.dumps(stats))
    Path('runs').mkdir(exist_ok=True)
    Path('runs', args.output.stem + '.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
