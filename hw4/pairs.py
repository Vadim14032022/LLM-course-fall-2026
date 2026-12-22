import json
import time
from pathlib import Path

import torch

from common import GROUP, generate, load, subset, write
from score import is_correct


def build_pairs(groups, concise=False):
    pairs = []
    for group in groups:
        good, bad = [], []
        for candidate in group['texts']:
            (good if is_correct(candidate, group['answer']) else bad).append(candidate)
        if concise and good and bad:
            good = [min(good, key=len)]
            bad = [max(bad, key=len)]
        for chosen, rejected in zip(good, bad):
            if chosen != rejected:
                pairs.append(dict(id=group['id'], question=group['question'], chosen=chosen, rejected=rejected))
    return pairs


def main():
    model, tokenizer = load()
    model.eval()
    rows = subset()
    groups = []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(rows), 8):
        batch = rows[i:i + 8]
        candidates = generate(model, tokenizer, batch, sample=True)
        assert len(candidates) == GROUP * len(batch)
        for j, row in enumerate(batch):
            texts = [text for text, length in candidates[j * GROUP:(j + 1) * GROUP]]
            groups.append(dict(id=row['id'], question=row['question'], answer=row['answer'], texts=texts))
        write('runs/groups.jsonl', groups)
        print(len(groups), len(build_pairs(groups)), round(time.monotonic() - start, 1), flush=True)
    pairs = build_pairs(groups)
    write('runs/pairs.jsonl', pairs)
    stats = dict(seconds=time.monotonic() - start, generations=sum(len(g['texts']) for g in groups),
                 pairs=len(pairs), mixed=len({p['id'] for p in pairs}),
                 peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    Path('runs/collection.json').write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == '__main__':
    main()
