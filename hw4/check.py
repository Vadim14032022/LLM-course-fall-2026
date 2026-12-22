import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file

from common import GROUP, N, REV, SEED, read, subset, write
from evaluate import FINAL_DPO, check, inspect_format
from pairs import build_pairs
from score import same_number


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package(name):
    folder = Path('adapters', FINAL_DPO if name == 'dpo' else name)
    archive = Path('adapters', name + '.zip')
    config = json.loads((folder / 'adapter_config.json').read_text())
    assert config['revision'] == REV and config['peft_type'] == 'LORA'
    tensors = load_file(folder / 'adapter_model.safetensors')
    assert all('lora_' in k and torch.isfinite(v).all() for k, v in tensors.items())
    assert any('lora_B' in k and v.count_nonzero() for k, v in tensors.items())
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for file in ['adapter_config.json', 'adapter_model.safetensors']:
            z.writestr(f'{folder.name}/{file}', (folder / file).read_bytes())
    with ZipFile(archive) as z:
        z.extractall('runs/unpacked')
    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=64)
    args = parser.parse_args()
    inputs = read('data/test_inputs.jsonl')
    train = {r['id']: r for r in subset()}
    groups = read('runs/groups.jsonl')
    assert len(groups) == len(train) == N
    assert {g['id'] for g in groups} == set(train)
    for group in groups:
        ref = train[group['id']]
        assert len(group['texts']) == GROUP
        assert group['question'] == ref['question'] and group['answer'] == ref['answer']
    assert build_pairs(groups) == read('runs/pairs.jsonl')
    assert len(inputs) == 1319 and all(set(r) == {'id', 'question'} for r in inputs)
    sample = random.Random(SEED).sample(inputs, args.size)
    write('runs/sample.jsonl', sample)
    result = {}
    for name in ['base', 'dpo', 'grpo']:
        path = f'test_answers_{name}.jsonl'
        rows = read(path)
        check(rows, inputs)
        info = inspect_format(rows)
        info['file_sha256'] = digest(path)
        result[name] = info
        if name == 'base':
            continue
        archive = package(name)
        info['variant'] = FINAL_DPO if name == 'dpo' else name
        info['archive_sha256'] = digest(archive)
        info['format_ok'] = info['parsed'] / len(rows) >= .95
        output = f'runs/repeat_{name}.jsonl'
        subprocess.run([sys.executable, 'predict.py', '--adapter', 'runs/unpacked/' + info['variant'],
                        '--input', 'runs/sample.jsonl', '--output', output], check=True)
        repeated = read(output)
        check(repeated, sample)
        answers = {r['id']: r['answer'] for r in rows}
        info['matching_numbers'] = sum(same_number(r['answer'], answers[r['id']]) for r in repeated)
        info['sample'] = len(sample)
        info['repro_ok'] = info['matching_numbers'] / len(sample) >= .9
        info['gpu'] = torch.cuda.get_device_name()
    print(json.dumps(result, indent=2))
    Path('results/check.json').write_text(json.dumps(result, indent=2))
    assert all(result[n]['format_ok'] and result[n]['repro_ok'] for n in ('dpo', 'grpo'))


if __name__ == '__main__':
    main()
