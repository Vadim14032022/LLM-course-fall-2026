import csv
import hashlib
import json
from pathlib import Path

from score import norm_calls, score
from src.common import REVISION, read_jsonl


def main():
    import torch
    from safetensors.torch import load_file

    inputs = read_jsonl('data/test_inputs.jsonl')
    expected_ids = {row['id'] for row in inputs}
    checks = {}
    for name in ('test_answers_base.jsonl', 'test_answers.jsonl'):
        rows = read_jsonl(name)
        assert len(rows) == len(inputs) == len({row['id'] for row in rows})
        assert {row['id'] for row in rows} == expected_ids
        valid = sum(norm_calls(row.get('calls')) is not None for row in rows)
        if name == 'test_answers.jsonl':
            assert valid / len(rows) >= .95
        checks[name] = {'examples': len(rows), 'valid_share': valid / len(rows), 'sha256': hashlib.sha256(Path(name).read_bytes()).hexdigest()}
    config = json.loads(Path('configs/experiments.json').read_text())
    selected = json.loads(Path('configs/selected.json').read_text())
    experiments = list(csv.DictReader(Path('experiments.csv').open()))
    names = {row['name'] for row in experiments}
    assert set(config['variants']) <= names
    assert {'base_zero', 'base_three'} <= names
    data_hashes, training_counts, steps = set(), set(), set()
    weights = {}
    for variant in config['variants']:
        folder = Path('adapters') / variant
        prep = json.loads((folder / 'preparation.json').read_text())
        metrics = json.loads((folder / 'training_metrics.json').read_text())
        adapter = json.loads((folder / 'adapter_config.json').read_text())
        assert prep['common'] == config['common']
        assert metrics['common'] == config['common']
        assert metrics['adapter'] == config['variants'][variant]
        assert prep['base_revision'] == REVISION
        assert adapter['revision'] == REVISION
        assert all('lora_' in name for name in prep['trainable_modules'])
        weight_path = folder / 'adapter_model.safetensors'
        tensors = load_file(str(weight_path), device='cpu')
        assert all('lora_' in name and torch.isfinite(value).all() for name, value in tensors.items())
        assert all(torch.count_nonzero(value) > 0 for name, value in tensors.items() if 'lora_B' in name)
        assert sum(value.numel() for value in tensors.values()) == metrics['trainable_params']
        weights[variant] = {'sha256': hashlib.sha256(weight_path.read_bytes()).hexdigest(), 'tensors': len(tensors), 'all_finite': True}
        data_hashes.add(prep['train_sha256'])
        training_counts.add(metrics['training_examples'])
        steps.add(metrics['steps'])
        result = score(read_jsonl(f'outputs/dev_{variant}.jsonl'), read_jsonl('data/dev.jsonl'))
        row = next(row for row in experiments if row['name'] == variant)
        assert abs(float(row['dev_accuracy']) - result['accuracy']) < 1e-12
        assert int(row['trainable_params']) == metrics['trainable_params']
    assert len(data_hashes) == len(training_counts) == len(steps) == 1
    chosen_row = next(row for row in experiments if row['name'] == selected['name'])
    assert float(chosen_row['dev_accuracy']) == max(float(row['dev_accuracy']) for row in experiments if row['name'] in config['variants'])
    report = {'status': 'passed', 'predictions': checks, 'training_examples': next(iter(training_counts)), 'steps_per_variant': next(iter(steps)), 'selected': selected, 'model_revision': REVISION, 'weights': weights}
    Path('execution/submission_validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
