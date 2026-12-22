import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from score import score
from src.common import read_jsonl

ROOT = Path(__file__).resolve().parent


def main():
    import fcntl

    os.chdir(ROOT)
    Path('execution').mkdir(exist_ok=True)
    Path('outputs').mkdir(exist_ok=True)
    lock = open('execution/run.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = Path('execution/status.json')
    if status_path.exists():
        status = json.loads(status_path.read_text())
        assert status['status'] != 'completed', 'All experiments already completed'
    else:
        status = {'status': 'starting', 'completed': [], 'started_at': time.time()}

    def save():
        status['updated_at'] = time.time()
        status_path.write_text(json.dumps(status, indent=2))

    def run(label, command, expected):
        if label in status['completed']:
            assert Path(expected).exists()
            return
        status.update(status='running', stage=label)
        save()
        print('START', label, flush=True)
        with Path('execution/' + label + '.log').open('a') as log:
            subprocess.run([sys.executable, *command], check=True, stdout=log, stderr=subprocess.STDOUT)
        assert Path(expected).exists()
        status['completed'].append(label)
        save()
        print('DONE', label, flush=True)

    save()
    try:
        run('prepare', ['prepare.py'], 'data/train_augmented.jsonl')
        for label, shots in [('base_zero', 0), ('base_three', 3)]:
            run(label, ['predict.py', '--adapter', 'none', '--input', 'data/dev.jsonl', '--output', f'outputs/dev_{label}.jsonl', '--few-shot', str(shots)], f'outputs/dev_{label}.jsonl')
        run('base_test', ['predict.py', '--adapter', 'none', '--input', 'data/test_inputs.jsonl', '--output', 'test_answers_base.jsonl'], 'test_answers_base.jsonl')
        variants = list(json.loads(Path('configs/experiments.json').read_text())['variants'])
        references = read_jsonl('data/dev.jsonl')
        results = []
        for label in ('base_zero', 'base_three'):
            metrics = score(read_jsonl(f'outputs/dev_{label}.jsonl'), references)
            runtime = json.loads(Path(f'outputs/dev_{label}.runtime.json').read_text())
            results.append({'name': label, 'trainable_params': 0, 'train_minutes': 0, 'peak_memory_gb': runtime['peak_memory_gb'], 'dev_accuracy': metrics['accuracy']})
        for variant in variants:
            adapter = Path('adapters') / variant
            command = ['train.py', '--variant', variant]
            if (adapter / 'checkpoints').exists() and list((adapter / 'checkpoints').glob('checkpoint-*')):
                command.append('--resume')
            run('train_' + variant, command, adapter / 'training_metrics.json')
            run('dev_' + variant, ['predict.py', '--adapter', str(adapter), '--input', 'data/dev.jsonl', '--output', f'outputs/dev_{variant}.jsonl'], f'outputs/dev_{variant}.jsonl')
            metrics = score(read_jsonl(f'outputs/dev_{variant}.jsonl'), references)
            Path(f'outputs/dev_{variant}.score.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
            training = json.loads((adapter / 'training_metrics.json').read_text())
            results.append({key: training[key] for key in ('name', 'trainable_params', 'train_minutes', 'peak_memory_gb')} | {'dev_accuracy': metrics['accuracy']})
            with Path('experiments.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['name', 'trainable_params', 'train_minutes', 'peak_memory_gb', 'dev_accuracy'])
                writer.writeheader()
                writer.writerows(results)
        candidates = [row for row in results if row['name'] in variants]
        selected = max(candidates, key=lambda row: (row['dev_accuracy'], -row['trainable_params']))
        Path('configs/selected.json').write_text(json.dumps(selected, indent=2))
        run('final_test', ['predict.py', '--adapter', 'adapters/' + selected['name'], '--input', 'data/test_inputs.jsonl', '--output', 'test_answers.jsonl'], 'test_answers.jsonl')
        status.update(status='completed', selected=selected, finished_at=time.time())
        save()
    except Exception as error:
        status.update(status='failed', error=str(error))
        save()
        raise


if __name__ == '__main__':
    main()
