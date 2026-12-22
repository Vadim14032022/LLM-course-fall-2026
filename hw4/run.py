import fcntl
import subprocess
import sys
from pathlib import Path

from evaluate import FINAL_DPO, VARIANTS


def main():
    root = Path('runs')
    root.mkdir(exist_ok=True)
    lock = (root / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def launch(label, command, target):
        finished = Path(target).exists()
        if command[0] == 'predict.py':
            finished = finished and (root / (Path(target).stem + '.json')).exists()
        if finished:
            print('Found', target, flush=True)
            return
        print('Start', label, flush=True)
        with (root / (label + '.log')).open('a') as log:
            subprocess.run([sys.executable, '-u', *command], check=True, stdout=log, stderr=subprocess.STDOUT)
        assert Path(target).is_file()
        print('Done', label, flush=True)

    def predict(name, split):
        is_dev = split == 'dev'
        source = 'data/dev.jsonl' if is_dev else 'data/test_inputs.jsonl'
        output = f'runs/dev_{name}.jsonl' if is_dev else f'test_answers_{name}.jsonl'
        variant = FINAL_DPO if not is_dev and name == 'dpo' else name
        adapter = 'none' if name == 'base' else 'adapters/' + variant
        launch(split + '_' + name, ['predict.py', '--adapter', adapter, '--input', source, '--output', output], output)

    subprocess.run([sys.executable, 'prepare.py'], check=True)
    launch('dev_zero', ['predict.py', '--zero-shot', '--adapter', 'none', '--input', 'data/dev.jsonl',
                        '--output', 'runs/dev_zero.jsonl'], 'runs/dev_zero.jsonl')
    predict('base', 'dev')
    launch('collection', ['pairs.py'], root / 'collection.json')
    for name in VARIANTS:
        launch('train_' + name, ['train.py', name], root / name / 'training.json')
        predict(name, 'dev')
    for name in ['base', 'dpo', 'grpo']:
        predict(name, 'test')
    subprocess.run([sys.executable, 'evaluate.py'], check=True)


if __name__ == '__main__':
    main()
