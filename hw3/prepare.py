import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from src.common import augment_train, read_jsonl, write_jsonl

COMMIT = '1347d27bbeef34551cee8e9ac4983541487af2f4'
BASE_URL = f'https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{COMMIT}/homeworks/hw03_lora_tools/data/'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ('train', 'dev', 'test_inputs'):
        path = args.data_dir / (name + '.jsonl')
        if not path.exists():
            with urllib.request.urlopen(BASE_URL + path.name, timeout=60) as response:
                path.write_bytes(response.read())
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    splits = {name: read_jsonl(args.data_dir / (name + '.jsonl')) for name in hashes}
    for name, rows in splits.items():
        assert len({row['id'] for row in rows}) == len(rows)
        for other, other_rows in splits.items():
            if name != other:
                assert not {row['query'] for row in rows} & {row['query'] for row in other_rows}
    rows, provenance = augment_train(splits['train'])
    write_jsonl(args.data_dir / 'train_augmented.jsonl', rows)
    write_jsonl(args.data_dir / 'augmentation_provenance.jsonl', provenance)
    metadata = {'course_commit': COMMIT, 'hashes': hashes, 'split_sizes': {name: len(values) for name, values in splits.items()}, 'training_examples': len(rows), 'added_no_tool': len(provenance), 'augmentation': 'Remove all called functions from existing train examples that retain at least one distractor tool; preserve query; set answers to []', 'seed': 42}
    Path('execution').mkdir(exist_ok=True)
    Path('execution/data_preparation.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
