import csv
import json
from pathlib import Path

from score import score
from src.common import read_jsonl


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    experiments = list(csv.DictReader(Path('experiments.csv').open()))
    selected = json.loads(Path('configs/selected.json').read_text())
    references = read_jsonl('data/dev.jsonl')
    summary = {}
    for row in experiments:
        result = score(read_jsonl('outputs/dev_' + row['name'] + '.jsonl'), references)
        summary[row['name']] = {key: value for key, value in result.items() if key != 'details'}
    Path('outputs/dev_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    predictions = read_jsonl('outputs/dev_' + selected['name'] + '.jsonl')
    result = score(predictions, references)
    by_id = {row['id']: row for row in references}
    predicted = {row['id']: row for row in predictions}
    errors = [{**detail, 'query': by_id[detail['id']]['query'], 'tools': by_id[detail['id']]['tools'], 'expected': by_id[detail['id']]['answers'], 'got': predicted[detail['id']]['calls']} for detail in result['details'] if not detail['correct']]
    chosen, seen = [], set()
    for reason in dict.fromkeys(row['reason'] for row in errors):
        row = next(row for row in errors if row['reason'] == reason)
        chosen.append(row)
        seen.add(row['id'])
    for row in errors:
        if len(chosen) >= 5:
            break
        if row['id'] not in seen:
            chosen.append(row)
            seen.add(row['id'])
    Path('outputs/report_errors.json').write_text(json.dumps(chosen[:5], ensure_ascii=False, indent=2))
    labels = [row['name'].replace('_', '\n') for row in experiments]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    values = [float(row['dev_accuracy']) * 100 for row in experiments]
    axes[0].bar(labels, values, color=['#6c757d' if row['name'].startswith('base') else '#2364aa' for row in experiments])
    axes[0].set_ylabel('Dev exact match, %')
    axes[0].set_ylim(0, 100)
    axes[0].bar_label(axes[0].containers[0], labels=[f'{value:.1f}' for value in values], padding=3)
    trained = [row for row in experiments if not row['name'].startswith('base')]
    memory = [float(row['peak_memory_gb']) for row in trained]
    axes[1].bar([row['name'].replace('_', '\n') for row in trained], memory, color='#2a9d8f')
    axes[1].set_ylabel('Peak CUDA allocated, GiB')
    axes[1].set_ylim(0, max(memory) * 1.15)
    axes[1].bar_label(axes[1].containers[0], labels=[f'{value:.2f}' for value in memory], padding=3)
    fig.savefig('comparison.png', dpi=180)
    plt.close(fig)
    print(json.dumps({'selected': selected, 'errors_for_report': len(chosen[:5]), 'summary': summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
