import csv
import json
from pathlib import Path

from score import compare, extract_answer, is_correct, read_jsonl, score


FINAL_DPO = 'dpo_one'
VARIANTS = ['dpo', 'dpo_alt', 'dpo_short', 'dpo_one', 'grpo']


def rows(path):
    data, bad = read_jsonl(path)
    assert not bad and data, path
    return data


def load(path):
    return json.loads(Path(path).read_text())


def check(predictions, inputs):
    assert [p['id'] for p in predictions] == [r['id'] for r in inputs]
    assert len({p['id'] for p in predictions}) == len(inputs)
    assert all(p['answer'] == extract_answer(p['text']) for p in predictions)


def inspect_format(data):
    parsed = [row for row in data if extract_answer(row['text']) is not None]
    return dict(total=len(data), parsed=len(parsed),
                repeats_example=sum('Lara' in row['text'] and '16 + 10' in row['text'] for row in data),
                bare=sum(not row['text'].partition('####')[0].strip() for row in parsed),
                short_prefix=sum(len(row['text'].partition('####')[0].strip()) < 15 for row in parsed),
                multiple=sum(row['text'].count('####') > 1 for row in data))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from collections import defaultdict

    ref = rows('data/dev.jsonl')
    test = rows('data/test_inputs.jsonl')
    assert len(test) == 1319 and len(ref) == 300
    stats, table, dev = {}, [], {}
    for name in ['base', *VARIANTS]:
        path = 'runs/dev_' + name
        predictions = rows(path + '.jsonl')
        check(predictions, ref)
        dev[name] = score(predictions, ref)
        info = {k: v for k, v in dev[name].items() if k != 'correct'}
        info['dev_format'] = inspect_format(predictions)
        if name != 'base':
            info['comparison'] = compare(dev[name], dev['base'])
        if name in ('base', FINAL_DPO, 'grpo'):
            label = 'dpo' if name == FINAL_DPO else name
            outputs = rows('test_answers_' + label + '.jsonl')
            check(outputs, test)
            info['test_format'] = inspect_format(outputs)
        stats[name] = info
        training = load(f'runs/{name}/training.json') if name != 'base' else dict(generations=0, train_minutes=0)
        table.append(dict(name=name, method=name.split('_')[0], generations=training['generations'],
                          train_minutes=training['train_minutes'], dev_accuracy=info['accuracy'],
                          mean_answer_tokens=load(path + '.json')['mean_answer_tokens']))
    pilot = rows('runs/dev_zero.jsonl')
    check(pilot, ref)
    zero = score(pilot, ref)
    stats['base_zero'] = {k: v for k, v in zero.items() if k != 'correct'}
    table.append(dict(name='base_zero', method='base', generations=0, train_minutes=0,
                      dev_accuracy=zero['accuracy'], mean_answer_tokens=load('runs/dev_zero.json')['mean_answer_tokens']))
    stats['grpo_vs_final_dpo'] = compare(dev['grpo'], dev[FINAL_DPO])
    stats['short_vs_dpo'] = compare(dev['dpo_short'], dev['dpo'])
    stats['dpo_alt_vs_dpo'] = compare(dev['dpo_alt'], dev['dpo'])
    groups = rows('runs/groups.jsonl')
    gold = {row['id']: row['answer'] for row in rows('data/train.jsonl')}
    rewards = rows('runs/grpo/rewards.jsonl')
    grouped = defaultdict(list)
    by_task = defaultdict(list)
    for row in rewards:
        assert row['reward'] == is_correct(row['text'], gold[row['id']])
        grouped[row['step']].append(row['reward'])
        by_task[row['id']].append(row['reward'])
    assert {g['id']: len(g['texts']) for g in groups} == {key: len(v) for key, v in by_task.items()}
    assert len(rewards) == sum(len(g['texts']) for g in groups)
    assert all(r['generations'] == len(rewards) for r in table if r['method'] != 'base')
    history = rows('runs/grpo/history.jsonl')
    logged = {r['step']: r['reward'] for r in history if 'reward' in r}
    assert sorted(grouped) == sorted(logged)
    for step, values in grouped.items():
        assert abs(sum(values) / len(values) - logged[step]) < 1e-6
    stats['rollout_format'] = inspect_format(rewards)
    stats['rewarded_format'] = inspect_format([r for r in rewards if r['reward']])
    stats['mixed_grpo'] = sum(len(set(v)) > 1 for v in by_task.values())
    steps = sorted(grouped)
    means = [sum(grouped[i]) / len(grouped[i]) for i in steps]
    smooth = [sum(means[max(i-4, 0):i+1]) / min(i+1, 5) for i in range(len(steps))]
    Path('results').mkdir(exist_ok=True)
    with open('results/rewards.csv', 'w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['step', 'mean_reward', 'moving_mean_5'])
        writer.writerows(zip(steps, means, smooth))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
    ax.plot(steps, means, color='#8aabcf', marker='o', ms=3, label='Step mean')
    ax.plot(steps, smooth, color='#054a66', lw=2.3, label='Trailing mean, up to 5 steps')
    ax.set(xlabel='GRPO step', ylabel='Fraction correct', ylim=(0, 1))
    ax.legend(loc='upper left', frameon=False)
    ax.grid(axis='y', alpha=.2)
    fig.savefig('reward_curve.png', dpi=180)
    plt.close(fig)
    with open('experiments.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    Path('results/metrics.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
