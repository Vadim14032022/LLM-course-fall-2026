import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from safetensors.torch import load_file
from transformers import TrainerCallback
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

from common import GROUP, LIMIT, N, REV, SEED, load, prompt, read, subset
from score import is_correct
from pairs import build_pairs


class History(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        values = {k: v for k, v in logs.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        with self.path.open('a') as stream:
            print(json.dumps(dict(step=state.global_step, **values)), file=stream)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=['dpo', 'dpo_alt', 'dpo_short', 'dpo_one', 'grpo'])
    args = parser.parse_args()
    name = args.method
    output = Path('adapters', name)
    folder = Path('runs', name)
    if output.exists() or (folder / 'history.jsonl').exists():
        raise FileExistsError(f'Existing run: {name}')
    folder.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load()
    peft = LoraConfig(r=8, lora_alpha=16, lora_dropout=0, target_modules='all-linear',
                      bias='none', task_type='CAUSAL_LM', revision=REV)
    settings = dict(output_dir=str(folder), seed=SEED, data_seed=SEED, logging_steps=1, save_strategy='no',
                    fp16=True, bf16=False, activation_checkpointing=True,
                    activation_checkpointing_kwargs={'use_reentrant': False}, max_grad_norm=1.0,
                    warmup_steps=0.08, lr_scheduler_type='cosine', optim='adamw_torch_fused',
                    disable_tqdm=True, report_to='none', learning_rate=1e-5)
    kwargs = dict(model=model, processing_class=tokenizer, peft_config=peft,
                  callbacks=[History(folder / 'history.jsonl')])
    tasks = subset()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if name == 'grpo':
        counts = Counter()

        def correct(completions, answer, task_id, trainer_state, **kwargs):
            rewards = [float(is_correct(text, ref)) for text, ref in zip(completions, answer, strict=True)]
            counts.update(task_id)
            with (folder / 'rewards.jsonl').open('a') as stream:
                for key, text, reward in zip(task_id, completions, rewards, strict=True):
                    print(json.dumps(dict(step=trainer_state.global_step + 1, id=key, text=text, reward=reward)), file=stream)
            return rewards

        dataset = Dataset.from_list([dict(prompt=prompt(tokenizer, row), answer=row['answer'], task_id=row['id']) for row in tasks])
        config = GRPOConfig(**settings, per_device_train_batch_size=2, gradient_accumulation_steps=16,
                            max_steps=N * GROUP // 32, num_generations=GROUP, max_completion_length=LIMIT,
                            temperature=0.8, top_p=0.95, top_k=0, beta=0.0, loss_type='grpo',
                            generation_kwargs={'use_cache': True}, scale_rewards='group')
        trainer = GRPOTrainer(**kwargs, args=config, train_dataset=dataset, reward_funcs=correct)
    else:
        pairs = read('runs/pairs.jsonl')
        if name == 'dpo_short':
            pairs = build_pairs(read('runs/groups.jsonl'), concise=True)
        by_id = {row['id']: row for row in tasks}
        for pair in pairs:
            row = by_id[pair['id']]
            assert row['question'] == pair['question']
            assert is_correct(pair['chosen'], row['answer']) and not is_correct(pair['rejected'], row['answer'])
        dataset = Dataset.from_list([dict(prompt=prompt(tokenizer, p), chosen=p['chosen'], rejected=p['rejected']) for p in pairs])
        config = DPOConfig(**settings, per_device_train_batch_size=1, gradient_accumulation_steps=4,
                           num_train_epochs=1 if name == 'dpo_one' else 2, max_length=1024, beta=0.3 if name == 'dpo_alt' else 0.1,
                           precompute_ref_log_probs=True, precompute_ref_batch_size=2)
        trainer = DPOTrainer(**kwargs, args=config, train_dataset=dataset)
    trainable = {k: v.numel() for k, v in trainer.model.named_parameters() if v.requires_grad}
    assert trainable and all('lora_' in k for k in trainable)
    if trainer.accelerator.scaler is not None:
        trainer.accelerator.scaler.load_state_dict({**trainer.accelerator.scaler.state_dict(), 'scale': 128.0})
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    if name == 'grpo':
        assert counts == Counter({row['id']: GROUP for row in tasks}), counts
        generations = sum(counts.values())
    else:
        generations = json.loads(Path('runs/collection.json').read_text())['generations']
    assert generations == N * GROUP
    trainer.model.save_pretrained(output)
    tensors = load_file(output / 'adapter_model.safetensors')
    assert all('lora_' in k and torch.isfinite(t).all() for k, t in tensors.items())
    assert any('lora_B' in k and t.count_nonzero() for k, t in tensors.items())
    stats = dict(method=name, beta=config.beta, steps=result.global_step, train_minutes=elapsed / 60,
                 trainable_params=sum(trainable.values()), generations=generations, gpu=torch.cuda.get_device_name(),
                 peak_gib=torch.cuda.max_memory_allocated() / 2**30, loss=result.training_loss)
    (folder / 'training.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(stats)


if __name__ == '__main__':
    main()
