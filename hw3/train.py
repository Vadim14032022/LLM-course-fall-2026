import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from src.common import MODEL_ID, REVISION, load_model, messages, read_jsonl


def encode_rows(rows, tokenizer, max_length):
    encoded, omitted = [], []
    for row in rows:
        prefix = tokenizer.apply_chat_template(messages(row), tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
        answer = json.dumps(row['answers'], ensure_ascii=False, separators=(',', ':')) + tokenizer.eos_token
        suffix = tokenizer.encode(answer, add_special_tokens=False)
        if len(prefix) + len(suffix) > max_length:
            omitted.append({'id': row['id'], 'tokens': len(prefix) + len(suffix)})
            continue
        encoded.append({'input_ids': prefix + suffix, 'attention_mask': [1] * (len(prefix) + len(suffix)), 'labels': [-100] * len(prefix) + suffix})
    return encoded, omitted


def main():
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments, set_seed

    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', default='lora_r16_all')
    parser.add_argument('--config', type=Path, default=Path('configs/experiments.json'))
    parser.add_argument('--train', type=Path, default=Path('data/train_augmented.jsonl'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    configs = json.loads(args.config.read_text())
    common, variant = configs['common'], configs['variants'][args.variant]
    output = args.output or Path('adapters') / args.variant
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'training_metrics.json').exists(), 'Completed run already exists'
    set_seed(common['seed'])
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = load_model(quantized=variant['quantized'], training=True)
    if variant['quantized']:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    lora = LoraConfig(r=variant['rank'], lora_alpha=variant['alpha'], lora_dropout=common['lora_dropout'], target_modules=variant['targets'], bias='none', task_type='CAUSAL_LM', revision=REVISION)
    model = get_peft_model(model, lora)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable and all('lora_' in name for name, _ in trainable)
    trainable_params = sum(parameter.numel() for _, parameter in trainable)
    encoded, omitted = encode_rows(read_jsonl(args.train), tokenizer, common['max_length'])
    assert encoded
    preparation = {'variant': args.variant, 'common': common, 'adapter': variant, 'base_model': MODEL_ID, 'base_revision': REVISION, 'train_sha256': hashlib.sha256(args.train.read_bytes()).hexdigest(), 'trainable_params': trainable_params, 'training_examples': len(encoded), 'omitted': omitted, 'max_encoded_length': max(len(row['input_ids']) for row in encoded), 'trainable_modules': [name for name, _ in trainable]}
    (output / 'preparation.json').write_text(json.dumps(preparation, indent=2))
    training = TrainingArguments(output_dir=str(output / 'checkpoints'), num_train_epochs=common['epochs'], max_steps=args.max_steps, per_device_train_batch_size=common['batch_size'], gradient_accumulation_steps=common['gradient_accumulation_steps'], learning_rate=common['learning_rate'], warmup_steps=common['warmup_ratio'], lr_scheduler_type='cosine', weight_decay=0.01, max_grad_norm=1.0, fp16=True, bf16=False, activation_checkpointing=True, activation_checkpointing_kwargs={'use_reentrant': False}, optim='adamw_torch_fused', logging_steps=1 if args.max_steps > 0 else 10, save_strategy='steps', save_steps=100, save_total_limit=1, report_to='none', seed=common['seed'], data_seed=common['seed'], dataloader_num_workers=2, remove_unused_columns=False, train_sampling_strategy='group_by_length')

    class Progress(TrainerCallback):
        def on_log(self, training_args, state, control, logs=None, **kwargs):
            record = {'step': state.global_step, 'epoch': state.epoch, **(logs or {})}
            with (output / 'training_log.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            (output / 'progress.json').write_text(json.dumps(record, indent=2))

    trainer = Trainer(model=model, args=training, train_dataset=Dataset.from_list(encoded), data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100), processing_class=tokenizer, callbacks=[Progress()])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    trainer.save_model(str(output))
    tokenizer.save_pretrained(output)
    metrics = {'name': args.variant, 'trainable_params': trainable_params, 'train_minutes': elapsed / 60, 'peak_memory_gb': torch.cuda.max_memory_allocated() / 2**30, 'training_examples': len(encoded), 'omitted_examples': len(omitted), 'steps': trainer.state.global_step, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'metrics': result.metrics, 'common': common, 'adapter': variant}
    (output / 'training_metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
