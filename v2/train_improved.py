"""Project 2: label-only SFT and single-GPU GRPO. Adapted from course baseline.py.
Official prompt, parser, frozen base model, and inference are unchanged.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from baseline import CAP, load_base
from reward import INVALID, arithmetic_reward, messages, parse_answer

TRAIN_HASH = '091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6'


def training_rows():
    path = Path(__file__).resolve().parent / 'train.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != TRAIN_HASH:
        raise ValueError('Training CSV differs from the original course training file.')
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1800 and all(r['id'].startswith('train_') for r in rows)
    return rows


def shaped_reward(completions, answer, **kwargs):
    """Exact matches dominate; small bounded proximity reward for parsed errors.
    Uses provided TRAIN labels only; never evaluates arithmetic expressions.
    """
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    rewards = []
    for text, label in zip(texts, answer):
        pred, target = parse_answer(text), int(label)
        if pred == INVALID:
            rewards.append(0.0)
        elif pred == target:
            rewards.append(1.0)
        else:
            relative_error = abs(pred - target) / max(1, abs(target))
            rewards.append(0.1 + 0.1 / (1.0 + relative_error))
    return rewards


def model_and_tokenizer(args):
    from peft import LoraConfig, PeftModel, get_peft_model
    model, tok, bf16 = load_base()
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            task_type='CAUSAL_LM', r=args.rank, lora_alpha=2*args.rank,
            target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, bias='none'))
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert 'lora_' in name, f'Unexpected trainable weight: {name}'
            param.data = param.data.float()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < count <= CAP, f'Parameter cap violated: {count}'
    print(f'Trainable parameters: {count:,}', flush=True)
    return model, tok, bf16, count


def sft_dataset(tok, rows):
    from datasets import Dataset
    examples = []
    for row in rows:
        prompt = messages(row['expression'])
        # The only target is the label supplied by the course, not a generated trace.
        completion = [{'role': 'assistant', 'content': 'FINAL: ' + row['answer']}]
        prefix = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        whole = tok.apply_chat_template(prompt + completion, tokenize=True, add_generation_prompt=False)
        assert whole[:len(prefix)] == prefix, 'Chat template prefix mismatch'
        # Keep assistant completion and its end-of-message token; no prompt loss.
        labels = [-100] * len(prefix) + whole[len(prefix):]
        examples.append({'input_ids': whole, 'attention_mask': [1]*len(whole), 'labels': labels})
    return Dataset.from_list(examples)


def sft_collator(tok):
    import torch
    def collate(examples):
        size = max(len(x['input_ids']) for x in examples)
        size = ((size + 7)//8)*8
        data = {'input_ids': [], 'attention_mask': [], 'labels': []}
        for x in examples:
            n = size-len(x['input_ids'])
            data['input_ids'].append(x['input_ids']+[tok.pad_token_id]*n)
            data['attention_mask'].append(x['attention_mask']+[0]*n)
            data['labels'].append(x['labels']+[-100]*n)
        return {k: torch.tensor(v, dtype=torch.long) for k,v in data.items()}
    return collate


def train(args):
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    rows = training_rows()
    set_seed(args.seed)
    model, tok, bf16, n = model_and_tokenizer(args)
    args.output.mkdir(parents=True, exist_ok=True)
    common = dict(output_dir=str(args.output), learning_rate=args.lr,
                  fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={'use_reentrant':False},
                  logging_steps=5, report_to='none', seed=args.seed,
                  data_seed=args.seed, remove_unused_columns=False,
                  optim='adamw_torch', max_grad_norm=1.0,
                  warmup_ratio=0.05, lr_scheduler_type='cosine')
    if args.mode == 'sft':
        model.config.use_cache = False
        cfg = TrainingArguments(**common, num_train_epochs=args.epochs,
                                max_steps=args.steps if args.steps else -1,
                                per_device_train_batch_size=8, gradient_accumulation_steps=4,
                                save_strategy='no')
        trainer = Trainer(model=model, args=cfg, train_dataset=sft_dataset(tok, rows),
                          data_collator=sft_collator(tok), processing_class=tok)
    else:
        # G=8; effective batch 16 = two prompt groups per optimizer step.
        # Match group size to effective batch so TRL can normalize within groups.
        if 16 % args.group or args.group < 2:
            raise ValueError('Group size must divide 16 and be >=2')
        dataset = Dataset.from_list([{'prompt': messages(r['expression']),
                                      'answer': int(r['answer'])} for r in rows])
        # Fixed warmup and constant LR make the first 150 steps comparable
        # between the two reward runs even when their total lengths differ.
        common.update(warmup_ratio=0.0, warmup_steps=30, lr_scheduler_type='constant_with_warmup')
        cfg = GRPOConfig(**common, max_steps=args.steps, per_device_train_batch_size=4,
                         gradient_accumulation_steps=4, num_generations=args.group,
                         max_prompt_length=128, max_completion_length=64,
                         temperature=args.temperature, top_p=1.0, top_k=None,
                         beta=args.beta, loss_type='grpo', num_iterations=1,
                         use_vllm=False, save_strategy='steps', save_steps=args.save_every,
                         save_only_model=False)
        trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok,
                              reward_funcs=arithmetic_reward if args.reward=='exact' else shaped_reward,
                              train_dataset=dataset)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(args.output/'adapter'))
    tok.save_pretrained(str(args.output/'adapter'))
    stats = dict(trainable_parameters=n, seconds=time.monotonic()-start,
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 gpu=torch.cuda.get_device_name(), mode=args.mode,
                 optimizer_steps=trainer.state.global_step,
                 config={k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    (args.output/'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    (args.output/'stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats,indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['sft','grpo'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--init-adapter', type=Path)
    p.add_argument('--resume', type=Path, help='Resume the same interrupted GRPO run from a full checkpoint')
    p.add_argument('--rank', type=int, default=14)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float)
    p.add_argument('--epochs', type=float, default=2)
    p.add_argument('--steps', type=int)
    p.add_argument('--group', type=int, default=8)
    p.add_argument('--temperature', type=float, default=0.9)
    p.add_argument('--beta', type=float, default=0.01)
    p.add_argument('--reward', choices=['exact','shaped'], default='shaped')
    p.add_argument('--save-every', type=int, default=150)
    args = p.parse_args()
    if args.lr is None: args.lr = 1e-4 if args.mode=='sft' else 2e-5
    if args.steps is None: args.steps = 0 if args.mode=='sft' else 900
    if args.mode == 'grpo' and args.steps <= 0: p.error('GRPO requires positive steps')
    train(args)
