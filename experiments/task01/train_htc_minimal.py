"""Real GPU/LoRA GRPO plumbing on a constrained one-token arithmetic policy.

Not GSM8K reproduction or a benchmark. Digit restriction and temperature are
part of the policy, and are identical for rollout and gradient computation.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--output', default='run01')
args = parser.parse_args()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

ROOT = Path(args.output)
ROOT.mkdir(parents=True, exist_ok=False)
def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))

started = time.time()
seed = 20261214
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
assert torch.cuda.is_available(), 'Must run inside a Slurm GPU allocation'
revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
snapshot = Path(os.environ["MODEL_PATH"])
config = dict(model='Qwen/Qwen2.5-1.5B-Instruct', revision=revision,
              seed=seed, group_size=32, temperature=2.0, learning_rate=1e-4,
              target_updates=4, max_groups=24, lora_rank=8, lora_alpha=16,
              loss='importance_sampling', advantage='reward - group mean',
              reward='1 if sampled digit equals arithmetic answer, otherwise 0',
              action_space=list('0123456789'), task='synthetic arithmetic, one token',
              limitations=['Not GSM8K or course-model reproduction',
                           'Policy renormalized over ten digits, temperature 2',
                           'No held-out evaluation; before/after are training prompts',
                           'No reference KL penalty, no PPO clipping, one update per group'])
save('config.json', config)
save('environment.json', dict(python=sys.version, host=platform.node(),
     job_id=os.environ.get('SLURM_JOB_ID'), gpu=torch.cuda.get_device_name(0),
     cuda=torch.version.cuda, packages={k: importlib.metadata.version(k)
     for k in ['torch', 'transformers', 'peft', 'accelerate']},
     source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
digit_ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
assert all(len(ids) == 1 for ids in digit_ids), digit_ids
digit_ids = torch.tensor([ids[0] for ids in digit_ids], device='cuda')
base = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
       trust_remote_code=False, torch_dtype=torch.float16, attn_implementation='sdpa').to('cuda')
model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16,
        target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, task_type='CAUSAL_LM'))
model.eval()  # Dropout disabled; gradients remain enabled outside no_grad.
model.config.use_cache = False
trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
initial = {n: p.detach().cpu().clone() for n, p in trainable}
optimizer = torch.optim.AdamW([p for _, p in trainable], lr=config['learning_rate'], weight_decay=0)
save('parameters.json', dict(trainable=sum(p.numel() for _, p in trainable),
                            total=sum(p.numel() for p in model.parameters())))
tasks = [('What is the last digit of 17 + 25?', 2),
         ('What is the last digit of 7 times 8?', 6),
         ('What is the last digit of 9 + 4?', 3),
         ('What is the last digit of 3 times 3?', 9)]
inputs = []
for question, answer in tasks:
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content':
        question + ' Reply with exactly one digit, without explanation.'}],
        tokenize=False, add_generation_prompt=True)
    inputs.append(tokenizer(prompt, return_tensors='pt').to('cuda'))

def distribution(index):
    # The categorical policy is explicitly conditioned on the allowed digits.
    logits = model(**inputs[index]).logits[0, -1, digit_ids].float()
    return torch.distributions.Categorical(logits=logits / config['temperature'])

def evaluate():
    with torch.no_grad():
        return [dict(question=q, answer=a, probabilities=distribution(i).probs.cpu().tolist(),
                     correct_probability=float(distribution(i).probs[a]))
                for i, (q, a) in enumerate(tasks)]

before = evaluate()
save('before.json', before)
updates = 0
records = []
for attempt in range(config['max_groups']):
    i = attempt % len(tasks)
    with torch.no_grad():
        old = distribution(i)
        actions = old.sample((config['group_size'],))
        old_logprobs = old.log_prob(actions)
        rewards = (actions == tasks[i][1]).float()
        advantages = rewards - rewards.mean()
    record = dict(group=attempt, question=tasks[i][0], answer=tasks[i][1],
                  sampled_digits=actions.cpu().tolist(), rewards=rewards.cpu().tolist(),
                  advantages=advantages.cpu().tolist(), mean_reward=float(rewards.mean()))
    if not bool(advantages.abs().any()):
        record['status'] = 'degenerate_group_skipped'
    else:
        optimizer.zero_grad(set_to_none=True)
        current = distribution(i)
        ratio = (current.log_prob(actions) - old_logprobs).exp()
        loss = -(ratio * advantages).mean()
        assert torch.isfinite(loss)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        assert torch.isfinite(grad_norm) and float(grad_norm) > 0
        optimizer.step()
        updates += 1
        with torch.no_grad():
            probability_after = float(distribution(i).probs[tasks[i][1]])
        record.update(status='updated', update=updates, loss=float(loss.detach()),
                      grad_norm=float(grad_norm), ratio_max_error=float((ratio.detach()-1).abs().max()),
                      correct_probability_before=float(old.probs[tasks[i][1]]),
                      correct_probability_after=probability_after)
    records.append(record)
    save('groups.json', records)
    print(json.dumps(record), flush=True)
    if updates == config['target_updates']:
        break
assert updates == config['target_updates'], 'Insufficient nondegenerate groups; inspect groups.json'
after = evaluate()
save('after.json', after)
delta_sq = sum(float((p.detach().cpu().float() - initial[n].float()).square().sum()) for n, p in trainable)
assert delta_sq > 0, 'No adapter parameter change'
model.save_pretrained(ROOT / 'adapter', safe_serialization=True)
with torch.no_grad():
    expected = distribution(0).probs.clone()
model.load_adapter(ROOT / 'adapter', adapter_name='reload_check', is_trainable=False)
model.set_adapter('reload_check')
model.eval()
with torch.no_grad():
    reload_error = float((distribution(0).probs - expected).abs().max())
assert reload_error < 1e-5, reload_error
summary = dict(status='REAL_GPU_GRPO_SMOKE_COMPLETED', updates=updates, groups=len(records),
               sampled_actions=len(records)*config['group_size'],
               degenerate_groups=sum(r['status'] != 'updated' for r in records),
               adapter_parameter_l2_change=delta_sq**0.5,
               checkpoint_reload_max_probability_error=reload_error,
               mean_correct_probability_before=sum(r['correct_probability'] for r in before)/len(before),
               mean_correct_probability_after=sum(r['correct_probability'] for r in after)/len(after),
               peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3,
               elapsed_seconds=time.time()-started,
               interpretation='Training plumbing verified; not evidence of generalization or benchmark improvement')
save('summary.json', summary)
print(json.dumps(summary), flush=True)
