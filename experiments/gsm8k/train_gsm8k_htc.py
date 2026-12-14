"""HTC adaptation of the course GSM8K GRPO loop; fresh base, full-vocab text.

Prompt/reward helpers are copied unchanged into course_logic.py. The local
loss explicitly averages token objectives over all nondegenerate completion
tokens in a step; this does not claim bitwise equivalence to PyTRIO reduction.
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

START = time.time()
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
parser.add_argument('--steps', type=int, default=4)
parser.add_argument('--batch-size', type=int, default=2)
parser.add_argument('--group-size', type=int, default=4)
parser.add_argument('--max-tokens', type=int, default=512)
parser.add_argument('--eval-size', type=int, default=4)
args = parser.parse_args()
OUT = Path(args.output)
OUT.mkdir(parents=True, exist_ok=False)
def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))
def log(event, **kwargs):
    print(json.dumps({'event':event, 'elapsed_seconds':time.time()-START, **kwargs}), flush=True)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
log('start', job_id=os.environ.get('SLURM_JOB_ID'))
sys.path.insert(0, str(HERE))
from course_logic import build_prompt, grade_answer, extract_boxed, extract_gsm8k_answer
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import LoraConfig, get_peft_model
log('imports_ready')
assert torch.cuda.is_available()
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
snapshot = Path(os.environ["MODEL_PATH"])
train = [json.loads(s) for s in (HERE/'data/train.jsonl').read_text().splitlines()]
test = [json.loads(s) for s in (HERE/'data/test.jsonl').read_text().splitlines()]
assert len(train) == 7473 and len(test) == 1319
assert args.steps * args.batch_size <= len(train)
assert not ({r['question'] for r in train[:args.steps*args.batch_size]} &
            {r['question'] for r in test[:args.eval_size]})
config = dict(model='Qwen/Qwen2.5-1.5B-Instruct', revision=revision, fresh_base=True,
    course_commit='6065110c457832bf37b2a205c89cabba9bffb7b7', seed=42,
    steps=args.steps, batch_size=args.batch_size, group_size=args.group_size,
    max_tokens=args.max_tokens, temperature=1.0, top_p=1.0, top_k=0,
    lora_rank=32, lora_alpha=64, lora_targets=['q_proj','v_proj'],
    learning_rate=4e-5, betas=[0.9,0.95], weight_decay=0.0, grad_clip=1.0,
    loss='importance_sampling', advantage='reward - same-prompt group mean',
    reduction='sum token objectives / all nondegenerate completion tokens per step',
    train_indices=list(range(args.steps*args.batch_size)), eval_split='test',
    eval_indices=list(range(args.eval_size)), eval_decoding='greedy',
    data_sources={split:dict(url=f'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl',
                            sha256=sha(HERE/f'data/{split}.jsonl'), rows=len(rows))
                  for split,rows in [('train',train),('test',test)]},
    limitations=['Different model/backend/budget from course demo',
                 'Tiny fixed test subset is a smoke check, not benchmark accuracy',
                 'No critic, reference KL, PPO clipping, or standard-deviation normalization',
                 'Native token reduction explicitly defined; not verified identical to PyTRIO'])
save('config.json', config)
save('environment.json', dict(job_id=os.environ.get('SLURM_JOB_ID'),host=platform.node(),
    python=sys.version,gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
    packages={k:importlib.metadata.version(k) for k in ['torch','transformers','peft','accelerate']},
    source_sha256=sha(__file__),course_logic_sha256=sha(HERE/'course_logic.py')))
tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
base = AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,
    trust_remote_code=False,torch_dtype=torch.float16,attn_implementation='sdpa').to('cuda')
model = get_peft_model(base,LoraConfig(r=32,lora_alpha=64,target_modules=['q_proj','v_proj'],
    lora_dropout=0.0,task_type='CAUSAL_LM'))
model.eval()  # Disable dropout; this does not disable autograd.
trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
initial = {n:p.detach().cpu().clone() for n,p in trainable}
save('parameters.json', dict(trainable=sum(p.numel() for _,p in trainable),
                             total=sum(p.numel() for p in model.parameters())))
optimizer = torch.optim.AdamW([p for _,p in trainable],lr=4e-5,betas=(0.9,0.95),weight_decay=0)
eos_ids = list(dict.fromkeys([tokenizer.eos_token_id,tokenizer.convert_tokens_to_ids('<|im_end|>')]))
assert all(isinstance(i,int) and i >= 0 for i in eos_ids)
pad_id = tokenizer.eos_token_id
generation = GenerationConfig(do_sample=True,temperature=1.0,top_p=1.0,top_k=0,
    max_new_tokens=args.max_tokens,eos_token_id=eos_ids,pad_token_id=pad_id,
    repetition_penalty=1.0,use_cache=True)
log('model_ready')

def completion(seq, plen):
    ids = seq[plen:].tolist()
    for j,t in enumerate(ids):
        if t in eos_ids:
            return ids[:j+1], 'eos'
    return ids, 'max_tokens'

def evaluate(label):
    results=[]
    for i,row in enumerate(test[:args.eval_size]):
        prompt=build_prompt(tokenizer,row['question'])
        batch=torch.tensor([prompt],device='cuda')
        with torch.inference_mode():
            output=model.generate(input_ids=batch,attention_mask=torch.ones_like(batch),
                do_sample=False,max_new_tokens=args.max_tokens,eos_token_id=eos_ids,
                pad_token_id=pad_id,use_cache=True,repetition_penalty=1.0)
        ids,reason=completion(output[0],len(prompt))
        text=tokenizer.decode(ids,skip_special_tokens=True)
        target=extract_gsm8k_answer(row['answer'])
        result=dict(split='test',index=i,question=row['question'],target=target,
            response=text,extracted=extract_boxed(text),reward=grade_answer(text,target),
            completion_tokens=len(ids),stop_reason=reason)
        results.append(result)
        save(f'eval_{label}.json',results)
        log('evaluation',phase=label,index=i,reward=result['reward'],tokens=len(ids))
    return results

before=evaluate('before')
metrics=[]
groups=[]
alignment_written=False
for step in range(args.steps):
    t0=time.time()
    active=[]
    batch_groups=[]
    for idx in range(step*args.batch_size,(step+1)*args.batch_size):
        row=train[idx]
        prompt=build_prompt(tokenizer,row['question'])
        target=extract_gsm8k_answer(row['answer'])
        batch=torch.tensor([prompt],device='cuda')
        with torch.inference_mode():
            output=model.generate(input_ids=batch,attention_mask=torch.ones_like(batch),
                generation_config=generation,num_return_sequences=args.group_size,
                return_dict_in_generate=True,output_scores=True)
            # Store the actual rollout policy probabilities. No top-k/p truncation.
            old_columns=[]
            for t,score in enumerate(output.scores):
                selected=output.sequences[:,len(prompt)+t,None]
                old_columns.append(score.float().log_softmax(-1).gather(1,selected))
            old_lps=torch.cat(old_columns,dim=1).cpu().tolist()
        samples=[]
        for k,seq in enumerate(output.sequences):
            ids,reason=completion(seq,len(prompt))
            assert len(ids)>0
            text=tokenizer.decode(ids,skip_special_tokens=True)
            samples.append(dict(completion_ids=ids,old_logprobs=old_lps[k][:len(ids)],
                response=text,extracted=extract_boxed(text),reward=grade_answer(text,target),
                stop_reason=reason))
        del output,old_columns
        mean=sum(s['reward'] for s in samples)/len(samples)
        for sample in samples:
            sample['advantage']=sample['reward']-mean
        degenerate=all(s['advantage']==0 for s in samples)
        record=dict(step=step,split='train',index=idx,question=row['question'],target=target,
                    prompt_ids=prompt,prompt_tokens=len(prompt),mean_reward=mean,
                    degenerate=degenerate,samples=samples)
        groups.append(record)
        batch_groups.append(record)
        if not degenerate:
            active.extend((prompt,s) for s in samples)
        save('groups.json',groups)
        log('rollout_group',step=step,index=idx,rewards=[s['reward'] for s in samples],
            lengths=[len(s['completion_ids']) for s in samples],degenerate=degenerate)
        if not alignment_written:
            c=samples[0]['completion_ids']
            save('alignment_example.json',dict(prompt_length=len(prompt),completion_length=len(c),
                input_length=len(prompt)+len(c)-1,first_completion_logit_index=len(prompt)-1,
                ignored_prompt_target_positions=len(prompt)-1,
                first_completion_token_ids=c[:12],
                explanation='Input is (prompt + completion)[:-1]. Logits at prompt_length-1 predict completion[0]. Only completion targets including EOS enter loss; prompt and padding never do.'))
            alignment_written=True
    denominator=sum(len(s['completion_ids']) for _,s in active)
    loss_value=0.0
    ratio_abs_sum=0.0
    ratio_max_error=0.0
    optimizer.zero_grad(set_to_none=True)
    if denominator:
        # Accumulate gradients across sequences; step only after the full batch.
        for prompt,sample in active:
            c=sample['completion_ids']
            sequence=torch.tensor([prompt+c],device='cuda')
            outputs=model(input_ids=sequence[:,:-1],
                attention_mask=torch.ones_like(sequence[:,:-1]),use_cache=False)
            logits=outputs.logits[0,len(prompt)-1:,:].float()
            targets=torch.tensor(c,device='cuda')
            assert logits.shape[0]==len(c)
            current_lps=logits.log_softmax(-1).gather(1,targets[:,None]).squeeze(1)
            old=torch.tensor(sample['old_logprobs'],device='cuda')
            assert current_lps.shape==old.shape
            ratio=(current_lps-old).exp()
            loss=-(ratio*sample['advantage']).sum()/denominator
            assert bool(torch.isfinite(loss))
            loss.backward()
            loss_value+=float(loss.detach())
            ratio_abs_sum+=float((ratio.detach()-1).abs().sum())
            ratio_max_error=max(ratio_max_error,float((ratio.detach()-1).abs().max()))
            del outputs,logits,current_lps,ratio,loss
        norm=torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.0)
        assert bool(torch.isfinite(norm)) and float(norm)>0
        optimizer.step()
        grad_norm=float(norm)
    else:
        grad_norm=None
    m=dict(step=step,reward=sum(g['mean_reward'] for g in batch_groups)/args.batch_size,
        frac_degenerate=sum(g['degenerate'] for g in batch_groups)/args.batch_size,
        avg_gen_len=sum(len(s['completion_ids']) for g in batch_groups for s in g['samples'])/(args.batch_size*args.group_size),
        train_tokens=denominator,updated=bool(denominator),loss=loss_value,grad_norm=grad_norm,
        ratio_mean_absolute_error=ratio_abs_sum/denominator if denominator else None,
        ratio_max_absolute_error=ratio_max_error if denominator else None,
        seconds=time.time()-t0)
    metrics.append(m)
    save('steps.json',metrics)
    log('training_step',**m)
assert any(m['updated'] for m in metrics),'No nondegenerate training groups; inspect rollout records'
after=evaluate('after')
delta_sq=sum(float((p.detach().cpu().float()-initial[n].float()).square().sum()) for n,p in trainable)
assert delta_sq>0
model.save_pretrained(OUT/'adapter',safe_serialization=True)
check_input=torch.tensor([build_prompt(tokenizer,test[0]['question'])],device='cuda')
with torch.inference_mode():
    expected=model(input_ids=check_input,use_cache=False).logits[0,-1,:].float().softmax(-1)
model.load_adapter(OUT/'adapter',adapter_name='reload_check',is_trainable=False)
model.set_adapter('reload_check')
model.eval()
with torch.inference_mode():
    reloaded=model(input_ids=check_input,use_cache=False).logits[0,-1,:].float().softmax(-1)
    reload_error=float((expected-reloaded).abs().max())
assert reload_error<1e-5
all_samples=[s for g in groups for s in g['samples']]
summary=dict(status='GSM8K_HTC_GRPO_COMPLETED',steps=args.steps,
    effective_updates=sum(m['updated'] for m in metrics),training_questions=len(groups),
    rollouts=len(all_samples),sampled_completion_tokens=sum(len(s['completion_ids']) for s in all_samples),
    optimized_completion_tokens=sum(m['train_tokens'] for m in metrics),
    degenerate_groups=sum(g['degenerate'] for g in groups),
    train_reward=sum(s['reward'] for s in all_samples)/len(all_samples),
    missing_boxed=sum(s['extracted'] is None for s in all_samples),
    truncated_rollouts=sum(s['stop_reason']=='max_tokens' for s in all_samples),
    eval_size=len(before),eval_correct_before=sum(s['reward'] for s in before),
    eval_correct_after=sum(s['reward'] for s in after),
    eval_truncated_before=sum(s['stop_reason']=='max_tokens' for s in before),
    eval_truncated_after=sum(s['stop_reason']=='max_tokens' for s in after),
    adapter_parameter_l2_change=delta_sq**0.5,
    checkpoint_reload_max_probability_error=reload_error,
    peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
    elapsed_seconds=time.time()-START,
    interpretation='Course prompt/reward and completion-only GRPO run on HTC with a different model; tiny evaluation does not establish a capability improvement')
save('summary.json',summary)
log('completed',**summary)
