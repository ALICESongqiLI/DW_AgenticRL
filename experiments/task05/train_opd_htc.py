"""Small native OPD adaptation. Requires cached compatible Qwen models and GSM8K.

Frozen teacher; student on-policy generation; sampled local token advantages.
Explicit completion-token mean IS surrogate, not an exact PyTRIO reproduction.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

parser = argparse.ArgumentParser()
parser.add_argument('--student', required=True)
parser.add_argument('--teacher', required=True)
parser.add_argument('--data', required=True)
parser.add_argument('--deps', default=None)
parser.add_argument('--output', required=True)
parser.add_argument('--steps', type=int, default=4)
parser.add_argument('--max-tokens', type=int, default=256)
args = parser.parse_args()
if args.deps:
    import sys
    sys.path.insert(0, args.deps)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import LoraConfig, get_peft_model, PeftModel

start = time.time()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)
def save(name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
def log(event, **kw):
    print(json.dumps({'event':event,'elapsed_seconds':time.time()-start,**kw}), flush=True)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

assert torch.cuda.is_available()
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
tokenizer = AutoTokenizer.from_pretrained(args.student, local_files_only=True)
teacher_tok = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
assert tokenizer.get_vocab() == teacher_tok.get_vocab(), 'Token-ID vocab mismatch'
assert tokenizer.special_tokens_map == teacher_tok.special_tokens_map
assert tokenizer.chat_template == teacher_tok.chat_template
def prompt(question):
    text=tokenizer.apply_chat_template([{'role':'user','content':question+
        '\n\nPlease solve the problem step by step and put the final answer in \\boxed{}.'}],
        tokenize=False, add_generation_prompt=True)
    ids=tokenizer.encode(text, add_special_tokens=False)
    # Some tokenizer implementations expose tokenizers.Encoding rather than list.
    ids=list(ids.ids if hasattr(ids,'ids') else ids)
    assert ids and all(isinstance(i,int) for i in ids)
    return ids
assert len(prompt('What is 1 + 1?'))>0
# Use the FP16 path previously validated on this HTC setup. BF16 pilot runs
# exceeded the rollout/full-forward logprob consistency threshold.
dtype = torch.float16
def load(path):
    return AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        dtype=dtype, attn_implementation='sdpa').to('cuda').eval()
log('tokenizers_compatible', vocab=len(tokenizer))
teacher = load(args.teacher)
teacher.requires_grad_(False)
student = get_peft_model(load(args.student), LoraConfig(r=32, lora_alpha=64,
    target_modules=['q_proj','v_proj'], lora_dropout=0.0, task_type='CAUSAL_LM')).eval()
trainable = [(n,p) for n,p in student.named_parameters() if p.requires_grad]
initial = {n:p.detach().cpu().float().clone() for n,p in trainable}
opt = torch.optim.AdamW([p for _,p in trainable], lr=4e-5, betas=(0.9,0.95), weight_decay=0)
eos = list(dict.fromkeys([tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')]))
gen = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
    max_new_tokens=args.max_tokens, eos_token_id=eos, pad_token_id=tokenizer.eos_token_id,
    repetition_penalty=1.0, use_cache=True)
data = Path(args.data)
train = [json.loads(s) for s in (data/'train.jsonl').read_text().splitlines()]
test = [json.loads(s) for s in (data/'test.jsonl').read_text().splitlines()]
# Fixed before looking at results. Different test questions from earlier GRPO run.
eval_indices = [4,5,6,7]
save('config.json', dict(student_model='Qwen/Qwen2.5-1.5B-Instruct',
    teacher_model='Qwen/Qwen2.5-7B-Instruct', seed=42, steps=args.steps,
    train_indices=list(range(args.steps)), eval_indices=eval_indices,
    dataset='official GSM8K; train question only; answers only in evaluation',
    dataset_sha256={s:sha(data/f'{s}.jsonl') for s in ['train','test']},
    max_tokens=args.max_tokens, temperature=1, top_p=1, top_k=0, group_size=1,
    secondary_eval_max_tokens=512,
    secondary_eval_reason='Exploratory cap diagnostic added after incomplete run showed truncation; not an independent benchmark',
    beta=1.0, learning_rate=4e-5, lora_rank=32, lora_alpha=64, weight_dtype=str(dtype),
    loss='negative mean(exp(current_lp-old_lp)*detached(teacher_lp-old_lp))',
    source_sha256=sha(__file__), tokenizer_vocab_compatible=True,
    tokenizer_special_tokens_compatible=True, tokenizer_chat_template_identical=True,
    model_revisions={k:Path(v).name for k,v in [('student',args.student),('teacher',args.teacher)]},
    limitations=['Native adaptation, not course default models/backend/dataset',
                 'Four steps and four test questions are pipeline checks, not a benchmark',
                 'Local sampled token advantages, no full-sequence KL-gradient equivalence claim']))
save('environment.json', dict(job_id=os.environ.get('SLURM_JOB_ID'),
    gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
    packages={k:importlib.metadata.version(k) for k in ['torch','transformers','peft','accelerate']},
    trainable_parameters=sum(p.numel() for _,p in trainable),
    teacher_frozen=not any(p.requires_grad for p in teacher.parameters())))
def selected_lp(model, pids, cids):
    ids=torch.tensor([pids+cids], device='cuda')
    logits=model(input_ids=ids[:,:-1], attention_mask=torch.ones_like(ids[:,:-1]),
        use_cache=False).logits[:,len(pids)-1:,:].float()
    target=torch.tensor(cids,device='cuda')[None,:,None]
    return logits.log_softmax(-1).gather(-1,target).squeeze(0).squeeze(-1)
def generate(model,pids,sample=False,max_tokens=None):
    ids=torch.tensor([pids],device='cuda')
    with torch.inference_mode():
        result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
            generation_config=gen if sample else GenerationConfig(do_sample=False,
                max_new_tokens=max_tokens or args.max_tokens,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id),
            return_dict_in_generate=True,output_scores=sample)
        cids=result.sequences[0,len(pids):].tolist()
        if sample:
            lps=[float(score.float().log_softmax(-1)[0,t]) for score,t in zip(result.scores,cids)]
        else:
            lps=None
    return cids,lps
def boxed(text):
    marker='\\boxed{'
    pos=text.rfind(marker)
    if pos < 0:return None
    begin=pos+len(marker); depth=1
    for i in range(begin,len(text)):
        depth += (text[i]=='{') - (text[i]=='}')
        if depth==0:return text[begin:i].strip().replace(',','').replace('$','')
    return None
def evaluate(model,label,max_tokens=None):
    rows=[]
    for i in eval_indices:
        row=test[i]; pids=prompt(row['question']); cids,_=generate(model,pids,max_tokens=max_tokens)
        text=tokenizer.decode(cids,skip_special_tokens=True)
        target=row['answer'].split('####')[-1].strip().replace(',','')
        rows.append(dict(index=i,question=row['question'],target=target,response=text,
            extracted=boxed(text),correct=boxed(text)==target,tokens=len(cids),
            stop_reason='eos' if cids[-1] in eos else 'max_tokens'))
        save(f'eval_{label}.json',rows)
        log('evaluation',phase=label,index=i,correct=rows[-1]['correct'])
    return rows
log('models_ready')
before=evaluate(student,'before')
teacher_eval=evaluate(teacher,'teacher')
before_512=evaluate(student,'before_512',512)
teacher_512=evaluate(teacher,'teacher_512',512)
# Fixed contexts: exact full-vocabulary conditional KL on first-answer token.
# This holds the evaluation contexts fixed; not full sequence KL or math accuracy.
@torch.inference_mode()
def probe():
    values=[]
    for i in eval_indices:
        ids=torch.tensor([prompt(test[i]['question'])],device='cuda')
        sl=student(input_ids=ids,use_cache=False).logits[0,-1].float().log_softmax(-1)
        tl=teacher(input_ids=ids,use_cache=False).logits[0,-1].float().log_softmax(-1)
        # Qwen checkpoints share tokenizer IDs but may pad output heads differently.
        # Embed the smaller student's distribution in the teacher's larger support:
        # missing student categories have probability zero and contribute zero KL.
        assert len(tl)>=len(sl)
        values.append(float((sl.exp()*(sl-tl[:len(sl)])).sum()))
    return values
probe_before=probe()
metrics=[]; trajectories=[]
for step in range(args.steps):
    tick=time.time(); row=train[step]; pids=prompt(row['question'])
    cids,old_list=generate(student,pids,True)
    with torch.no_grad():
        old=torch.tensor(old_list,device='cuda')
        tlp=selected_lp(teacher,pids,cids)
        recomputed=selected_lp(student,pids,cids)
        alignment=float((old-recomputed).abs().max())
        assert alignment < 0.15, f'rollout/forward mismatch: {alignment}'
        adv=(tlp-old).detach()
    current=selected_lp(student,pids,cids)
    ratios=(current-old).exp()
    # Explicit zero-beta gradient control on the exact same real trajectory.
    if step==0:
        opt.zero_grad(set_to_none=True)
        (-(ratios*torch.zeros_like(adv)).mean()).backward(retain_graph=True)
        control_grad=float(torch.sqrt(sum(p.grad.float().square().sum()
            for _,p in trainable if p.grad is not None)))
        assert control_grad==0.0
    opt.zero_grad(set_to_none=True)
    loss=-(ratios*adv).mean()
    assert torch.isfinite(loss)
    loss.backward()
    grad=float(torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.0))
    if not (grad>0 and grad<float('inf')):raise ValueError('Invalid gradient')
    assert all(p.grad is None for p in teacher.parameters())
    opt.step()
    with torch.no_grad():
        post=selected_lp(student,pids,cids)
        after_surrogate=float(-((post-old).exp()*adv).mean())
    record=dict(step=step,question=row['question'],prompt_ids=pids,completion_ids=cids,
        response=tokenizer.decode(cids,skip_special_tokens=True),old_logprobs=old_list,
        teacher_logprobs=tlp.cpu().tolist(),advantages=adv.cpu().tolist(),
        current_logprobs_before=current.detach().cpu().tolist(),
        no_grad_logprobs_before=recomputed.cpu().tolist(),
        current_logprobs_after=post.cpu().tolist())
    trajectories.append(record);save('trajectories.json',trajectories)
    metric=dict(step=step,completion_tokens=len(cids),loss_before=float(loss),
        same_trajectory_surrogate_after=after_surrogate,grad_norm_before_clip=grad,
        reverse_kl_sample_mean=float((-adv).mean()),advantage_std=float(adv.std()),
        positive_advantages=int((adv>0).sum()),negative_advantages=int((adv<0).sum()),
        rollout_forward_max_abs_error=alignment,seconds=time.time()-tick,
        stop_reason='eos' if cids[-1] in eos else 'max_tokens')
    metrics.append(metric);save('steps.json',metrics)
    student.save_pretrained(out/'adapter',safe_serialization=True)
    log('step',**metric)
after=evaluate(student,'after')
after_512=evaluate(student,'after_512',512)
probe_after=probe()
delta=sum((p.detach().cpu().float()-initial[n]).square().sum().item() for n,p in trainable)**0.5
student.save_pretrained(out/'adapter',safe_serialization=True)
pids=prompt(test[eval_indices[0]]['question'])
with torch.no_grad():
    ids=torch.tensor([pids],device='cuda')
    expected=student(input_ids=ids).logits[0,-1].float().softmax(-1).cpu()
del opt,trainable,student
import gc
gc.collect();torch.cuda.empty_cache()
reloaded=PeftModel.from_pretrained(load(args.student),out/'adapter').eval()
with torch.no_grad():
    actual=reloaded(input_ids=ids).logits[0,-1].float().softmax(-1).cpu()
reload_error=float((expected-actual).abs().max())
assert reload_error<1e-5
save('summary.json',dict(status='completed',steps=len(metrics),
    completion_tokens=sum(m['completion_tokens'] for m in metrics),
    before_correct=sum(r['correct'] for r in before),after_correct=sum(r['correct'] for r in after),
    teacher_correct=sum(r['correct'] for r in teacher_eval),eval_count=len(eval_indices),
    secondary_512=dict(before_correct=sum(r['correct'] for r in before_512),
        after_correct=sum(r['correct'] for r in after_512),
        teacher_correct=sum(r['correct'] for r in teacher_512)),
    zero_beta_control_grad_norm=control_grad,student_adapter_delta_l2=delta,
    teacher_gradients_absent=True,reload_next_token_probability_max_abs_error=reload_error,
    fixed_first_token_exact_kl_before=probe_before,fixed_first_token_exact_kl_after=probe_after,
    max_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,seconds=time.time()-start))
log('completed',adapter_delta=delta,reload_error=reload_error)
