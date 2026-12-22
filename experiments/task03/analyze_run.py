"""Recompute Task03 analysis from recorded GSM8K GPU results; no training."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'gsm8k' / 'results'
OUT = HERE / 'analysis'
OUT.mkdir(exist_ok=True)
def load(name):
    return json.loads((SOURCE/name).read_text(encoding='utf-8'))
def write_csv(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
groups=load('groups.json'); steps=load('steps.json'); original=load('summary.json')
question_rows=[]; answer_rows=[]
for group in groups:
    samples=group['samples']; mean=sum(s['reward'] for s in samples)/len(samples)
    assert math.isclose(mean,group['mean_reward'])
    for i,s in enumerate(samples):
        assert math.isclose(s['advantage'],s['reward']-mean)
        assert len(s['completion_ids'])==len(s['old_logprobs'])
        answer_rows.append(dict(step=group['step'],train_index=group['index'],sample_index=i,
            target=group['target'],extracted=s['extracted'],reward=s['reward'],
            advantage=s['advantage'],completion_tokens=len(s['completion_ids']),
            stop_reason=s['stop_reason']))
    question_rows.append(dict(step=group['step'],train_index=group['index'],target=group['target'],
        rewards=' '.join(str(int(s['reward'])) for s in samples),mean_reward=mean,
        degenerate=group['degenerate'],generated_tokens=sum(len(s['completion_ids']) for s in samples)))
all_tokens=sum(row['completion_tokens'] for row in answer_rows)
optimized=sum(g['generated_tokens'] for g in question_rows if not g['degenerate'])
assert all_tokens==original['sampled_completion_tokens'] and optimized==original['optimized_completion_tokens']
assert sum(m['train_tokens'] for m in steps)==optimized
before=load('eval_before.json');after=load('eval_after.json')
assert [r['index'] for r in before]==[r['index'] for r in after]
review=load('unboxed_manual_review.json')['records']
summary=dict(source_job='9678884',source_run_date='2026-12-14',
    provenance='Reanalysis of an existing real GPU run; no new GPU training',
    configured_steps=len(steps),effective_updates=sum(s['updated'] for s in steps),
    questions=len(groups),answers=len(answer_rows),reward_positive=sum(r['reward'] for r in answer_rows),
    strict_reward=sum(r['reward'] for r in answer_rows)/len(answer_rows),
    degenerate_groups=sum(g['degenerate'] for g in groups),
    degenerate_fraction=sum(g['degenerate'] for g in groups)/len(groups),
    generated_tokens=all_tokens,optimized_tokens=optimized,token_utilization=optimized/all_tokens,
    mean_generated_length=all_tokens/len(answer_rows),
    missing_boxed=sum(r['extracted'] is None for r in answer_rows),
    unboxed_final_numeric_correct_manual=sum(r['final_numeric_answer_correct'] for r in review),
    truncated=sum(r['stop_reason']=='max_tokens' for r in answer_rows),
    greedy_test_size=len(before),greedy_test_correct_before=sum(s['reward'] for s in before),
    greedy_test_correct_after=sum(s['reward'] for s in after),
    step_rollout_and_training_seconds=sum(s['seconds'] for s in steps),
    adapter_l2_change=original['adapter_parameter_l2_change'],
    checkpoint_reload_error=original['checkpoint_reload_max_probability_error'],
    peak_gpu_allocated_gib=original['peak_gpu_allocated_gib'],
    limitation='Tiny single-seed workflow verification; no comparative or generalization improvement established')
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
write_csv('questions.csv',question_rows); write_csv('answers.csv',answer_rows);write_csv('steps.csv',steps)
print(json.dumps(summary,ensure_ascii=False,indent=2))
