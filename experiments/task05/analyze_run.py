"""Recompute saved OPD arithmetic without a GPU or third-party packages."""
import argparse
import json
import math
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    def read(name):return json.loads((args.run/name).read_text(encoding='utf-8'))
    trajectories=read('trajectories.json'); steps=read('steps.json'); summary=read('summary.json')
    rows=[]
    for t,m in zip(trajectories,steps):
        old=t['old_logprobs']; teacher=t['teacher_logprobs']; adv=t['advantages']
        current=t['current_logprobs_before']; after=t['current_logprobs_after']
        n=len(t['completion_ids'])
        assert n==len(old)==len(teacher)==len(adv)==len(current)==len(after)
        error=max(abs(a-(q-p)) for p,q,a in zip(old,teacher,adv))
        assert error<1e-5
        before_loss=-sum(math.exp(c-o)*a for c,o,a in zip(current,old,adv))/n
        actual_alignment=max(abs(c-o) for c,o in zip(current,old))
        assert actual_alignment<0.15
        after_loss=-sum(math.exp(c-o)*a for c,o,a in zip(after,old,adv))/n
        assert abs(before_loss-m['loss_before'])<1e-5
        probe=t['no_grad_logprobs_before']
        no_grad_before=-sum(math.exp(c-o)*a for c,o,a in zip(probe,old,adv))/n
        assert abs(after_loss-m['same_trajectory_surrogate_after'])<1e-5
        rows.append(dict(step=t['step'],tokens=n,advantage_max_error=error,
            no_grad_surrogate_before=no_grad_before,surrogate_after=after_loss,
            actual_surrogate_before=before_loss,
            recorded_autograd_loss_before=m['loss_before'],
            no_grad_vs_autograd_loss_difference=no_grad_before-m['loss_before'],
            rollout_autograd_max_abs_error=actual_alignment,
            grad_norm=m['grad_norm_before_clip'],stop_reason=m['stop_reason']))
    assert len(trajectories)==len(steps)==summary['steps']
    assert sum(r['tokens'] for r in rows)==summary['completion_tokens']
    assert summary['student_adapter_delta_l2']>0
    assert summary['zero_beta_control_grad_norm']==0
    assert summary['reload_next_token_probability_max_abs_error']<1e-5
    evaluations={}
    for label in ['before','teacher','after','before_512','teacher_512','after_512']:
        examples=read(f'eval_{label}.json')
        assert len(examples)==summary['eval_count']
        evaluations[label]=dict(correct=sum(x['correct'] for x in examples),
            count=len(examples),truncated=sum(x['stop_reason']=='max_tokens' for x in examples),
            tokens=sum(x['tokens'] for x in examples))
    report=dict(steps=rows,summary=summary,evaluations=evaluations,
        exact_first_token_kl_mean_before=sum(summary['fixed_first_token_exact_kl_before'])/summary['eval_count'],
        exact_first_token_kl_mean_after=sum(summary['fixed_first_token_exact_kl_after'])/summary['eval_count'])
    (args.run/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
