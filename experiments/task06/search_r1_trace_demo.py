"""Synthetic two-turn field exercise, NOT a model rollout or RL training run."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import course_build_datum as course
from course_reward import score_answer

# Execute the original build_datum body with plain-list containers.
# This checks field construction, not NumPy precision or PyTRIO service behavior.
course.np=NS(asarray=lambda xs,dtype=None:list(xs),int64=int,float32=float)
course.trio=NS(ModelInput=NS(from_ints=lambda xs:list(xs)),Datum=lambda **kw:NS(**kw))

def main():
    texts=['Answer: The France.','Answer: Spain','France','Answer: France']
    rewards=[score_answer(x,['France']).reward for x in texts]
    mean=sum(rewards)/len(rewards)
    advantages=[r-mean for r in rewards]
    equal_rewards=[1.0]*4
    equal_advantages=[r-sum(equal_rewards)/len(equal_rewards) for r in equal_rewards]
    assert equal_advantages==[0.0]*4
    duplicate=score_answer('Answer: France\nAnswer: France',['France'])
    assert rewards==[1.0,0.0,-0.1,1.0] and duplicate.reward==-0.1
    assert abs(sum(advantages))<1e-12
    # IDs are invented. 301-303 represent a preset tool observation; 104 is
    # a template-provided assistant prefix. None of them was sampled by the model.
    turns=[
        NS(prompt_tokens=[101,102,103],completion_tokens=[201,202],logprobs=[-0.5,-0.7]),
        NS(prompt_tokens=[101,102,103,201,202,301,302,303,104],
           completion_tokens=[203,204,205],logprobs=[-0.2,-0.4,-0.1]),
    ]
    trajectory=NS(turns=turns,advantage=advantages[0])
    datum=course.build_datum(trajectory)
    fields=datum.loss_fn_inputs
    targets=[102,103,201,202,301,302,303,104,203,204,205]
    generated_mask=[0,0,1,1,0,0,0,0,1,1,1]
    assert fields['target_tokens']==targets
    assert fields['advantages']==[advantages[0]*m for m in generated_mask]
    assert len(datum.model_input)==len(targets)==len(fields['logprobs'])==11
    zero=course.build_datum(NS(turns=turns,advantage=0.0))
    assert all(a==0 for a in zero.loss_fn_inputs['advantages'])
    # A corrupt second-turn prefix must be rejected, not silently re-tokenized.
    invalid=NS(turns=[turns[0],NS(prompt_tokens=[999],completion_tokens=[203],logprobs=[-0.2])],advantage=advantages[0])
    try:
        course.build_datum(invalid)
    except ValueError as exc:
        prefix_error=str(exc)
    else:
        raise AssertionError('Invalid prefix was accepted')
    numerator=-sum(fields['advantages']) # Teaching example: current/old ratios=1.
    result=dict(kind='Synthetic field and arithmetic exercise; no search, model or parameter update',
        scripted_final_texts=texts,rewards=rewards,group_mean_reward=mean,advantages=advantages,
        equal_reward_group_advantages=equal_advantages,
        duplicate_answer_reward=duplicate.reward,input_ids=datum.model_input,
        target_ids=targets,old_logprobs=fields['logprobs'],padded_advantages=fields['advantages'],
        generated_token_mask=generated_mask,generated_tokens=sum(generated_mask),
        shifted_positions=len(targets),zero_advantage_still_has_five_generated_tokens=True,
        rejected_invalid_prefix=prefix_error,
        teaching_loss_numerator=numerator,
        teaching_assistant_token_mean=numerator/sum(generated_mask),
        teaching_all_position_mean=numerator/len(targets),
        reduction_note='Two explicit teaching denominators; neither asserts PyTRIO SDK reduction')
    output=json.dumps(result,ensure_ascii=False,indent=2)
    Path(__file__).with_name('demo_result.json').write_text(output+'\n',encoding='utf-8')
    print(output)

if __name__=='__main__':main()
