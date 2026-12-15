"""Synthetic GRPO/gradient illustration. Standard library only; no LLM/GPU.

Run from the repository root on Windows/macOS/Linux:
    python experiments/task02/grpo_math_demo.py
"""
import json
import math
from pathlib import Path


def relative_advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    centered = [r - mean for r in rewards]
    normalized = [a / std for a in centered] if std else None
    return dict(rewards=rewards, mean=mean, population_std=std,
                centered_advantages=centered, standardized_advantages=normalized)


def sigmoid(theta):
    return 1 / (1 + math.exp(-theta))


def fixed_rollout_loss(theta):
    # Rollout, old probabilities and advantages remain FIXED while theta varies.
    p = sigmoid(theta)
    actions = [1, 0, 1, 0]
    advantages = [0.5, -0.5, 0.5, -0.5]
    ratios = [(p if action else 1-p) / 0.5 for action in actions]
    return -sum(ratio*a for ratio, a in zip(ratios, advantages)) / len(actions)


def ppo_logprob_gradient(ratio, advantage, epsilon=0.2):
    # d objective / d current_logprob; avoid non-differentiable boundaries.
    if (advantage > 0 and ratio > 1+epsilon) or (advantage < 0 and ratio < 1-epsilon):
        return 0.0
    return ratio * advantage


def main():
    theta = 0.0
    h = 1e-5
    gradient = (fixed_rollout_loss(theta+h)-fixed_rollout_loss(theta-h)) / (2*h)
    learning_rate = 0.1
    next_theta = theta-learning_rate*gradient
    cases = [(5.0, 1.0), (0.5, -1.0), (2.0, -1.0)]
    result = dict(
        kind='SYNTHETIC_MATH_ILLUSTRATION_NOT_MODEL_TRAINING',
        groups=[relative_advantages(r) for r in [[0,1,0,0],[1,1,1,1],[0,0,0,0],[1]]],
        zero_loss_nonzero_gradient=dict(
            fixed_rollout_actions=[1,0,1,0], fixed_old_action_probabilities=[0.5]*4,
            loss_before=fixed_rollout_loss(theta), finite_difference_gradient=gradient,
            analytic_gradient=-0.25, scalar_sgd_learning_rate=learning_rate,
            theta_before=theta, theta_after=next_theta,
            correct_action_probability_before=sigmoid(theta),
            correct_action_probability_after=sigmoid(next_theta)),
        gradient_coefficient_examples=[dict(
            ratio=ratio, advantage=a, importance_sampling=ratio*a,
            ppo=ppo_logprob_gradient(ratio,a),
            cispo=max(0.0,min(4.0,ratio))*a) for ratio,a in cases],
        conventions=dict(
            coefficient='d maximized objective / d current_logprob; loss gradient has opposite sign',
            ppo_epsilon='0.2 for teaching; not a claim about PyTRIO defaults',
            cispo_bounds=[0.0,4.0],
            cispo='stop_gradient(clipped_ratio) * current_logprob * advantage',
            standardization='population standard deviation; all-equal group yields null, not division by zero',
            limitation='Fixed binary synthetic rollout and scalar SGD only; no performance comparison or training claim'))
    out = Path(__file__).resolve().parent / 'math_demo_result.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
