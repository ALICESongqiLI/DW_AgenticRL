"""Synthetic OPD arithmetic and alignment demo; no model, GPU or SDK required."""
import json
import math
from pathlib import Path


def main():
    # Invented token IDs and probabilities, NOT a real model response.
    prompt = [101, 102, 103]
    completion = [201, 202, 203]
    student = [0.2, 0.6, 0.5]
    teacher = [0.4, 0.3, 0.5]
    old_lp = [math.log(p) for p in student]
    teacher_lp = [math.log(p) for p in teacher]
    advantage = [t - s for s, t in zip(old_lp, teacher_lp)]
    n = len(prompt) - 1
    datum = {
        "input_ids": prompt + completion[:-1],
        "target_ids": [0] * n + completion,
        "old_logprobs": [0.0] * n + old_lp,
        "advantages": [0.0] * n + advantage,
    }
    # Token mean is a declared teaching convention, not a claim about SDK reduction.
    def surrogate(current_lp):
        ratios = [math.exp(c - o) for c, o in zip(current_lp, old_lp)]
        return -sum(r * a for r, a in zip(ratios, advantage)) / len(advantage)

    h = 1e-6
    finite_difference = []
    for i in range(len(old_lp)):
        plus, minus = old_lp.copy(), old_lp.copy()
        plus[i] += h
        minus[i] -= h
        finite_difference.append((surrogate(plus) - surrogate(minus)) / (2 * h))
    analytic = [-a / len(advantage) for a in advantage]
    error = max(abs(a - b) for a, b in zip(finite_difference, analytic))
    assert len({len(v) for v in datum.values()}) == 1
    assert error < 1e-8
    # A normalized two-action distribution demonstrates full KL nonnegativity.
    p, q = [0.8, 0.2], [0.5, 0.5]
    full_kl = sum(a * math.log(a / b) for a, b in zip(p, q))
    result = {
        "kind": "synthetic arithmetic only; no model training",
        "student_probabilities_on_selected_tokens": student,
        "teacher_probabilities_on_same_tokens": teacher,
        "advantages_beta_1": advantage,
        "aligned_datum": datum,
        "loss_at_current_equals_old": surrogate(old_lp),
        "d_loss_d_current_selected_logprob": analytic,
        "finite_difference_max_error": error,
        "normalized_two_action_reverse_kl": full_kl,
        "negative_single_sample_log_ratio": math.log(p[1] / q[1]),
    }
    output = json.dumps(result, ensure_ascii=False, indent=2)
    Path(__file__).with_name("math_result.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
