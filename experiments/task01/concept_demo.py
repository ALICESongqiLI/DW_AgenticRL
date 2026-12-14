"""Synthetic GRPO signal exercise; no model, gradients, or remote service."""
import json

groups = {"mixed": [1, 0, 1, 0], "all_correct": [1, 1, 1, 1], "all_wrong": [0, 0, 0, 0]}
results = []
for name, rewards in groups.items():
    mean_reward = sum(rewards) / len(rewards)
    advantages = [r - mean_reward for r in rewards]
    results.append({"group": name, "synthetic_rewards": rewards,
                    "mean_reward": mean_reward, "advantages": advantages,
                    "has_relative_signal": any(a != 0 for a in advantages)})
print(json.dumps({"kind": "synthetic_concept_exercise_not_model_training", "results": results}, indent=2))
