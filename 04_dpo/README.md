# 04 · DPO (Direct Preference Optimization)

## Beginner
RLHF trains a reward model and then runs RL. DPO trains the LLM **directly** on `(prompt, chosen, rejected)`: make chosen more likely and rejected less likely, relative to the starting model.

## Intermediate
| | PPO-RLHF | DPO |
|---|---|---|
| Reward model | yes | no |
| Sampling during training | yes | no |
| Critic | yes | no |
| Data | prompts + RM | preference pairs |
| Difficulty | high | low |

## Advanced
- β is usually around 0.1. It controls how far the model may move.
- DPO is **offline**: it never checks its own new answers. Online or iterative DPO fixes this.
- Both probabilities can fall while their gap grows. Monitor the chosen log-probability.
- Length bias in the data is learned too.

## Code
- `code/dpo.py`: from scratch, about ten lines of loss.
- `code/dpo_trl.py`: real model with TRL.

## Exercises
1. Try β = 0.01, 0.1, 1.
2. Print the mean log-probability of chosen answers during training.

## Reading
Rafailov et al. 2023 (arXiv 2305.18290).
