# 07 · GRPO and RL with Verifiable Rewards

## Beginner
For maths or code we can **check** the answer, so no reward model is needed. This is **RLVR**.
**GRPO** writes several answers to the same prompt and rewards those that beat the group average.

## Intermediate
- No critic: the group mean is the baseline.
- Sample G answers, score, normalise inside the group, apply a PPO-style clipped update.
- DeepSeekMath introduced GRPO. DeepSeek-R1 used it to train reasoning behaviour.

## Advanced
- If all G answers score the same, the advantage is zero and the prompt teaches nothing.
- Dividing by the standard deviation gives more weight to groups with little spread, such as very easy or very hard prompts.
- The original loss uses an unbiased per-token KL estimator. Our code computes the exact KL, which is easy with 11 tokens. Some later recipes drop the KL term.
- Verifiers can be gamed: loose answer parsing, or code that special-cases the tests.
- RL sharpens abilities that the model can already sometimes show; if it never samples a correct answer, there is no signal.

## Code
- `code/grpo_core.py`, `code/run_grpo.py`: from scratch.
- `code/grpo_trl.py`: arithmetic on a real model with TRL.

## Exercises
1. Try G = 2, 4, 16.
2. Make the reward 1 only when **all** tokens are correct. How often is there no signal?

## Reading
DeepSeekMath (arXiv 2402.03300). DeepSeek-R1 (arXiv 2501.12948).
