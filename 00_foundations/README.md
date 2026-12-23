# 00 · Foundations

## Beginner: what is RL for an LLM?
An LLM writes one token at a time. We can describe that as a decision process.

| RL word | Meaning for an LLM |
|---|---|
| Agent / policy π_θ | the language model |
| State s_t | prompt + tokens written so far |
| Action a_t | the next token |
| Transition | append the token (deterministic) |
| Reward r | score of the answer, usually given at the end |
| Episode | one complete response |

## Why not only supervised learning?
**SFT** (supervised fine-tuning) copies example answers. It copies their mistakes too, and it cannot say *which of the model's own answers* is better. **RL** lets the model try answers and reinforces the good ones.

## Intermediate: the loop
1. Sample an answer. 2. Score it. 3. Raise the probability of above-average answers and lower the others.

## Advanced points
- The environment is known and deterministic, so the difficulty lies in the huge action space and in the reward.
- Rewards are sparse (one per answer), which makes gradients noisy. A **baseline** reduces the noise without adding bias.
- RL starts from an SFT model. From random weights, good answers are almost never sampled.

## Code
- `code/01_sft.py`: trains the starting model (true reward about 0.42).
- `code/02_reinforce.py`: REINFORCE pushes it close to 1.0.

## Exercises
1. Remove the baseline (`adv = r`). What changes?
2. Set `quality=0.0` in `sloppy_answers`. Can RL still learn? Why is it slower?

## Reading
Sutton & Barto, *Reinforcement Learning: An Introduction*, chapter 13. Williams (1992), REINFORCE.
