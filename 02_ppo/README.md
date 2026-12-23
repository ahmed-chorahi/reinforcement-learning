# 02 · PPO (Proximal Policy Optimization)

## Beginner
Plain policy gradient can take a step so large that the model breaks. PPO says: **improve, but do not move too far at once.**

## Intermediate: four parts
1. **Critic (value head):** predicts the expected final reward from a partial answer.
2. **Advantage (GAE):** was this token better than expected?
3. **Clipping:** limits how much a token's probability can change from one batch.
4. **KL penalty:** keeps the model close to the frozen SFT reference.

Clipping limits each update. The KL penalty limits total drift from the start.

## Advanced
- Four models are in memory in full RLHF: policy, reference, reward model, critic.
- Common tricks: advantage normalisation, gradient clipping, reward normalisation.
- γ is usually 1, because answers are finite and the reward comes at the end.
- A constant β is used here. Some systems adapt β to hit a target KL.

## Code
- `code/ppo_core.py`: GAE and the PPO update.
- `code/run_ppo.py`: PPO on the true reward.

## Exercises
1. Set `beta=0` and `beta=1`. Compare reward and KL.
2. Set `eps=10` (almost no clipping). Is training stable?

## Reading
Schulman et al. 2017, PPO (arXiv 1707.06347). Schulman et al. 2015, GAE (arXiv 1506.02438).
