# 08 · Advanced Topics

## Reward hacking
The model finds a way to score high without doing what you wanted: flattery, padding, gaming unit tests. **Goodhart's law:** a measure that becomes a target stops being a good measure.

`code/reward_hacking.py` gives the judge a weakness for the digit 7. With a small β the model writes only 7s: proxy reward high, true reward low. A stronger KL penalty reduces the hacking. A very large one also limits real learning. The KL penalty helps but does not fix a wrong reward.

## DAPO ideas
- **Clip-higher:** a larger upper clip, so rare tokens can grow and exploration lasts longer.
- **Dynamic sampling:** skip groups where every reward is equal.
- **Token-level loss:** average over all tokens so long answers are not under-weighted.
- **Overlong reward shaping:** softer penalty for answers near the length limit.

`code/dapo_tricks.py` tries the first two. The toy task is too easy to show a meaningful difference.

## Evaluation checklist
- Held-out tasks, never the training reward alone.
- Track KL, entropy, answer length and reward variance.
- Read samples by hand.
- Run several random seeds.

## Where to go next
Process reward models, RL for tool-using agents, off-policy and asynchronous training, search with verifiers. This field changes quickly, so check recent papers.

## Reading
DAPO (arXiv 2503.14476). Gao et al. 2022, reward model overoptimization (arXiv 2210.10760).
