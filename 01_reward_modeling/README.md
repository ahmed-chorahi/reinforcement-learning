# 01 · Reward Modeling

## Beginner
"Helpful" is hard to write as a formula. People find it easier to **compare**: answer A is better than answer B. A **reward model (RM)** learns from these comparisons to give any answer a score.

## Intermediate
- Data: `(prompt, chosen, rejected)`.
- Model: usually a pretrained LLM with the vocabulary head replaced by one number.
- Loss: Bradley-Terry, which wants `score(chosen) > score(rejected)`.
- Check: accuracy on held-out pairs.

## Advanced
- **Label noise:** people disagree. Our code flips 10% of labels.
- **Only differences matter:** adding a constant to all scores changes nothing, so normalise before RL.
- **Imperfect proxy:** RL searches for the RM's errors (see folder 08). Ensembles and length controls help.
- **Other forms:** process reward models score each reasoning step; LLM-as-judge replaces the trained head.

## Code
`code/reward_model.py`: trains an RM and prints ranking accuracy.

## Exercises
1. Set `noise=0.4`. How does accuracy change?
2. Add a length bias to the labels in a variable-length version. Does the RM learn it?

## Reading
Christiano et al. 2017 (arXiv 1706.03741). Stiennon et al. 2020 (arXiv 2009.01325).
