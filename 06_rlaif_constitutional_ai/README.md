# 06 · RLAIF and Constitutional AI

## Beginner
Human labels are slow and costly. **RLAIF** asks an AI to do the comparing. **Constitutional AI** gives that AI a written list of principles.

## Intermediate: two phases of Constitutional AI
1. **Supervised:** the model answers, critiques its answer against a principle, revises it, then is fine-tuned on the revisions.
2. **RL:** an AI compares pairs of answers using the principles. These labels train a preference model, then RL optimises against it.

## Advanced
- The judge has biases: answer position, length, liking its own style. Swap the order and average, and audit a sample by hand.
- Principles can conflict, so their wording and weighting matter.
- Self-rewarding language models use one model as both writer and judge.

## Code
`code/rlaif.py` is a simplified stand-in. Rules are Python functions instead of an LLM judge, and the labels go straight to a DPO loss. The critique-and-revise phase is not implemented.

## Exercises
1. Add your own principle and weight.
2. Make the judge wrong 30% of the time.
3. Replace `ai_judge` with calls to a real LLM.

## Reading
Bai et al. 2022 (arXiv 2212.08073). Lee et al. 2023, RLAIF (arXiv 2309.00267).
