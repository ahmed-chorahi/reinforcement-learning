# 03 · RLHF (RL from Human Feedback)

## Beginner: three steps
1. **SFT:** teach the format of good answers.
2. **Reward model:** learn what people prefer.
3. **RL:** the model writes answers, the RM scores them, PPO improves the model.

```
pretrained LLM → SFT → [policy] → answers → reward model → score
                          ↑________ PPO update + KL to SFT ______|
```

## Intermediate
The KL penalty matters because the RM is only reliable near the kind of text it was trained on.

## Advanced
- InstructGPT used this recipe: labellers preferred its 1.3B model over the 175B GPT-3.
- Iterative (online) RLHF collects new preferences on new model outputs.
- Costs: human labels, several models in memory, many settings to tune. This motivated DPO.
- Evaluate with held-out prompts and human or judge comparisons, not the training RM alone.

## Code
`code/rlhf_pipeline.py` runs all three steps. It reuses folders 01 and 02. The policy never sees the true reward; we use it only to check the result.

## Exercises
1. Train the RM with `noise=0.3`. What happens to the final true reward?
2. Set `beta=0`. Compare KL.

## Reading
Ouyang et al. 2022, InstructGPT (arXiv 2203.02155). Ziegler et al. 2019 (arXiv 1909.08593).
