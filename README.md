<<<<<<< HEAD
# Reinforcement Learning for LLMs: Beginner to Advanced

This repo covers RL **only as it is used to train large language models**.

## Learning path
| # | Folder | Level | You will learn |
|---|--------|-------|----------------|
| 00 | [foundations](00_foundations) | Beginner | tokens as actions, SFT, policy gradient |
| 01 | [reward_modeling](01_reward_modeling) | Beginner | learning a reward from preferences |
| 02 | [ppo](02_ppo) | Intermediate | value function, GAE, clipping, KL |
| 03 | [rlhf](03_rlhf) | Intermediate | the full SFT → RM → PPO pipeline |
| 04 | [dpo](04_dpo) | Intermediate | preference training without a reward model |
| 05 | [ipo_kto_orpo_simpo](05_ipo_kto_orpo_simpo) | Advanced | the DPO family |
| 06 | [rlaif_constitutional_ai](06_rlaif_constitutional_ai) | Advanced | AI feedback and written principles |
| 07 | [grpo_rlvr](07_grpo_rlvr) | Advanced | GRPO, verifiable rewards, reasoning models |
| 08 | [advanced](08_advanced) | Advanced | reward hacking, DAPO, evaluation |

Each folder has `README.md` (explanation), `math.md` (derivations), `notes/` (handwriting-style PDF) and `code/`.

## Setup
```bash
pip install -r requirements.txt
python 00_foundations/code/01_sft.py
```

## About the code
The scripts use a **tiny transformer and a toy task** (`common/llm.py`): see a digit, repeat it 6 times.
They run on a laptop CPU, mostly in under a minute or two each, so you can read every line and watch the reward change.
The scores show how the mechanics work. They do **not** rank the algorithms on real LLMs.
`*_trl.py` files show DPO and GRPO on a real model with Hugging Face TRL (library APIs change between versions).

## Study method
Read the folder README, then the notes, run the code, work through `math.md`, then do the exercises.
=======
# reinforcement-learning
>>>>>>> 71852e95b2a2b917790a9c1536e76691d27a13de
