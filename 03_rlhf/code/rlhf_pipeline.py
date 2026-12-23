"""Full RLHF: SFT -> reward model -> PPO with a KL penalty."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *

# Also import the reward model (folder 01) and PPO (folder 02).
root = pathlib.Path(__file__).resolve().parents[2]
sys.path += [str(root / "01_reward_modeling/code"), str(root / "02_ppo/code")]
from reward_model import train_reward_model
from ppo_core import train_ppo

# === Stage 1: supervised fine-tuning ===
print("[1/3] SFT")
policy = sft_model()
before = evaluate(policy)

# === Stage 2: learn what is preferred ===
print("[2/3] reward model from preferences")
rm = train_reward_model()

# Measure the scale of the reward-model scores on SFT samples.
with torch.no_grad():                      # normalise reward-model scores
    p = prompts(2000)
    s = rm(p, generate(policy, p))
    mean, std = s.mean(), s.std()

# === Stage 3: reinforcement learning ===
# The lambda wraps the reward model and returns normalised scores.
print("[3/3] PPO (the policy sees only the reward model, never the true reward)")
train_ppo(policy, lambda p, y: (rm(p, y) - mean) / std, beta=0.1)

# Final check with the true reward, which PPO never saw.
print(f"true reward: SFT {before:.3f} -> RLHF {evaluate(policy):.3f}")
