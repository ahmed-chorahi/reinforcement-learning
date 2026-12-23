"""Reward hacking: a flawed reward model, and how the KL penalty helps."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *
import copy

# Reuse the GRPO trainer from folder 07.
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "07_grpo_rlvr/code"))
from grpo_core import train_grpo


# --- A deliberately broken judge ---
# Writing 7s earns up to 1.5 points, more than a correct answer (1.0).
def flawed_reward(p, y):
    """Correct answers score well, but the judge also has a weakness for the digit 7."""
    return true_reward(p, y) + 1.5 * (y == 7).float().mean(1)


# --- Experiment: sweep the KL strength ---
# proxy = what training sees; true = what we actually wanted.
base = sft_model()
print(f"{'beta':>5} {'proxy reward':>13} {'true reward':>12} {'share of 7s':>12}")
for beta in [0.0, 0.2, 0.5, 2.0]:
    # Same seed and starting weights, so only beta differs.
    torch.manual_seed(1)
    m = train_grpo(copy.deepcopy(base), flawed_reward, steps=120, beta=beta, log=False)
    p = prompts(2000); y = generate(m, p)
    print(f"{beta:5.1f} {flawed_reward(p, y).mean():13.3f} "
          f"{true_reward(p, y).mean():12.3f} {(y == 7).float().mean():12.3f}")
