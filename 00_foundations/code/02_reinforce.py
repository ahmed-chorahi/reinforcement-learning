"""REINFORCE: the simplest policy gradient, with a baseline."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *

# --- REINFORCE ---
# Start from the SFT model; Adam updates its weights.
model = sft_model()
opt = torch.optim.Adam(model.parameters(), 3e-4)
print(f"before: {evaluate(model):.3f}")
# Each loop: sample, score, compare with the average, update.
for step in range(201):
    # A fresh batch of 128 questions.
    p = prompts(128)
    y = generate(model, p)                       # 1. sample from the policy
    r = true_reward(p, y)                        # 2. score the sample
    adv = r - r.mean()                           # 3. baseline lowers variance
    # adv > 0: raise this answer's probability. adv < 0: lower it.
    # adv[:, None] applies one score to all 6 tokens.
    # The minus sign is needed because optimisers minimise.
    loss = -(adv[:, None] * token_logp(model, p, y)).mean()   # 4. policy gradient
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(f"step {step:3d}  reward {r.mean():.3f}")
print(f"after: {evaluate(model):.3f}")
