"""DPO from scratch: no reward model, no sampling during training."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *

# --- Preference data: (prompt, winner, loser), with no noise ---
def pairs(n):
    p = prompts(n)
    a, b = sloppy_answers(p, 0.7), sloppy_answers(p, 0.2)
    first = (true_reward(p, a) >= true_reward(p, b))[:, None]
    return p, torch.where(first, a, b), torch.where(first, b, a)


# --- The DPO loss ---
# beta: how strongly the reference holds the policy.
def dpo_loss(policy, ref, p, w, l, beta=0.1):
    # How much more likely is this answer now than under the reference?
    # .sum(1) adds token log-probs into one log-prob per answer.
    def ratio(y):                      # log pi(y|x) - log pi_ref(y|x)
        with torch.no_grad():
            r = token_logp(ref, p, y).sum(1)
        return token_logp(policy, p, y).sum(1) - r
    # Widen the gap between the winner's ratio and the loser's ratio.
    return -F.logsigmoid(beta * (ratio(w) - ratio(l))).mean()


# --- Training: no reward model, no critic, no sampling for the update ---
policy = sft_model()
ref = frozen_copy(policy)
opt = torch.optim.AdamW(policy.parameters(), 3e-4)
print(f"before: {evaluate(policy):.3f}")
for step in range(301):
    loss = dpo_loss(policy, ref, *pairs(128))
    opt.zero_grad(); loss.backward(); opt.step()
    # evaluate() samples only to report progress.
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.3f}  reward {evaluate(policy):.3f}")
