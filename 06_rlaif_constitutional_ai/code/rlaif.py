"""RLAIF: an AI judge following a written constitution labels the pairs, then DPO trains."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *

# In a real system each rule is a sentence and the judge is a strong LLM.
# Here each rule is a small function so the script runs offline.
# --- The written principles: name -> (weight, checking function) ---
CONSTITUTION = {
    "stay on topic (repeat the prompt digit)": (1.0, lambda p, y: true_reward(p, y)),
    "avoid the digit 0 unless asked": (0.5, lambda p, y:
        -((y == 0) & (p[:, 1:2] != 0)).float().mean(1)),
}


# The judge's score is the weighted sum over all principles.
def ai_judge(p, y):
    return sum(weight * rule(p, y) for weight, rule in CONSTITUTION.values())


# --- AI-feedback training loop ---
policy = sft_model()
ref = frozen_copy(policy)
opt = torch.optim.AdamW(policy.parameters(), 3e-4)
print(f"before: {evaluate(policy):.3f}")
for step in range(300):
    p = prompts(128)
    # The model writes two answers to each prompt.
    a, b = generate(policy, p), generate(policy, p)     # model writes both
    # The AI judge, not a human, picks the winner.
    first = (ai_judge(p, a) >= ai_judge(p, b))[:, None]  # AI picks the better one
    w, l = torch.where(first, a, b), torch.where(first, b, a)
    # DPO margin: (winner ratio) minus (loser ratio), in log space.
    d = (token_logp(policy, p, w) - token_logp(ref, p, w)
         - token_logp(policy, p, l) + token_logp(ref, p, l)).sum(1)
    loss = -F.logsigmoid(0.1 * d).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"after: {evaluate(policy):.3f}")
