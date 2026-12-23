"""Train a reward model from preference pairs (Bradley-Terry loss)."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *

# --- Reward model: transformer body + one number ---
# The vocabulary head inside TinyLLM is not used here.
class RewardModel(nn.Module):
    """Transformer body plus a scalar head, read at the last token."""
    def __init__(self):
        super().__init__()
        self.net = TinyLLM()
        self.score = nn.Linear(48, 1)

    # Read the last position, which has seen the whole prompt and answer.
    def forward(self, p, y):
        return self.score(self.net.hidden(torch.cat([p, y], 1))[:, -1]).squeeze(-1)


# --- Fake "human" preference data ---
# Returns (prompt, winner, loser).
def preference_pairs(n, noise=0.1):
    """Two answers per prompt; a 'human' picks one and is wrong `noise` of the time."""
    p = prompts(n)
    # a tends to be good (0.7), b tends to be bad (0.2).
    a = sloppy_answers(p, 0.7); b = sloppy_answers(p, 0.2)
    # The simulated human prefers the higher true reward...
    a_wins = true_reward(p, a) >= true_reward(p, b)
    # ...but flips the choice sometimes (XOR), like a real annotator's mistake.
    a_wins ^= torch.rand(n) < noise
    # Sort each pair into winner and loser.
    win = torch.where(a_wins[:, None], a, b)
    lose = torch.where(a_wins[:, None], b, a)
    return p, win, lose


# --- Training ---
def train_reward_model(steps=300):
    rm = RewardModel()
    opt = torch.optim.AdamW(rm.parameters(), 2e-3)
    for _ in range(steps):
        p, w, l = preference_pairs(128)
        # Bradley-Terry: push score(winner) above score(loser).
        loss = -F.logsigmoid(rm(p, w) - rm(p, l)).mean()   # Bradley-Terry
        opt.zero_grad(); loss.backward(); opt.step()
    return rm.eval()


# --- Test ---
# Runs only when this file is executed, not when folder 03 imports it.
if __name__ == "__main__":
    torch.manual_seed(0)
    rm = train_reward_model()
    with torch.no_grad():
        p, w, l = preference_pairs(2000, noise=0.0)
        # Ignore ties, then count how often the winner gets the higher score.
        keep = true_reward(p, w) != true_reward(p, l)
        acc = (rm(p, w) > rm(p, l))[keep].float().mean()
    print(f"held-out ranking accuracy: {acc:.3f}")
