"""IPO, KTO, ORPO and SimPO side by side on the same data."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *
import copy

# --- Shared data for all four methods ---
# All loss functions take the same arguments so one loop can run them.
# m = model being trained, ref = frozen reference, w/l = winner/loser.
def pairs(n):
    p = prompts(n)
    a, b = sloppy_answers(p, 0.7), sloppy_answers(p, 0.2)
    first = (true_reward(p, a) >= true_reward(p, b))[:, None]
    return p, torch.where(first, a, b), torch.where(first, b, a)


# --- IPO: pull the margin h towards the target 1/(2*tau) ---
# This version uses token-averaged log-probs; 0.1 rescales the loss.
def ipo(m, ref, p, w, l, tau=0.1):
    with torch.no_grad():
        base = token_logp(ref, p, w).mean(1) - token_logp(ref, p, l).mean(1)
    h = token_logp(m, p, w).mean(1) - token_logp(m, p, l).mean(1) - base
    return ((h - 1 / (2 * tau)) ** 2).mean() * 0.1


# --- KTO: each answer is judged alone as good or bad ---
def kto(m, ref, p, w, l, beta=1.0):
    """Uses each answer on its own, labelled good or bad."""
    def r(y):
        with torch.no_grad():
            q = token_logp(ref, p, y).sum(1)
        return token_logp(m, p, y).sum(1) - q
    rg, rb = r(w), r(l)
    # p.roll pairs answers with other prompts to estimate the KL.
    with torch.no_grad():   # reference point z: KL estimated on mismatched prompts
        px = p.roll(1, 0)
        y = generate(m, px)
        z = (token_logp(m, px, y) - token_logp(ref, px, y)).sum(1).mean().clamp(min=0)
    # Good answers should sit above z, bad answers below it.
    good = 1 - torch.sigmoid(beta * (rg - z))
    bad = 1 - torch.sigmoid(beta * (z - rb))
    return (good.mean() + bad.mean()) / 2


# --- ORPO: SFT loss + odds-ratio preference loss ---
def orpo(m, ref, p, w, l, lam=0.5):
    """No reference model: SFT loss on the winner plus an odds-ratio penalty."""
    lw, ll = token_logp(m, p, w).mean(1), token_logp(m, p, l).mean(1)
    # log(p / (1 - p)), with a clamp to avoid log(0).
    log_odds = lambda x: x - torch.log1p(-x.exp().clamp(max=1 - 1e-6))
    return -lw.mean() - lam * F.logsigmoid(log_odds(lw) - log_odds(ll)).mean()


# --- SimPO: average log-prob gap must beat the margin gamma ---
def simpo(m, ref, p, w, l, beta=2.0, gamma=0.5):
    """No reference model: length-normalised log-prob with a target margin."""
    diff = token_logp(m, p, w).mean(1) - token_logp(m, p, l).mean(1)
    return -F.logsigmoid(beta * diff - gamma).mean()


# --- Fair start: every method begins from a copy of the same model and seed ---
base = sft_model()
print(f"SFT   {evaluate(base):.3f}")
for name, fn in [("IPO", ipo), ("KTO", kto), ("ORPO", orpo), ("SimPO", simpo)]:
    torch.manual_seed(1)
    m, ref = copy.deepcopy(base), frozen_copy(base)
    opt = torch.optim.AdamW(m.parameters(), 3e-4)
    for _ in range(300):
        loss = fn(m, ref, *pairs(128))
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"{name:5s} {evaluate(m):.3f}")
