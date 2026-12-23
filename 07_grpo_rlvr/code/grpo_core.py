"""GRPO with a verifiable reward, plus optional DAPO-style improvements."""
# --- Setup ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
from common.llm import *


# --- GRPO training loop ---
# G: answers per prompt; beta: KL strength
# eps_low / eps_high: clip range (DAPO raises eps_high)
# dynamic: skip prompts whose answers all score the same
def train_grpo(policy, reward_fn, steps=80, G=8, beta=0.02,
               eps_low=0.2, eps_high=0.2, dynamic=False, log=True):
    ref = frozen_copy(policy)
    opt = torch.optim.Adam(policy.parameters(), 3e-4)
    for step in range(steps + 1):
        # 32 prompts, each repeated G times in a row.
        p = prompts(32).repeat_interleave(G, 0)          # G answers per prompt
        y = generate(policy, p)
        # Reshape to (prompts, G) so each row is one group.
        r = reward_fn(p, y).view(-1, G)
        std = r.std(1, keepdim=True)
        # Compare each answer with its own group. No critic is needed.
        # 1e-6 avoids dividing by zero when every reward is equal.
        adv = ((r - r.mean(1, keepdim=True)) / (std + 1e-6)).flatten()
        # By default every sample is used.
        keep = torch.ones_like(adv, dtype=torch.bool)
        if dynamic:                                       # drop groups with no signal
            keep = (std > 0).repeat(1, G).flatten()
        # Nothing to learn from in this batch.
        if not keep.any():
            continue
        p, y, adv = p[keep], y[keep], adv[keep]
        with torch.no_grad():
            # Fixed numbers for this batch: old log-probs and reference probabilities.
            old = token_logp(policy, p, y)
            ref_logd = log_dist(ref, p, y)
        # Two clipped updates per batch.
        for _ in range(2):
            logd = log_dist(policy, p, y)
            logp = logd.gather(-1, y[..., None]).squeeze(-1)
            ratio = (logp - old).exp()
            a = adv[:, None]
            # PPO-style clipped objective with the group advantage.
            pg = -torch.min(ratio * a, ratio.clamp(1 - eps_low, 1 + eps_high) * a).mean()
            # KL penalty keeps the policy close to the SFT model.
            kl = (logd.exp() * (logd - ref_logd)).sum(-1).mean()
            opt.zero_grad(); (pg + beta * kl).backward(); opt.step()
        if log and step % 20 == 0:
            print(f"step {step:3d}  reward {r.mean():.3f}  KL {kl.item():.3f}")
    return policy
