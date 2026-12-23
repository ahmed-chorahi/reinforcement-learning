"""PPO for a language model: value head, GAE, clipped objective and KL penalty."""
# --- Setup ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
from common.llm import *


# --- Generalised Advantage Estimation ---
# rewards, values: (batch, L). Returns one advantage per token.
def gae(rewards, values, gamma=1.0, lam=0.95):
    adv = torch.zeros_like(rewards)
    running = torch.zeros(rewards.size(0))
    # Go backwards: each step builds on the advantage of the next one.
    for t in reversed(range(L)):
        # After the last token there is no future value.
        next_v = values[:, t + 1] if t + 1 < L else 0.0
        # TD error: how much better things went than the critic expected.
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        # lam blends one-step estimates (low variance) with full returns (low bias).
        running = delta + gamma * lam * running
        adv[:, t] = running
    return adv


# --- PPO training loop ---
# reward_fn: any function (prompt, answer) -> score
# beta: strength of the KL penalty; eps: clipping range
def train_ppo(policy, reward_fn, steps=80, beta=0.05, eps=0.2, log=True):
    # Frozen snapshot used for the KL penalty.
    ref = frozen_copy(policy)
    # Small network that predicts the final reward from a partial answer.
    critic = nn.Sequential(nn.Linear(48, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(list(policy.parameters()) + list(critic.parameters()), 3e-4)

    # One value per answer token, read BEFORE that token is written.
    # h.detach(): critic errors do not change the policy's weights.
    def values_of(p, y):
        h = policy.hidden(torch.cat([p, y], 1)[:, :-1])[:, p.size(1) - 1:]
        return critic(h.detach()).squeeze(-1)

    for step in range(steps + 1):
        # 1) Collect experience.
        p = prompts(256)
        y = generate(policy, p)
        # 2) Numbers that stay FIXED during the update.
        with torch.no_grad():
            old_logp = token_logp(policy, p, y)
            score = reward_fn(p, y)
            rewards = torch.zeros(len(p), L)
            # Sparse reward: only the final token position receives it.
            rewards[:, -1] = score                  # reward arrives at the end
            values = values_of(p, y)
            # 3) Advantages, critic targets, then normalise for stable steps.
            adv = gae(rewards, values)
            returns = adv + values
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        # 4) Several small updates on the same batch.
        for _ in range(4):                          # reuse the batch
            logd = log_dist(policy, p, y)
            logp = logd.gather(-1, y[..., None]).squeeze(-1)
            # New probability divided by old probability, per token.
            ratio = (logp - old_logp).exp()
            # Clipped objective: no extra gain from moving the ratio too far.
            pg = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()
            # Critic loss: squared error.
            vf = (values_of(p, y) - returns).pow(2).mean()
            with torch.no_grad():
                ref_logd = log_dist(ref, p, y)
            # Exact KL(policy || reference), averaged over tokens.
            kl = (logd.exp() * (logd - ref_logd)).sum(-1).mean()
            # Total loss = policy + value + KL penalty.
            loss = pg + 0.5 * vf + beta * kl
            opt.zero_grad(); loss.backward()
            # Cap the gradient size to avoid sudden jumps.
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        if log and step % 20 == 0:
            print(f"step {step:3d}  reward {score.mean():.3f}  KL {kl.item():.3f}")
    return policy
