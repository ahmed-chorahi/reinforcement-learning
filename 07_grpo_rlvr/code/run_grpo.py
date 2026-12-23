"""GRPO: no reward model and no value network."""
# --- GRPO with a verifiable reward (we can check the answer exactly) ---
from grpo_core import *

policy = sft_model()
print(f"before: {evaluate(policy):.3f}")
train_grpo(policy, true_reward)
print(f"after: {evaluate(policy):.3f}")
