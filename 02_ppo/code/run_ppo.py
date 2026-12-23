"""Run PPO directly against the true reward."""
# --- PPO with a perfect (true) reward ---
from ppo_core import *

# Start from SFT, measure, train, measure again.
policy = sft_model()
print(f"before: {evaluate(policy):.3f}")
train_ppo(policy, true_reward)
print(f"after: {evaluate(policy):.3f}")
