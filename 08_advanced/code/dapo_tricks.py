"""Compare plain GRPO with two DAPO ideas: clip-higher and dynamic sampling."""
# --- Setup ---
import sys, pathlib, copy
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "07_grpo_rlvr/code"))
from grpo_core import *

# --- Ablation: switch each DAPO idea on and off ---
# kw holds the extra settings passed to train_grpo.
# The toy task is easy, so expect only tiny differences.
base = sft_model()
for name, kw in [("GRPO", {}), ("clip-higher", {"eps_high": 0.28}),
                 ("dynamic sampling", {"dynamic": True}),
                 ("both", {"eps_high": 0.28, "dynamic": True})]:
    torch.manual_seed(1)
    m = train_grpo(copy.deepcopy(base), true_reward, steps=40, log=False, **kw)
    print(f"{name:17s} true reward after 40 steps: {evaluate(m):.3f}")
