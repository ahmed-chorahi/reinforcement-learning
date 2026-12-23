"""Step 0: supervised fine-tuning (SFT). The model copies its data, mistakes included."""
# --- Setup: let Python find the shared "common" folder two levels up ---
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import torch
import torch.nn as nn
import torch.nn.functional as F
from common.llm import *

# Train on imperfect demonstrations (see common/llm.py).
model = sft_model()
# Expect about 0.42: the model learned the data, mistakes included.
print(f"SFT model true reward: {evaluate(model):.3f}  (random guessing = 0.100)")
# Look at real outputs, not only the average score.
p = prompts(3)
for q, a in zip(p, generate(model, p)):
    print("prompt", q[1].item(), "->", a.tolist())
