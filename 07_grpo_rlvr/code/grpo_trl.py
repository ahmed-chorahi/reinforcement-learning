"""GRPO on a REAL LLM with Hugging Face TRL: arithmetic with a verifiable reward.

    python grpo_trl.py                      # default small chat model
    python grpo_trl.py --model <name or path>
"""
# --- Libraries ---
import argparse, random, re
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

# Choose the model from the command line with --model.
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
args = ap.parse_args()

# --- Data: random additions with the known answer ---
rows = []
for _ in range(512):
    a, b = random.randint(2, 99), random.randint(2, 99)
    rows.append({"prompt": f"Compute {a}+{b}. Reply with the number only: ", "answer": a + b})


# --- Verifier (the reward function) ---
# TRL passes the generated texts and the matching dataset columns.
def correct(completions, answer, **kwargs):
    """1 if the first number in the completion is right, else 0."""
    out = []
    for text, ans in zip(completions, answer):
        # Take the first integer in the reply.
        found = re.search(r"-?\d+", text)
        out.append(float(bool(found) and int(found.group()) == ans))
    return out


# --- Load tokenizer and model ---
tok = AutoTokenizer.from_pretrained(args.model)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model)
# --- Settings ---
# num_generations is G, the group size; batch size must be divisible by it.
cfg = GRPOConfig(output_dir="grpo_out", num_generations=8,
                 per_device_train_batch_size=8, max_completion_length=16,
                 learning_rate=1e-6, logging_steps=1, num_train_epochs=1,
                 report_to="none", save_strategy="no",
                bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                use_cpu=not torch.cuda.is_available())
# TRL samples, scores, computes group advantages and updates.
GRPOTrainer(model=model, args=cfg, reward_funcs=correct,
            train_dataset=Dataset.from_list(rows), processing_class=tok).train()
