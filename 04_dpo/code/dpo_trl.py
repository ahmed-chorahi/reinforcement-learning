"""DPO on a REAL LLM with Hugging Face TRL. Needs a download and ideally a GPU.

    python dpo_trl.py                       # default small chat model
    python dpo_trl.py --model <name or path>
Replace the three examples with your own dataset (hundreds or more).
"""
# --- Libraries: datasets (data), transformers (model), trl (training) ---
import argparse
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

# Choose the model from the command line with --model.
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
args = ap.parse_args()

# --- Data: three demo rows. Real training needs many more. ---
data = Dataset.from_list([
    {"prompt": "What is 2+2?", "chosen": " 2+2 = 4.", "rejected": " 5."},
    {"prompt": "Say hello.", "chosen": " Hello! How can I help?", "rejected": " No."},
    {"prompt": "Capital of France?", "chosen": " Paris.", "rejected": " London."},
])

# --- Load tokenizer and model ---
# Padding is needed to batch sequences of different lengths.
tok = AutoTokenizer.from_pretrained(args.model)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model)
# --- Settings ---
# beta: DPO anchor strength; a small learning rate protects the model.
# bf16/use_cpu are chosen from the available hardware.
cfg = DPOConfig(output_dir="dpo_out", beta=0.1, learning_rate=1e-6,
                per_device_train_batch_size=2, num_train_epochs=1,
                logging_steps=1, report_to="none", save_strategy="no",
                bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                use_cpu=not torch.cuda.is_available())
# TRL makes the reference model and computes the DPO loss.
DPOTrainer(model=model, args=cfg, train_dataset=data, processing_class=tok).train()
