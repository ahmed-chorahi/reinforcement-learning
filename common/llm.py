"""A tiny "LLM" and a toy task, so every algorithm runs on a CPU without downloads.

Task: the prompt is one digit d. The model writes 6 tokens.
True reward = fraction of those tokens that equal d.
The starting (SFT) model is trained on sloppy data, so it is right only ~40% of the time.
"""
# --- Imports ---
# copy: to clone a model; torch: tensors and gradients; F: losses and softmax.
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Global settings ---
# VOCAB = 11 tokens: digits 0..9 and one BOS ("beginning of sequence") token, id 10.
# L = 6 means every answer is exactly 6 tokens long.
VOCAB, BOS, L = 11, 10, 6          # tokens 0-9 plus BOS; response length


# --- The model ---
# Same building blocks as a large LLM: token + position embeddings,
# masked self-attention layers, and a head that predicts the next token.
class TinyLLM(nn.Module):
    """A real (very small) causal transformer."""
    def __init__(self, d=48, heads=4, layers=2):
        super().__init__()
        # One vector per token id.
        self.tok = nn.Embedding(VOCAB, d)
        # One vector per position, so the model knows the word order.
        self.pos = nn.Embedding(L + 2, d)
        # One transformer layer. Dropout is 0 so log-probs are repeatable,
        # which matters when we compare the policy with its old or reference copy.
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        # Turns each hidden vector into a score (logit) for every token.
        self.head = nn.Linear(d, VOCAB)

    # ids: (batch, time) integers -> (batch, time, d) vectors.
    def hidden(self, ids):
        T = ids.size(1)
        # Causal mask: position t may only look at positions <= t (no peeking ahead).
        mask = nn.Transformer.generate_square_subsequent_mask(T)
        x = self.tok(ids) + self.pos(torch.arange(T))
        return self.body(x, mask=mask, is_causal=True)

    # Returns logits of shape (batch, time, VOCAB).
    def forward(self, ids):
        return self.head(self.hidden(ids))


# --- The toy task ---
def prompts(n):
    """Each prompt is [BOS, d]."""
    return torch.stack([torch.full((n,), BOS), torch.randint(0, 10, (n,))], 1)


# --- Probabilities (used by every RL algorithm) ---
# p = prompts (B, 2), y = answers (B, L).
def log_dist(model, p, y):
    """Log-probabilities over the vocabulary at every response position: (B, L, V)."""
    # Glue prompt and answer together.
    ids = torch.cat([p, y], 1)
    # Shift by one: the output at position t predicts token t+1.
    # We keep only the positions that predict answer tokens.
    logits = model(ids[:, :-1])[:, p.size(1) - 1:]
    return F.log_softmax(logits, -1)


# Pick out the log-prob of the token that was actually written.
def token_logp(model, p, y):
    """log pi(y_t | prompt, y_<t) for each response token: (B, L)."""
    return log_dist(model, p, y).gather(-1, y.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
# --- Sampling (the "action" step of RL) ---
# no_grad: sampling needs no gradients; log-probs are recomputed later.
def generate(model, p):
    ids = p
    # Write one token at a time, feeding each back into the model.
    for _ in range(L):
        # [:, -1] = prediction for the next position; [:10] excludes BOS.
        probs = F.softmax(model(ids)[:, -1, :10], -1)   # never sample BOS
        # Sample (not argmax): randomness gives exploration.
        ids = torch.cat([ids, torch.multinomial(probs, 1)], 1)
    return ids[:, p.size(1):]


# --- Reward ---
# Fraction of answer tokens equal to the prompt digit: 0.0 (bad) to 1.0 (perfect).
# p[:, 1:2] is the digit; p[:, 0] is BOS.
def true_reward(p, y):
    return (y == p[:, 1:2]).float().mean(1)


# --- Imperfect training data ---
def sloppy_answers(p, quality=0.35):
    """Human-like imperfect data: each token is correct with prob `quality`, else random."""
    rand = torch.randint(0, 10, (p.size(0), L))
    return torch.where(torch.rand(p.size(0), L) < quality, p[:, 1:2], rand)


# --- Supervised fine-tuning ---
# Every algorithm starts from the model built here.
def sft_model(seed=0, steps=300):
    """Supervised fine-tuning: maximise log-likelihood of the demonstrations."""
    torch.manual_seed(seed)
    model = TinyLLM()
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(steps):
        p = prompts(128)
        # Negative log-likelihood: make the demonstrated tokens more likely.
        loss = -token_logp(model, p, sloppy_answers(p)).mean()
        # Clear old gradients, backpropagate, update weights.
        opt.zero_grad(); loss.backward(); opt.step()
    return model


# --- Reference model ---
# A snapshot that never changes. RL compares against it (KL penalty, DPO ratio).
def frozen_copy(model):
    ref = copy.deepcopy(model).eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    return ref


@torch.no_grad()
# --- Evaluation ---
# Average TRUE reward on 1000 fresh samples.
def evaluate(model, n=1000):
    p = prompts(n)
    return true_reward(p, generate(model, p)).mean().item()
