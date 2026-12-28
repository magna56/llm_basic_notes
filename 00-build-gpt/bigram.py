"""Bigram language model: predicts the next character from the current one only.

Run from the repo root: uv run python 00-build-gpt/bigram.py
"""
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# --- settings ---
batch_size = 32       # B: chunks processed at once
block_size = 8        # T: characters per chunk
max_iters = 3000      # training steps
eval_interval = 300   # how often to print the losses
eval_iters = 200      # batches averaged for each loss estimate
learning_rate = 1e-2
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

torch.manual_seed(1337)

# --- data ---
text = (Path(__file__).parent / 'input.txt').read_text(encoding='utf-8')

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: ''.join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])   # x shifted by 1
    return x.to(device), y.to(device)


# --- model ---
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # row = current character, columns = scores for the next character
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)              # (B, T) -> (B, T, C)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)                          # runs forward
            logits = logits[:, -1, :]                         # last position: (B, C)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)   # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)           # (B, T+1)
        return idx


@torch.no_grad()   # only measuring, so no gradients needed
def estimate_loss():
    """Average the loss over many batches, since a single batch is noisy."""
    out = {}
    for split in ('train', 'val'):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            _, loss = model(*get_batch(split))
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    return out


@torch.no_grad()
def sample(max_new_tokens):
    start = torch.zeros((1, 1), dtype=torch.long, device=device)   # ID 0 is newline
    return decode(model.generate(start, max_new_tokens)[0].tolist())


model = BigramLanguageModel(vocab_size).to(device)
print(f"device: {device}, parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"\n--- sample before training ---{sample(100)}\n")

# --- training ---
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
start_time = time.time()

for step in range(max_iters):
    if step % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {step:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)             # 1. guess and measure
    optimizer.zero_grad(set_to_none=True)    # 2. clear old gradients
    loss.backward()                          # 3. work out the improvements
    optimizer.step()                         # 4. apply them

losses = estimate_loss()
print(f"final    : train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
print(f"time: {time.time() - start_time:.1f}s (including loss estimates)")
print(f"\n--- sample after training ---{sample(300)}")
