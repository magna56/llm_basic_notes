"""Runnable versions of the examples in notes.md. Needs only PyTorch."""
import math
from collections import Counter

import torch
from torch.nn import functional as F

torch.manual_seed(1337)


def title(s):
    print(f"\n=== {s} ===")


title("1. Tokenize")
text = "hello"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
ids = [stoi[c] for c in text]
print("vocabulary:", chars)
print("encoded:   ", ids)
print("decoded:   ", "".join(itos[i] for i in ids))

title("2. Each context and its target")
sample, block_size = "First Cit", 8
x, y = sample[:block_size], sample[1:block_size + 1]
for t in range(block_size):
    print(f"{x[:t + 1]!r:12} -> {y[t]!r}")

title("3. What happens when a chunk starts too late")
data = torch.arange(12)
for i in (0, 3, 4):
    target = data[i + 1:i + block_size + 1]
    print(f"start {i}: target length {len(target)}", "" if len(target) == block_size else "<- too short")

title("4. A random batch")
ix = torch.randint(len(data) - block_size, (2,))
xb = torch.stack([data[i:i + block_size] for i in ix])
yb = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
print("starts:", ix.tolist())
print("x:\n", xb)
print("y (x shifted by 1):\n", yb)

title("5. stack and cat")
a, b = torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])
print("stack       ", tuple(torch.stack([a, b]).shape))
print("stack, dim=1", tuple(torch.stack([a, b], dim=1).shape))
print("cat         ", tuple(torch.cat([a, b]).shape))

title("6. Bigram model by counting")
text = "hehehi"
pairs = Counter(zip(text, text[1:]))
for current in "he":
    row = {nxt: n for (cur, nxt), n in pairs.items() if cur == current}
    total = sum(row.values())
    print(f"after {current!r}:", {nxt: round(n / total, 2) for nxt, n in row.items()})

title("7. Softmax and loss")
logits = torch.tensor([[2.0, 1.0, 0.0]])
probs = F.softmax(logits, dim=-1)
print("probabilities:", [round(p, 4) for p in probs[0].tolist()])
for target in range(3):
    by_hand = -math.log(probs[0, target].item())
    by_torch = F.cross_entropy(logits, torch.tensor([target])).item()
    print(f"correct token {target}: by hand {by_hand:.4f}, PyTorch {by_torch:.4f}")
print(f"even guess among 65 tokens: {math.log(65):.2f}")
