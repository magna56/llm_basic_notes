# Cheat sheet

## Names and shapes

| Name | Meaning | Example |
|---|---|---|
| `vocab_size` | Number of distinct tokens | 65 |
| `block_size` | Longest context, in tokens | 8 |
| `batch_size` | Chunks processed at once | 4 |
| B, T, C | Batch, time (position), channels | 4, 8, 65 |

| Tensor | Shape | Example |
|---|---|---|
| `data` | `(N,)` | `(1115394,)` |
| `ix` | `(B,)` | `(4,)` |
| `x`, `y` | `(B, T)` | `(4, 8)` |
| `logits` from the model | `(B, T, C)` | `(4, 8, 65)` |
| `logits` for `cross_entropy` | `(B*T, C)` | `(32, 65)` |
| `targets` for `cross_entropy` | `(B*T,)` | `(32,)` |
| `logits[:, -1, :]` in `generate` | `(B, C)` | `(4, 65)` |

## Operations

| Code | What it does |
|---|---|
| `torch.tensor(lst, dtype=torch.long)` | List of integers → tensor of token IDs |
| `data[a:b]` | Positions `a` to `b-1` |
| `torch.randint(high, (n,))` | `n` random integers from 0 to `high-1` |
| `torch.stack([a, b])` | Adds a dimension: two `(3,)` → `(2, 3)` |
| `torch.cat([a, b], dim=0)` | Lengthens a dimension: two `(2, 2)` → `(4, 2)` |
| `torch.cat([a, b], dim=1)` | Two `(2, 2)` → `(2, 4)` |
| `t.view(B*T, C)` | New shape, same values |
| `t.tolist()` | Tensor → Python list (use before `decode`) |
| `t.item()` | One-element tensor → Python number |
| `t.to(device)` | Copy to the GPU or CPU |
| `F.softmax(logits, dim=-1)` | Scores → probabilities |
| `torch.multinomial(probs, 1)` | Pick one index at random, by probability |

## Formulas

```
targets                     = inputs shifted by 1
tokens needed per chunk     = block_size + 1
high for randint            = len(data) - block_size
training examples per batch = batch_size * block_size
loss                        = -ln(probability of the correct token)
starting loss               ≈ ln(vocab_size)       ln(65) ≈ 4.17
```

## Easy to mix up

| This | Is not this |
|---|---|
| Position: where a token is | Value: which token it is |
| `stack`: new dimension | `cat`: longer existing dimension |
| `(4,)`: tuple with one element | `(4)`: just the number 4 |
| `[f(i) for i in xs]`: list | `(f(i) for i in xs)`: generator |
| Logits: any number | Probabilities: 0 to 1, adding up to 1 |
| `block_size`: length of a chunk | `batch_size`: number of chunks |

## Common errors

| Error or symptom | Likely cause | Fix |
|---|---|---|
| `stack(): argument 'tensors' ... not generator` | Missing `[]` inside `stack` | `torch.stack([... for i in ix])` |
| `stack expects each tensor to be equal size` | A chunk ran past the end of the data | Use `len(data) - block_size` in `randint` |
| `KeyError: tensor(18)` in `decode` | Dictionary keys are ints, not tensors | `decode(t.tolist())` |
| Shape error in `cross_entropy` | Passed `(B, T, C)` | Reshape to `(B*T, C)` and `(B*T,)` |
| Tensors on different devices | Data on the CPU, model on the GPU | `x, y = x.to(device), y.to(device)` |
| Loss falls, but validation loss rises | Overfitting | Stop earlier, add data or use dropout |

## Pick a device

```python
import torch

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
```
