# Notes

1. [Tokens](#1-tokens-turning-text-into-numbers)
2. [Tensors](#2-tensors-values-positions-and-shapes)
3. [Inputs and targets](#3-inputs-and-targets-why-the-1)
4. [Random batches](#4-random-batches)
5. [stack and cat](#5-stack-and-cat)
6. [The bigram model, by counting](#6-the-bigram-model-by-counting)
7. [Logits, softmax and loss](#7-logits-softmax-and-loss)
8. [The bigram model as a neural network](#8-the-bigram-model-as-a-neural-network)
9. [Training](#9-training)
10. [Generating text](#10-generating-text)

## 1. Tokens: turning text into numbers

A model works on numbers, so text is first split into **tokens**, and each token gets an integer ID.

The simplest tokenizer gives every distinct character an ID:

```python
text = "hello"
chars = sorted(set(text))                      # ['e', 'h', 'l', 'o']
stoi = {ch: i for i, ch in enumerate(chars)}   # character → ID
itos = {i: ch for i, ch in enumerate(chars)}   # ID → character

encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

print(encode("hello"))           # [1, 0, 2, 2, 3]
print(decode([1, 0, 2, 2, 3]))   # hello
```

The number of distinct tokens is the **vocabulary size**. It is 4 here and 65 for the Tiny Shakespeare file.

### BPE (Byte Pair Encoding)

Most large models use pieces of words as tokens, and BPE is a common way to find those pieces.
Start with single bytes, then repeatedly merge the most frequent neighbouring pair into a new token.

```
aaabdaaabac     merge aa → Z
ZabdZabac       merge ab → Y
ZYdZYac         merge ZY → X
XdXac           11 tokens became 5
```

| Tokenizer | Vocabulary | Sequence length |
|---|---|---|
| Characters | small | long |
| BPE | medium to large | medium |
| Whole words | very large, and fails on unseen words | short |

Fewer tokens for the same text means less work for the model. The cost is a larger vocabulary, and so larger tables.

## 2. Tensors: values, positions and shapes

A tensor is a grid of numbers of one type. Its **shape** is its size along each dimension.

```python
import torch

data = torch.tensor(encode("hello"), dtype=torch.long)
print(data)         # tensor([1, 0, 2, 2, 3])
print(data.shape)   # torch.Size([5])
```

Keep these two apart:

```
position:   0  1  2  3  4
character:  h  e  l  l  o
value:      1  0  2  2  3
```

- The **position** says where the character is in the text.
- The **value** says which character it is. Both `l`s have the value 2.

`torch.long` is a 64-bit integer. Token IDs are integers because they are used to look up rows in a table.

## 3. Inputs and targets: why the `+1`

The model learns to predict the **next** token, so the targets are the inputs shifted by one position.

**block_size** is the longest context the model sees. To get `block_size` predictions you need `block_size + 1` tokens,
because the last input also needs a target.

With `block_size = 8` and the text `First Cit`:

```
x:  F   i   r   s   t  ' '  C   i
y:  i   r   s   t  ' '  C   i   t
```

One chunk holds 8 training examples, each with a longer context:

| Context | Target |
|---|---|
| `F` | `i` |
| `Fi` | `r` |
| `Fir` | `s` |
| ... | ... |
| `First Ci` | `t` |

Slices leave out the end index, so `data[:9]` gives positions 0 to 8, which is 9 items.

## 4. Random batches

A **batch** is several chunks processed at once. The chunks do not affect each other. The GPU just handles them in parallel.

```python
block_size, batch_size = 4, 2
data = torch.arange(12)          # 0, 1, ..., 11, so each value equals its position

ix = torch.randint(len(data) - block_size, (batch_size,))
x = torch.stack([data[i:i+block_size] for i in ix])
y = torch.stack([data[i+1:i+block_size+1] for i in ix])
```

- `ix` holds random **starting positions**, not token IDs.
- `(batch_size,)` is the shape of the output. The comma makes it a tuple.
- `x` and `y` both have shape `(batch_size, block_size)`, often written **(B, T)**.
- `y[row, col]` is the token that comes right after `x[row, col]`.

### Why `len(data) - block_size`, and not one less?

Take 12 tokens and `block_size = 8`. Each chunk needs 9 tokens.

| Start | Positions needed | Fits? |
|---|---|---|
| 3 | 3 to 11 | yes, exactly |
| 4 | 4 to 12 | no, position 12 does not exist |

The last valid start is `12 - 9 = 3`. `randint(high)` never returns `high` itself, so to allow 3 you pass 4, which is `12 - 8`.

```
last valid start     = len(data) - 9
what randint needs   = len(data) - 9 + 1 = len(data) - 8
```

### Train and validation split

Keep the last 10% of the text for validation, and never train on it. If training loss falls while validation loss rises,
the model is memorising (**overfitting**).

Split off one continuous block. If you picked random characters, the validation text would be surrounded by
training text, and the test would no longer be fair.

## 5. `stack` and `cat`

- **`stack` adds a new dimension.** All shapes must match.
- **`cat` makes an existing dimension longer.** The number of dimensions stays the same.

```python
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

torch.stack([a, b])          # shape (2, 3): each tensor is a row
torch.stack([a, b], dim=1)   # shape (3, 2): each tensor is a column
torch.cat([a, b])            # shape (6,):   one longer line
```

With 2-D tensors, `dim` decides the direction for `cat`:

```python
m = torch.zeros(2, 2)
torch.cat([m, m], dim=0)     # shape (4, 2): more rows
torch.cat([m, m], dim=1)     # shape (2, 4): wider
```

`get_batch` uses `stack` to turn chunks into rows. `generate` uses `cat` with `dim=1` to add a token to the end of each row.

## 6. The bigram model, by counting

A **bigram** is a pair of neighbouring tokens. A bigram model predicts the next token from the current one only.

Suppose the training text is `hehehi`. Count what follows each character:

| Current ↓ / Next → | h | e | i |
|---|---|---|---|
| **h** | 0 | 2 | 1 |
| **e** | 2 | 0 | 0 |
| **i** | 0 | 0 | 0 |

After `h`, the next character is `e` with probability 2/3 or `i` with probability 1/3. After `e`, it is always `h`.

To generate text, look up the current character's row, pick the next character using those probabilities, and repeat.

**Its weakness:** it sees one token of context. After `h` it makes the same guess whether the text was `th` or `oh`.

## 7. Logits, softmax and loss

**Logits** are raw scores, one for each possible next token. They can be any number.

**Softmax** turns logits into probabilities that are positive and add up to 1:

```python
logits = torch.tensor([2.0, 1.0, 0.0])
torch.softmax(logits, dim=-1)    # tensor([0.6652, 0.2447, 0.0900])
```

**Cross-entropy loss** measures how wrong the prediction was:

```
loss = -ln(probability given to the correct token)
```

| Probability of the correct token | Loss |
|---|---|
| 1.0 | 0 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 1/65 (guessing evenly among 65) | 4.17 |

This gives a useful check. An untrained model with 65 tokens should start at a loss of about 4.17 or somewhat higher,
because random weights are not perfectly even. A loss far from that at the start often means a bug.

`F.cross_entropy` takes logits, not probabilities. It applies softmax itself.

## 8. The bigram model as a neural network

This is the same table as in section 6, but it starts with random numbers and is **learned** instead of counted.

```python
import torch.nn as nn
from torch.nn import functional as F

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)     # (B, T) → (B, T, C)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss
```

- **`nn.Embedding(65, 65)`** is a table of 65 rows and 65 columns. Token ID 58 fetches row 58. In this model,
  that row holds the scores for the next token.
- **B, T, C** mean batch, time (position in the chunk) and channels (numbers per position).
- **`view`** changes the shape without changing the values. `cross_entropy` wants one row per prediction,
  so `(4, 8, 65)` becomes `(32, 65)`.

Why learn the table when you could count it? The same training method also works for a GPT, where counting is
impossible because there are far too many different contexts.

## 9. Training

Training repeats four steps:

```python
model = BigramLanguageModel(vocab_size=12)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for step in range(100):
    logits, loss = model(x, y)               # 1. predict, and measure the loss
    optimizer.zero_grad(set_to_none=True)    # 2. clear the old gradients
    loss.backward()                          # 3. work out how each weight affects the loss
    optimizer.step()                         # 4. nudge each weight to lower the loss
```

- A **gradient** says which way, and how strongly, the loss changes when a weight changes.
- The **learning rate** (`lr`) sets the size of each nudge. Too high and training is unstable. Too low and it is slow.
- PyTorch **adds** new gradients to old ones, which is why step 2 is needed.

A real training loop fetches a new batch at every step.

## 10. Generating text

```python
def generate(model, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        logits, _ = model(idx)
        logits = logits[:, -1, :]                            # last position only: (B, C)
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)   # pick one token: (B, 1)
        idx = torch.cat((idx, idx_next), dim=1)              # attach it: (B, T+1)
    return idx
```

`multinomial` picks at random, using the probabilities. Always taking the most likely token (**greedy decoding**)
tends to produce repetitive text.

### How this connects to inference speed

- **Prefill:** the prompt is already known, so all its positions are processed in one parallel pass.
- **Decode:** each new token depends on the one before it, so tokens come out one step at a time.
- **KV cache:** the loop above reprocesses the whole sequence for every new token. A GPT avoids most of that
  by saving results from earlier positions, at the cost of memory.
