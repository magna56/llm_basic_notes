# LLM basics: notes and cheat sheet

Notes from building a small GPT from scratch, following Andrej Karpathy's
[Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY).

| File | Use it for |
|---|---|
| [notes.md](notes.md) | Understanding each idea, with small worked examples |
| [cheatsheet.md](cheatsheet.md) | Quick lookup: shapes, tensor operations, common errors |
| [practice.md](practice.md) | Self-test questions with hidden answers, and what to learn next |
| [examples/basics.py](examples/basics.py) | Running the examples yourself |

Run the examples (needs only PyTorch):

```bash
pip install torch
python examples/basics.py
```

## The whole pipeline

```
text → token IDs → random chunks (x, y) → model → logits → loss → update the weights
                                                     ↓
                                    softmax → sample → next token → repeat
```

The top line is training. The bottom line is generation.
