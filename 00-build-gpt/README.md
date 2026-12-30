# Foundations: Phases 1–3

Karpathy's *Neural Networks: Zero to Hero*, with short 3Blue1Brown videos beforehand for visual intuition.
Playlist: https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ

**Why it matters at work:** everything later (inference speed, the KV cache, quantization, fine-tuning, evals) is about these models. After these three phases, "gradient," "embedding," "attention" and "loss" will mean code you wrote yourself.

**Folder layout**
- `micrograd/`: Phase 1 code
- `makemore/`: Phase 2 code (Karpathy downloads `names.txt` in the video)
- `gpt-dev.ipynb`, `bigram.py`, `gpt.py`, `input.txt`: Phase 3
- `training_loop.ipynb`, `concepts.ipynb`: review notebooks, used at the points marked below

**General rules:** type the code yourself; don't copy-paste. Use the two-pass method (watch, then code along) from the main README. Wherever Karpathy writes `'cuda'`, use:
```python
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
```

---

## Phase 1: How a neural network learns (~8 h)

**Exercise-first:** you build everything yourself in 5 notebooks, with checks that turn ✅ when your code is right. Karpathy's video becomes optional review afterwards.

**Watch first:** 3Blue1Brown *Neural networks* ch. 1–3 (~55 min, no code). Ch. 2 (gradient descent) and ch. 3 (backpropagation) give you the "foggy hill" picture you'll build in code.

**Do, in order** (in `micrograd/`; one notebook per session):
| Notebook | You build | Time |
|---|---|---|
| `01_derivatives` | Slopes by nudging; the two rules for `+` and `*` | ~30 min |
| `02_value_graph` | A `Value` class that records the computation graph | ~30 min |
| `03_backprop` | Backprop by hand, then automatic `backward()` | ~45 min |
| `04_more_ops` | `tanh`, `exp`, `**`; your engine checked against PyTorch | ~40 min |
| `05_tiny_neural_net` | Neuron → Layer → MLP, trained with the standard 4-step loop | ~45 min |

Each notebook has ✏️ exercises with `TODO`s, check cells, and 🤔 predict-before-you-run steps. Reference answers are in `micrograd/solutions/`: look only after a real attempt.

**Then:** `training_loop.ipynb`, which should feel like easy review by now. Answer its 4 questions.

**Optional review:** Karpathy **#1: The spelled-out intro to neural networks and backpropagation: building micrograd**, at 1.5x without coding, to watch an expert build what you just built.

**Done when:** you can explain, without notes, what `loss.backward()` and `optimizer.step()` do, and you can predict the sign of a gradient (the predict-then-run cell in `training_loop.ipynb` section 3).

---

## Phase 2: Language models from scratch (~10 h)

**Watch**
1. Karpathy **#2: The spelled-out intro to language modeling: building makemore** (~2 h): bigram model, softmax, cross-entropy loss
2. Karpathy **#3: Building makemore Part 2: MLP** (~1.25 h): embeddings, hidden layers, train/val/test splits, learning rate

Code along in `makemore/`.

**Do**
- `concepts.ipynb` sections 1–5 (shapes, embeddings, `nn.Linear`, positional embeddings)
- **Practical bridge, temperature:** in your MLP's sampling loop, divide the logits by `T` before the softmax. Sample 10 names each at `T = 0.5`, `1.0` and `1.5`, and describe the difference. Open-model servers like Ollama expose this same knob as `temperature`.

**Done when:** your MLP's val loss is recorded, and you can explain what an embedding is and why we hold out a validation set.

---

## Phase 3: Transformers, Let's build GPT (~10 h)

**Watch**
1. 3Blue1Brown ch. 5–6 (*But what is a GPT?* and *Attention in transformers*, ~55 min, no code)
2. Karpathy **#7: Let's build GPT: from scratch, in code, spelled out** (~2 h), from the start: https://www.youtube.com/watch?v=kCc8FmEb1nY. Phases 1–2 cover everything it assumes, including the 58:26 "code cleanup" that was hard before.

**Do:** explore in `gpt-dev.ipynb` (his Colab notebook, running locally; skip his `!wget` cell since `input.txt` is already here), then write `bigram.py` and `gpt.py` when he switches to scripts. Run them with `Cmd+Shift+B`. After the attention section, do `concepts.ipynb` sections 6–7.

**Model size for your Mac.** The video's final config takes ~15 min on an A100 and much longer on an M4. Use this one (~5–10 min):
```python
batch_size = 32; block_size = 128; n_embd = 192; n_head = 6; n_layer = 4
max_iters = 3000; learning_rate = 1e-3; dropout = 0.1
```

**Checkpoints (log each in PROGRESS.md)**
| # | Video section | Done when |
|---|---|---|
| 0.1 | Data, tokenizer, train/val split, batching | You can explain why `y` is `x` shifted by 1, and what `block_size` and `batch_size` each control |
| 0.2 | Bigram model + training loop | `bigram.py` trains and you have its val loss (about 2.5) |
| 0.3 | "The mathematical trick in self-attention" | You can explain why the lower-triangular mask makes the model causal |
| 0.4 | Single self-attention head | You can explain what Q, K and V each do in one sentence, and why scores are divided by √head_size |
| 0.5 | Multi-head attention, feed-forward, residuals, LayerNorm, dropout | `gpt.py` trains and val loss is clearly below the bigram's |
| 0.6 | Scaling up | You've recorded val loss and training time, and the samples look like Shakespeare |

**Bridge questions (after the video).** Answer these for **your** `gpt.py`. Each previews a later phase:
1. **Parameter count:** print `sum(p.numel() for p in model.parameters())`. How many MB is that in fp32? In 4-bit? (→ Phase 4)
2. **Cost of `generate()`:** it reruns the *whole* context for each new token. Time 500 tokens of generation. Which work is repeated every step? (→ Phase 4, exercise 4.4)
3. **Context limit:** what happens, and why, if you remove the `idx[:, -block_size:]` crop in `generate()`?
4. **Overfitting:** train 3x longer. When does val loss stop improving while train loss keeps dropping? (→ Phase 8)

**Optional after:** Karpathy *Let's build the GPT Tokenizer* (~2 h): how text becomes tokens, which explains why API cost and context limits are measured in tokens (→ Phase 5).
