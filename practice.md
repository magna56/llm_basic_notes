# Practice

Answer each question before opening it.

<details>
<summary>1. The text is <code>hehehi</code>. What comes after <code>e</code>, and with what probability?</summary>

`h`, with probability 1. Both times `e` appears, `h` follows.
</details>

<details>
<summary>2. The data has 100 tokens and <code>block_size</code> is 10. What is the largest valid start?</summary>

89. A chunk needs 11 tokens, so it uses positions 89 to 99. In code: `torch.randint(90, ...)`.
</details>

<details>
<summary>3. With <code>batch_size = 32</code> and <code>block_size = 128</code>, how many predictions does one batch train on?</summary>

32 × 128 = 4,096.
</details>

<details>
<summary>4. <code>a</code> and <code>b</code> have shape (3,). What is the shape of <code>torch.stack([a, b], dim=1)</code>?</summary>

`(3, 2)`. Each tensor becomes a column.
</details>

<details>
<summary>5. What starting loss do you expect with a vocabulary of 65? And with 50,000?</summary>

About ln(65) ≈ 4.17 and ln(50,000) ≈ 10.8. Random weights usually put it somewhat higher.
</details>

<details>
<summary>6. You switch from characters to BPE. Why can't you compare the two losses directly?</summary>

Loss is measured per token, and a BPE token covers more text. Predicting it is also a harder choice among more options.
Compare loss per character or per byte instead: total loss ÷ number of characters or bytes.
</details>

<details>
<summary>7. Why does <code>generate</code> use only <code>logits[:, -1, :]</code>?</summary>

The last position predicts the token that comes next. The earlier positions predict tokens we already have.
</details>

<details>
<summary>8. How many parameters does the bigram model have with a vocabulary of 65?</summary>

65 × 65 = 4,225, all in the embedding table.
</details>

## Worth revisiting

- [ ] **Python slicing:** the end index is left out, and going past the end gives a shorter result instead of an error.
- [ ] **Shapes:** before running a line, say the shape you expect. Then check it with `.shape`.
- [ ] **List or generator:** know when the square brackets matter.
- [ ] **Matrix multiplication:** `(2, 3) @ (3, 4)` gives `(2, 4)`. Attention depends on it.
- [ ] **Softmax and loss by hand:** work through one example with three scores.

## Learn next, in this order

1. **Averaging over earlier tokens:** a lower-triangular matrix lets each position see only itself and the past.
2. **Self-attention:** each token decides which earlier tokens matter. A *query* says what it is looking for,
   a *key* says what a token offers, and a *value* is what gets passed on.
3. **Position embeddings:** attention alone has no built-in sense of position, so position is added as a second vector.
4. **The transformer block:** multi-head attention, feed-forward layers, residual connections and layer normalisation.
5. **KV cache:** why generation can skip most of the repeated work.
6. **BPE:** write `get_pair_counts(ids)` and `merge(ids, pair, new_id)` yourself, then measure bytes ÷ tokens.

## Small experiments

- Train the bigram model and compare its starting loss with ln(65).
- Print its table row for `q` after training. Which character scores highest?
- Remove `optimizer.zero_grad()` and watch what happens to the loss.
