# 04 Local inference

**Why it matters at work:** running open models helps with cost, privacy, latency and on-device features. This is also where you build the core intuition behind inference engineering: **decode speed ≈ memory bandwidth / bytes of weights read per token.**

Your machine: Apple M4, 16 GB unified memory, about 120 GB/s memory bandwidth.

## Concepts
- **Prefill vs. decode:** prefill processes all prompt tokens in parallel and is compute-bound. Decode generates one token at a time, reads *all* weights for each token, and is memory-bandwidth-bound.
- **Back-of-envelope:** a 3B model at 4-bit ≈ 1.5–2 GB of weights, and 120 GB/s / ~2 GB ≈ 60 tok/s upper bound. Real numbers land below that bound.
- **KV cache:** stores attention keys and values so earlier tokens aren't recomputed. Size ≈ 2 × layers × kv_heads × head_dim × seq_len × bytes. It's why long contexts eat memory.
- **Quantization:** FP16 → INT8 → 4-bit (GGUF Q4_K_M, AWQ, GPTQ). Fewer bytes means faster decode and smaller memory, traded against some quality loss that you have to measure.
- **Runtimes:** llama.cpp/Ollama (GGUF), MLX (Apple-native), Hugging Face `transformers` (reference implementation, slow).

## Exercises

### 4.1 Ollama benchmark
Write `ollama_bench.py` using Ollama's REST API (`/api/generate` returns `eval_count`, `eval_duration`, `prompt_eval_count` and `prompt_eval_duration`). Benchmark 1B, 3B and 8B models.
**Done when:** you have a table of prefill tok/s and decode tok/s per model.

### 4.2 Bandwidth math
Before running 4.1, *predict* decode tok/s from model file size and 120 GB/s. Compare with what you measured.
**Done when:** you can explain the gap (efficiency, KV-cache reads, overhead).

### 4.3 Quantization tradeoff
Same model at Q4, Q8 and FP16 if it fits. Measure speed, then check quality with a quick test: 20 questions with known short answers (arithmetic, facts, simple extraction), scored by exact match. You'll build a proper eval harness in Phase 6.
**Done when:** you can say which quantization you'd ship and back it up with numbers.

### 4.4 Generate loop with KV cache
**Part A (your own model):** your `gpt.py` from Phase 3 recomputes attention over the whole context for every new token. Add a KV cache: each attention head keeps the keys and values it has already computed and processes only the newest token. Check that generation gives identical output with and without the cache.
**Part B (a real model):** do the same with `transformers` on MPS with a small model (e.g. `Qwen2.5-0.5B`): write your own greedy `generate()` without a cache, then with `past_key_values`.
**Done when:** you've plotted time per token vs. position for both versions, and can explain why one grows and the other stays flat.

## Check yourself
- Why does doubling batch size barely slow down decode, at first?
- Estimate the KV-cache memory for an 8B model at 32k context.
- Why is prefill much faster per token than decode?
