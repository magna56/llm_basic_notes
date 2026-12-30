# Progress

Tick items as you finish them and write down the numbers you measured. Those numbers are the point.

## Track B: Discover (weekly, see DISCOVERY.md)
- [ ] Read *The Mom Test* (Rob Fitzpatrick)
- [ ] Learned how my employer makes money and what it's doing with AI
- [ ] Phase write-ups published: 0 / 11
- [ ] Field map filled in (all 7 layers)
- [ ] Friction log: 15+ entries (current: 1)
- [ ] Conversations: 5 by month 1 / 15 by month 2 / 30 by month 3 (current: 0)
- [ ] Opportunity scorecard with 3–5 candidates
- [ ] Problem chosen for the MVP (Phase 11)

## Phase 1: How a neural network learns (`00-build-gpt/`)
- [ ] 3Blue1Brown *Neural networks* ch. 1–3
- [ ] `micrograd/01_derivatives`
- [ ] `micrograd/02_value_graph`
- [ ] `micrograd/03_backprop`
- [ ] `micrograd/04_more_ops`
- [ ] `micrograd/05_tiny_neural_net` (final loss: ___)
- [ ] `training_loop.ipynb` and its 4 questions
- [ ] (Optional) Karpathy #1 micrograd at 1.5x as review
- [ ] Done when: I can explain `loss.backward()` and `optimizer.step()` without notes, and predict the sign of a gradient

## Phase 2: Language models from scratch (`00-build-gpt/`)
- [ ] Karpathy #2 makemore Part 1: bigram (counting + neural net versions), loss: ___
- [ ] Karpathy #3 makemore Part 2: MLP with embeddings, val loss: ___
- [ ] `concepts.ipynb` sections 1–5
- [ ] Temperature experiment (T = 0.5 / 1.0 / 1.5), what changed: ___

## Phase 3: Transformers (`00-build-gpt/`)
- [ ] 3Blue1Brown ch. 5–6 (GPT, attention)
- [ ] 0.1 Data, tokenizer, batching
- [ ] 0.2 Bigram baseline (val loss: ___)
- [ ] 0.3 Masked-average trick
- [ ] 0.4 Single attention head
- [ ] 0.5 Full transformer block (val loss: ___)
- [ ] 0.6 Scaled-up run (config, val loss, train time: ___)
- [ ] `concepts.ipynb` sections 6–7
- [ ] Bridge questions 1–4
- [ ] (Optional) Karpathy *Let's build the GPT Tokenizer*

## Phase 4: Running models locally (`04-local-inference/`)
- [~] 4.1 Ollama benchmark: model size vs. tok/s
  - qwen3:8b (Q4, 5.2 GB) on M4: prefill ~170 tok/s (2k-token prompt → 12 s TTFT), decode ~18–20 tok/s
  - Gotcha: repeated identical prompts hit Ollama's KV-cache reuse → fake 17k tok/s prefill. Use a unique prefix per run.
  - TODO: add a smaller model (e.g. `qwen3:1.7b`) to compare
- [ ] 4.2 Bandwidth math prediction
- [ ] 4.3 Quantization quality vs. speed
- [ ] 4.4A KV cache in my own `gpt.py`
- [ ] 4.4B KV cache with `transformers` on a real model

## Phase 5: Building with LLM APIs (`01-llm-apps/`)
- [ ] 1.1 Benchmark latency and cost across models
- [ ] 1.2 Structured extraction
- [ ] 1.3 Tool use, by hand
- [ ] 1.4 Prompt caching
- [ ] 1.5 Async concurrency and rate limits

## Phase 6: Evals (`02-evals/`)
- [ ] 2.1 Golden dataset
- [ ] 2.2 Code-graded eval harness
- [ ] 2.3 LLM-as-judge, calibrated against my own labels
- [ ] 2.4 Regression gate

## Phase 7: RAG and agents (`03-rag-agents/`)
- [ ] 3.1 RAG from scratch
- [ ] 3.2 Retrieval evals
- [ ] 3.3 Agent loop with tools
- [ ] 3.4 Agent evals and failure analysis

## Phase 8: Fine-tuning (`06-fine-tuning/`)
- [ ] Watch: *Deep Dive into LLMs* post-training sections (optional: makemore Part 3)
- [ ] 6.1 Baseline with prompting
- [ ] 6.2 Build a training set
- [ ] 6.3 LoRA with MLX
- [ ] 6.4 Eval: fine-tune vs. prompt vs. API model

## Phase 9: Serving at scale (`05-serving/`, rented GPU)
- [ ] 5.1 vLLM up on a rented GPU
- [ ] 5.2 Load test: latency vs. QPS curve
- [ ] 5.3 Toy continuous-batching scheduler
- [ ] 5.4 Prefix caching and speculative decoding experiments
- [ ] 5.5 Unit economics: cost per 1M tokens self-hosted vs. API, break-even utilization: ___

## Phase 10: GPUs and training at scale (`07-gpu/`, rented GPU)
- [ ] Watch + code along: Karpathy *Let's reproduce GPT-2 (124M)*
- [ ] 7.1 Roofline for my GPU
- [ ] 7.2 Triton kernels
- [ ] 7.3 Profile a real forward pass
- [ ] 7.4 (Optional) CUDA matmul

## Phase 11: Capstone (`08-capstone/`)
- [ ] Shipped, with eval report and cost/latency report
