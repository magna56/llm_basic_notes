# 05 Serving at scale

**Why it matters at work:** this is the core of inference engineering. Turning one GPU into many concurrent users at a target latency is mostly a **scheduling** problem: which requests run together, and how KV-cache memory is shared between them.

Needs a rented NVIDIA GPU (L4/A10 is fine). Keep scripts in this repo, `rsync` them over, and shut the box down when you're done.

## Concepts
- **Metrics:** TTFT, TPOT/ITL (time per output token), end-to-end latency, throughput (tokens/sec across all users) and goodput (requests that meet the SLO).
- **Static vs. continuous batching:** static batching waits for the slowest request in the batch. Continuous (iteration-level) batching adds and removes requests at every decode step (Orca paper).
- **PagedAttention (vLLM):** KV cache stored in fixed-size blocks, like OS virtual memory, so there's no fragmentation and batches can be bigger.
- **Prefix caching:** reuse KV for shared prompt prefixes (system prompts, few-shot examples).
- **Chunked prefill:** split long prefills so they don't stall decode for everyone else.
- **Speculative decoding:** a small draft model proposes tokens and the big model verifies them in one pass.
- **Parallelism:** tensor parallel (split layers across GPUs) and pipeline parallel (split the stack). See *How to Scale Your Model*.
- **Disaggregated serving:** prefill and decode on separate GPU pools.
- Papers: Orca, vLLM/PagedAttention, SGLang/RadixAttention, speculative decoding (Leviathan et al.).

## Exercises

### 5.1 vLLM up
Serve a 7–8B model with `vllm serve` (OpenAI-compatible endpoint). Note GPU memory use and how much goes to the KV cache (`gpu_memory_utilization`).
**Done when:** you can query it and explain the memory split.

### 5.2 Load test
Write an async load generator with Poisson arrivals at a target QPS and mixed prompt and output lengths. Record TTFT, TPOT and E2E per request.
**Done when:** you've plotted p50/p99 TTFT and throughput vs. QPS, and found the knee where latency blows up.

### 5.3 Toy continuous-batching scheduler
In plain Python (simulated or on a small HF model): a request queue, a running batch, a KV-cache budget in "blocks," admission control, and preemption when memory runs out. Compare static vs. continuous batching on the same workload trace.
**Done when:** the simulation shows continuous batching's throughput win, and you can explain your preemption policy.

### 5.4 Serving features
Re-run 5.2 with prefix caching on and off (use a long shared system prompt), and with speculative decoding.
**Done when:** you can say when each one helps, and when it hurts.

### 5.5 Unit economics
Using your 5.2 results: GPU price per hour ÷ (tokens/sec you can serve while meeting your latency target × 3600) = cost per token. Multiply by 1M. Compare with API prices for a model of similar quality, and work out the GPU utilization at which self-hosting breaks even.
**Done when:** you can say, with numbers, when a company should self-host and when it should use an API. This calculation underlies most inference businesses and most companies' build-vs-buy decisions.

## Check yourself
- p99 TTFT spikes at 10 QPS but GPU utilization is only 60%. What's happening?
- How would you size GPUs for 1,000 concurrent chat users with a 1s TTFT SLO?
- Why can speculative decoding *hurt* at high batch sizes?
