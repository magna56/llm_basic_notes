# 07 GPU fundamentals

**Why it matters at work:** essential for inference and infra roles, and useful context for everyone else. You may never write a production kernel, but you need to read a profile and know whether you're compute-bound, memory-bound or overhead-bound.

Needs a rented NVIDIA GPU.

**Watch first:** Karpathy's *Let's reproduce GPT-2 (124M)* (~4 h). It takes the GPT you built in Phase 3 to real hardware: mixed precision, `torch.compile`, FlashAttention and multi-GPU training. Code along on the rented GPU; it's the best hands-on intro to everything below.

## Concepts
- **Hardware:** SMs, warps (32 threads in lockstep), tensor cores, and the memory hierarchy: registers → shared memory/SRAM (fast, small) → HBM (big, slower).
- **Roofline model:** arithmetic intensity (FLOPs per byte moved) decides whether you're limited by compute or by bandwidth.
- **Why fusion matters:** each separate op round-trips through HBM. FlashAttention's main trick is keeping the attention working set in SRAM.
- **Overhead:** Python and kernel-launch overhead dominate small ops. CUDA graphs and `torch.compile` fix that.
- References: Horace He's "Brrrr" essay, GPU MODE lectures, Triton tutorials, *Programming Massively Parallel Processors* chapters 1–6.

## Exercises

### 7.1 Roofline
Look up your GPU's peak FLOPs and bandwidth. Benchmark `torch.matmul` across sizes and an elementwise add across sizes. Plot both against the roofline.
**Done when:** you can predict, before measuring, whether an op will be compute-bound or memory-bound.

### 7.2 Triton kernels
Work through the official Triton tutorials: vector add, fused softmax, matmul. Benchmark each against PyTorch.
**Done when:** your fused softmax beats unfused PyTorch, and you can explain why.

### 7.3 Profile a real forward pass
Profile a small LLM forward pass (prefill and one decode step) with `torch.profiler`. Then apply `torch.compile` and profile again.
**Done when:** you can name the top 3 kernels by time in each phase, and explain why decode looks so different from prefill.

### 7.4 (Optional) CUDA matmul
Naive → shared-memory tiled → compare with cuBLAS.

## Check yourself
- Why does FlashAttention speed things up without reducing FLOPs?
- Your model runs at 30% of peak FLOPs during decode. Is that a problem?
- What does `torch.compile` actually do?
