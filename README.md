# Inference Engineering: a practical path to AI software work

**Goal:** understand the AI / LLM / inference stack well enough to find real, unsolved problems, and build a company around one. Built for a senior software engineer who is new to the math behind ML.

The course runs on **two tracks at the same time**:
- **Track A, Learn:** the 11 technical phases below. The aim is enough depth to judge what's feasible and what it costs, to be credible with technical buyers, and to build an MVP. Not to become a researcher.
- **Track B, Discover:** about 3 hours a week, starting in week 1. Map the field, log every friction you hit, and talk to people who build or buy AI. Problems are found in people's workflows, not in tutorials. See [DISCOVERY.md](DISCOVERY.md).

Track A has three stages:

1. **Foundations (Phases 1–3):** how neural networks and LLMs actually work, built from scratch alongside Karpathy's videos
2. **Build (Phases 4–8):** running models, shipping LLM features, evals, RAG and agents, fine-tuning
3. **Scale (Phases 9–11):** serving on GPUs, training at scale, and a capstone project

Every phase follows the same loop: **Watch** (visual intuition first, then code) → **Build** → **Check** (a "Done when" you can verify) → record numbers in [PROGRESS.md](PROGRESS.md).

**Also in this repo:** [`llm-basics/`](llm-basics/) holds my earlier LLM basics notes, cheat sheet, practice questions and examples.

## The phases

| Phase | Topic | Watch first | Then build | Folder | ~Hours |
|---|---|---|---|---|---|
| 1 | How a neural network learns | 3Blue1Brown *Neural networks* ch. 1–3 (Karpathy **#1 micrograd** as optional review afterwards) | 5 exercise notebooks that rebuild micrograd from scratch (`micrograd/01–05`), then `training_loop.ipynb` | [`00-build-gpt/`](00-build-gpt/) | 6–8 |
| 2 | Language models from scratch | Karpathy **#2 makemore Part 1** → **#3 makemore Part 2 (MLP)** | Bigram and MLP name generators; `concepts.ipynb` §1–5 | [`00-build-gpt/`](00-build-gpt/) | 10 |
| 3 | Transformers | 3Blue1Brown ch. 5–6 (GPT, attention) → Karpathy **#7 Let's build GPT** | Your own GPT trained on Shakespeare | [`00-build-gpt/`](00-build-gpt/) | 10 |
| 4 | Running models locally | — | Ollama benchmarks, quantization, a KV cache for *your* GPT | [`04-local-inference/`](04-local-inference/) | 8 |
| 5 | Building with LLM APIs | — | Streaming, structured output, tool use, caching | [`01-llm-apps/`](01-llm-apps/) | 10 |
| 6 | Evals | — | An eval harness and a calibrated LLM judge | [`02-evals/`](02-evals/) | 8 |
| 7 | RAG and agents | — | Retrieval and a tool-using agent, both evaluated | [`03-rag-agents/`](03-rag-agents/) | 10 |
| 8 | Fine-tuning | Karpathy *Deep Dive into LLMs* (post-training parts); optional **#4 makemore Part 3** | LoRA with MLX vs. prompting | [`06-fine-tuning/`](06-fine-tuning/) | 10 |
| 9 | Serving at scale | — | vLLM, load testing, a batching scheduler, **cost per million tokens: self-host vs. API** | [`05-serving/`](05-serving/) | 10 + GPU |
| 10 | GPUs and training at scale *(optional unless you pick an infra problem)* | Karpathy *Let's reproduce GPT-2 (124M)* | Roofline, Triton kernels, profiling | [`07-gpu/`](07-gpu/) | 12 + GPU |
| 11 | Capstone: MVP | — | An MVP for the problem you validated in Track B, used by real people | [`08-capstone/`](08-capstone/) | 15+ |

**Total: about 110 hours of Track A plus ~3 hours a week of Track B.** Alongside a full-time job at ~10 hours a week (7 Track A + 3 Track B), that's **about 4–5 months**. Consistency matters more than speed. Folder numbers are just IDs, so follow the phase order. The two rented-GPU phases come last so you rent a GPU for one block of time.

**Need a break from theory?** Phase 5 (LLM APIs) doesn't depend on Phases 1–4, and it's close to normal software work. Do it anytime you want a quick win, then come back.

**Background viewing (no code, anytime):** Karpathy's *Deep Dive into LLMs like ChatGPT* (~3.5 h) covers the big picture of how ChatGPT-style models are built: pretraining, fine-tuning, RL, tool use and hallucinations. Watch it in chunks during Phases 1–3.

## Weekly rhythm (alongside a job)
| When | What | Track |
|---|---|---|
| 3 weekday evenings, ~1 h each | One video chunk or notebook section per evening | A |
| One weekend block, ~4 h | Build: the phase's exercises | A |
| ~3 h across the week | Friction log, one conversation, field-map research, writing | B |

## After every phase: business lens + write-up
Building gives you technical knowledge. Domain knowledge comes from understanding who has the problem, what they pay and who decides. So every phase ends with a **one-page write-up**: what you built, the numbers you measured, one surprise, the frictions you hit, and your answers to that phase's business-lens questions. **Publish it** (a blog, LinkedIn, dev.to). It builds credibility and a network, and the people with the problems you write about will find you.

| Phase | Business-lens questions |
|---|---|
| 1–3 Foundations | What does it cost to train models like the ones you use? Why can only a handful of companies train frontier models, and what does that leave for everyone else? |
| 4 Local inference | Who runs models on their own hardware instead of an API, and why (cost, privacy, offline, latency)? Which of your frictions would they share? |
| 5 LLM APIs | What does one AI feature cost per user per month? How do companies price AI features to their own customers? |
| 6 Evals | Who decides an AI feature is "good enough" to ship? What happens in a company when it gets worse after a model update? |
| 7 RAG and agents | Why do company RAG and agent projects stall between demo and production? Who owns the data, and what blocks access to it? |
| 8 Fine-tuning | When does fine-tuning pay for itself compared with prompting a bigger model? Who has the data to do it? |
| 9 Serving | At what scale does self-hosting beat an API (your 5.5 numbers)? Who's at that scale, and what do they struggle with? |
| 10 GPUs | Where does GPU money go, and where is it wasted (idle GPUs, poor utilization)? |
| 11 MVP | Who paid, or said they would, and why? |

## How to study a Karpathy video
1. **Small chunks.** Split each video into 20–30 minute pieces. One piece per session is fine.
2. **Two passes per chunk.** Watch it once without typing. Then rewind and code along.
3. **Predict before running.** Before he runs a cell, guess what it will print. A wrong guess shows you exactly what you didn't understand yet.
4. **Print shapes constantly.** `print(x.shape)` clears up most confusion.
5. **Stuck for more than 10 minutes?** Rewind 2 minutes and rewatch once. If you're still stuck, ask Claude (the panel in VS Code) with the timestamp and your code.
6. **Don't skip a phase's "Done when".** If you can't do the check, the next phase will be confusing. Going back is faster than pushing through.

Playlist: https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ. The 3Blue1Brown videos are the *Neural networks* series on YouTube (search "3Blue1Brown neural networks").

## Setup

```bash
uv sync                            # creates .venv (Python 3.12/3.13) with torch, transformers, mlx, jupyter
uv run python <script.py>          # or Cmd+Shift+B in VS Code to run the current file
export ANTHROPIC_API_KEY=...       # needed from Phase 5 on
```

Ollama is installed and `qwen3:8b` is already downloaded (used in Phase 4). For Phases 9 and 10, rent a GPU by the hour (RunPod, Lambda, Modal, vast.ai). An L4 or A10 (about $0.50–1/hr) covers most exercises. **Shut it down when you're done.**

## Core references (look things up as needed; don't read cover to cover)
- 3Blue1Brown, *Neural networks* series: visual intuition for everything in Phases 1–3
- Karpathy, *Neural Networks: Zero to Hero*: building it all in code
- Horace He, *Making Deep Learning Go Brrrr From First Principles*: compute vs. memory vs. overhead (Phases 4, 9, 10)
- Google DeepMind, *How to Scale Your Model*: parallelism and inference math (Phases 9, 10)
- Chip Huyen, *AI Engineering*, and Hamel Husain's blog on evals (Phases 5–7)
- Anthropic, *Building Effective Agents*, and the Claude API docs (Phases 5, 7)
