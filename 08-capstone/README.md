# 08 Capstone: MVP

Build an MVP for the problem you validated in Track B ([DISCOVERY.md](../DISCOVERY.md)), and get it in front of real users. This is the first version of the company, not a portfolio piece.

## Requirements
1. **A validated problem.** The top candidate from your opportunity scorecard, with at least 3 people from your conversations who said they'd try it.
2. **An eval suite** (Phase 6) that you used to make at least two decisions (prompt, model, retrieval, fine-tune or not).
3. **A serving choice you can defend:** API model, local or self-hosted, with measured p50/p95 latency and cost per 1k requests.
4. **Failure handling:** timeouts, retries, refusals, bad tool output and rate limits.
5. **A write-up (`REPORT.md`):** problem, design, eval results, what you tried that didn't work, cost and latency, and what you'd do next.
6. **Real users.** 3–5 people use it on their own work. Record what they did, what broke, what they asked for, and whether they'd pay or run a pilot.

## Warm-up ideas (only if you want practice before the MVP)
- Assistant that answers questions over your own codebase (RAG + agent with code-search tools)
- PR review bot with an eval set built from past PR comments
- Support-ticket triage: fine-tuned small model vs. API model, with a real cost comparison
- Self-hosted model behind an API with a load-tested SLO and autoscaling notes
