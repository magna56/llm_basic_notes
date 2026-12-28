# 03 RAG and agents

**Why it matters at work:** "answer questions over our docs" and "let the model take actions" make up most AI feature requests. The hard part isn't wiring them up. It's knowing *why* they fail.

## Concepts
- **RAG pipeline:** chunk → embed → index → retrieve top-k → (rerank) → generate with citations. Most RAG bugs are retrieval bugs.
- **Retrieval options:** BM25 (keyword), dense embeddings and hybrid. BM25 is a strong baseline, so measure against it.
- **Long context vs. RAG:** with 1M-token context windows, sometimes you can skip RAG and just include the documents. Know the cost and latency tradeoff.
- **Agents:** a loop of model → tool calls → results. Start with the simplest workflow that works and use an agent only when the steps can't be fixed in advance.
- **Agent failure modes:** wrong tool, bad arguments, loops, giving up early, and context bloat from big tool results.
- Reference: Anthropic, "Building Effective Agents".

## Exercises

### 3.1 RAG from scratch
Pick a doc set you know (e.g. a library's docs, ~200 pages). Implement chunking, BM25 (`rank_bm25`) and generation with citations, without a framework.
**Done when:** it answers questions and cites the chunks it used.

### 3.2 Retrieval evals
Write 40 questions, each with the chunk(s) that contain the answer. Measure recall@k for BM25 vs. embeddings vs. hybrid, and for two chunk sizes.
**Done when:** you have a table and you know which retriever wins on your data, and why.

### 3.3 Agent loop with tools
Build an agent with 3–4 tools over something real, such as a SQLite database (`list_tables`, `describe_table`, `run_query`) for a "talk to your data" assistant. Add a max-turn limit and truncate big tool results.
**Done when:** it answers multi-step questions ("which month had the highest revenue growth?") and you've logged full transcripts.

### 3.4 Agent evals and failure analysis
Write 25 tasks with checkable answers. Run them 3 times each. Classify every failure by type.
**Done when:** you've fixed the top failure category (through tool descriptions, prompt or tool design) and shown that the pass rate moved.

## Check yourself
- Your RAG answers are wrong, but the right document is in the index. How do you debug it?
- When is an agent the wrong choice?
- How do you stop an agent's context from filling up with tool output?
