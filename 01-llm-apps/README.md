# 01 LLM apps

**Why it matters at work:** most AI feature work is calling a model API well. That means picking the model, streaming responses, getting reliable structured output, using tools, and keeping latency and cost under control. Teams care most about TTFT, cost per request, and failure handling.

## Concepts
- **Latency anatomy:** network + queueing + **prefill** (processing input, roughly proportional to input tokens) + **decode** (one token at a time). TTFT is mostly prefill. Total time ≈ TTFT + output_tokens / decode speed.
- **Thinking models:** reasoning tokens are generated (and billed) before the visible answer, so they add to time-to-first-*text*. `effort` controls how much the model thinks.
- **Cost:** input tokens are cheap, output tokens cost about 5x more, and cached input costs about 0.1x. Prompt caching is usually the biggest single cost lever.
- **Structured output:** get schema-valid JSON with structured outputs (`client.messages.parse` + Pydantic). Don't regex the model's text.
- **Tool use:** the model emits `tool_use` blocks, your code runs them and sends back `tool_result`s, and the loop repeats until `stop_reason == "end_turn"`.
- Reference: Claude API docs on streaming, structured outputs, tool use and prompt caching.

## Exercises

### 1.1 Benchmark latency and cost
Use `llm_bench.py` (provided). Run it across `claude-haiku-5-5`, `claude-sonnet-5-5` and `claude-opus-5-5`, and across effort levels, with a short prompt and a ~5k-token prompt.
**Done when:** you have a table of TTFT, output tok/s and $/request, and can explain each difference in terms of prefill, decode and thinking.

### 1.2 Structured extraction
Write `extract.py`: turn 20 messy, real-looking support emails (have a model generate them) into a Pydantic schema (category, urgency, product, summary).
**Done when:** you get 100% schema-valid output and have handled a field the model can't infer (e.g. `Optional` / `"unknown"`).

### 1.3 Tool use, by hand
Write the agentic loop yourself, with no tool runner. Give it two tools: `get_weather(city)` (fake) and `calculate(expr)`. Handle parallel tool calls (all results in one user message) and tool errors (`is_error: true`).
**Done when:** "What's the temperature difference between Paris and Tokyo in °F?" works, and you can explain every message in the transcript.

### 1.4 Prompt caching
Put a large, stable document (~20k tokens) in the system prompt with `cache_control`. Send 5 different questions about it.
**Done when:** you've shown `cache_read_input_tokens > 0` on calls 2–5, measured the TTFT and cost drop, and then broken caching on purpose by adding a timestamp to the system prompt.

### 1.5 Async concurrency and rate limits
Use `AsyncAnthropic` to run 50 requests with an `asyncio.Semaphore`. Sweep concurrency over 1, 5, 20 and 50.
**Done when:** you have a throughput-vs-concurrency plot, you've seen a 429 (or explained why you didn't), and you know what the SDK's built-in retries do.

## Check yourself
- A user complains the chat "takes 4 seconds to start responding." List five possible causes and how you'd measure each.
- When would you pick a smaller model over a lower effort setting on a bigger one? How would you decide?
- Why must all parallel `tool_result`s go back in one message?
- What silently breaks prompt caching?
