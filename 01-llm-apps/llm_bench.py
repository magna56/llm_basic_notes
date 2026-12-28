"""Benchmark latency and cost of a single Claude request.

Usage:
    uv run python 01-llm-apps/llm_bench.py "your prompt"
    uv run python 01-llm-apps/llm_bench.py --model claude-haiku-5-5 --effort low --runs 3 "prompt"
    uv run python 01-llm-apps/llm_bench.py --prompt-file big.txt "Summarize the document above."

Measures:
    ttfb        time until the first stream event (network + queueing)
    ttft_any    time until the first content block starts (thinking or text)
    ttft_text   time until the first visible text token (what a user perceives)
    total       end-to-end time
    out_tok/s   output tokens / generation time (thinking tokens count as output)
"""

import argparse
import statistics
import time

import anthropic

# USD per 1M tokens (input, output). Cache reads are ~0.1x input, cache writes ~1.25x.
PRICING = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def run_once(client: anthropic.Anthropic, model: str, effort: str, prompt: str, show: bool) -> dict:
    t0 = time.perf_counter()
    ttfb = ttft_any = ttft_text = None

    # Server-side fallbacks re-run the request on another model if the safety classifier declines it.
    # final.model tells us which model actually served the request.
    with client.beta.messages.stream(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": effort},
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for event in stream:
            now = time.perf_counter() - t0
            if ttfb is None:
                ttfb = now
            if event.type == "content_block_start" and ttft_any is None:
                ttft_any = now
            elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                if ttft_text is None:
                    ttft_text = now
                if show:
                    print(event.delta.text, end="", flush=True)
        final = stream.get_final_message()
    total = time.perf_counter() - t0
    if show:
        print("\n")

    u = final.usage
    in_price, out_price = PRICING.get(final.model, PRICING.get(model, (0.0, 0.0)))
    cache_read = u.cache_read_input_tokens or 0
    cache_write = u.cache_creation_input_tokens or 0
    cost = (
        u.input_tokens * in_price
        + cache_read * in_price * 0.1
        + cache_write * in_price * 1.25
        + u.output_tokens * out_price
    ) / 1e6
    gen_time = total - (ttft_any or total)
    return {
        "served_by": final.model,
        "stop_reason": final.stop_reason,
        "ttfb": ttfb,
        "ttft_any": ttft_any,
        "ttft_text": ttft_text,
        "total": total,
        "in_tok": u.input_tokens + cache_read + cache_write,
        "out_tok": u.output_tokens,
        "out_tok_s": u.output_tokens / gen_time if gen_time > 0 else float("nan"),
        "cost_usd": cost,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICING))
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--prompt-file", help="file whose contents are prepended to the prompt (for long-input tests)")
    p.add_argument("--quiet", action="store_true", help="don't print the response text")
    args = p.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file) as f:
            prompt = f.read() + "\n\n" + prompt

    client = anthropic.Anthropic()
    results = []
    for i in range(args.runs):
        try:
            r = run_once(client, args.model, args.effort, prompt, show=(i == 0 and not args.quiet))
        except anthropic.RateLimitError as e:
            print(f"run {i + 1}: rate limited ({e.status_code}); SDK retries were exhausted")
            continue
        except anthropic.APIStatusError as e:
            print(f"run {i + 1}: API error {e.status_code}: {e.message}")
            continue
        except anthropic.APIConnectionError as e:
            print(f"run {i + 1}: connection error: {e}")
            continue
        if r["stop_reason"] == "refusal":
            print(f"run {i + 1}: refused (fallback chain also declined)")
        results.append(r)

    if not results:
        return

    def med(key: str) -> float:
        vals = [r[key] for r in results if r[key] is not None]
        return statistics.median(vals) if vals else float("nan")

    print(f"model={args.model} effort={args.effort} runs={len(results)} served_by={results[-1]['served_by']}")
    print(f"  ttfb       {med('ttfb'):7.2f} s")
    print(f"  ttft_any   {med('ttft_any'):7.2f} s")
    print(f"  ttft_text  {med('ttft_text'):7.2f} s")
    print(f"  total      {med('total'):7.2f} s")
    print(f"  in_tok     {med('in_tok'):7.0f}")
    print(f"  out_tok    {med('out_tok'):7.0f}   (includes thinking)")
    print(f"  out_tok/s  {med('out_tok_s'):7.1f}")
    print(f"  cost       ${med('cost_usd'):.5f} per request")


if __name__ == "__main__":
    main()
