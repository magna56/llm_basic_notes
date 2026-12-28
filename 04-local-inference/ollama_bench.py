"""Measure prefill and decode speed of a local Ollama model. Stdlib only.

Usage:
    uv run python 04-local-inference/ollama_bench.py                  # default: qwen3:8b
    uv run python 04-local-inference/ollama_bench.py --model qwen3:8b --runs 3

Ollama's /api/generate returns timing fields (durations in nanoseconds):
    prompt_eval_count / prompt_eval_duration  -> prefill
    eval_count        / eval_duration         -> decode
"""

import argparse
import json
import statistics
import urllib.request

URL = "http://localhost:11434/api/generate"

SHORT = "Explain what a GPU is in one paragraph."
# ~2k tokens of input, so prefill shows up clearly.
LONG = ("The quick brown fox jumps over the lazy dog. " * 200) + "\n\nSummarize the text above, then explain what a GPU is in one paragraph."


def generate(model: str, prompt: str, num_predict: int) -> dict:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,  # qwen3 is a thinking model; turn thinking off so runs are comparable
        "options": {"num_predict": num_predict, "temperature": 0},
        "keep_alive": "10m",
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--num-predict", type=int, default=200)
    args = p.parse_args()

    print(f"warming up {args.model} (loads weights into memory)...")
    warm = generate(args.model, "hi", 1)
    print(f"  load time: {warm.get('load_duration', 0) / 1e9:.2f} s\n")

    for name, prompt in [("short prompt", SHORT), ("long prompt", LONG)]:
        prefill, decode, ttft, n_in, n_out = [], [], [], [], []
        for i in range(args.runs):
            # Unique prefix per run: Ollama reuses the KV cache for a repeated prompt prefix,
            # which would make prefill look ~50x faster than it really is.
            r = generate(args.model, f"[run {i} nonce {id(prefill)}]\n{prompt}", args.num_predict)
            pe_s = r["prompt_eval_duration"] / 1e9
            ev_s = r["eval_duration"] / 1e9
            prefill.append(r["prompt_eval_count"] / pe_s)
            decode.append(r["eval_count"] / ev_s)
            ttft.append(pe_s)
            n_in.append(r["prompt_eval_count"])
            n_out.append(r["eval_count"])
        med = statistics.median
        print(f"{name}: in={med(n_in):.0f} tok, out={med(n_out):.0f} tok")
        print(f"  prefill  {med(prefill):8.1f} tok/s   (TTFT ~ {med(ttft):.2f} s)")
        print(f"  decode   {med(decode):8.1f} tok/s")
        print()


if __name__ == "__main__":
    main()
