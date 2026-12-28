# 02 Evals

**Why it matters at work:** "did my prompt or model change make things better?" is the question asked most often on AI teams, and "it looked good on 3 examples" doesn't answer it. Engineers who can build trustworthy evals quickly are in demand at labs and product companies alike.

## Concepts
- **Product evals vs. benchmarks:** MMLU-style benchmarks tell you about the model. Product evals tell you about *your feature*. You mostly need the second kind.
- **Grading methods, cheapest first:** exact match / code checks → schema and rule checks → LLM-as-judge with a rubric → human review.
- **LLM-as-judge pitfalls:** position bias, verbosity bias and self-preference. Always measure judge agreement against your own labels before trusting it.
- **Statistics:** with 50 examples, a 4-point difference is often noise. Report confidence intervals, or at least run repeats.
- **Error analysis comes before metrics:** read 50 outputs, group the failures, then write evals for the groups that matter.
- References: Hamel Husain, "Your AI Product Needs Evals" and "Creating a LLM-as-a-Judge That Drives Business Results".

## Exercises
Use the extractor from Phase 5, exercise 1.2 (or any feature you built) as the system under test.

### 2.1 Golden dataset
Build 50–100 labeled examples in `data/golden.jsonl`. Include easy cases, edge cases and adversarial ones.
**Done when:** at least 20% of the examples are cases you expect to be hard, and each has an expected output.

### 2.2 Code-graded harness
Write `run_eval.py`: run the system on the dataset (concurrently), grade with code, and write per-example results plus a summary (accuracy per field, cost, p50/p95 latency) to `results/<timestamp>.json`.
**Done when:** one command evaluates a prompt or model variant, and two runs can be diffed.

### 2.3 LLM-as-judge
Add a judge for a field that code can't grade (e.g. summary quality). Hand-label 30 outputs yourself and measure judge-vs-you agreement.
**Done when:** you've iterated the judge prompt until agreement is above 85%, and you can name the cases where it still disagrees.

### 2.4 Regression gate
Compare two prompt versions using the harness. Bootstrap a 95% CI on the accuracy difference.
**Done when:** you can say "B is better than A" (or "we can't tell") and back it up with numbers.

## Check yourself
- Your judge says the new prompt is 8% better, but users complain more. What happened?
- How do you build an eval set when you have no production data yet?
- What's the cost of running your eval suite, and how would you cut it 10x?
