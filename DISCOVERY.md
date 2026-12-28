# Track B: Discover

Track A teaches you how the technology works. Track B finds the problem worth building a company around. About 3 hours a week, starting in week 1, alongside the phases.

**The core idea:** courses teach solved problems. Unsolved problems live in people's workflows, budgets and workarounds. You find them by mapping the field, noticing your own friction, and, above all, talking to the people who have the problem.

---

## 0. Your starting position (read this first)
- **Building alone doesn't create domain knowledge.** It gives you technical knowledge. Domain knowledge comes from contact with the people who have the problem: how they work, what they pay for, who decides. Every week of this track should include some of that contact.
- **"No domain" isn't quite true: software engineering is your domain.** You know from the inside how engineering teams work, what slows them down and how tools get adopted. That makes **engineering teams adding AI to their products** the customers you understand best, and they're exactly what Track A teaches. They're your default first hypothesis. Revisit it at the month-2 scorecard.
- **Your day job is a domain lab.** Learn how your company makes money, who its customers are and what it's trying to do with AI. Volunteer for AI work there: you get real users, real constraints and real budget discussions, on paid time. *Do your own company work on your own time and equipment, and check your employment contract's IP and side-project clauses before building anything commercial.*
- **No network yet? Build one by writing.** Publish the one-page write-up at the end of every phase (see the README). People who have the problems you write about will find you, and they become your conversations.

---

## 1. Field map (weeks 1–2, then keep updating)
Fill in the table with your own research. The example players are starting points as of mid-2026. **Check each one; this changes monthly.** The useful columns are the last three: where the money flows, where it's crowded, and where you have an angle.

| Layer | What it is | Example players (verify) | Who pays whom, and how | Crowded? | My notes / angles |
|---|---|---|---|---|---|
| Chips | GPUs and AI accelerators | NVIDIA, AMD, Google TPU, AWS Trainium, Groq, Cerebras | | | |
| GPU clouds | Renting compute | Hyperscalers, CoreWeave, Lambda, RunPod | | | |
| Inference platforms | Model-serving APIs | Model labs' APIs; Together, Fireworks, Baseten, Modal, Replicate | | | |
| Inference engines (open source) | The software that runs models | vLLM, SGLang, TensorRT-LLM, llama.cpp, MLX | | | |
| Models | Closed and open-weight | Closed labs; Llama, Qwen, Mistral, DeepSeek, Gemma | | | |
| Tooling / LLMOps | Evals, observability, gateways and routing, guardrails, vector DBs, fine-tuning platforms | (research this layer yourself) | | | |
| Applications | Horizontal (coding, support, search) and vertical (legal, health, finance, ...) | (research this layer yourself) | | | |

**Questions to answer for each layer:** What does a customer pay, per what unit? What are the margins likely to be? What would make a customer switch providers? What do customers complain about?

---

## 2. Friction log (add to it in every session)
Every time something in the course is painful, confusing, slow, expensive or misleading, write it down. Most entries will be noise. A few will point at real problems that other people have too.

| Date | What I was doing | What was painful | How I worked around it | Who else hits this? | Would anyone pay to make it go away? |
|---|---|---|---|---|---|
| 2026-12-26 | Benchmarking qwen3:8b on Ollama | A repeated prompt silently reused the KV cache, so prefill showed 17,838 tok/s instead of ~170. Benchmarks are easy to get wrong without noticing. | Added a unique prefix to every run | Anyone comparing models or hardware for self-hosting | ? |

---

## 3. Conversations (from week 2: 2 a week, ~30 by month 3)
This is the most important part of Track B.

**Who to talk to:**
- Engineers shipping AI features at work
- Teams running their own models (self-hosted or fine-tuned)
- People deciding AI budgets (engineering managers, CTOs, PMs)
- People in an industry you know well

**Where to find them, easiest first:**
1. **Coworkers at your day job.** Start here: engineers, PMs and managers dealing with AI right now.
2. **People who respond to your phase write-ups.**
3. Online communities (e.g. the GPU MODE Discord, vLLM and other open-source project communities). Answer questions there first; conversations follow.
4. Local AI meetups, and engineers who write about their AI work on engineering blogs (a short, specific message about their post works well).

**Rules** (from Rob Fitzpatrick's *The Mom Test*, a short book worth reading this month):
- Ask about **their** work and what they've actually done, not about your idea. Don't pitch.
- Ask about specific past events, not hypotheticals: "Tell me about the last time…" beats "Would you use…?"
- Pain shows up in money and time already spent. Workarounds, spreadsheets, hires and vendor bills are the evidence.

**Starter questions:**
1. What AI features or models are you running in production right now?
2. What was the hardest part of getting them there?
3. Tell me about the last time something went wrong with them. What did you do?
4. What does it cost you (money, people's time), and who worries about that cost?
5. What have you tried to fix it? What didn't work?
6. Who else should I talk to?

| Date | Who (role, company type) | Their biggest AI-related pain | Evidence it's real (time/money spent, workarounds) | Follow-up |
|---|---|---|---|---|
| | | | | |

---

## 4. Signals to read (30 min a week)
- **Job postings:** what companies are hiring for shows what's painful for them
- **Pricing pages** of inference providers: how price per million tokens is trending
- **Engineering blogs and postmortems** from companies running AI in production
- **GitHub issues** of open-source tools (vLLM, SGLang, agent frameworks): recurring complaints
- **Funding announcements:** where money is flowing is where competition is coming

---

## 5. Opportunity scorecard (month 2)
Score each candidate problem from 1 to 5:

| Problem | Pain intensity | Evidence of willingness to pay | My unfair advantage | Room in the market (5 = empty) | Survives better models? | MVP buildable in ~1 month? | Total |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

**Survives better models?** If the next model release would make your product unnecessary (because it only patches a current model weakness), score it low. Products that get better as models improve score high.

---

## 6. Milestones
- **End of month 1:** field map filled in; friction log has 15+ entries; 5+ conversations
- **End of month 2:** 15+ conversations; scorecard with 3–5 candidates; pick the top 1–2
- **End of month 3:** MVP (Phase 11) in front of 3–5 real users; at least one says they'd pay or run a pilot
