# 06 Fine-tuning

**Why it matters at work:** fine-tuning is often proposed and often not needed. You need to know how to do it, and also how to prove when prompting or a bigger model would do better. A small fine-tuned model can be much cheaper and faster for a narrow task.

Runs on your Mac with MLX (`mlx-lm` supports LoRA on Apple Silicon).

**Watch first:** the post-training parts of Karpathy's *Deep Dive into LLMs like ChatGPT* (supervised fine-tuning and RL), if you haven't seen them. Optional: playlist **#4 makemore Part 3** on initialization and training dynamics, which helps when reading loss curves.

## Concepts
- **Training basics:** loss, learning rate, overfitting, train/val split. Karpathy's "Let's build GPT" covers what training actually does.
- **Pretraining vs. SFT vs. preference tuning (RLHF/DPO):** you'll mostly do SFT.
- **LoRA:** train small low-rank adapter matrices instead of all weights. Far less memory and quick to train.
- **Data matters more than hyperparameters:** 500 clean examples beat 5,000 noisy ones.
- **Distillation:** use a strong API model to generate training data for a small model. This is common in practice.
- Reference: `mlx-lm` LoRA docs. Stanford CS336 if you want to go deep on training.

## Exercises

### 6.1 Baseline
Pick a narrow task, for example your extraction task from Phase 5 (exercise 1.2) or classifying support tickets. Measure a small local model (prompted) and an API model with your Phase 6 eval harness.

### 6.2 Training set
Generate around 1,000 examples with a strong model (distillation), filter them with code checks, and hold out a test set that the generator never saw.
**Done when:** you have train/valid/test JSONL files and have spot-checked 30 examples by hand.

### 6.3 LoRA with MLX
Fine-tune a 0.5B–3B model with `mlx_lm.lora`. Watch the train and val loss.
**Done when:** you've seen overfitting happen (train too long on purpose) and picked a checkpoint based on val loss.

### 6.4 The real question
Eval the fine-tuned model vs. the prompted small model vs. the API model, on accuracy, latency and cost per 1k requests.
**Done when:** you can write a one-paragraph recommendation that a manager would accept.

## Check yourself
- Your fine-tune scores 98% on val but 70% in production. List the likely causes.
- When would you fine-tune instead of improving the prompt or retrieval?
- What does LoRA rank control?
