---
title: "Chapter 5 — Training Loop Anatomy"
---

[← Back to Table of Contents](./README.md)

# Chapter 5 — Training Loop Anatomy

> *"The training loop is where theory meets engineering."*

## Topics to Cover

### The Canonical Loop
- Forward → Loss → Backward → Step → Zero Grad
- Why this exact order matters
- Common variations and their purposes

### Gradient Accumulation
- Simulating large batch sizes on limited GPU memory
- Correct scaling of loss
- Interaction with batch normalization

### Gradient Clipping
- `torch.nn.utils.clip_grad_norm_` — global norm clipping
- `torch.nn.utils.clip_grad_value_` — value clipping
- When and why to clip (exploding gradients)
- Monitoring gradient norms

### Validation & Evaluation
- `torch.no_grad()` / `torch.inference_mode()` in eval
- Metric computation: accuracy, F1, perplexity
- Validation frequency tradeoffs

### Checkpointing
- `torch.save` / `torch.load` — model + optimizer + epoch
- Resuming training correctly
- Checkpoint sharding for large models
- `safetensors` format

### Early Stopping & Best Model
- Patience-based stopping
- Model selection criteria
- Saving best model vs last model

### Logging & Monitoring
- TensorBoard integration
- Weights & Biases (wandb)
- Key metrics to track: loss, lr, grad norm, throughput

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 4 — Data Loading](./04_data_loading.md) · **Next: [Chapter 6 — Optimizers & Schedulers →](./06_optimizers_schedulers.md)**
