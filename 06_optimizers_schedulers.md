---
title: "Chapter 6 — Optimizers & Schedulers"
---

[← Back to Table of Contents](./README.md)

# Chapter 6 — Optimizers & Schedulers

> *"The optimizer is the steering wheel. The scheduler is the throttle."*

## Topics to Cover

### Optimizer Fundamentals
- `torch.optim.Optimizer` base class
- `step()`, `zero_grad()`, `state_dict()`, `load_state_dict()`
- Parameter groups: different LR for different layers

### Core Optimizers
- SGD: momentum, Nesterov, weight decay
- Adam: first/second moment estimation, bias correction
- AdamW: decoupled weight decay (the correct version)
- LAMB / LARS: layer-wise adaptive rates for large batch
- Adafactor: memory-efficient adaptive
- Muon, SOAP: frontier optimizers

### Learning Rate Schedulers
- `StepLR`, `MultiStepLR`, `ExponentialLR`
- `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`
- `OneCycleLR` — super-convergence
- `LinearLR` + `SequentialLR` — warmup then decay
- Custom schedulers with `LambdaLR`

### Warmup Strategies
- Linear warmup
- Why warmup helps: gradient variance at initialization
- Interaction with large batch sizes

### Weight Decay vs L2 Regularization
- Why they differ with Adam
- Which parameters to decay (not biases, not norms)
- Correct implementation in parameter groups

### Advanced
- Gradient centralization
- Lookahead optimizer
- SAM (Sharpness-Aware Minimization)
- 8-bit optimizers (bitsandbytes)

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 5 — Training Loop](./05_training_loop.md) · **Next: [Chapter 7 — Loss Functions →](./07_loss_functions.md)**
