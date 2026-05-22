---
title: "Chapter 7 — Loss Functions"
---

[← Back to Table of Contents](./README.md)

# Chapter 7 — Loss Functions

> *"The loss function is the only thing the model optimizes. Choose wisely."*

## Topics to Cover

### Classification Losses
- `nn.CrossEntropyLoss` — combines LogSoftmax + NLLLoss
- `nn.BCEWithLogitsLoss` — binary cross-entropy (numerically stable)
- Focal Loss — handling class imbalance
- Label smoothing — regularization via soft targets

### Regression Losses
- `nn.MSELoss`, `nn.L1Loss`, `nn.SmoothL1Loss` (Huber)
- When to use which: outlier sensitivity

### Sequence/Language Losses
- Cross-entropy with ignore_index (padding)
- CTC Loss — `nn.CTCLoss`
- Perplexity computation

### Contrastive & Metric Learning
- Triplet loss: `nn.TripletMarginLoss`
- InfoNCE / NT-Xent (CLIP, SimCLR)
- Cosine embedding loss

### Distillation Losses
- KL divergence: `nn.KLDivLoss`
- Temperature scaling for soft targets
- Feature-level distillation losses

### Custom Loss Functions
- Writing differentiable custom losses
- Numerical stability: log-sum-exp trick
- Weighted losses for multi-task learning
- Auxiliary losses (e.g., load balancing in MoE)

### Pitfalls
- `CrossEntropyLoss` expects raw logits (not softmax)
- `KLDivLoss` expects log-probabilities as input
- Reduction modes: `'mean'` vs `'sum'` vs `'none'`
- NaN from log(0): adding epsilon

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 6 — Optimizers & Schedulers](./06_optimizers_schedulers.md) · **Next: [Chapter 8 — CNNs →](./08_cnns.md)**
