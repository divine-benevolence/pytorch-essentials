---
title: "Chapter 11 — Transfer Learning & Pretrained Models"
---

[← Back to Table of Contents](./README.md)

# Chapter 11 — Transfer Learning & Pretrained Models

> *"Don't train from scratch when someone has already spent millions on pretraining."*

## Topics to Cover

### Feature Extraction
- Freezing backbone, training head only
- Which layers to freeze: empirical guidelines
- `param.requires_grad = False`

### Fine-Tuning Strategies
- Full fine-tuning: unfreeze everything
- Gradual unfreezing: unfreeze from top layers down
- Discriminative learning rates: lower LR for pretrained layers
- LoRA and adapter-based fine-tuning

### Loading Pretrained Models
- `torchvision.models`: weights API
- HuggingFace `from_pretrained`
- Handling architecture mismatches: `strict=False`
- Converting between frameworks

### Domain Adaptation
- When source and target domains differ significantly
- Strategies: continued pretraining, data mixing
- Few-shot and zero-shot transfer

### Practical Patterns
- `model.backbone` + `model.head` pattern
- Feature extraction with hooks for arbitrary layers
- Multi-task heads sharing a backbone
- Knowledge distillation from large to small

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 10 — Transformers](./10_transformers.md) · **Next: [Chapter 12 — Mixed Precision →](./12_mixed_precision.md)**
