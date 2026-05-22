---
title: "Chapter 12 — Mixed Precision & AMP"
---

[← Back to Table of Contents](./README.md)

# Chapter 12 — Mixed Precision & AMP

> *"Half the bits, double the throughput — if you handle the numerics correctly."*

## Topics to Cover

### Why Mixed Precision
- FP32 vs FP16 vs BF16: range, precision, memory
- Tensor Core utilization (requires specific dtypes)
- Memory savings: 2× model, 2× batch size
- Throughput gains: 2-3× on modern GPUs

### torch.amp (Automatic Mixed Precision)
- `torch.amp.autocast` context manager
- `torch.amp.GradScaler` — loss scaling for FP16
- Which ops run in FP16, which stay in FP32
- Device-specific autocast: `device_type='cuda'`

### BF16 vs FP16
- BF16: same range as FP32, less precision
- BF16 doesn't need GradScaler (no underflow risk)
- Hardware support: A100+, H100, TPUs
- When to use which

### Loss Scaling (FP16 only)
- Why: small gradients underflow to zero in FP16
- Dynamic loss scaling: scale up until overflow, then back off
- `GradScaler` internals: `scale`, `update`, `unscale_`
- Interaction with gradient clipping

### Where Precision Matters
- Operations that must stay FP32: softmax, layer norm, loss computation
- Accumulation in FP32 for reductions
- Embedding layers: usually FP32 or BF16
- Optimizer states: always FP32

### Practical Patterns
- AMP + gradient accumulation
- AMP + DDP/FSDP
- Debugging precision issues: comparing FP32 vs mixed outputs
- Custom autocast for new operations

### Pitfalls
- NaN from overflow in FP16 without scaling
- Convergence differences between FP32 and mixed precision
- `GradScaler` + gradient clipping order
- Forgetting to disable autocast during evaluation metrics

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 11 — Transfer Learning](./11_transfer_learning.md) · **Next: [Chapter 13 — Memory Management →](./13_memory_profiling.md)**
