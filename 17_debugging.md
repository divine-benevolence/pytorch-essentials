---
title: "Chapter 17 — Debugging & Reproducibility"
---

[← Back to Table of Contents](./README.md)

# Chapter 17 — Debugging & Reproducibility

> *"If you can't reproduce it, you can't debug it. If you can't debug it, you can't ship it."*

## Topics to Cover

### Reproducibility
- `torch.manual_seed()`, `torch.cuda.manual_seed_all()`
- `torch.use_deterministic_algorithms(True)`
- `torch.backends.cudnn.deterministic = True`
- `torch.backends.cudnn.benchmark = False`
- CUBLAS workspace configuration
- DataLoader worker seeds

### Anomaly Detection
- `torch.autograd.set_detect_anomaly(True)`
- Finding the op that produced NaN/Inf
- Performance cost: use only for debugging

### Gradient Checking
- `torch.autograd.gradcheck()` — numerical vs analytical
- `torch.autograd.gradgradcheck()` — second-order
- Testing custom autograd functions

### Common NaN Sources
- Learning rate too high
- Log of zero or negative
- Division by zero in normalization
- Overflow in FP16 without scaling
- Uninitialized tensors

### Debugging Tools
- `torch.isnan()`, `torch.isinf()` — tensor checks
- `register_hook` for gradient inspection
- `torch.autograd.profiler.emit_nvtx()` — NVIDIA ranges
- `breakpoint()` in forward pass
- `TORCH_DISTRIBUTED_DEBUG=DETAIL`

### Testing Patterns
- Unit testing with `torch.testing.assert_close()`
- Testing across devices (CPU/CUDA)
- Testing backward pass correctness
- Regression tests for model outputs

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 16 — Multi-GPU](./16_multi_gpu.md) · **Next: [Chapter 18 — Deployment →](./18_deployment.md)**
