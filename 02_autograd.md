---
title: "Chapter 2 — Autograd"
---

[← Back to Table of Contents](./README.md)

# Chapter 2 — Autograd

> *"Autograd is PyTorch's automatic differentiation engine — the backbone of all neural network training."*

## Topics to Cover

### Computation Graph
- Dynamic graph construction (define-by-run)
- Leaf tensors vs intermediate tensors
- `requires_grad=True`, `.grad_fn`, `.grad`
- Graph visualization and debugging

### Backward Pass
- `loss.backward()` — what actually happens
- `torch.autograd.grad()` for explicit gradient computation
- Gradient accumulation: why `optimizer.zero_grad()` exists
- `retain_graph=True` — when needed, memory cost

### Gradient Control
- `torch.no_grad()` context manager
- `torch.inference_mode()` — faster than no_grad
- `.detach()` — stopping gradient flow
- `requires_grad_()` in-place toggle

### Custom Autograd Functions
- `torch.autograd.Function` — forward/backward/ctx
- Saving tensors for backward: `ctx.save_for_backward()`
- Double backward (higher-order gradients)
- `@once_differentiable` decorator

### Hooks
- Tensor hooks: `.register_hook()`
- Module hooks: `register_forward_hook`, `register_backward_hook`, `register_full_backward_hook`
- Gradient modification and clipping via hooks
- Use cases: gradient logging, feature extraction

### Gradient Checkpointing
- `torch.utils.checkpoint.checkpoint()`
- Trading compute for memory
- When to use: large models, long sequences
- Segment-level vs layer-level checkpointing

### Advanced Topics
- Jacobian-vector products (JVPs) and vector-Jacobian products (VJPs)
- `torch.func` (functorch): `vmap`, `grad`, `jacrev`, `jacfwd`
- Per-sample gradients
- Higher-order optimization (Hessians, Fisher information)

### Pitfalls
- Modifying leaf tensors in-place after graph construction
- Forgetting `zero_grad()` → gradient accumulation bugs
- `.item()` breaking computation graph
- Memory leaks from retaining graphs

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 1 — Tensors](./01_tensors.md) · **Next: [Chapter 3 — nn.Module →](./03_nn_module.md)**
