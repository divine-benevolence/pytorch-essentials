---
title: "Chapter 14 — Custom CUDA Extensions"
---

[← Back to Table of Contents](./README.md)

# Chapter 14 — Custom CUDA Extensions

> *"When PyTorch's built-in ops aren't fast enough, write your own kernel."*

## Topics to Cover

### When to Write Custom Kernels
- Fused operations: reduce memory round-trips
- Ops not available in PyTorch
- Memory-bound → compute-bound conversion
- Custom attention patterns

### C++ Extensions
- `torch.utils.cpp_extension`
- `CppExtension` — CPU-only
- `CUDAExtension` — GPU kernels
- JIT compilation with `load()` vs ahead-of-time with `setup.py`

### CUDA Kernel Basics
- Thread hierarchy: grid → block → thread
- Memory hierarchy: global → shared → registers
- `__global__` functions
- Binding to PyTorch: `torch::Tensor` in C++

### Triton Kernels
- Python-first GPU programming
- `@triton.jit` decorator
- Block-level programming model
- Autotuning with `@triton.autotune`
- Easier than raw CUDA for many patterns

### Common Patterns
- Fused LayerNorm + activation
- Fused attention (Flash Attention design)
- Custom loss functions avoiding materialization
- Element-wise fused ops

### Integration with Autograd
- Custom forward/backward in C++/CUDA
- `torch::autograd::Function` in C++
- Gradient checking for custom ops

### Pitfalls
- Thread divergence killing performance
- Bank conflicts in shared memory
- Incorrect synchronization → race conditions
- Forgetting to handle non-contiguous tensors

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 13 — Memory Management](./13_memory_profiling.md) · **Next: [Chapter 15 — torch.compile →](./15_torch_compile.md)**
