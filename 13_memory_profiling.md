---
title: "Chapter 13 — Memory Management & Profiling"
---

[← Back to Table of Contents](./README.md)

# Chapter 13 — Memory Management & Profiling

> *"Out of memory is the most common PyTorch error. Understanding memory is non-negotiable."*

## Topics to Cover

### GPU Memory Anatomy
- Model parameters
- Optimizer states (2× for Adam)
- Gradients
- Activations (the biggest consumer during training)
- CUDA context overhead (~500MB-1GB)

### Memory Tracking
- `torch.cuda.memory_allocated()` vs `torch.cuda.memory_reserved()`
- `torch.cuda.memory_summary()` — detailed breakdown
- `torch.cuda.max_memory_allocated()` — peak tracking
- Memory snapshots with `torch.cuda.memory._record_memory_history()`

### Activation Checkpointing
- `torch.utils.checkpoint.checkpoint()` — recompute instead of store
- Memory savings: √N layers worth of activations
- Compute cost: ~33% more forward compute
- Selective checkpointing: which layers to checkpoint

### Memory-Efficient Attention
- Flash Attention: O(N) memory instead of O(N²)
- `F.scaled_dot_product_attention` backend selection
- Memory-efficient attention implementations

### Profiling Tools
- `torch.profiler` — CPU, GPU, memory
- Chrome trace viewer
- NVIDIA Nsight Systems
- `torch.cuda.Event` for timing
- Identifying bottlenecks: compute-bound vs memory-bound

### Reducing Memory Usage
- Gradient accumulation (smaller micro-batch)
- Mixed precision (Ch 12)
- Model sharding (Ch 16 — FSDP)
- Offloading to CPU/NVMe
- In-place operations (careful with autograd)
- `del` tensors + `torch.cuda.empty_cache()`

### Pitfalls
- CUDA memory fragmentation
- `empty_cache()` doesn't free memory to other processes
- Memory leaks from stored references to tensors
- Profiler overhead affecting measurements

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 12 — Mixed Precision](./12_mixed_precision.md) · **Next: [Chapter 14 — Custom CUDA Extensions →](./14_cuda_extensions.md)**
