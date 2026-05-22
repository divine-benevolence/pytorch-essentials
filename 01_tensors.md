---
title: "Chapter 1 — Tensors"
---

[← Back to Table of Contents](./README.md)

# Chapter 1 — Tensors

> *"Everything in PyTorch is a tensor. Master tensors and you master the framework."*

## Topics to Cover

### Creation & Initialization
- `torch.tensor`, `torch.zeros`, `torch.ones`, `torch.randn`, `torch.arange`, `torch.linspace`
- `torch.empty` + in-place init vs direct creation
- From NumPy: shared memory semantics, `.numpy()`, `torch.from_numpy()`
- Factory functions: `torch.zeros_like`, `torch.rand_like`
- Sparse tensors: `torch.sparse_coo_tensor`

### Data Types (dtypes)
- Float: float16, bfloat16, float32, float64
- Integer: int8, int16, int32, int64, uint8
- Boolean, complex
- Casting: `.to()`, `.float()`, `.half()`, type promotion rules
- Default dtype: `torch.set_default_dtype()`

### Memory Layout & Strides
- Contiguous vs non-contiguous tensors
- `.stride()`, `.storage()`, `.storage_offset()`
- Row-major (C) vs column-major (Fortran) order
- Why `.contiguous()` matters and when it's called implicitly
- Stride tricks for sliding windows, im2col

### Views vs Copies
- Operations that return views: `reshape`, `narrow`, `expand`, `permute`, `transpose`, `slice`
- Operations that copy: `clone()`, `contiguous()` (when needed)
- The `.is_contiguous()` check
- In-place operations and autograd implications

### Indexing & Slicing
- Basic/advanced indexing
- Boolean masking
- `torch.where`, `torch.gather`, `torch.scatter`
- `torch.index_select`, `torch.masked_select`

### Broadcasting
- Broadcasting rules (NumPy-compatible)
- Common broadcasting patterns
- Pitfalls: unintended broadcasting, memory implications

### Shape Manipulation
- `view`, `reshape`, `permute`, `transpose`
- `squeeze`, `unsqueeze`, `flatten`
- `cat`, `stack`, `split`, `chunk`
- `einops`-style rearrangement with `torch.einsum`

### GPU Operations
- `.to(device)`, `.cuda()`, `.cpu()`
- `torch.cuda.is_available()`, device context
- Pinned memory: `pin_memory()`, non-blocking transfers
- Multi-GPU device placement
- `torch.cuda.synchronize()` — when and why

### Performance Pitfalls
- Python-level loops over tensors (use vectorization)
- Repeated small allocations
- Unnecessary `.item()` calls in hot loops
- CPU-GPU synchronization points

---

*Status: PLANNED — Content to be completed*

**Next: [Chapter 2 — Autograd →](./02_autograd.md)**
