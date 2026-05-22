---
title: "Chapter 15 — TorchScript & torch.compile"
---

[← Back to Table of Contents](./README.md)

# Chapter 15 — TorchScript & torch.compile

> *"From eager Python to optimized machine code — without rewriting your model."*

## Topics to Cover

### TorchScript (Legacy but Relevant)
- `torch.jit.trace` — records ops from example input
- `torch.jit.script` — parses Python AST
- Limitations: dynamic control flow, Python features
- Saving/loading: `model.save()`, `torch.jit.load()`
- Use case: deployment without Python runtime

### torch.compile (PyTorch 2.0+)
- `torch.compile(model)` — one-line speedup
- Backends: `inductor` (default), `cudagraphs`, `aot_eager`
- Modes: `default`, `reduce-overhead`, `max-autotune`
- Speedups: 1.3-2× typical on modern GPUs

### How torch.compile Works
- TorchDynamo: Python bytecode analysis
- FX Graph capture
- AOTAutograd: ahead-of-time gradient graph
- Inductor: generates Triton kernels

### Graph Breaks
- What causes graph breaks: data-dependent control flow, unsupported ops
- `torch._dynamo.explain()` — diagnosing breaks
- Minimizing breaks: restructuring code
- `fullgraph=True` — strict mode

### Dynamic Shapes
- `dynamic=True` — avoid recompilation on shape change
- `torch._dynamo.mark_dynamic()`
- Guards and recompilation behavior
- Padding vs dynamic shapes tradeoff

### torch.export
- `torch.export.export()` — full graph capture for deployment
- ExportedProgram: IR for deployment
- Relationship to ONNX export
- Custom ops in export

### Practical Patterns
- Compiling only the hot path
- Warmup time: first call is slow (compilation)
- Combining with AMP
- CUDA Graphs via compile

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 14 — Custom CUDA Extensions](./14_cuda_extensions.md) · **Next: [Chapter 16 — Multi-GPU Training →](./16_multi_gpu.md)**
