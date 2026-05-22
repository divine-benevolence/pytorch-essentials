---
title: "Chapter 18 — Production Deployment"
---

[← Back to Table of Contents](./README.md)

# Chapter 18 — Production Deployment

> *"Training is research. Deployment is engineering. Both must be excellent."*

## Topics to Cover

### Export Formats
- TorchScript: `torch.jit.trace` / `torch.jit.script`
- ONNX: `torch.onnx.export()` — interop with TensorRT, ONNX Runtime
- `torch.export` — the new standard
- SafeTensors — safe weight serialization

### TorchServe
- Model packaging: `.mar` files
- Handler pattern: preprocess → inference → postprocess
- Batched inference
- Multi-model serving
- Metrics and monitoring

### ONNX Runtime
- Export gotchas: dynamic axes, operator support
- Optimization passes
- Execution providers: CUDA, TensorRT, DirectML

### TensorRT
- `torch-tensorrt` integration
- Precision calibration for INT8
- Dynamic shapes vs static shapes
- Layer fusion and kernel autotuning

### Quantization for Deployment
- Post-training quantization (PTQ)
- Quantization-aware training (QAT)
- `torch.quantization` module
- INT8 inference: CPU and GPU

### Edge/Mobile Deployment
- ExecuTorch: PyTorch for mobile/edge
- Model optimization: pruning, quantization, distillation
- Latency vs accuracy tradeoffs
- ONNX for cross-platform

### Serving Infrastructure
- vLLM for LLM serving
- Triton Inference Server
- Batching strategies: static, dynamic, continuous
- Auto-scaling and load balancing

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 17 — Debugging](./17_debugging.md) · **Next: [Appendix A — PyTorch Internals →](./appendix_a_internals.md)**
