---
title: "PyTorch Essentials — From Tensors to Multi-GPU"
permalink: /
---

# ⚡ PyTorch Essentials — From Tensors to Multi-GPU

> **Code-first, PhD-level depth**: The complete PyTorch reference for building, training, and scaling neural networks. Minimal prose, maximum signal.

## Who This Is For

You know Python. You know basic ML. You want to master PyTorch — not the "hello world" tutorials, but the real engineering: memory layouts, autograd internals, custom kernels, and multi-node distributed training. This guide takes you from tensor fundamentals to frontier-scale training with code you can copy, adapt, and ship.

## 📋 Table of Contents

| # | Chapter | What You'll Learn |
|---|---------|-------------------|
| **Foundations** | | |
| 1 | [Tensors](./01_tensors.md) | Creation, dtypes, views vs copies, memory layout, stride tricks, broadcasting, GPU transfer |
| 2 | [Autograd](./02_autograd.md) | Computation graph, .backward(), gradient accumulation, hooks, custom autograd functions, checkpointing |
| 3 | [nn.Module & Building Blocks](./03_nn_module.md) | Module anatomy, parameter registration, hooks, state_dict, common layers, custom modules |
| 4 | [Data Loading & Preprocessing](./04_data_loading.md) | Dataset, DataLoader, samplers, transforms, prefetching, memory-mapped data, streaming |
| 5 | [Training Loop Anatomy](./05_training_loop.md) | The canonical loop, gradient clipping, accumulation, validation, early stopping, checkpointing |
| 6 | [Optimizers & Schedulers](./06_optimizers_schedulers.md) | SGD, Adam, AdamW, LAMB, learning rate schedules, warmup, cosine decay, parameter groups |
| 7 | [Loss Functions](./07_loss_functions.md) | Cross-entropy, focal loss, contrastive losses, label smoothing, custom losses, numerical stability |
| **Architecture Patterns** | | |
| 8 | [CNNs in PyTorch](./08_cnns.md) | Conv2d internals, receptive fields, residual blocks, modern architectures, feature extraction |
| 9 | [RNNs, LSTMs & Sequence Models](./09_rnns_lstms.md) | Packed sequences, bidirectional, attention in RNNs, when to use vs transformers |
| 10 | [Transformers from Scratch](./10_transformers.md) | Self-attention, multi-head, positional encoding, encoder/decoder, nn.Transformer vs custom |
| 11 | [Transfer Learning & Pretrained Models](./11_transfer_learning.md) | Feature extraction, fine-tuning strategies, freezing layers, domain adaptation |
| **Performance & Optimization** | | |
| 12 | [Mixed Precision & AMP](./12_mixed_precision.md) | torch.amp, GradScaler, BF16 vs FP16, loss scaling, where precision matters |
| 13 | [Memory Management & Profiling](./13_memory_profiling.md) | torch.cuda.memory, profiler, bottleneck analysis, activation checkpointing, memory-efficient attention |
| 14 | [Custom CUDA Extensions](./14_cuda_extensions.md) | C++/CUDA extensions, torch.utils.cpp_extension, Triton kernels, fused operations |
| 15 | [TorchScript & torch.compile](./15_torch_compile.md) | JIT tracing/scripting, torch.compile modes, graph breaks, dynamic shapes, AOTAutograd |
| **Scaling** | | |
| 16 | [Multi-GPU Training & Inference](./16_multi_gpu.md) | DDP, FSDP, tensor/pipeline parallelism, DeepSpeed, multi-node, inference parallelism |
| **Engineering** | | |
| 17 | [Debugging & Reproducibility](./17_debugging.md) | Deterministic mode, anomaly detection, gradient checking, common NaN sources, seed management |
| 18 | [Production Deployment](./18_deployment.md) | TorchServe, ONNX export, torch.export, quantization for deployment, mobile/edge |
| **Appendices** | | |
| A | [PyTorch Internals](./appendix_a_internals.md) | Dispatcher, TensorImpl, ATen, C10, how operators are registered |
| B | [Common Pitfalls](./appendix_b_pitfalls.md) | The 30 most common PyTorch bugs and how to avoid them |

## 🗺️ Learning Path

```
Foundations (Ch 1-7)  →  Architecture (Ch 8-11)  →  Performance (Ch 12-15)  →  Scale (Ch 16)  →  Production (Ch 17-18)
```

## ⚡ Quick Start Paths

### Path A: "I'm new to PyTorch" (Ch 1–5)
Tensors → Autograd → Modules → Data → Training Loop

### Path B: "I need to train faster" (Ch 12–16)
Mixed Precision → Memory → CUDA → Compile → Multi-GPU

### Path C: "I'm deploying a model" (Ch 15, 17–18)
torch.compile → Debugging → Deployment

## 📚 Prerequisites

- **Python** — comfortable with classes, decorators, context managers
- **NumPy** — array operations, broadcasting
- **Linear Algebra** — matrix multiplication, eigenvalues, SVD
- **ML Fundamentals** — backpropagation, gradient descent, loss functions
- **GPU Basics** — what a CUDA core is, host vs device memory

---

*Last updated: May 2026*
