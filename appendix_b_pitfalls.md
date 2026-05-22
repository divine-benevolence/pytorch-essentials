---
title: "Appendix B — Common Pitfalls"
---

[← Back to Table of Contents](./README.md)

# Appendix B — Common Pitfalls

> *"Every PyTorch practitioner hits these. Here they are, collected, so you don't have to learn the hard way."*

## Topics to Cover

### Tensor Pitfalls
1. In-place operations breaking autograd
2. Views sharing storage unexpectedly
3. `.item()` in training loops (GPU sync)
4. Forgetting `.contiguous()` before `.view()`
5. Default dtype surprises (Python float → float32)

### Training Pitfalls
6. Forgetting `model.eval()` during validation
7. Forgetting `optimizer.zero_grad()`
8. BatchNorm with batch_size=1
9. Gradient accumulation with wrong loss scaling
10. Learning rate too high with mixed precision

### Memory Pitfalls
11. Storing loss tensor instead of `.item()` → graph retention
12. Growing list of tensors (Python reference keeps GPU memory)
13. DataLoader with `num_workers > 0` on macOS (fork issues)
14. `pin_memory` on machines without CUDA
15. Not using `non_blocking=True` with pinned memory

### Distributed Pitfalls
16. All processes must call collective ops (deadlock if not)
17. Different batch sizes across ranks → gradient mismatch
18. Forgetting `DistributedSampler` → duplicate data
19. Logging from all ranks instead of rank 0 only
20. Saving checkpoint from all ranks instead of rank 0

### Model Pitfalls
21. Using Python lists instead of `nn.ModuleList`
22. Weight sharing gone wrong with `.to(device)`
23. Dropout active during inference
24. Wrong dimension in `CrossEntropyLoss`
25. Transposing Q/K wrong in attention

### Performance Pitfalls
26. CPU-GPU sync from print/log in hot loop
27. Small batch sizes underutilizing Tensor Cores
28. `torch.compile` recompilation from shape changes
29. `cudnn.benchmark = True` with variable input sizes
30. Not using Flash Attention when available

---

*Status: PLANNED — Content to be completed*

[← Previous: Appendix A — Internals](./appendix_a_internals.md)
