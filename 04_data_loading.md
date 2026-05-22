---
title: "Chapter 4 — Data Loading & Preprocessing"
---

[← Back to Table of Contents](./README.md)

# Chapter 4 — Data Loading & Preprocessing

> *"The fastest GPU is useless if it's starved for data."*

## Topics to Cover

### Dataset Classes
- `torch.utils.data.Dataset` — map-style
- `torch.utils.data.IterableDataset` — streaming
- `__getitem__` and `__len__` contract
- In-memory vs on-disk vs streaming tradeoffs

### DataLoader
- `DataLoader` arguments: `batch_size`, `shuffle`, `num_workers`, `pin_memory`
- Collate functions: `collate_fn` for variable-length sequences
- Prefetching and overlap with GPU computation
- `persistent_workers=True` — amortize worker startup

### Samplers
- `RandomSampler`, `SequentialSampler`
- `DistributedSampler` — essential for multi-GPU
- `WeightedRandomSampler` — imbalanced datasets
- Custom samplers: curriculum learning, bucket sampling

### Transforms & Augmentation
- `torchvision.transforms` vs `torchvision.transforms.v2`
- Composing transforms: `Compose`, `RandomApply`
- GPU-accelerated transforms: `kornia`
- Text tokenization as transforms

### Memory-Mapped Data
- `numpy.memmap` integration
- `torch.Tensor` from memory-mapped files
- WebDataset for large-scale sharded data
- Arrow/Parquet with `datasets` library

### Performance Optimization
- `num_workers` tuning: rule of thumb
- `pin_memory=True` + `non_blocking=True`
- Avoiding Python GIL bottlenecks
- Data pipeline profiling

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 3 — nn.Module](./03_nn_module.md) · **Next: [Chapter 5 — Training Loop →](./05_training_loop.md)**
