---
title: "Chapter 3 — nn.Module & Building Blocks"
---

[← Back to Table of Contents](./README.md)

# Chapter 3 — nn.Module & Building Blocks

> *"nn.Module is the atom of PyTorch model construction. Everything composes from here."*

## Topics to Cover

### Module Anatomy
- `__init__` and `forward`
- Parameter registration: `nn.Parameter`, `register_buffer`
- Recursive module trees: `children()`, `modules()`, `named_parameters()`
- `state_dict()` and `load_state_dict()`

### Common Layers
- Linear: `nn.Linear` — weight initialization, bias
- Convolution: `nn.Conv1d/2d/3d` — kernel math, padding modes
- Normalization: `BatchNorm`, `LayerNorm`, `GroupNorm`, `RMSNorm`
- Dropout: `nn.Dropout`, `nn.Dropout2d` — training vs eval mode
- Activation: `nn.ReLU`, `nn.GELU`, `nn.SiLU/Swish`
- Embedding: `nn.Embedding`, `nn.EmbeddingBag`
- Attention: `nn.MultiheadAttention`, `F.scaled_dot_product_attention`

### Containers
- `nn.Sequential` — when to use and limitations
- `nn.ModuleList` — dynamic module collections
- `nn.ModuleDict` — named module lookup
- Why plain Python lists/dicts break parameter tracking

### Weight Initialization
- `nn.init` functions: `xavier_uniform_`, `kaiming_normal_`, etc.
- Impact on training dynamics
- Initialization for residual networks
- Modern initialization: muP, spectral initialization

### Model Mode
- `model.train()` vs `model.eval()` — what changes
- Layers affected: BatchNorm, Dropout
- Common bug: forgetting `model.eval()` at inference

### Custom Modules
- Building blocks: residual connection pattern
- Lazy modules: `nn.LazyLinear`
- Parameterized modules: `nn.utils.parametrize`
- Registering non-persistent buffers

### Hooks & Introspection
- `register_forward_hook` — feature extraction
- `register_forward_pre_hook` — input modification
- `register_full_backward_hook` — gradient inspection
- Module-level `apply()` for recursive operations

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 2 — Autograd](./02_autograd.md) · **Next: [Chapter 4 — Data Loading →](./04_data_loading.md)**
