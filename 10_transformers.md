---
title: "Chapter 10 — Transformers from Scratch"
---

[← Back to Table of Contents](./README.md)

# Chapter 10 — Transformers from Scratch

> *"Attention is all you need — but implementing it correctly requires knowing the details."*

## Topics to Cover

### Self-Attention
- Q, K, V computation from input
- Scaled dot-product: `softmax(QK^T / √d_k) V`
- Causal masking for autoregressive models
- `F.scaled_dot_product_attention` — Flash Attention backend

### Multi-Head Attention
- Splitting into heads: reshape and transpose
- Parallel attention computations
- Output projection
- Tensor shapes: `[B, n_heads, T, d_k]`

### Positional Encoding
- Sinusoidal (original transformer)
- Learned positional embeddings
- Rotary Position Embedding (RoPE)
- ALiBi — no explicit position encoding

### Transformer Block
- Pre-norm vs post-norm (pre-norm preferred now)
- LayerNorm / RMSNorm placement
- Feed-forward network: expand → activate → project
- SwiGLU activation (LLaMA-style FFN)
- Residual connections

### Full Architecture
- Encoder-only (BERT): bidirectional attention
- Decoder-only (GPT): causal attention
- Encoder-decoder (T5): cross-attention
- `nn.Transformer` — PyTorch built-in

### Implementation from Scratch
- Complete decoder-only transformer in ~100 lines
- KV-cache for efficient generation
- Weight tying (embedding ↔ output projection)

### Key Optimizations
- Flash Attention: memory-efficient, IO-aware
- Multi-query / Grouped-query attention
- Sliding window attention
- KV-cache pre-allocation

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 9 — RNNs & LSTMs](./09_rnns_lstms.md) · **Next: [Chapter 11 — Transfer Learning →](./11_transfer_learning.md)**
