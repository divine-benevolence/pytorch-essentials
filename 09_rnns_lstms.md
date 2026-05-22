---
title: "Chapter 9 — RNNs, LSTMs & Sequence Models"
---

[← Back to Table of Contents](./README.md)

# Chapter 9 — RNNs, LSTMs & Sequence Models

> *"Before transformers dominated, recurrent networks owned sequence modeling."*

## Topics to Cover

### RNN Fundamentals
- `nn.RNN`: hidden state, input/output shapes
- Vanishing/exploding gradient problem
- Truncated backpropagation through time (TBPTT)

### LSTM & GRU
- `nn.LSTM`: cell state, gates (forget, input, output)
- `nn.GRU`: simplified gating, when to prefer
- Bidirectional: `bidirectional=True`
- Multi-layer: `num_layers`, dropout between layers

### Packed Sequences
- `pack_padded_sequence` / `pad_packed_sequence`
- Why packing matters for variable-length sequences
- `enforce_sorted=False` for convenience

### Attention with RNNs
- Bahdanau attention (additive)
- Luong attention (multiplicative)
- Seq2seq with attention pattern

### Practical Patterns
- Teacher forcing vs scheduled sampling
- Beam search decoding
- Encoder-decoder for translation

### When to Use vs Transformers
- Streaming / online inference
- Very long sequences with limited memory
- Latency-sensitive applications
- State-space models as modern alternative

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 8 — CNNs](./08_cnns.md) · **Next: [Chapter 10 — Transformers →](./10_transformers.md)**
