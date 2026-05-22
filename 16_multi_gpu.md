---
title: "Chapter 16 — Multi-GPU Training & Inference"
---

[← Back to Table of Contents](./README.md)

# Chapter 16 — Multi-GPU Training & Inference

> *"Single-GPU training hits a wall. Multi-GPU is not optional — it's how real models get trained and served."*

This chapter covers every multi-GPU strategy in PyTorch: from simple data parallelism to full 3D parallelism used at frontier labs. Each section includes when to use it, how it works, and production-ready code.

---

## The Landscape

| Strategy | Splits | Communication | Best For |
|----------|--------|---------------|----------|
| **DataParallel (DP)** | Batches | Gather/scatter on GPU 0 | ❌ Legacy, don't use |
| **DistributedDataParallel (DDP)** | Batches | All-reduce (NCCL) | Model fits in 1 GPU, scale throughput |
| **FSDP (ZeRO-3)** | Parameters + Gradients + Optimizer | All-gather / reduce-scatter | Large models, memory-constrained |
| **Tensor Parallelism (TP)** | Weight matrices | All-reduce per layer | Very large layers, intra-node (NVLink) |
| **Pipeline Parallelism (PP)** | Model layers | Point-to-point activations | Very deep models, inter-node |
| **Sequence Parallelism (SP)** | Sequence dimension | All-gather / reduce-scatter | Long sequences |
| **Expert Parallelism (EP)** | MoE experts | All-to-all | Mixture of Experts models |

---

## 1. DataParallel (Legacy — Don't Use)

`nn.DataParallel` is PyTorch's oldest multi-GPU wrapper. It uses a single process and splits batches across GPUs, gathering results on GPU 0.

```python
# DON'T USE THIS — shown only for awareness
model = nn.DataParallel(model)  # wraps model
output = model(input)           # splits input across GPUs
```

**Why it's bad:**
- GIL-limited (single process)
- GPU 0 bottleneck (gathers all outputs)
- Uneven memory usage
- No multi-node support
- ~60-70% scaling efficiency vs DDP's ~95%

**Rule: Always use DDP instead.**

---

## 2. DistributedDataParallel (DDP)

The workhorse of multi-GPU training. Each GPU runs its own process with a full model copy. Gradients are synchronized via all-reduce.

### How It Works

```
GPU 0: full model → forward(batch_0) → backward → ∇W₀ ─┐
GPU 1: full model → forward(batch_1) → backward → ∇W₁ ─┼─ All-Reduce → ∇W_avg → all GPUs update
GPU 2: full model → forward(batch_2) → backward → ∇W₂ ─┤
GPU 3: full model → forward(batch_3) → backward → ∇W₃ ─┘
```

### Minimal DDP Example

```python
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def train(rank, world_size):
    # 1. Initialize process group
    dist.init_process_group(
        backend="nccl",       # NVIDIA GPUs — always use nccl
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank)
    
    # 2. Create model on this rank's GPU
    model = MyModel().to(rank)
    model = DDP(model, device_ids=[rank])
    
    # 3. Use DistributedSampler — ensures no duplicate data
    dataset = MyDataset()
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # 4. Training loop — identical to single-GPU
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)  # CRITICAL: ensures different shuffle per epoch
        for batch in dataloader:
            batch = batch.to(rank)
            loss = model(batch)
            loss.backward()        # gradients synced automatically here
            optimizer.step()
            optimizer.zero_grad()
    
    dist.destroy_process_group()
```

### Launching DDP

```bash
# Single node, 8 GPUs
torchrun --nproc_per_node=8 train.py

# Multi-node (2 nodes × 8 GPUs = 16 GPUs)
# Node 0:
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
    --master_addr=10.0.0.1 --master_port=29500 train.py
# Node 1:
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 \
    --master_addr=10.0.0.1 --master_port=29500 train.py
```

### DDP with Gradient Accumulation

```python
# Effective batch = micro_batch × accum_steps × world_size
# Example: 4 × 8 × 8 = 256 effective batch size
accum_steps = 8

for i, batch in enumerate(dataloader):
    with model.no_sync() if (i + 1) % accum_steps != 0 else nullcontext():
        loss = model(batch) / accum_steps
        loss.backward()
    
    if (i + 1) % accum_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
```

**Key detail**: `model.no_sync()` skips the all-reduce on intermediate accumulation steps — critical for performance.

### DDP + AMP

```python
scaler = torch.amp.GradScaler()

for batch in dataloader:
    optimizer.zero_grad()
    
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = model(batch)
    
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
```

### When to Use DDP
- Model fits entirely in one GPU's memory
- You want linear scaling of throughput with GPU count
- Simplest distributed strategy — start here

### DDP Pitfalls
| Pitfall | Consequence | Fix |
|---------|-------------|-----|
| Missing `DistributedSampler` | GPUs train on same data | Always use sampler |
| Missing `sampler.set_epoch(epoch)` | Same shuffle every epoch | Call before each epoch |
| Logging from all ranks | Duplicated output | Guard with `if rank == 0` |
| Saving from all ranks | Corrupted checkpoints | Save only on rank 0 |
| Unused parameters in forward | Deadlock (DDP expects all params to get gradients) | `find_unused_parameters=True` |

---

## 3. Fully Sharded Data Parallel (FSDP)

FSDP is PyTorch's native implementation of ZeRO-3. Instead of replicating the full model on each GPU, it **shards** parameters, gradients, and optimizer states across all ranks.

### Memory Savings

For a 7B parameter model on 8 GPUs:

| Component | DDP (per GPU) | FSDP (per GPU) |
|-----------|---------------|----------------|
| Parameters (BF16) | 14 GB | 1.75 GB |
| Gradients (BF16) | 14 GB | 1.75 GB |
| Optimizer (FP32, AdamW) | 56 GB | 7 GB |
| **Total** | **84 GB** | **10.5 GB** |

### How FSDP Works

```
Before forward:  each GPU holds only 1/N of parameters
                 ↓ all-gather
During forward:  full parameters materialized temporarily
                 ↓ discard non-local shards
After forward:   back to 1/N parameters
                 ↓ all-gather (for backward)
During backward: full parameters + compute gradients
                 ↓ reduce-scatter
After backward:  each GPU holds 1/N of gradients → update 1/N of parameters
```

### FSDP2 (PyTorch 2.x — Recommended)

```python
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

def train(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    model = build_transformer_model()  # e.g., 7B params
    
    # Mixed precision policy
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
    )
    
    # Shard each transformer block individually
    for layer in model.transformer.layers:
        fully_shard(layer, mp_policy=mp_policy)
    
    # Shard the top-level model
    fully_shard(model, mp_policy=mp_policy)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    for batch in dataloader:
        loss = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
```

### FSDP1 (Legacy API — Still Widely Used)

```python
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import functools

# Define which modules get individually sharded
wrap_policy = functools.partial(
    transformer_auto_wrap_policy,
    transformer_layer_cls={TransformerBlock},
)

mp_policy = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
    buffer_dtype=torch.bfloat16,
)

model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3
    mixed_precision=mp_policy,
    auto_wrap_policy=wrap_policy,
    device_id=rank,
)
```

### Sharding Strategies

```python
from torch.distributed.fsdp import ShardingStrategy

# ZeRO-1: shard optimizer states only
ShardingStrategy.NO_SHARD  # basically DDP

# ZeRO-2: shard optimizer + gradients
ShardingStrategy.SHARD_GRAD_OP

# ZeRO-3: shard everything (most memory efficient)
ShardingStrategy.FULL_SHARD

# Hybrid: full shard within node, replicate across nodes
ShardingStrategy.HYBRID_SHARD
```

### FSDP + Activation Checkpointing

```python
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

# Checkpoint every transformer layer — recomputes activations in backward
apply_activation_checkpointing(
    model,
    checkpoint_wrapper_fn=checkpoint_wrapper,
    check_fn=lambda module: isinstance(module, TransformerBlock),
)
```

### Saving/Loading FSDP Checkpoints

```python
from torch.distributed.checkpoint import save, load
from torch.distributed.checkpoint.state_dict import (
    get_state_dict, set_state_dict, StateDictOptions
)

# Save (distributed — each rank saves its shard)
model_state, optimizer_state = get_state_dict(model, optimizer)
save({"model": model_state, "optimizer": optimizer_state}, checkpoint_dir)

# Load
set_state_dict(
    model, optimizer,
    model_state_dict=model_state,
    optim_state_dict=optimizer_state,
)
load({"model": model_state, "optimizer": optimizer_state}, checkpoint_dir)
```

### When to Use FSDP
- Model too large for single GPU (parameters + optimizer)
- 7B+ parameter models
- You need PyTorch-native solution (no DeepSpeed dependency)
- HYBRID_SHARD for multi-node with fast intra-node communication

### FSDP Pitfalls
| Pitfall | Consequence | Fix |
|---------|-------------|-----|
| Not wrapping sub-modules | One giant FSDP unit, OOM during all-gather | Wrap each transformer layer |
| Using FULL_SHARD across slow interconnect | Communication bottleneck | Use HYBRID_SHARD |
| Accessing `.parameters()` after wrapping | See flattened params | Use original model for analysis |
| Forgetting activation checkpointing | OOM from activations | Always checkpoint for large models |

---

## 4. Tensor Parallelism (TP)

Tensor parallelism splits individual weight matrices across GPUs. Each GPU computes a portion of every layer's output.

### Column-Parallel Linear

Split weight matrix along columns — each GPU computes part of the output features:

```python
# Conceptual: Y = XW where W is [d_in, d_out]
# GPU 0 gets W[:, :d_out//2], GPU 1 gets W[:, d_out//2:]

# Input X is replicated on all GPUs
# GPU k computes: Y_k = X @ W_k  →  shape [B, T, d_out // TP]
# All-gather to get full Y: [B, T, d_out]
```

### Row-Parallel Linear

Split weight matrix along rows — each GPU processes part of the input features:

```python
# Y = XW where W is [d_in, d_out]
# GPU 0 gets W[:d_in//2, :], GPU 1 gets W[d_in//2:, :]

# Input X is split: GPU k gets X[:, :, k*chunk:(k+1)*chunk]
# GPU k computes: Y_k = X_k @ W_k  →  shape [B, T, d_out]
# All-reduce (sum) to get final Y: [B, T, d_out]
```

### TP in a Transformer Layer

```
Attention:
  Q, K, V projections → Column-parallel (split across heads naturally)
  Output projection    → Row-parallel
  
FFN:
  First linear (up-project)  → Column-parallel
  Second linear (down-project) → Row-parallel
```

This arrangement requires only **2 all-reduces per transformer layer** (one after attention, one after FFN).

### PyTorch Tensor Parallel API

```python
from torch.distributed.tensor.parallel import (
    parallelize_module,
    ColwiseParallel,
    RowwiseParallel,
)
from torch.distributed.device_mesh import init_device_mesh

# Create a 1D mesh for TP across 8 GPUs
tp_mesh = init_device_mesh("cuda", (8,), mesh_dim_names=("tp",))

# Parallelize specific layers
model = MyTransformer()
for layer in model.layers:
    parallelize_module(
        layer,
        tp_mesh,
        {
            "attention.q_proj": ColwiseParallel(),
            "attention.k_proj": ColwiseParallel(),
            "attention.v_proj": ColwiseParallel(),
            "attention.out_proj": RowwiseParallel(),
            "ffn.up_proj": ColwiseParallel(),
            "ffn.down_proj": RowwiseParallel(),
        },
    )
```

### When to Use TP
- Individual layers too large for one GPU
- Within a node (requires NVLink — 900 GB/s on H100)
- Typically TP=8 within a DGX node
- Always combined with other parallelism strategies

### TP Communication Cost

```
Per transformer layer: 2 × all-reduce × [B × T × d_model] × dtype_size
For LLaMA-70B (d=8192, BF16): 2 × 2 × B × T × 8192 × 2 bytes per layer
With B=1, T=4096: ~128 MB per layer × 80 layers = ~10 GB total
```

This is why TP requires NVLink — inter-node bandwidth (~50 GB/s) would be 20× slower than intra-node (~900 GB/s).

---

## 5. Pipeline Parallelism (PP)

Pipeline parallelism assigns different model layers to different GPUs. Data flows sequentially through the pipeline.

### The Bubble Problem

Naive pipeline parallelism has severe idle time:

```
Time →
GPU 0 (layers 0-9):   [F1][F2][F3][F4]        [B4][B3][B2][B1]
GPU 1 (layers 10-19):      [F1][F2][F3][F4]    [B4][B3][B2][B1]
GPU 2 (layers 20-29):          [F1][F2][F3][F4][B4][B3][B2][B1]
GPU 3 (layers 30-39):              [F1][F2][F3][F4][B4][B3][B2][B1]
                              ^^^^^^^^ idle (bubble) ^^^^^^^^
```

### 1F1B Schedule (One Forward One Backward)

Interleave forward and backward micro-batches to reduce bubble:

```
Time →
GPU 0: [F1][F2][F3][F4][B1][B2][B3][B4]
GPU 1:     [F1][F2][F3][B1][F4][B2][B3][B4]
GPU 2:         [F1][F2][B1][F3][B2][F4][B3][B4]
GPU 3:             [F1][B1][F2][B2][F3][B3][F4][B4]

Bubble fraction ≈ (PP - 1) / num_microbatches
With PP=4, μ=32: bubble ≈ 9.4%
```

### PyTorch Pipeline Parallelism

```python
from torch.distributed.pipelining import (
    pipeline,
    SplitPoint,
    ScheduleGPipe,
    Schedule1F1B,
)

# Define split points
pipe = pipeline(
    model,
    mb_args=(microbatch_input,),
    split_spec={
        "layers.10": SplitPoint.BEGINNING,  # GPU boundary after layer 9
        "layers.20": SplitPoint.BEGINNING,
        "layers.30": SplitPoint.BEGINNING,
    },
)

# Create schedule
schedule = Schedule1F1B(
    pipe,
    n_microbatches=32,
    loss_fn=loss_fn,
)

# Execute pipeline
losses = schedule.step(input_batch)
```

### When to Use PP
- Model is very deep (many layers)
- Cross-node communication (only sends activations between adjacent stages)
- Communication volume: activation_size per micro-batch (much less than all-reduce)
- Combined with TP within nodes

---

## 6. Sequence Parallelism (SP)

Sequence parallelism splits the **sequence dimension** across GPUs. Used for very long sequences and to distribute the memory cost of activations.

### Context Parallelism (Ring Attention)

```python
# For very long sequences that don't fit in one GPU's memory
# Each GPU processes a chunk of the sequence
# Ring attention: passes KV between GPUs in a ring pattern

# Sequence length 128K, 8 GPUs → each GPU handles 16K tokens
# KV tensors circulate in a ring during attention computation
```

### SP for LayerNorm/Dropout

In standard TP, LayerNorm and Dropout operate on replicated tensors (wasteful). SP splits these along the sequence dimension:

```
Standard TP:     TP region → all-gather → LayerNorm (replicated) → scatter → TP region
With SP:         TP region → reduce-scatter → LayerNorm (sharded on seq) → all-gather → TP region
```

This saves memory proportional to `T / TP_size` for LayerNorm activations.

### When to Use SP
- Training with very long sequences (32K+ tokens)
- Combined with TP — handles operations outside tensor-parallel regions
- Memory savings for activation-heavy workloads

---

## 7. 3D Parallelism (Combining DP + TP + PP)

Real-world large-scale training combines all strategies. PyTorch's `DeviceMesh` makes this composable:

### DeviceMesh: The Composition Tool

```python
from torch.distributed.device_mesh import init_device_mesh

# 64 GPUs organized as: 4 DP × 8 TP × 2 PP
mesh = init_device_mesh(
    "cuda",
    (4, 8, 2),
    mesh_dim_names=("dp", "tp", "pp"),
)

# Each dimension is independent:
# - dp: 4 data-parallel replicas
# - tp: 8-way tensor parallelism (within node)
# - pp: 2-stage pipeline
```

### Practical Configuration: Training a 70B Model

```python
# 64 H100 GPUs (8 nodes × 8 GPUs per node)
# Configuration:
#   TP = 8  (within each node — NVLink)
#   PP = 2  (across 2 nodes per pipeline)
#   DP = 4  (4 pipeline replicas)
# Total: 8 × 2 × 4 = 64 GPUs

mesh = init_device_mesh("cuda", (4, 2, 8), mesh_dim_names=("dp", "pp", "tp"))

# Apply TP within each node
for layer in model.layers:
    parallelize_module(layer, mesh["tp"], {...})

# Apply FSDP for data parallelism (with sharding)
for layer in model.layers:
    fully_shard(layer, mesh=mesh["dp"])
fully_shard(model, mesh=mesh["dp"])

# Pipeline parallelism splits model across pp dimension
# (using torch.distributed.pipelining)
```

### Real Training Configs

| Model | GPUs | TP | PP | DP | Notes |
|-------|------|----|----|-----|-------|
| LLaMA-3 8B | 64 | 1 | 1 | 64 | Small enough for DDP/FSDP |
| LLaMA-3 70B | 512 | 8 | 4 | 16 | TP within node, PP across nodes |
| LLaMA-3 405B | 16,384 | 8 | 16 | 128 | Full 3D parallelism |
| GPT-4 (est.) | 25,000+ | 8 | 8+ | 400+ | + expert parallelism |
| DeepSeek-V3 | 2,048 | 1 | 16 | 128 | + EP for MoE |

---

## 8. DeepSpeed ZeRO

DeepSpeed is Microsoft's distributed training library. Its ZeRO optimizer is the most widely-used alternative to FSDP.

### ZeRO Stages

```
Stage 1: Shard optimizer states           → 4× memory reduction (Adam: 3 states)
Stage 2: + Shard gradients                → 8× memory reduction  
Stage 3: + Shard parameters               → N× memory reduction (linear with GPU count)
Stage 3 + Offload: + CPU/NVMe offloading  → Train massive models on fewer GPUs
```

### DeepSpeed with HuggingFace

```python
# ds_config.json
{
    "bf16": {"enabled": true},
    "zero_optimization": {
        "stage": 3,
        "overlap_comm": true,
        "contiguous_gradients": true,
        "reduce_bucket_size": 5e8,
        "stage3_prefetch_bucket_size": 5e8,
        "stage3_param_persistence_threshold": 1e6
    },
    "gradient_accumulation_steps": 4,
    "gradient_clipping": 1.0,
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto"
}
```

```bash
# Launch with HuggingFace Accelerate
accelerate launch --config_file accelerate_config.yaml train.py

# Or with DeepSpeed directly
deepspeed --num_gpus=8 train.py --deepspeed ds_config.json
```

### DeepSpeed ZeRO-3 Programmatic

```python
import deepspeed

model = MyLargeModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    optimizer=optimizer,
    config=ds_config,
)

for batch in dataloader:
    loss = model_engine(batch)
    model_engine.backward(loss)
    model_engine.step()
```

### ZeRO-Offload (CPU/NVMe)

```json
{
    "zero_optimization": {
        "stage": 3,
        "offload_param": {
            "device": "cpu",
            "pin_memory": true
        },
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": true
        }
    }
}
```

**Tradeoff**: CPU offload dramatically reduces GPU memory but slows training due to PCIe bandwidth (64 GB/s) vs GPU HBM (3.35 TB/s on H100).

### When to Use DeepSpeed vs FSDP
| Factor | FSDP | DeepSpeed |
|--------|------|-----------|
| PyTorch-native | ✅ | ❌ (separate library) |
| CPU/NVMe offload | Limited | Full support |
| Ecosystem integration | Growing | Mature (HuggingFace) |
| Communication overlap | Good | Excellent |
| MoE support | Limited | Built-in |
| Ease of debugging | Easier | Harder (custom runtime) |

---

## 9. Multi-GPU Inference

Training isn't the only use case. Large model inference also requires parallelism.

### Tensor Parallel Inference

The most common approach for serving large models:

```python
# Using HuggingFace + Accelerate (simplest)
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3-70B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",  # automatic model parallelism
)
```

### Manual Tensor Parallel for Inference

```python
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
from torch.distributed.device_mesh import init_device_mesh

# 8 GPU tensor parallel inference
tp_mesh = init_device_mesh("cuda", (8,))

model = load_model()  # load on meta device first
parallelize_module(model, tp_mesh, plan)  # distribute weights
model.eval()

with torch.inference_mode():
    output = model(input_ids)
```

### Pipeline Parallel Inference

Useful when latency is acceptable but you need to fit a huge model:

```python
# Split model across GPUs by layers
# GPU 0: embedding + layers 0-19
# GPU 1: layers 20-39
# GPU 2: layers 40-59
# GPU 3: layers 60-79 + lm_head

# For single requests: latency = sum of all stages (no pipeline benefit)
# For batches: pipeline fills up, throughput ≈ single-GPU throughput
```

### Inference Parallelism Strategies

| Strategy | Latency | Throughput | Memory | Use Case |
|----------|---------|------------|--------|----------|
| TP across N GPUs | ~1/1 (communication overhead) | N× | 1/N per GPU | Real-time serving, low latency |
| PP across N GPUs | N× single layer | ~1× per pipeline | 1/N per GPU | Fitting huge models, batch processing |
| TP + PP hybrid | Good | Good | Very distributed | Serving 400B+ models |
| Replicated (multiple instances) | 1× | N× | Full per GPU | High throughput, model fits in 1 GPU |

### vLLM Multi-GPU Serving

```python
from vllm import LLM

# Tensor parallel inference with vLLM
llm = LLM(
    model="meta-llama/Llama-3-70B-Instruct",
    tensor_parallel_size=8,    # TP across 8 GPUs
    dtype="bfloat16",
    max_model_len=8192,
)

# For pipeline parallel + tensor parallel:
llm = LLM(
    model="meta-llama/Llama-3-405B-Instruct",
    tensor_parallel_size=8,
    pipeline_parallel_size=4,  # 32 GPUs total
    dtype="bfloat16",
)
```

### Multi-Node Inference with vLLM

```bash
# Start Ray cluster first
ray start --head --port=6379  # on head node
ray start --address=10.0.0.1:6379  # on worker nodes

# Then launch vLLM with multi-node TP
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3-405B-Instruct \
    --tensor-parallel-size 16 \
    --pipeline-parallel-size 2
```

---

## 10. Expert Parallelism (MoE)

For Mixture-of-Experts models, experts are distributed across GPUs:

```python
# DeepSeek-V3: 256 experts, distributed across GPUs
# Each GPU holds a subset of experts
# All-to-All communication routes tokens to correct expert GPU

# Token routing:
# 1. Router selects top-k experts for each token
# 2. All-to-All: send tokens to GPUs hosting selected experts
# 3. Each GPU processes tokens assigned to its experts
# 4. All-to-All: return processed tokens to original GPUs
```

### MoE + TP + PP Configuration

```python
# DeepSeek-V3 style: 2048 GPUs
# TP = 1 (experts are small enough)
# EP = 64 (64-way expert parallelism)
# PP = 16 (16 pipeline stages)
# DP = 2 (2 replicas)
# Total: 1 × 64 × 16 × 2 = 2,048

mesh = init_device_mesh("cuda", (2, 16, 64), mesh_dim_names=("dp", "pp", "ep"))
```

---

## 11. HuggingFace Accelerate

The highest-level API for distributed training — handles DDP, FSDP, and DeepSpeed:

```python
from accelerate import Accelerator

accelerator = Accelerator(
    mixed_precision="bf16",
    gradient_accumulation_steps=4,
)

model, optimizer, dataloader, scheduler = accelerator.prepare(
    model, optimizer, dataloader, scheduler
)

for batch in dataloader:
    with accelerator.accumulate(model):
        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

# Save
accelerator.save_state("checkpoint/")
```

### Accelerate Config (YAML)

```yaml
# accelerate_config.yaml
compute_environment: LOCAL_MACHINE
distributed_type: FSDP
fsdp_config:
  fsdp_sharding_strategy: FULL_SHARD
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
  fsdp_backward_prefetch: BACKWARD_PRE
  fsdp_state_dict_type: SHARDED_STATE_DICT
  fsdp_cpu_ram_efficient_loading: true
mixed_precision: bf16
num_machines: 1
num_processes: 8
```

```bash
accelerate launch --config_file accelerate_config.yaml train.py
```

---

## 12. Communication Primitives

Understanding the building blocks:

### All-Reduce

```python
# Every rank gets the sum (or mean) of all ranks' tensors
tensor = torch.randn(1024).cuda()
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
# Now tensor = sum of all ranks' original tensors

# Used in: DDP gradient synchronization
# Cost: 2(N-1)/N × data_size (ring all-reduce)
```

### All-Gather

```python
# Every rank gets everyone's data concatenated
local_tensor = torch.randn(1024).cuda()  # each rank has different data
gathered = [torch.empty_like(local_tensor) for _ in range(world_size)]
dist.all_gather(gathered, local_tensor)
# gathered[i] = rank i's original tensor

# Used in: FSDP parameter collection before forward
# Cost: (N-1)/N × data_size
```

### Reduce-Scatter

```python
# Each rank gets a reduced chunk of the data
input_list = [torch.randn(1024).cuda() for _ in range(world_size)]
output = torch.empty(1024).cuda()
dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)
# rank k gets: sum of input_list[k] across all ranks

# Used in: FSDP gradient sharding after backward
# Cost: (N-1)/N × data_size
```

### All-to-All

```python
# Each rank sends different data to every other rank
# Used in: MoE expert routing
input_list = [torch.randn(chunk_size).cuda() for _ in range(world_size)]
output_list = [torch.empty(chunk_size).cuda() for _ in range(world_size)]
dist.all_to_all(output_list, input_list)
# output_list[k] = what rank k sent to this rank
```

### Bandwidth Requirements

| Collective | Data moved per rank | Ideal bandwidth utilization |
|-----------|--------------------|-----------------------------|
| All-Reduce | 2 × (N-1)/N × M | Ring: near 100% of bisection BW |
| All-Gather | (N-1)/N × M | Ring: near 100% |
| Reduce-Scatter | (N-1)/N × M | Ring: near 100% |
| All-to-All | (N-1)/N × M | Depends on traffic pattern |

Where M = message size per rank, N = world size.

---

## 13. Practical Recipes

### Recipe: Fine-tune LLaMA-3 8B on 4 GPUs

```python
# Simple FSDP — model fits in memory with sharding
import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.checkpoint import save

mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)

model = load_llama_8b()
for layer in model.layers:
    fully_shard(layer, mp_policy=mp)
fully_shard(model, mp_policy=mp)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
# Train...
```

### Recipe: Pre-train 70B on 512 GPUs

```python
# 3D parallelism: TP=8, PP=4, DP=16
mesh = init_device_mesh("cuda", (16, 4, 8), mesh_dim_names=("dp", "pp", "tp"))

# TP first (within node)
for layer in model.layers:
    parallelize_module(layer, mesh["tp"], tp_plan)

# Then FSDP on the DP dimension
for layer in model.layers:
    fully_shard(layer, mesh=mesh["dp"], mp_policy=mp)
fully_shard(model, mesh=mesh["dp"], mp_policy=mp)

# PP via pipelining API
pipe = pipeline(model, split_spec=split_points)
schedule = Schedule1F1B(pipe, n_microbatches=32)
```

### Recipe: Serve 70B with Lowest Latency

```python
# Tensor parallel across 8 GPUs in one node
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3-70B-Instruct",
    tensor_parallel_size=8,
    dtype="bfloat16",
    enforce_eager=False,  # use CUDA graphs
    max_model_len=8192,
    gpu_memory_utilization=0.90,
)

params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=512)
outputs = llm.generate(prompts, params)
```

### Recipe: Inference 405B Across 8 Nodes

```python
# 64 GPUs: TP=8 (intra-node) × PP=8 (inter-node)
# Using vLLM with Ray for multi-node coordination
llm = LLM(
    model="meta-llama/Llama-3-405B-Instruct",
    tensor_parallel_size=8,
    pipeline_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,  # longer contexts need more memory
)
```

---

## 14. Debugging Distributed Training

### Common Issues

```python
# 1. Deadlock: not all ranks call the same collectives
# Fix: ensure all ranks take identical code paths for dist ops

# 2. Gradient mismatch across ranks
# Debug:
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_tensor = param.grad.clone()
        dist.all_reduce(grad_tensor)
        if not torch.allclose(grad_tensor / world_size, param.grad, atol=1e-5):
            print(f"Rank {rank}: gradient mismatch in {name}")

# 3. NCCL timeout
# Fix: increase timeout
dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))

# 4. Environment variables for debugging
# NCCL_DEBUG=INFO              — verbose NCCL logging
# TORCH_DISTRIBUTED_DEBUG=DETAIL — PyTorch distributed debug
# NCCL_ASYNC_ERROR_HANDLING=1  — detect hangs faster
```

### Monitoring Distributed Training

```python
# Log only from rank 0
if dist.get_rank() == 0:
    wandb.init(project="my-training")

# Aggregate metrics across ranks
loss_tensor = torch.tensor([loss.item()], device="cuda")
dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)

if dist.get_rank() == 0:
    wandb.log({"loss": loss_tensor.item(), "lr": scheduler.get_last_lr()[0]})
```

---

## 15. Decision Flowchart

```
Does your model fit in 1 GPU (with optimizer states)?
├── YES → Use DDP
│         Need higher throughput? → Add more GPUs with DDP
│         
└── NO → Does it fit with FSDP (sharded across available GPUs)?
    ├── YES → Use FSDP (FULL_SHARD)
    │         Multi-node? → HYBRID_SHARD
    │         Still OOM? → Add activation checkpointing
    │         
    └── NO → Use 3D parallelism
              TP=8 (within node) + PP (across nodes) + FSDP (data parallel)
              Very long sequences? → Add Sequence Parallelism
              MoE model? → Add Expert Parallelism

For inference:
├── Model fits in 1 GPU → Single GPU (maybe quantized)
├── Model fits in 1 node → Tensor Parallel (TP=8)
└── Model needs multiple nodes → TP + PP
```

---

## Key Takeaways

1. **Start with DDP** — it's the simplest and most efficient when the model fits in one GPU
2. **FSDP when memory-constrained** — shards everything, enables training models that don't fit in one GPU
3. **TP for latency-sensitive inference** — splits computation within a node for fast serving
4. **PP for very deep models** — splits layers across nodes with lower communication than TP
5. **3D parallelism for frontier models** — combine all strategies based on model size and hardware topology
6. **Communication topology matters** — TP requires NVLink (intra-node), PP works over ethernet (inter-node)
7. **Always profile** — `torch.profiler` + NCCL debug to find communication bottlenecks

---

[← Previous: Chapter 15 — torch.compile](./15_torch_compile.md) · **Next: [Chapter 17 — Debugging & Reproducibility →](./17_debugging.md)**

---

*Last updated: May 2026*
