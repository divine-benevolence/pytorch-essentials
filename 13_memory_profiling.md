---
title: Memory and time
dek: Out of memory is not bad luck. You can work out in advance what a training needs. And before you make something faster, find out what is slow, because it is nearly never what you think.
quiz:
  - q: "nvidia-smi shows 20 GB in use, your tensors add up to 12. Is there a leak?"
    a: "Probably not. PyTorch keeps memory it has asked for once, to be quicker next time. Compare `memory_allocated` with `memory_reserved`."
  - q: "It runs out of memory in validation, though training was fine. Why?"
    a: "`torch.no_grad()` is missing, so the tape is recorded for each batch. Or you collect the outputs in a list and they stay on the card."
  - q: "Checkpointing: what do you pay, what do you get?"
    a: "You pay about one more forward pass. You get back most of the memory of the tape, because only the marked places are kept and the rest is computed again when it is needed."
ten: |
  You are cooking and the table is full. Where did all the space go? The bowls you need at the very end stand there from the beginning. You could put them away, and wash and fill them again later. That takes a bit longer, but there is room.

  And if cooking takes too long, do not guess. Take a watch and write down each step. Usually it is not the cooking. It is looking for the spoon.
try: "Time your way to school or the shop in pieces: shoes, door, stairs, waiting, walking. Guess first, then measure. Which piece surprised you?"
src: [torch-cuda-notes, torch-memviz, torch-profiler, torch-checkpoint, chen-checkpoint, torch-tuning]
---
Four things fill the memory in training. Move the sliders, and see which of them is yours.

<div class="lab" data-lab="mem"></div>

Weights, gradients and the memory of the optimizer depend on the size of the model. The **tape** depends on the batch, and in training it is often the largest part. You can ask what it holds:

```python
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
torch.manual_seed(0)
blocks = nn.ModuleList([nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
                        for _ in range(8)])
x = torch.randn(512, 256)

def tape(f):
    seen = {}
    def look(t): seen[t.untyped_storage().data_ptr()] = t; return t
    with torch.autograd.graph.saved_tensors_hooks(look, lambda t: t): f()
    mine = {p.untyped_storage().data_ptr() for p in blocks.parameters()}
    return sum(t.untyped_storage().nbytes() for k, t in seen.items() if k not in mine) / 1e6

def normal(h):
    for b in blocks: h = b(h)
    return h.sum()

def sparing(h):
    for b in blocks: h = checkpoint(b, h, use_reentrant=False)
    return h.sum()

print(f"normal {tape(lambda: normal(x)):.1f} MB, with checkpoints {tape(lambda: sparing(x)):.1f} MB")

normal(x).backward(); a = blocks[0][0].weight.grad.clone(); blocks.zero_grad()
sparing(x).backward()
print("same gradient:", torch.allclose(a, blocks[0][0].weight.grad))
```
```text
normal 16.8 MB, with checkpoints 4.2 MB
same gradient: True
```

## Compute again in place of keeping

<div class="lab" data-lab="ckpt"></div>

This is **checkpointing**. You wrap each block of the model, not each layer. If blocks are too fine, you save nothing, if they are too coarse, the one that is computed again fills the memory by itself.

## When it runs out

In this order, from cheap to dear:

1. Is something held on to? `total += loss`, a list of outputs, a missing `no_grad`.
2. A smaller batch with accumulation ([chapter 5](05_training_loop.md)). Same result, a little slower.
3. bfloat16 ([chapter 13](12_mixed_precision.md)). The tape shrinks to half.
4. Checkpointing. Around a third slower.
5. A thriftier optimizer, or LoRA.
6. More cards ([chapter 18](19_sharding.md)).

`torch.cuda.empty_cache()` is not on the list. It gives memory back to the system, not to you.

On a card, ask for numbers: `torch.cuda.max_memory_allocated()` gives the highest point since `reset_peak_memory_stats()`. If the message says that much is *reserved but unallocated*, the memory is in pieces that are too small. Set `PYTORCH_ALLOC_CONF=expandable_segments:True`.

For a film of every block of memory, with the line of code that asked for it: `torch.cuda.memory._record_memory_history()`, run some steps, `torch.cuda.memory._dump_snapshot("mem.pickle")`, and drop the file on [pytorch.org/memory_viz](https://pytorch.org/memory_viz).

## Where the time goes

Guess first. This small net has a slow place:

```python
import torch
from torch import nn
from torch.profiler import profile, ProfilerActivity
from digits import x
torch.manual_seed(0)

class Odd(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(64, 512), nn.Linear(512, 10)
    def forward(self, x):
        h = self.a(x)
        h = torch.stack([row.relu() for row in h])        # one after the other
        return self.b(h)

net = Odd()
with profile(activities=[ProfilerActivity.CPU]) as p:
    for _ in range(5): net(x[:512])
calls = {e.key: e.count for e in p.key_averages()}
for k in ("aten::linear", "aten::relu", "aten::stack"): print(f"{k:13} called {calls[k]} times")
```
```text
aten::linear  called 10 times
aten::relu    called 2560 times
aten::stack   called 5 times
```

2,560 calls where five would do. `p.key_averages().table(sort_by="self_cpu_time_total")` prints the times, and `p.export_chrome_trace("trace.json")` writes a file that you can open at [ui.perfetto.dev](https://ui.perfetto.dev). There you see one lane for the processor and one for the card. **Gaps in the lane of the card** are what you are looking for: at those moments it is waiting for you.

<div class="lab" data-lab="trace"></div>

For a long training, record a few steps out of many: `schedule(wait=10, warmup=2, active=3)`, and call `p.step()` after each step. Never profile the first step. It contains everything that happens only once.

## Order of attack

Find out first what holds you back, then read the matching chapter.

| You see | It is | Go to |
| --- | --- | --- |
| Large gaps, one batch over and over is fast | Feeding | [Chapter 4](04_data_loading.md) |
| Many tiny pieces with small gaps between | Python gives orders too slowly | [torch.compile](15_torch_compile.md), larger batches |
| Card is full, one operation dominates | Real work | [Fewer bits](12_mixed_precision.md), a better method |
| Regular long waits after `item` or `cpu` | You ask for numbers too often | Every hundredth step is enough |
| With several cards: waiting for each other | Uneven or slow lines | [Many cards](16_multi_gpu.md) |
