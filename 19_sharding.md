---
title: Too large for one card
dek: When the model does not fit, you have to cut it. By rows, by columns, by layers, or by keeping only a quarter of everything until it is needed. Each cut has its price in talking.
quiz:
  - q: "FSDP and tensor parallel both give each card a quarter of the weights. What is the difference?"
    a: "FSDP collects the full layer before it computes, so everyone computes with whole tables on their own data. With tensor parallel each card only ever computes with its quarter, and the results are put together."
  - q: "Why do you wrap each block and not only the whole model in fully_shard?"
    a: "What is wrapped together is collected together. If you wrap only the whole, all weights are gathered at once, and you are back at the start."
  - q: "Four stages, eight small batches. How much of the time is a stage idle?"
    a: "3 of 11 beats: 27%. The rule is (stages − 1) / (batches + stages − 1). More small batches make the gap smaller."
ten: |
  A puzzle is too big for one table. You can share it out in different ways. Everyone does a corner. Or one sorts the edges and passes them on, the next one does the sky, like in a factory. Or everyone keeps a bag of pieces and hands them round when somebody needs them.

  All of it works. But each time you have to talk, and talking takes time. People who sit next to each other can talk a lot. People in different houses should talk as little as possible.
try: "Cook a meal with three people. Once each does a whole dish, once like a factory: washing, cutting, cooking. When did somebody stand around?"
src: [zero, fsdp-paper, torch-fsdp2, megatron, torch-tp, torch-pp, gpipe, torch-dcp, llama3, deepseek-v3, torchtitan]
---
Training needs far more than the weights. With AdamW and 32 bits it is 16 bytes for each number: 4 for the weight, 4 for the gradient, 8 for the two averages. Seven billion of them make 112 GB, before the first word is on the tape.

<div class="lab" data-lab="cuts"></div>

## Keep a quarter, collect when needed

**FSDP** gives each card a piece of every table. Just before a layer computes, all send each other their pieces. After it, the borrowed ones are thrown away. On the way back the gradients are added up and each keeps its part: a `reduce_scatter`. The optimizer only ever sees its own piece.

It is the `all_reduce` of the last chapter, cut in half, with the step of the optimizer in between.

```bash
cat > shard.py <<'PY'
import torch, torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from digits import Net, x, y

dist.init_process_group("gloo"); me = dist.get_rank()
mesh = init_device_mesh("cpu", (4,))
torch.manual_seed(0); net = Net(256)
for layer in (net.inp, net.out): fully_shard(layer, mesh=mesh)     # each block by itself
fully_shard(net, mesh=mesh)                                        # then the rest
opt = torch.optim.AdamW(net.parameters(), lr=0.01)                 # after cutting

for step in range(3):
    mine = torch.arange(64 * step, 64 * step + 64).chunk(4)[me]
    loss = torch.nn.functional.cross_entropy(net(x[mine]), y[mine])
    opt.zero_grad(); loss.backward(); opt.step()
w = net.inp.weight
if me == 0: print("whole", list(w.shape), "| my part", list(w.to_local().shape), "|", w.placements[0])
dist.destroy_process_group()
PY
torchrun --nproc-per-node 4 shard.py 2>/dev/null
```
```text
whole [256, 64] | my part [64, 64] | S(0)
```

A tensor that is cut up like this is a **DTensor**. It knows its full shape and which part lies here.

You will also find the older `FullyShardedDataParallel`. Use `fully_shard` in new code: it keeps the names of the weights, and mixes with everything below.

<details class="walk" id="walk-zero" data-walk="train/zero"><summary>ZeRO and FSDP: each GPU keeps a part of the training state</summary></details>

## Cut the tables

With **tensor parallel** nobody ever has the whole table. The first of two layers is cut by columns, so each card computes a part of the results. The second is cut by rows and takes exactly these parts. They have to talk only once, at the end.

```bash
cat > tp.py <<'PY'
import torch, torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
from digits import Net, x

dist.init_process_group("gloo"); me = dist.get_rank()
torch.manual_seed(0); net = Net(256); want = net(x[:4]).detach()
parallelize_module(net, init_device_mesh("cpu", (4,)), {"inp": ColwiseParallel(), "out": RowwiseParallel()})
same = torch.allclose(net(x[:4]), want, atol=1e-5)
if me == 0:
    for name in ("inp", "out"):
        w = getattr(net, name).weight; print(name, list(w.shape), "my part", list(w.to_local().shape))
    print("same answer:", same)
dist.destroy_process_group()
PY
torchrun --nproc-per-node 4 tp.py 2>/dev/null
```
```text
inp [256, 64] my part [64, 64]
out [10, 256] my part [10, 64]
same answer: True
```

This happens in every layer, so the cards have to be close, with fast lines between them. In practice: inside one machine.

<details class="walk" id="walk-tensorpar" data-walk="train/tensorpar"><summary>Tensor parallelism: cut the matrix, not the batch</summary></details>

## Cut by layers

In a **pipeline** the first card has the first layers, the second one the next. While card 2 works on the first small batch, card 1 already does the second.

<div class="lab" data-lab="pipe"></div>

```bash
cat > pp.py <<'PY'
import torch, torch.distributed as dist
from torch import nn
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from digits import x, y

dist.init_process_group("gloo"); me = dist.get_rank()
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
want = nn.functional.cross_entropy(net(x[:64]), y[:64]).item()
stage = PipelineStage([net[:2], net[2:]][me], me, 2, torch.device("cpu"))
run = Schedule1F1B(stage, n_microbatches=4, loss_fn=nn.functional.cross_entropy)
if me == 0:
    run.step(x[:64])                               # pictures go in here
else:
    losses = []; run.step(target=y[:64], losses=losses)     # and labels here
    print(f"in the pipeline {torch.stack(losses).mean():.4f}, alone {want:.4f}")
dist.destroy_process_group()
PY
torchrun --nproc-per-node 2 pp.py 2>/dev/null
```
```text
in the pipeline 2.3364, alone 2.3364
```

Only the results of one layer travel, and only to the neighbour. That is little, so the cards may be in different machines.

<details class="walk" id="walk-pipeline" data-walk="train/pipeline"><summary>Pipeline parallelism: an assembly line for layers</summary></details>

## All at once

Arrange the cards in a block with an axis for each kind, a **mesh**, and use each cut where its talking costs least:

| Cut | Talks | Put it |
| --- | --- | --- |
| Tensor parallel | in every layer | inside a machine |
| Pipeline | between neighbours | between machines |
| FSDP or DDP | once per step and weight | over everything |
| Experts (for mixtures of experts) | words travel to their expert | where the lines are fast |

Two that have been published: Llama 3 with 405 billion numbers was trained on up to 16,384 cards with all three cuts, 8 for the tables, 16 for the layers and 128 for the data. DeepSeek-V3 used 2,048 cards.

`torchtitan` is a readable example of the whole thing, by the people who write PyTorch.

## Saving the pieces

If each card has a part, each should also write its part. `torch.distributed.checkpoint` does that, and can read the parts back into another number of cards:

```bash
cat > save.py <<'PY'
import os, torch, torch.distributed as dist, torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from digits import Net
dist.init_process_group("gloo"); me, n = dist.get_rank(), dist.get_world_size()
torch.manual_seed(n); net = Net(256)
fully_shard(net, mesh=init_device_mesh("cpu", (n,)))
state = net.state_dict()
if n == 4: dcp.save(state, checkpoint_id="here")
else: dcp.load(state, checkpoint_id="here")
total = net.inp.weight.full_tensor().sum().item()
if me == 0: print(n, "processes, sum of the weights", round(total, 3), "| files:", len(os.listdir("here")))
dist.destroy_process_group()
PY
torchrun --nproc-per-node 4 save.py 2>/dev/null
torchrun --nproc-per-node 2 save.py 2>/dev/null
```
```text
4 processes, sum of the weights 1.419 | files: 5
2 processes, sum of the weights 1.419 | files: 5
```

## Which one do I need?

1. The model fits with its optimizer into one card: `DDP`. Done.
2. It does not: `fully_shard` by block, with bfloat16 and checkpointing. That goes a long way.
3. One layer alone is too large or the lines are the problem: add tensor parallel inside the machine.
4. Thousands of cards: all of it, and people who do only that.

For answering questions, not training, it is a different game: there you cut to be quick, and a ready-made server such as vLLM does it for you. That is in the [inference guide](https://divine-benevolence.github.io/inference/).
