---
title: Many cards, one model each
dek: The simplest way to use many cards. Everyone has the whole model and a part of the batch, and before each step all share what they have learned. You can try it on a laptop without a single card.
quiz:
  - q: "You go from 1 to 8 cards with 64 pictures each. What is the batch size now?"
    a: "512. So you make fewer steps in a round, and probably need a higher learning rate and a longer warm-up."
  - q: "One process skips a batch because it is broken. What happens?"
    a: "The others wait for its gradient, for ever or until the time limit. All processes must make the same calls in the same order."
  - q: "Why does each round need sampler.set_epoch(round)?"
    a: "The sampler mixes with a seed made from that number. Without it, every round has the same order."
ten: |
  Four friends want to learn the same song. Each practises a different part of it at home. In the evening they meet, tell each other what they have noticed, and then all know the same.

  Then the next day, again four different parts. They learn nearly four times as fast. Nearly, because the meeting takes time too. And if one of them is late, all have to wait.
try: "Sort a pack of cards alone and take the time. Then sort it with two or three people, each with a part, and put it together at the end. Was it twice as fast? Where did the rest go?"
src: [torch-ddp, torch-ddp-notes, torchrun, ddp-paper, torch-dist, ring]
---
All programs on this page are started with `torchrun` and ran as four processes on one ordinary processor. They use `gloo` for talking. On graphics cards you write `nccl`, put the model on the card, and leave the rest as it is.

## Everyone the same, everyone something else

```bash
cat > train.py <<'PY'
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from digits import Net, x, y

dist.init_process_group("gloo")                    # "nccl" on cards
me, all_ = dist.get_rank(), dist.get_world_size()
torch.manual_seed(me)                              # everybody starts differently
net = DDP(Net())                                   # now all have the weights of number 0

mine = torch.arange(64).chunk(all_)[me]            # my 16 of the 64 pictures
torch.nn.functional.cross_entropy(net(x[mine]), y[mine]).backward()    # and here they talk

g = net.module.inp.weight.grad
if me == 0:
    alone = Net(); alone.load_state_dict(net.module.state_dict())
    torch.nn.functional.cross_entropy(alone(x[:64]), y[:64]).backward()
    print(all_, "processes with", len(mine), "pictures each")
    print("same gradient as one with 64:", torch.allclose(g, alone.inp.weight.grad, atol=1e-6))
dist.destroy_process_group()
PY
torchrun --nproc-per-node 4 train.py 2>/dev/null
```
```text
4 processes with 16 pictures each
same gradient as one with 64: True
```

There is no trick in it. The average of four gradients of 16 pictures is the gradient of 64 pictures. `DDP` takes care of the averaging while you play back, so your loop stays as it was.

What you have to change:

1. Start with `torchrun`. It starts one process per card and tells each its number.
2. Wrap the model in `DDP`.
3. Give each process its own part of the data, with `DistributedSampler`, and call `set_epoch`.
4. Print and save only on number 0.

## How they agree

If all sent everything to one, that one would drown. So they stand in a circle, cut the numbers into pieces, and each passes a piece to its neighbour, over and over.

<div class="lab" data-lab="ring"></div>

Each one sends 2 · (n − 1) / n times the size of the gradient. With four that is 1.5 times, with a thousand nearly 2. It hardly depends on how many there are, and that is why it works with thousands.

This is `all_reduce`. It has relatives, and larger models are made of these five words:

```bash
cat > talk.py <<'PY'
import torch, torch.distributed as dist
dist.init_process_group("gloo"); me = dist.get_rank()
def show(name, t):
    got = [torch.zeros_like(t) for _ in range(4)]; dist.all_gather(got, t)
    if me == 0: print(f"{name:14}", *[g.int().tolist() for g in got])

have = torch.arange(4.) + 10 * me;                  show("everyone has", have)
t = have.clone(); dist.broadcast(t, src=2);         show("broadcast", t)
t = have.clone(); dist.all_reduce(t);               show("all_reduce", t)
t = torch.zeros(1); dist.reduce_scatter_tensor(t, have.clone()); show("reduce_scatter", t)
t = torch.zeros(4); dist.all_gather_into_tensor(t, have[:1]);    show("all_gather", t)
t = torch.zeros(4); dist.all_to_all_single(t, have);             show("all_to_all", t)
dist.destroy_process_group()
PY
torchrun --nproc-per-node 4 talk.py 2>/dev/null
```
```text
everyone has   [0, 1, 2, 3] [10, 11, 12, 13] [20, 21, 22, 23] [30, 31, 32, 33]
broadcast      [20, 21, 22, 23] [20, 21, 22, 23] [20, 21, 22, 23] [20, 21, 22, 23]
all_reduce     [60, 64, 68, 72] [60, 64, 68, 72] [60, 64, 68, 72] [60, 64, 68, 72]
reduce_scatter [60] [64] [68] [72]
all_gather     [0, 10, 20, 30] [0, 10, 20, 30] [0, 10, 20, 30] [0, 10, 20, 30]
all_to_all     [0, 10, 20, 30] [1, 11, 21, 31] [2, 12, 22, 32] [3, 13, 23, 33]
```

`all_reduce` is a `reduce_scatter` followed by an `all_gather`. Remember this. In the next chapter somebody puts something in between.

<details class="walk" id="walk-allreduce" data-walk="train/allreduce"><summary>Ring all-reduce: everyone gets the sum, nobody waits for a leader</summary></details>

## What it brings

<div class="lab" data-lab="speedup"></div>

The computing gets shared, the talking does not. Small models with small batches talk more than they work.

With accumulation, talk only once: put all but the last play back under `with net.no_sync():`.

## Where it hangs

The worst bug is silence. Everyone waits for someone who will not come.

| It happened | Look for |
| --- | --- |
| Hangs at the first step | Firewall, wrong address, one process that died. Set `NCCL_DEBUG=INFO` |
| Hangs at the end of a round | One has a batch more than the others. `drop_last=True`, or `with net.join():` |
| *Expected to have finished reduction* | A layer was not used. Say `find_unused_parameters=True`, or better, use it |
| Hangs while saving | Only number 0 called something that all have to call |
| It runs, but no better than one card | Everyone has the same data. The sampler is missing |

`TORCH_DISTRIBUTED_DEBUG=DETAIL` checks that all make the same calls and tells you who does not.

`nn.DataParallel`, without *Distributed*, is the old way: one process for all cards. It is slower and nobody should start with it. If your model does not fit into one card, read on: the next chapter cuts it up.
