---
title: Optimizers
dek: The gradient says which way is down. How far you walk, and whether you trust the last step or the last hundred, is up to the optimizer.
quiz:
  - q: "You may only tune one number. Which one?"
    a: "The learning rate. Too small and you wait for ever, too large and it explodes. Try factors of ten first."
  - q: "What does the W in AdamW do?"
    a: "It shrinks the weights by a small share in every step, separately from the gradient. In the old Adam the shrinking went through the same scaling as the gradient, so weights with large gradients were shrunk less."
  - q: "You unfreeze some layers in the middle of the training, but they do not change. Why?"
    a: "The optimizer was made with a list of the numbers at that time. Add the new ones with `opt.add_param_group({'params': …})`."
ten: |
  You stand on a hill in thick fog and want to go down to the valley. You can only feel with your feet where it goes down. So you take a step that way, and feel again.

  With tiny steps you will be there tomorrow. With giant steps you jump over the valley and land on the next hill. And if you roll like a ball in place of walking, you get through small holes, but it takes a while to stop.
try: "Put a marble into a bowl and let it roll from the edge. Count how often it goes back and forth. Now put a drop of water or a cloth into the bowl. What changes, and which would you like better?"
src: [torch-optim, adam, adamw, muon-blog, muon-docs, adafactor, warmup, sgdr, sam]
---
Every optimizer gets the same thing, the gradient, and does the same thing, changes the weights a little. What is different is how much it remembers.

<div class="lab" data-lab="valley"></div>

**SGD** goes straight down the slope. In a narrow valley it bounces from wall to wall.

**Momentum** adds a share of the last step. The bouncing cancels out, the way along the valley adds up.

**Adam** also keeps track of how large the gradients of each single number usually are, and divides by it. So every weight gets steps of about the same size, whether its gradient is large or tiny. It is hard to go wrong with it, and that is its charm. For each weight it keeps two more numbers, so it needs twice the memory of the model.

## By hand

There is no secret in it. Here is Adam in five lines, against the real one:

```python
import torch
w = torch.tensor([1.0, 1.0]); g = torch.tensor([0.5, 100.0])     # very different slopes
mine, m, v = w.clone(), 0, 0
p = w.clone().requires_grad_(); opt = torch.optim.Adam([p], lr=0.1)
for t in range(1, 4):
    m = 0.9 * m + 0.1 * g                    # average of the gradients
    v = 0.999 * v + 0.001 * g ** 2           # average of their squares
    mine = mine - 0.1 * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
    p.grad = g.clone(); opt.step()
print(mine, p.detach())
```
```text
tensor([0.7000, 0.7000]) tensor([0.7000, 0.7000])
```

One slope is 200 times steeper than the other, and both weights have moved by 0.3, three steps of 0.1. That is what dividing does. The learning rate of Adam is therefore easy to read: it is roughly the size of a step.

<details class="walk" id="walk-adamw" data-walk="train/adamw"><summary>AdamW: two running averages for every weight</summary></details>

## Which one

| | Memory for each weight | Reach for it when |
| --- | --- | --- |
| `SGD` with momentum | 1 number | Convolutional nets with time to tune |
| `AdamW` | 2 numbers | Nearly always. Start here |
| `Adafactor` | much less, it keeps rows and columns only | Memory is the problem |
| `Muon` | 1 number | The large tables inside a language model |

`Muon` has been part of PyTorch since 2.9. It treats a table as a table and evens out its directions, and it only takes 2D weights. So you need two optimizers: Muon for the tables in the middle, AdamW for the rest.

```python
import torch
from digits import Net
net = Net()
tables = [p for p in net.parameters() if p.ndim == 2]
rest   = [p for p in net.parameters() if p.ndim != 2]
opts = [torch.optim.Muon(tables, lr=0.02), torch.optim.AdamW(rest, lr=0.01)]
print([sum(p.numel() for g in o.param_groups for p in g["params"]) for o in opts])
```
```text
[2368, 42]
```

## Groups

An optimizer can treat some weights differently. The usual case: shrink the tables, leave the biases and the norms alone.

```python
import torch
from digits import Net
net = Net()
opt = torch.optim.AdamW([
    {"params": [p for p in net.parameters() if p.ndim >= 2], "weight_decay": 0.1},
    {"params": [p for p in net.parameters() if p.ndim < 2],  "weight_decay": 0.0},
], lr=3e-4)
for g in opt.param_groups:
    print(len(g["params"]), "tensors, weight decay", g["weight_decay"])
```
```text
2 tensors, weight decay 0.1
2 tensors, weight decay 0.0
```

The second use is a pretrained model: small steps for the old layers, large ones for the new layer on top ([chapter 12](11_transfer_learning.md)).

## The learning rate over time

Start small, because Adam has seen nothing yet and its averages are poor. Then go fast. In the end go slowly, so that it can settle.

<div class="lab" data-lab="sched"></div>

```python
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from digits import Net
opt = torch.optim.AdamW(Net().parameters(), lr=0.01)
sched = SequentialLR(opt, [LinearLR(opt, 0.1, total_iters=100),
                           CosineAnnealingLR(opt, 900)], milestones=[100])
for step in range(1000):
    if step in (0, 50, 100, 550, 999): print(step, f"{opt.param_groups[0]['lr']:.5f}")
    opt.step(); sched.step()                       # in this order
```
```text
0 0.00100
50 0.00550
100 0.01000
550 0.00500
999 0.00000
```

Call `sched.step()` after `opt.step()`, and decide if you count batches or rounds. A scheduler that expects 1,000 steps and is called once per round will never leave the warm-up.

<details class="walk" id="walk-lrsched" data-walk="train/lrsched"><summary>Learning-rate schedule: warm up, then decay</summary></details>

## Finding the number

Try 0.1, 0.01, 0.001 and 0.0001 for a few hundred steps. Take the largest that does not explode, and go down by a factor of about three. These runs are real, on our digits:

<div class="lab" data-lab="lrs"></div>

If you change the batch, change the rate. With SGD, twice the batch allows about twice the rate. With Adam the root of it is a better guess.

## Faster for nothing

`AdamW(…, fused=True)` does all weights in one go. On a graphics card that is a clear gain for models with many small tensors. The result is the same up to rounding.
