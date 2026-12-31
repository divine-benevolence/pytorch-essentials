---
title: Starting from a trained net
dek: Hardly anybody trains from zero. You take a net that has already seen a lot, keep most of it, and teach it your question with a few examples.
quiz:
  - q: "You froze the old layers with requires_grad = False, but their BatchNorm still changes. Why?"
    a: "Its running averages are not learned by gradient. They are updated on each pass in train mode. Put these layers into `eval()` as well."
  - q: "What does load_state_dict(state, strict=False) hide?"
    a: "Everything that did not fit by name. It returns the lists of missing and unexpected names. Print them, or you may be training a net full of random numbers and believe it was pretrained."
  - q: "How many numbers does LoRA with rank 8 train for a table of 4096 by 4096?"
    a: "8 × 4096 × 2 = 65,536, in place of 16.8 million. That is 0.4%."
ten: |
  If you can play the piano and want to learn the organ, you do not start with what a note is. Your fingers know a lot already. You only learn what is new.

  Computers can do that too. One that has looked at a million photos knows edges, eyes and wheels. If you want it to tell your three cats apart, you show it a few pictures of each. It keeps its eyes and only learns the names.
try: "Think of something you learned quickly because you could do something else already. Write down which half was old. Now do the same for something that was hard."
src: [lora, torchvision-models, ulmfit, hinton-distill, torch-transfer, torch-parametrize]
---
Our net has learned the digits 0 to 4. Now somebody wants 5 to 9, and has only ten examples of each. We will do it three ways.

```python
import torch
from torch import nn
from digits import x, y, train, test

def learn(net, groups, X, Y, steps):
    opt = torch.optim.AdamW(groups)
    for _ in range(steps):
        ix = torch.randint(0, len(X), (64,))
        loss = nn.functional.cross_entropy(net(X[ix]), Y[ix])
        opt.zero_grad(); loss.backward(); opt.step()

def body(): return nn.Sequential(nn.Unflatten(1, (1, 8, 8)),
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten())

X, Y, Xt, Yt = x[train], y[train], x[test], y[test]
low, high = Y < 5, Yt >= 5
few = torch.cat([torch.nonzero(Y == d)[:10, 0] for d in range(5, 10)])     # 50 pictures
torch.manual_seed(0); knows = nn.Sequential(body(), nn.Linear(256, 10))
learn(knows, [{"params": knows.parameters(), "lr": 3e-3}], X[low], Y[low], 400)

for way in ("from zero", "a new end", "a new end, small steps for the rest"):
    got = []
    for seed in range(3):
        torch.manual_seed(seed); b, end = body(), nn.Linear(256, 10)
        if way != "from zero": b.load_state_dict(knows[0].state_dict())
        groups = [{"params": end.parameters(), "lr": 3e-3}]
        if way != "a new end": groups.append({"params": b.parameters(), "lr": 3e-3 if way == "from zero" else 3e-4})
        else: b.requires_grad_(False)
        net = nn.Sequential(b, end); learn(net, groups, X[few], Y[few], 300)
        got.append((net(Xt[high]).argmax(1) == Yt[high]).float().mean())
    print(f"{way:36} {torch.stack(got).mean():.1%} of the new digits")
```
```text
from zero                            87.7% of the new digits
a new end                            91.8% of the new digits
a new end, small steps for the rest  92.1% of the new digits
```

What it learned from 0 to 4 helps with 5 to 9: edges and curves are the same. But look at the numbers with other amounts of examples below. With forty of each, starting from zero is better in our small case. Old knowledge is a help when you have little. It is not a law.

## How much to keep

<div class="lab" data-lab="freeze"></div>

| You have | Do this |
| --- | --- |
| A few examples, similar to what it knows | Freeze everything, train a new end |
| Some more | Open the last layers, with a learning rate ten times smaller |
| A lot, or something very different | Open everything, small steps, warm up first |
| A very large model | LoRA, see below |

Give old and new layers different rates with groups:

```python
import torch
from digits import Net
net = Net()
opt = torch.optim.AdamW([{"params": net.inp.parameters(), "lr": 1e-4},     # knows a lot
                         {"params": net.out.parameters(), "lr": 1e-2}])  # knows nothing
print([g["lr"] for g in opt.param_groups])
```
```text
[0.0001, 0.01]
```

If a layer is frozen, put it into `eval()` too, and compute it under `no_grad`. Even better: run all your pictures through the frozen part once, save the results, and train the end on those. Then a round takes a second.

## Weights that nearly fit

```python
import torch
from torch import nn
from digits import Net
old = Net().state_dict()
class New(Net):
    def __init__(self):
        super().__init__(); self.out = nn.Linear(32, 3)      # three classes now
        self.extra = nn.Linear(32, 32)
keep = {k: v for k, v in old.items() if not k.startswith("out.")}
print(New().load_state_dict(keep, strict=False))
```
```text
_IncompatibleKeys(missing_keys=['out.weight', 'out.bias', 'extra.weight', 'extra.bias'], unexpected_keys=[])
```

Read that list each time. `strict=False` forgives a missing name. A wrong shape is still an error, so take those out yourself.

## LoRA

A large table changes little when you teach it something new, and the change is simple. So write it as two thin tables: `W + B @ A`. Freeze `W`, train only the thin ones.

<div class="lab" data-lab="lora"></div>

PyTorch can hang this onto a layer without touching the model's code:

```python
import torch
from torch import nn
from torch.nn.utils import parametrize
from digits import Net

class LoRA(nn.Module):
    def __init__(self, w, rank=4):
        super().__init__()
        self.A = nn.Parameter(torch.randn(rank, w.shape[1]) / rank)
        self.B = nn.Parameter(torch.zeros(w.shape[0], rank))  # zero: changes nothing at first
    def forward(self, w): return w + self.B @ self.A

net = Net(256).requires_grad_(False); before = net(torch.ones(1, 64))
for layer in (net.inp, net.out):
    parametrize.register_parametrization(layer, "weight", LoRA(layer.weight))
print(torch.equal(before, net(torch.ones(1, 64))))
count = lambda ps: sum(p.numel() for p in ps)
print(count(p for p in net.parameters() if p.requires_grad), "of", count(net.parameters()), "learn")
parametrize.remove_parametrizations(net.inp, "weight")           # bake it in
```
```text
True
2344 of 21554 learn
```

For language models use the `peft` library. It does the same, and handles saving, merging and models in 4 bits.

<details class="walk" id="walk-lora" data-walk="kd/lora"><summary>LoRA: train a thin correction beside a frozen weight</summary></details>

## Where to find them

`torchvision.models` has pictures, with weights that know how they want their input: `weights.transforms()`. Use exactly that, or everything is slightly off and nobody says so. `timm` has over a thousand more. For language, `transformers` with `from_pretrained`. What to choose, and what the sizes mean, is in the [models guide](https://divine-benevolence.github.io/models/).
