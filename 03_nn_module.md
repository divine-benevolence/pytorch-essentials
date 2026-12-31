---
title: Modules
dek: A module is a box with numbers in it and a way to use them. Its real job is bookkeeping, and most bugs with modules are numbers it does not know about.
quiz:
  - q: "You keep your layers in a normal Python list. The net runs, the loss does not move. Why?"
    a: "The module never saw them. They are not in `parameters()`, so the optimizer does not touch them, and `.to(device)` leaves them behind. Use `nn.ModuleList`."
  - q: "What belongs in a buffer and not in a parameter?"
    a: "Numbers that the net needs and must not learn: a mask, a table of positions, the running average of a BatchNorm. They move with `.to()` and are saved, and the optimizer leaves them alone."
  - q: "Why do you write net(x) and not net.forward(x)?"
    a: "The brackets also run the hooks. Tools for profiling, for sharding a model over many cards and for looking inside all hang on them. `forward` alone skips them without a word."
ten: |
  A lunch box has a sandwich, an apple and a little box with nuts inside. If somebody asks what is in your lunch, you open the box, and the box in the box, and say everything.

  A module is such a box, with numbers in place of food. When the computer wants to improve the numbers, it asks the box for all of them. If you kept your apple in your pocket, it is not on the list, and nobody will ever make it better.
try: "Ask somebody in your family to pack a bag with a bag in it. Now write a list of everything inside, with the path to it, such as: bag, side pocket, key. This is exactly how PyTorch names its numbers."
src: [torch-module, torch-module-notes, kaiming, batchnorm, dropout, torch-safe-load]
---
Here is the whole net of this guide. It reads 64 dots and gives ten scores.

```python
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.inp = nn.Linear(64, hidden)
        self.out = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.out(torch.relu(self.inp(x)))

net = Net()
for name, p in net.named_parameters():
    print(f"{name:11} {str(list(p.shape)):9} {p.numel():5}")
print(sum(p.numel() for p in net.parameters()), "in total")
```
```text
inp.weight  [32, 64]   2048
inp.bias    [32]         32
out.weight  [10, 32]    320
out.bias    [10]         10
2410 in total
```

You never made a list. When you write `self.inp = …`, the module notices that this is a layer and signs it in under that name. Inside the layer it was the same with `weight` and `bias`. So every number in a large model has a path, like a file in folders.

## What it knows and what it does not

<div class="lab" data-lab="signin"></div>

| You have | Put it in | Learns | Moves and is saved |
| --- | --- | --- | --- |
| A weight | `nn.Parameter` | yes | yes |
| A fixed table, a mask | `self.register_buffer("mask", m)` | no | yes |
| Several layers in a row | `nn.Sequential` | yes | yes |
| Layers you loop over | `nn.ModuleList`, `nn.ModuleDict` | yes | yes |
| A normal list or tensor | nowhere | no | **no** |

## What a layer does

`nn.Linear(64, 32)` multiplies by a table and adds a row: `x @ weight.T + bias`. It only looks at the last axis. Anything in front is a crowd that is treated one by one, so the same layer takes `[64]`, `[128, 64]` and `[8, 50, 64]`.

After two linear layers in a row you have gained nothing, because two tables multiplied are one table. Between them there has to be something with a bend. `relu` is the simplest: below zero it says zero.

```python
import torch
from torch import nn
torch.manual_seed(0)
a, b = nn.Linear(4, 8, bias=False), nn.Linear(8, 3, bias=False)
x = torch.randn(5, 4)
one = x @ (b.weight @ a.weight).T
print(torch.allclose(b(a(x)), one, atol=1e-6))          # two layers, one table
print(torch.allclose(b(a(x).relu()), one, atol=1e-6))   # with a bend in between
```
```text
True
False
```

<details class="walk" id="walk-norm" data-walk="lm/norm"><summary>LayerNorm, RMSNorm and BatchNorm: over which numbers is the mean taken?</summary></details>

## Practice and exam

Two kinds of layers behave differently while learning. **Dropout** loses numbers at random, so that the net does not lean on a single one. **BatchNorm** uses the average of the batch at hand, and in the exam an average it has remembered.

<div class="lab" data-lab="mode"></div>

`net.train()` and `net.eval()` switch every box inside. If you forget `eval()`, your test result is worse and different each time. If you forget to go back, the training quietly loses its dropout.

## The first numbers

All zeros would be a bad start, because then every neuron of a layer computes the same and learns the same for ever. Too large, and the numbers explode from layer to layer. PyTorch gives you sensible dice. If you want your own, walk through the boxes:

```python
import torch
from torch import nn

def start(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)

for how in ("PyTorch's own", "Kaiming"):
    torch.manual_seed(0)
    net = nn.Sequential(*[l for _ in range(20) for l in (nn.Linear(256, 256), nn.ReLU())])
    if how == "Kaiming": net.apply(start)
    print(f"{how:14} spread after 20 layers: {net(torch.randn(64, 256)).std():.2g}")
```
```text
PyTorch's own  spread after 20 layers: 0.022
Kaiming        spread after 20 layers: 0.63
```

Twenty layers without any help, and with the usual start hardly anything is left of the signal. That is why deep nets have normalization and shortcuts, which you meet in [chapter 9](08_cnns.md). For our two layers it does not matter.

## Looking inside

A **hook** is a function that is called when a layer has done its work. You can look at anything without touching the model:

```python
import torch
from digits import Net, x
net = Net(); seen = {}
def look(m, inp, out): seen["dead"] = (out <= 0).float().mean().item()
h = net.inp.register_forward_hook(look)
net(x[:256])
print(f"{seen['dead']:.0%} of the answers of layer 1 are cut off by relu")
h.remove()                                              # do not forget it
```
```text
53% of the answers of layer 1 are cut off by relu
```

## Keep it and bring it back

Save the numbers, not the object. `state_dict()` is a plain dictionary from path to tensor.

```python
import torch
from digits import Net, x
a, b = Net(), Net()
torch.save(a.state_dict(), "net.pt")
print(torch.equal(a(x[:9]), b(x[:9])))
print(b.load_state_dict(torch.load("net.pt")))
print(torch.equal(a(x[:9]), b(x[:9])))
```
```text
False
<All keys matched successfully>
True
```

`torch.load` reads only tensors and simple containers unless you say otherwise. Leave it that way: a saved Python object can run any program it likes when it is opened. For sharing weights with others, `safetensors` is the common format.

A model that does not fit into memory twice can be made without numbers and filled afterwards: build it under `with torch.device("meta"):`, then `load_state_dict(state, assign=True)`.
