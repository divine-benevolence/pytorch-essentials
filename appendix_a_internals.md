---
title: Inside PyTorch
dek: You type a plus sign. This page follows it down to the processor and back up, so that the messages, the profiler and the source code make sense.
quiz:
  - q: "Two tensors, one storage. Which of them owns the memory?"
    a: "Both. The memory is counted, and it is given back when the last tensor that uses it is gone. This is why a small slice can hold on to a huge tensor."
  - q: "Why is a plus on two numbers so slow, compared to plain Python?"
    a: "Every call goes all the way down and up: about a microsecond, whatever the size. With a million numbers you do not notice. With one you pay only the way."
ten: |
  You order soup in a restaurant. The waiter writes it down, brings the note to the kitchen, somebody decides which cook can do it, the cook cooks, and the soup comes back to you.

  If you order one spoon of soup at a time, the waiter runs all day. So order a full plate. That is the most important thing to know about how such machines work inside.
try: "Fetch ten things from another room, one by one. Then all at once with a basket. How much of the time was carrying, and how much was walking?"
src: [ezyang-internals, ezyang-dispatcher, pytorch-src, torch-cuda-notes, torch-dispatch, pt2-paper]
---
<div class="lab" data-lab="descent"></div>

## A tensor is small

What Python holds is a thin shell. In it are the shape, the strides, a starting point, the type, and a pointer to a **storage**, which is only a block of bytes. Many tensors can point to the same block.

```python
import torch, sys
big = torch.zeros(1_000_000)
small = big[:3]
print(small.nbytes, "bytes seen,", small.untyped_storage().nbytes(), "bytes held")
print(small.clone().untyped_storage().nbytes(), "after clone")
torch.save(small, "a.pt"); torch.save(small.clone(), "b.pt")
import os; print(os.path.getsize("a.pt") > 1000 * os.path.getsize("b.pt"))
```
```text
12 bytes seen, 4000000 bytes held
12 after clone
True
```

Three numbers, and a file of four megabytes. If you save slices, clone them first.

## The dispatcher

`x + y` may have to record something, switch the type, talk to other cards, and in the end compute on a processor or a card. For each operation there is a table with a row for each of these jobs, in fixed order. The call goes through them one after the other, each does its part and passes it on. You can step in between:

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from digits import Net, x, y

class Listen(TorchDispatchMode):
    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        print(op); return op(*args, **(kwargs or {}))

net = Net()
with Listen():
    torch.nn.functional.cross_entropy(net(x[:4]), y[:4]).backward()
```
```text
aten.slice.Tensor
aten.t.default
aten.addmm.default
aten.relu.default
aten.detach.default
aten.t.default
aten.addmm.default
aten.slice.Tensor
aten._log_softmax.default
aten.detach.default
aten.nll_loss_forward.default
aten.ones_like.default
aten.nll_loss_backward.default
aten.detach.default
aten._log_softmax_backward_data.default
aten.t.default
aten.mm.default
aten.t.default
aten.mm.default
aten.t.default
aten.sum.dim_IntList
aten.view.default
aten.detach.default
aten.t.default
aten.detach.default
aten.detach.default
aten.threshold_backward.default
aten.t.default
aten.mm.default
aten.t.default
aten.sum.dim_IntList
aten.view.default
aten.detach.default
aten.t.default
aten.detach.default
```

This is what really ran, forwards and back. There is no `linear` in it: it was taken apart on the way. The transposes before the matrix products are there because the weights are stored as `[out, in]`.

This door is how profilers, the exporter, DTensor and tools for counting work are made.

## Planning without numbers

A tensor on the device `meta` has everything but the content. You can run a whole model with it and learn all shapes, without memory and in no time:

```python
import torch
from torch import nn
with torch.device("meta"):
    net = nn.TransformerEncoderLayer(4096, 32, 16384, batch_first=True)
    out = net(torch.empty(8, 2048, 4096))
print(out.shape, out.device, f"{sum(p.nbytes for p in net.parameters()) / 1e9:.2f} GB, if it were real")
```
```text
torch.Size([8, 2048, 4096]) meta 0.81 GB, if it were real
```

## Memory on a card

Asking the driver for memory is slow. So PyTorch asks for large blocks, cuts them up, and keeps what you give back for next time. That is why other programs show more memory in use than you have tensors. If the pieces no longer fit together, there is enough free and still none in one piece.

## Orders and answers

On a card, `x + y` returns before anything was computed. Your order goes into a queue, called a **stream**, and Python hurries on. It only stops when you want to know a number. Therefore:

- A clock around an operation measures giving the order. Call `torch.cuda.synchronize()` first.
- An error appears later, at some innocent line.
- `print(loss)` in each step makes the fast queue pointless.

## Reading the source

| You want | Look in |
| --- | --- |
| The list of all operations | `aten/src/ATen/native/native_functions.yaml` |
| The way back of each of them | `tools/autograd/derivatives.yaml` |
| The code for processor and card | `aten/src/ATen/native/cpu`, `…/cuda` |
| Modules, optimizers | `torch/nn/modules`, `torch/optim`. Readable Python. Start here |
| The compiler | `torch/_dynamo`, `torch/_inductor` |

`derivatives.yaml` is a good evening's reading: several hundred operations, and next to each one line of mathematics.
