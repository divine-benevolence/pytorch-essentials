---
title: Autograd, the tape
dek: While you compute, PyTorch keeps a record. When you say backward, it plays the record from the end and tells every number how much it had to do with the result.
quiz:
  - q: "You call loss.backward() twice on the same loss. What happens?"
    a: "An error: the tape was thrown away after the first time, to save memory. If you need it again, say `retain_graph=True` the first time. If you did not mean to do it twice, you have probably kept something from the last round on the tape."
  - q: "Why must you clear the gradients in every round?"
    a: "backward adds to what is already in `.grad`. That is on purpose, because a weight that is used in two places must collect from both. But nobody tells it when a new round begins."
  - q: "What is the difference between model.eval() and torch.no_grad()?"
    a: "eval changes how some layers behave, such as dropout. no_grad stops the recording. They have nothing to do with each other, and for testing you want both."
ten: |
  You bake a cake with a friend, and it is too sweet. Whose fault is it? If you wrote down every step, you can go through your notes from the end: the icing made it sweeter, and the icing had three spoons of sugar. So next time take two.

  PyTorch writes such notes while it computes. Then it reads them backwards and tells every number: if you had been a little larger, the result would have been so much better or worse.
try: "Build something in seven steps with bricks and write each step on a card. Now take it apart by reading the cards from the last to the first. Would it work in any other order?"
src: [torch-autograd, torch-autograd-notes, autodiff-survey, torch-custom-fn, torch-checkpoint, torch-func]
---
You have a net with 2,410 numbers and a loss, one number that says how wrong it is. For each of the 2,410 you want to know: if I turn this one up a little, does the loss go up or down, and how much? That is the **gradient**. Working it out by hand would be a week of algebra. PyTorch gets it by keeping a record.

## Record, then play back

Say of a tensor that it wants a gradient, and from then on every operation that touches it is written down.

<div class="lab" data-lab="tape"></div>

The same in code:

```python
import torch
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x, truth = 3.0, 5.0
said = w * x + b
loss = (said - truth) ** 2
print(loss, loss.grad_fn.name())
loss.backward()
print(w.grad, b.grad)
```
```text
tensor(4., grad_fn=<PowBackward0>) PowBackward0
tensor(12.) tensor(4.)
```

Check it by hand: the answer is 2 too high, squared is 4, and the slope of a square is twice the error, also 4. `w` was multiplied by 3 on the way, so its share is 4 × 3 = 12.

The record hangs on the result, in `grad_fn`. Each entry knows the ones before it:

```python
import torch
w = torch.randn(3, requires_grad=True)
loss = (w * 2).relu().sum()
f = loss.grad_fn
while f:
    print(f.name())
    f = f.next_functions[0][0] if f.next_functions else None
```
```text
SumBackward0
ReluBackward0
MulBackward0
torch::autograd::AccumulateGrad
```

The last entry, `AccumulateGrad`, is the end of the tape: here the gradient is put into `w.grad`. Numbers like `w`, which you made and did not compute, are called **leaves**. Only they get a `.grad`. For anything in between, ask with `h.retain_grad()` before you play back.

## Shares are added

If a number is used twice, it had two chances to do damage. Both shares count.

```python
import torch
w = torch.tensor(3.0, requires_grad=True)
(w * 2 + w * w).backward()           # 2 from the left, 2 · 3 from the right
print(w.grad)
(w * 5).backward()                   # a new round, and nobody has wiped
print(w.grad)
```
```text
tensor(8.)
tensor(13.)
```

This is right and useful, and it is also the reason why every training loop has a line that sets the gradients to nothing. Leave it out and you steer with the sum of all past rounds. [Chapter 5](05_training_loop.md) shows how that ends.

<details class="walk" id="walk-backprop" data-walk="train/backprop"><summary>Backpropagation through two layers, number by number</summary></details>

<details class="walk" id="walk-autodiff" data-walk="sys/autodiff"><summary>Forward and reverse mode: two ways through the same graph</summary></details>

## When not to record

A record costs memory: to play back a multiplication, you need the numbers that were multiplied. So switch it off when you only want answers.

| You write | It means |
| --- | --- |
| `with torch.no_grad():` | Do not record in here |
| `with torch.inference_mode():` | The same, stricter and a little faster. The results may never go on a tape later |
| `x.detach()` | These numbers, without their past |
| `w.requires_grad_(False)` | This one is frozen ([chapter 12](11_transfer_learning.md)) |

The classic leak: you want the average loss and write `total += loss`. Now `total` holds on to the record of every round, and memory grows until it is full. Write `total += loss.item()`, or `loss.detach()` on a card, so that it need not stop.

## Writing over what the tape needs

Operations with an underscore at the end, such as `x.relu_()`, write into the same memory. If an entry on the tape still needed the old numbers, playing back would give nonsense. PyTorch counts the versions and refuses:

```python
import torch
w = torch.ones(3, requires_grad=True)
h = w.exp()                          # its gradient is h itself
h.add_(1)                            # and now h is something else
try:
    h.sum().backward()
except RuntimeError as e:
    print(str(e).split(";")[0][:150])
```
```text
one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [3]], which is output 0 of Exp, is
```

If you see this message, take the underscore away. It saves little memory anyway.

## Your own entry

Sometimes the true gradient is no use. Rounding is flat everywhere, with a jump here and there, so its gradient is zero and nothing learns. The trick: on the way back, act as if rounding had not happened. It is called the **straight-through estimator**, and training for small numbers ([Quantization](https://divine-benevolence.github.io/quantization/)) rests on it.

```python
import torch
class Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.round()
    @staticmethod
    def backward(ctx, g): return g              # pass it on as it came

x = torch.tensor([0.2, 1.7], requires_grad=True)
x.round().sum().backward();      print("true    ", x.grad); x.grad = None
Round.apply(x).sum().backward(); print("straight", x.grad)
```
```text
true     tensor([0., 0.])
straight tensor([1., 1.])
```

Shorter, with the same effect: `x + (x.round() - x).detach()`. Read it slowly, it is worth it.

If you write a backward of your own, let PyTorch check it against tiny pushes of the input: `torch.autograd.gradcheck(f, inputs)`, with `float64`.

## A million gradients at once

`backward` starts from one number. What if you want a gradient for each picture of a batch? You could loop. Or say it for one picture and let `vmap` do the rest:

```python
import torch
from torch.func import functional_call, grad, vmap
from digits import Net, x, y

net = Net(); p = dict(net.named_parameters())
def loss(p, xi, yi):
    return torch.nn.functional.cross_entropy(functional_call(net, p, (xi[None],)), yi[None])

g = vmap(grad(loss), in_dims=(None, 0, 0))(p, x[:64], y[:64])
print(g["inp.weight"].shape)                  # one gradient for each of the 64 pictures
```
```text
torch.Size([64, 32, 64])
```

`torch.func` also has `jacrev`, `jvp` and `hessian`. The idea behind all of them is in the [mathematics guide](https://divine-benevolence.github.io/math/chapters/part-h-math-for-ai/26-matrix-calculus-autodiff.html).
