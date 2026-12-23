---
title: Debugging
dek: The hard bugs in PyTorch give no error. The net trains, a little worse than it should, for a week. Here is an order in which to look, and twelve bugs to practise on.
quiz:
  - q: "What is the first thing to try when a net does not learn?"
    a: "Let it learn a handful of examples by heart. If it cannot bring the loss of five pictures to zero, something is broken, and you have a test that takes two seconds."
  - q: "The loss is nan from step 4,000 on. Where do you look?"
    a: "At step 3,999. Save the length of the gradient at each step. If it grew before, clip it or lower the learning rate. If it came from nowhere, look for a division by zero, a log of zero or one bad example."
  - q: "You set the seed and still get different numbers. Why?"
    a: "The helpers of the loader have dice of their own, some operations on a card add up in a different order each time, and another PyTorch version may draw differently. `use_deterministic_algorithms(True)` tells you about the second."
ten: |
  Your bike does not go well. You could take it apart completely. Or you could lift it up and spin the wheel by hand. If the wheel turns freely, the trouble is somewhere else.

  Good searchers make the problem smaller first. Is it in the front or in the back? Is it there without the bell? With each question half of the bike is out of the game.
try: "Let someone hide a mistake in a drawing or in a tower of bricks that you both know. Find it with as few yes-or-no questions as you can. Good questions cut the rest in half."
src: [recipe, torch-repro, torch-anomaly, torch-debugger, howto-bugs, torch-faq]
---
If PyTorch gives an error, be glad. Read the last line, then the first line that is in your own file, print the shapes there, and you are nearly done. This chapter is about the other kind.

## Make it small

```python
import torch
from digits import Net, x, y
torch.manual_seed(0)
net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=0.01)
few, right = x[:5], y[:5]
for step in range(201):
    loss = torch.nn.functional.cross_entropy(net(few), right)
    if step in (0, 50, 200): print(step, f"{loss:.4f}")
    opt.zero_grad(); loss.backward(); opt.step()
```
```text
0 2.3423
50 0.0023
200 0.0006
```

Five pictures, two hundred steps, and the loss is as good as zero. If your net cannot do this, more data, a better card and a longer night will not help either.

## The order in which to look

1. **The data.** Take a batch from the loader and look at it, with its labels. Is it scaled? Is it mixed? Is the label the right one?
2. **The first loss.** For ten classes about 2.3, which is ln 10. Much more means that the start is wild, much less that the answer is leaking in.
3. **Five by heart.** As above.
4. **The gradients.** Does every weight get one? Is any of them zero or huge?
5. **The switches.** `train`, `eval`, `zero_grad`, learning rate.
6. Only now: the idea itself.

The fourth step in code. It finds frozen, forgotten and cut-off layers in one go:

```python
import torch
from torch import nn
from digits import x, y

class Odd(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(64, 32), nn.Linear(32, 32), nn.Linear(32, 10)
    def forward(self, x):
        h = self.a(x).relu()
        h = h + self.b(h).detach()               # one word too many
        return self.c(h)

net = Odd()
nn.functional.cross_entropy(net(x[:64]), y[:64]).backward()
for name, p in net.named_parameters():
    print(f"{name:9}", "no gradient" if p.grad is None else f"{p.grad.norm():.3f}")
```
```text
a.weight  0.293
a.bias    0.071
b.weight  no gradient
b.bias    no gradient
c.weight  0.202
c.bias    0.132
```

## Not a number

`nan` is what comes out of 0/0 or infinity minus infinity, and it spreads: whatever it touches becomes `nan` too. Ask PyTorch where it began:

```python
import torch
from torch.autograd import detect_anomaly
x = torch.tensor([0.0, 1.0], requires_grad=True)
y = torch.where(x > 0, x.sqrt(), 0.0).sum()     # looks safe
y.backward()
print(x.grad)

x = torch.tensor([0.0, 1.0], requires_grad=True)
safe = torch.where(x > 0, x, 1.0)               # first make it harmless, then compute
torch.where(x > 0, safe.sqrt(), 0.0).sum().backward()
print(x.grad)

import warnings; warnings.simplefilter("ignore")
x = torch.tensor([0.0, 1.0], requires_grad=True)
try:
    with detect_anomaly():
        torch.where(x > 0, x.sqrt(), 0.0).sum().backward()
except RuntimeError as e:
    print(e)
```
```text
tensor([   nan, 0.5000])
tensor([0.0000, 0.5000])
Function 'SqrtBackward0' returned nan values in its 0th output.
```

`where` computes both sides. On the unused side the slope of the root at zero is infinite, and infinite times zero is `nan`. `detect_anomaly` finds the place and makes everything slow, so switch it off afterwards.

## The same dice

```python
import torch
from digits import Net, fit, accuracy
def once(seed):
    torch.manual_seed(seed)
    return accuracy(fit(Net(), rounds=10))
print([f"{once(0):.1%}" for _ in range(2)])
print([f"{once(s):.1%}" for s in range(5)])
```
```text
['93.6%', '93.6%']
['93.6%', '95.6%', '96.9%', '96.7%', '95.0%']
```

With the same seed you get the same net. With other seeds the result moves, by more than many an improvement you can read about. So before you believe that your idea helped, run both versions with a few seeds.

For the last bit of sameness: `torch.use_deterministic_algorithms(True)`, a `generator` and a `worker_init_fn` for the loader, and the same versions of everything. It costs speed. Use it to hunt a bug, not always.

## Twelve bugs

Each of these programs runs without an error. The line below is what it really printed. Find the bad line.

<div class="lab" data-lab="bugs"></div>

There are thirty more traps in [appendix B](appendix_b_pitfalls.md), sorted by what you notice first.

## On a graphics card

- The error is reported later than it happens. Set `CUDA_LAUNCH_BLOCKING=1` and run it again, or run it on the processor, where the messages are better.
- *Device-side assert triggered* is nearly always a label or a word number that is too large for the table.
- If times look too good, you have measured how long it takes to give an order. Wait for the card with `torch.accelerator.synchronize()` before you look at the clock.
