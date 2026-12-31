---
title: The loop
dek: Record, measure, wipe, play back, adjust. Every model in the world is trained by these five lines, and everything else in the loop is there to find out early that something went wrong.
quiz:
  - q: "Training loss falls, test loss rises. What is it called and what do you do?"
    a: "Overfitting. The net learns the examples by heart. More data or augmentation helps most, then a smaller net, weight decay or dropout. And keep the weights from the best round, not from the last."
  - q: "You want a batch of 512 and only 128 fit. How do you do it?"
    a: "Play back four times and adjust once. Divide each loss by 4, so that the sum becomes an average. With BatchNorm it is not quite the same, because its averages still come from 128."
  - q: "What must be in a checkpoint besides the weights?"
    a: "The state of the optimizer and the scheduler, the number of the step, and if you want the same run again, the state of the dice and of the loader. Without Adam's memory the loss jumps after the restart."
ten: |
  How do you learn to throw a ball into a basket? You throw. You see that it went too far. You think about what your arm did. You throw a little less hard. And again, a thousand times.

  A computer learns in the same way: try, look how wrong it was, find out what to blame, change it a little. Not a lot, only a little, or you overshoot on the other side.
try: "Throw a crumpled paper into a bin ten times, and after each throw say aloud: too far, too short, left or right. Then change only one thing a tiny bit. Then try it with big changes. Which way gets better sooner?"
src: [torch-optim, torch-amp-recipes, clip-paper, torch-serialization, early-stopping, recipe]
---
```python
from digits import Net, x, y, train, test, accuracy
import torch
torch.manual_seed(0)
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=0.01)

for round in range(5):
    for ix in torch.randperm(1437).split(64):
        said = net(x[ix])                                      # record
        loss = torch.nn.functional.cross_entropy(said, y[ix])  # measure
        opt.zero_grad()                                        # wipe
        loss.backward()                                        # play back
        opt.step()                                             # adjust
    print(f"round {round + 1}: {accuracy(net):.1%} of the test pictures right")
```
```text
round 1: 86.7% of the test pictures right
round 2: 91.7% of the test pictures right
round 3: 93.1% of the test pictures right
round 4: 90.6% of the test pictures right
round 5: 93.9% of the test pictures right
```

That is a complete training. It takes about a second and reads the digits of people it has never seen.

## The order matters

<div class="lab" data-lab="order"></div>

And what if one line is missing? The most common one is `zero_grad`. These two runs were real, with the same start, the same pictures and simple gradient descent:

<div class="lab" data-lab="nowipe"></div>

For a while it even looks better, because the old gradients push along. Then the pushes from ten rounds ago take over.

## Practice and exam

Test on pictures the net has not learned from. Otherwise you measure its memory.

```python
import torch
from digits import x, y, test
@torch.no_grad()                         # nothing to record
def check(net):
    net.eval()                           # exam: no dropout, remembered averages
    said = net(x[test])
    net.train()                          # and back to practice
    return (said.argmax(1) == y[test]).float().mean().item()

from digits import Net, fit
torch.manual_seed(0)
print(f"{check(Net()):.1%} before, {check(fit(Net())):.1%} after 20 rounds")
```
```text
4.7% before, 96.7% after 20 rounds
```

Before the training it guesses. With ten digits, one in ten is right by luck. If your new net starts far better or worse than chance, look for a mistake.

<div class="lab" data-lab="curves"></div>

## When it does not fit

A large batch gives a steadier gradient and needs more memory. You can have the first without the second, because `backward` adds up:

```python
import torch
from torch.nn.functional import cross_entropy as ce
from digits import Net, x, y
torch.manual_seed(0); net = Net()

ce(net(x[:256]), y[:256]).backward()
whole = net.inp.weight.grad.clone(); net.zero_grad()

for ix in torch.arange(256).split(64):               # four small ones
    (ce(net(x[ix]), y[ix]) / 4).backward()
print(torch.allclose(whole, net.inp.weight.grad, atol=1e-7))
```
```text
True
```

This is **gradient accumulation**. Leave out the `/ 4` and you have a step four times as large.

<details class="walk" id="walk-accum" data-walk="train/accum"><summary>Gradient accumulation and clipping: a large batch in small pieces</summary></details>

## One bad batch

Now and then a batch gives a huge gradient, and one step throws away an hour of learning. So limit the length of the gradient before you adjust:

```python
import torch
from digits import Net, x, y
net = Net()
torch.nn.functional.cross_entropy(net(x[:64] * 50), y[:64]).backward()  # a broken batch
size = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
after = torch.nn.utils.get_total_norm([p.grad for p in net.parameters()])
print(f"length {size:.1f}, cut to {after:.1f}")
```
```text
length 27.7, cut to 1.0
```

The direction stays, only the length is cut. Write down the length before cutting, too. It is the best early sign of trouble there is.

## Keep going after a crash

```python
import torch
from digits import Net
net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1000)
step = 300

torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "step": step, "dice": torch.get_rng_state()}, "last.pt")

old = torch.load("last.pt")
net.load_state_dict(old["net"]); opt.load_state_dict(old["opt"]); sched.load_state_dict(old["sched"])
torch.set_rng_state(old["dice"])
print("going on at step", old["step"])
```
```text
going on at step 300
```

Write to a new file and rename it when it is complete. A crash while saving would otherwise take the only copy with it. Keep two: the last one and the best one.

## Before you start the long run

1. Is the loss at the start what chance would give? For ten classes that is ln 10 = 2.30.
2. Can it learn five examples by heart? If not, something is broken, and no amount of data will help.
3. Does the loss get worse if you feed noise? If not, the net does not look at the data.
4. Does the test run through? It would be a pity to find out after the first eight hours.

[Chapter 8](17_debugging.md) goes on from here.
