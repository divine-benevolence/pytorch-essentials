---
title: Fewer bits
dek: Most numbers in a net do not need 32 bits. With 16 they take half the space, move twice as fast, and modern cards compute with them far quicker. A few places do need the 32, and autocast knows them.
quiz:
  - q: "Do you need a GradScaler with bfloat16?"
    a: "No. bfloat16 has the same range as float32, so small gradients do not vanish. The scaler is for float16, which cannot write anything between 0 and about 0.00000006."
  - q: "Why do you not simply write model.half() for training?"
    a: "The weights change by tiny amounts. With 16 bits, 1 + 0.0001 is 1 again, and the step is lost. autocast keeps the weights in 32 bits and computes with 16."
  - q: "backward(): inside autocast or outside?"
    a: "Outside. The tape remembers which type each step used and uses the same on the way back."
ten: |
  If you measure how tall you are, centimetres are enough. Nobody needs hairs. Writing it down is quicker with fewer digits, and more of it fits on the page.

  But if you want to see how much you grew since yesterday, centimetres will not do. It would say nothing at all. So computers calculate with short numbers and keep the notebook, where the small changes are added up, in long ones.
try: "Measure how thick one sheet of paper is, with a ruler. You cannot. Now measure a hundred sheets and divide. Where were the small numbers hiding?"
src: [torch-amp, torch-amp-recipes, mp-paper, bf16, torch-tf32, torch-numerics]
---
A decimal number in a computer has two parts. One says how large it is, the other gives its digits. With 16 bits you have to choose where to save.

<div class="lab" data-lab="bits"></div>

**float16** saves on both: nothing above 65,504, nothing tiny. **bfloat16** keeps the range of float32 and has only two or three good digits. For nets the range matters more. That is why bfloat16 won.

```python
import torch
for t in (torch.float32, torch.bfloat16, torch.float16):
    f = torch.finfo(t)
    print(f"{str(t)[6:]:9} largest {f.max:8.3g}  smallest step after 1: {f.eps:.2g}")
print(torch.tensor(1.0, dtype=torch.bfloat16) + 0.003)      # and it was for nothing
print(torch.tensor(300.0, dtype=torch.float16) ** 2)
```
```text
float32   largest  3.4e+38  smallest step after 1: 1.2e-07
bfloat16  largest 3.39e+38  smallest step after 1: 0.0078
float16   largest 6.55e+04  smallest step after 1: 0.00098
tensor(1., dtype=torch.bfloat16)
tensor(inf, dtype=torch.float16)
```

## One line

```python
import torch
from digits import Net, x, y
net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=0.01)
device = "cuda" if torch.cuda.is_available() else "cpu"

with torch.autocast(device, dtype=torch.bfloat16):
    said = net(x[:64])
    loss = torch.nn.functional.cross_entropy(said, y[:64])
loss.backward()                                    # outside
opt.step()
print("weights", net.inp.weight.dtype, "| scores", said.dtype, "| loss", loss.dtype)
print("gradients", net.inp.weight.grad.dtype)
```
```text
weights torch.float32 | scores torch.bfloat16 | loss torch.float32
gradients torch.float32
```

Three kinds of numbers live side by side, and that is the point. Where the heavy multiplying happens, 16 bits. Where numbers are added up, 32: the loss, the weights, the gradients.

| Runs in 16 bits | Runs in 32 bits | Takes what comes |
| --- | --- | --- |
| `@`, `linear`, `conv`, attention | losses, `exp`, `log`, `norm`, sums | `relu`, `+`, `reshape`, `cat` |

You will find old code with `torch.cuda.amp.autocast()`. It still works, with a warning. Write `torch.autocast("cuda", …)`.

## Why the notebook keeps 32 bits

```python
import torch
w32 = torch.tensor(1.0); w16 = torch.tensor(1.0, dtype=torch.bfloat16)
for _ in range(1000):
    w32 += 0.001; w16 += 0.001
print(w32.item(), w16.item())
```
```text
2.000046730041504 1.0
```

A thousand small steps, and the 16-bit weight has not moved. If the learning rate is small, whole layers can stand still like this, and the loss curve looks merely tired.

## If your card only has float16

Cards before 2020 do not compute quickly with bfloat16. With float16 small gradients fall to zero. So multiply the loss by a large number, play back, and divide before you adjust. If something overflowed, skip the step and take a smaller number next time.

```python
import torch
from digits import Net, x, y
net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=0.01)
scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 16)        # "cuda" on a card
for step in range(3):
    with torch.autocast("cpu", dtype=torch.float16):
        loss = torch.nn.functional.cross_entropy(net(x[:64]), y[:64])
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)                                          # before clipping
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update()
print(scaler.get_scale())
```
```text
65536.0
```

The most common mistake here is to clip before `unscale_`. Then you cut a gradient that is 65,536 times too long, and what is left is nothing.

<details class="walk" id="walk-amp" data-walk="qat/amp"><summary>Automatic mixed precision: scale the loss so that small gradients survive</summary></details>

## Two more switches

`torch.set_float32_matmul_precision("high")` lets a card multiply 32-bit tables with fewer digits inside. One line at the top of your program, often a good gain, and rarely a problem.

For **answering only**, you may load the whole model in bfloat16: `model.to(torch.bfloat16)`. Nothing is added up over time there. And you can go further, to 8 and 4 bits: that is [quantization](https://divine-benevolence.github.io/quantization/).
