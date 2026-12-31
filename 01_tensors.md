---
title: Tensors
dek: A tensor is one long row of numbers and a small note that says how to read it. Most surprises come from changing the note and believing you changed the numbers.
quiz:
  - q: "x has the shape [3, 4]. What does x.sum(dim=0) return?"
    a: "Four numbers. The axis you name is the one that disappears, so the three rows are added up and the four columns stay."
  - q: "You write y = x[0] and then y[2] = 9. Did x change?"
    a: "Yes. A slice is a view: the same memory with another note. Use `x[0].clone()` if you want your own copy."
  - q: "a has the shape [64], b has [64, 1]. What is the shape of a - b?"
    a: "[64, 64]. The shapes are compared from the right, and lengths of 1 are stretched. No error, only a wrong loss. It is one of the most common silent bugs."
ten: |
  Imagine a long row of beads on a string. You can tell a friend: read them in rows of four. Or: read them in rows of two. The beads stay where they are. Only your instruction is new.

  That is what the computer does with pictures. All dots of a picture lie in one long row, and a small note says how wide a line is. Turning the picture on its side takes no time at all, because only the note is written again.
try: "Write the numbers 0 to 11 on small papers and lay them in one long row. Now read them as 3 rows of 4, without moving them. Then read out the columns. How many papers do you jump over each time?"
src: [torch-tensor, torch-views, torch-broadcast, torch-types, einsum-docs, ezyang-internals]
---
A picture of a handwritten digit, 8 by 8 dots. To PyTorch it is 64 numbers in a row, and a note: *read this as 8 rows of 8*.

```python
from digits import x, y
print(x.shape, x.dtype)              # all pictures at once
one = x[0].reshape(8, 8)
print(y[0].item())
print((one * 9).int())
```
```text
torch.Size([1797, 64]) torch.float32
6
tensor([[0, 0, 0, 5, 7, 0, 0, 0],
        [0, 0, 4, 7, 6, 1, 0, 0],
        [0, 0, 9, 1, 1, 0, 0, 0],
        [0, 1, 7, 0, 0, 0, 0, 0],
        [0, 2, 7, 0, 3, 5, 1, 0],
        [0, 1, 8, 7, 6, 5, 6, 0],
        [0, 0, 5, 9, 2, 2, 7, 0],
        [0, 0, 0, 5, 8, 7, 5, 0]], dtype=torch.int32)
```

We will use these pictures through the whole guide. They come with scikit-learn, and [`digits.py`](https://github.com/divine-benevolence/pytorch-essentials/blob/main/code/digits.py) loads them in five lines.

## Three things make a tensor

**Shape** says how many numbers lie along each axis. **dtype** says how each number is written down. **device** says in whose memory they lie. Nearly every error message you will ever see is about one of these three.

```python
import torch
a = torch.tensor([1, 2, 3])          # whole numbers
b = torch.tensor([1., 2., 3.])       # decimals
print(a.dtype, b.dtype, (a + b).dtype, (a / 2).dtype)
print(b.element_size(), "bytes each,", b.nbytes, "in total, on the", b.device)
```
```text
torch.int64 torch.float32 torch.float32 torch.float32
4 bytes each, 12 in total, on the cpu
```

| dtype | Bytes | Use it for |
| --- | --- | --- |
| `float32` | 4 | The normal case |
| `bfloat16` | 2 | Training and running large models ([chapter 13](12_mixed_precision.md)) |
| `float16` | 2 | The same on older cards, with care |
| `int64` | 8 | Labels and word numbers. The default for whole numbers |
| `uint8` | 1 | Pictures on disk |
| `bool` | 1 | Masks |

NumPy uses `float64` by default. If you bring such an array over, everything it touches grows to twice the size, or fails with *expected Float but found Double*. So write `torch.from_numpy(a).float()`.

## The note

Memory has no rows and columns. The note is called **strides**: how many places to jump for the next row, and how many for the next column. Change it here and watch what happens to the row of numbers below. Mostly nothing.

<div class="lab" data-lab="strides"></div>

An operation that only writes a new note gives you a **view**. It costs nothing, and it shares its numbers with the original.

```python
import torch
x = torch.arange(12).reshape(3, 4)
t = x.T
print(x.stride(), t.stride(), t.is_contiguous())
t[0, 1] = 99                         # write into the turned one
print(x[1])                          # and look at the original
try:
    t.view(12)
except RuntimeError as e:
    print(str(e).split(".")[0])
print(t.reshape(12)[:4])             # copies, because it has to
```
```text
(4, 1) (1, 4) False
tensor([99,  5,  6,  7])
view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces)
tensor([ 0, 99,  8,  1])
```

A rule to remember: slices, `T`, `permute`, `expand`, `unsqueeze` are views. A list of numbers or a mask in the brackets copies. `reshape` gives a view if it can and a copy if it must. If your code depends on which of the two you get, write `view` or `clone` and say what you mean.

## Shapes that stretch

You may add a row of 4 to a table of 3 by 4. PyTorch lines the shapes up **from the right**. Two lengths fit if they are equal, or if one of them is 1. A 1 is stretched without copying. This is **broadcasting**.

<div class="lab" data-lab="broadcast"></div>

It saves a lot of code and hides a famous mistake:

```python
import torch
said  = torch.tensor([1., 2., 3.])           # shape [3]
truth = torch.tensor([[1.], [2.], [3.]])    # shape [3, 1], from a table with one column
print((said - truth).shape)
print(((said - truth) ** 2).mean())          # all three were right
```
```text
torch.Size([3, 3])
tensor(1.3333)
```

Nothing is wrong, says the computer. The loss is not zero, says the number. When a loss does not want to go down, print the shapes of both sides first.

<details class="walk" id="walk-strides" data-walk="sys/strides"><summary>Strides and broadcasting: a tensor is a list and a rule</summary></details>

## Changing the shape

| You want | Write |
| --- | --- |
| Other line breaks | `x.reshape(6, 2)`, and `-1` for a length it should work out |
| The axes in another order | `x.permute(2, 0, 1)` |
| A new axis of length 1 | `x[:, None]` or `x.unsqueeze(1)` |
| Join along an axis | `torch.cat([a, b])` |
| Pile up as a new axis | `torch.stack([a, b])` |
| Multiply along a letter | `torch.einsum("bij,bjk->bik", a, b)` |

`reshape` and `permute` can give the same shape and quite different contents. If a picture comes out as noise, one was used in place of the other.

```python
import torch
x = torch.arange(6).reshape(2, 3)
print(x.reshape(3, 2).tolist())      # reads on, new line breaks
print(x.permute(1, 0).tolist())      # rows become columns
```
```text
[[0, 1], [2, 3], [4, 5]]
[[0, 3], [1, 4], [2, 5]]
```

`einsum` is worth ten minutes. You name each axis with a letter. A letter that stands on both sides of the comma is matched, and a letter missing on the right is summed. After that you no longer need to remember which of five functions multiplies batches of matrices.

## Another device

Everything you compute with has to lie in the same memory. Ask once at the start where you are, and pass it on:

```python
import torch
device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device("cpu")
x = torch.zeros(2, 3, device=device)         # made there, not carried there
print(x.device)
```
```text
cpu
```

`torch.accelerator` means whatever card there is, from NVIDIA, AMD, Apple or Intel. Carrying a batch over costs time. [Chapter 4](04_data_loading.md) shows how to do it while the card is busy with something else.

## Two habits

**Do not loop over a tensor in Python.** One operation on a million numbers is one call. A million operations on one number are a million calls.

```python
# timed
import torch, time
x = torch.rand(100_000)
t = time.perf_counter(); s = 0.0
for v in x: s += v * v
slow = time.perf_counter() - t
t = time.perf_counter(); s = (x * x).sum(); fast = time.perf_counter() - t
print(f"loop {slow * 1e3:.0f} ms, one operation {fast * 1e6:.0f} µs")
```
```text
loop 221 ms, one operation 226 µs
```

Measured on one core of a 2.3 GHz Xeon. Your numbers will differ, the gap will not.

**Do not ask for single numbers all the time.** `x.item()`, `print(x)` and `if x > 0` need the value now. On a graphics card that means: stop, finish everything, and carry one number across. In a training loop do it every hundredth step.

All the operations you meet here, and fifty more, hang on the [Op Wall](ops.md) with what goes in and what comes out.
