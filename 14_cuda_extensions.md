---
title: Your own operation
dek: Now and then you need an operation that does not exist. There are four ways to add one, from ten minutes to two weeks. Start at the easy end.
quiz:
  - q: "Your loop over a tensor is slow. What do you try before C++?"
    a: "Write it with existing operations. If that needs many of them, let torch.compile join them. Only a loop where each step needs the last one is a real case for your own code."
  - q: "Your C++ operation works, but backward fails. What is missing?"
    a: "PyTorch cannot look into your code, so it does not know the way back. Give it one with `register_autograd`."
  - q: "What does the fake version of an operation do?"
    a: "It only says what shape and type the answer will have. The compiler and export need that, because they plan without real numbers."
ten: |
  You have a box of bricks and want to build a car. First you try with what is there. Usually it works. If not, you glue two bricks together. Only if that is not enough, you carve a new one from wood. That takes long, and it must fit exactly on the others.

  With computers it is the same. Making your own part is exciting, but first look carefully whether the box already has it.
try: "Build a bridge from things on your desk. No scissors, no glue. What did you use that was never meant for it?"
src: [torch-custom-op, torch-cpp-ext, triton, pybind, pytorch-ops, nanobind]
---
Our example: a running average that remembers. Each result needs the one before, so it cannot be written as one normal operation:

`out[t] = 0.9 · out[t−1] + 0.1 · x[t]`

## Four ways

| Way | Effort | When |
| --- | --- | --- |
| Combine existing operations | minutes | Always try this first |
| `torch.compile` joins them | one line | Many small steps, place by place |
| A `torch.autograd.Function` in Python | an hour | You know a better way back than the tape does |
| C++, CUDA or Triton | days | A loop that nothing else can express, or a library that exists already |

## In C++

Here is the whole thing. `load_inline` compiles it while your program runs, which is fine for trying out.

```python
# timed
import torch, time
from torch.utils.cpp_extension import load_inline

load_inline("mine", r'''
#include <torch/extension.h>
torch::Tensor smooth(const torch::Tensor& x, double a) {
  TORCH_CHECK(x.dim() == 1 && x.dtype() == torch::kFloat, "one row of float32, please");
  auto y = torch::empty_like(x);
  auto in = x.accessor<float, 1>(); auto out = y.accessor<float, 1>();
  float last = 0;
  for (int64_t t = 0; t < x.size(0); ++t) out[t] = last = a * last + (1 - a) * in[t];
  return y;
}
TORCH_LIBRARY(mine, m) { m.def("smooth(Tensor x, float a) -> Tensor"); }
TORCH_LIBRARY_IMPL(mine, CPU, m) { m.impl("smooth", &smooth); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
''')
smooth = torch.ops.mine.smooth

def slow(x, a):
    out, last = [], 0.0
    for v in x: last = a * last + (1 - a) * v; out.append(last)
    return torch.stack(out)

x = torch.rand(10_000)
for name, f in (("Python", slow), ("C++", smooth)):
    t = time.perf_counter(); y = f(x, 0.9); print(f"{name:6} {(time.perf_counter() - t) * 1e3:.2f} ms")
print("same:", torch.allclose(slow(x, 0.9), smooth(x, 0.9), atol=1e-6))
```
```text
Python 59.81 ms
C++    0.35 ms
same: True
```

Measured on one core of a 2.3 GHz Xeon. Compiling takes far longer than one run in Python, so this pays only if you call it often.

`TORCH_LIBRARY` gives the operation a name and says what goes in and out. `TORCH_LIBRARY_IMPL` says who does the work on which device. You can add a line for `CUDA` later, and nobody who uses it has to change anything. That is the **dispatcher**: one name, several workers.

<div class="lab" data-lab="dispatch"></div>

## Tell PyTorch the rest

Your operation is a black box. Two things have to be said by you: how the way back goes, and what comes out if there are no real numbers.

```python
import torch

@torch.library.custom_op("mine::smooth", mutates_args=())
def smooth(x: torch.Tensor, a: float) -> torch.Tensor:
    y = torch.empty_like(x); last = 0.0                      # your fast code goes here
    for t in range(len(x)): last = a * last + (1 - a) * x[t]; y[t] = last
    return y

@smooth.register_fake                                       # shape and type, no numbers
def _(x, a): return torch.empty_like(x)

def back(ctx, g):                                    # the same thing from the other end
    return smooth(g.flip(0), ctx.a).flip(0), None
def note(ctx, inputs, output): ctx.a = inputs[1]           # what the way back must know
smooth.register_autograd(back, setup_context=note)

x = torch.rand(6, dtype=torch.float64, requires_grad=True)
print(torch.autograd.gradcheck(lambda x: smooth(x, 0.9), (x,)))
print(torch.library.opcheck(smooth, (x, 0.9))["test_faketensor"])
```
```text
True
SUCCESS
```

A smoothing that runs forwards has a way back that runs backwards. It is the same operation on the flipped row, and `gradcheck` confirms it by pushing each number a little.

## On a card

The structure stays the same. Only the worker changes: a kernel in CUDA C++, started for thousands of positions at once. Kernels, blocks and shared memory are explained in the [NVIDIA guide](https://divine-benevolence.github.io/nvidia/), and PyTorch builds such a file with `CUDAExtension` in place of `CppExtension`.

Often **Triton** is enough. It is Python that describes what happens to one tile of data, and it takes care of the rest. `torch.compile` writes Triton itself, so you can look at what it made: `TORCH_LOGS=output_code`.

## For others

If the operation is to be installed by others, compile it once in advance: a `setup.py` with `CppExtension` and `BuildExtension`. A compiled extension fits one version of PyTorch. After an update, build it again. That is the price, and a good reason to look twice at the first two rows of the table above.
