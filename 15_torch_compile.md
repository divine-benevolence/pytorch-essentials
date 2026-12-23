---
title: torch.compile
dek: Normally Python gives one order after another. torch.compile watches once, writes the orders down, joins what belongs together and runs that. One line, and mostly it just works. This chapter is about the times it does not.
quiz:
  - q: "The first call takes half a minute. Is something broken?"
    a: "No, it is compiling. Measure from the second call on. For a script that runs for ten seconds it is not worth it."
  - q: "It compiles again and again during training. What do you look for?"
    a: "Something that changes from step to step: the size of the last batch, sentences of different length, or an option that you pass in. Set `TORCH_LOGS=recompiles` and it tells you which."
  - q: "What is a graph break?"
    a: "A place where the recorder has to stop, because it needs a real number to go on: `if x.sum() > 0`, `print(x)`, `.item()`. It works, but in two pieces, with Python in between."
ten: |
  Someone calls out a recipe to you: take an egg. Crack it. Take another egg. Crack it. Take a bowl. You run back and forth all the time.

  If you read the whole recipe first, you take both eggs and the bowl at once. Reading takes a minute. But if you bake the same cake a hundred times, that minute is nothing. If you bake once, you might as well start.
try: "Let someone call out ten things to fetch, one after the other. Then do it again with the full list in your hand. Time both, and count the reading as well."
src: [torch-compile, pt2-paper, torch-compile-trouble, torch-cond, ezyang-compile, torch-regional]
---
```python
# timed
import torch, time
def f(x): return (x.sin() * x.cos() + x.exp()).tanh()
g = torch.compile(f)
x = torch.rand(5_000_000)

t = time.perf_counter(); g(x); print(f"first call {time.perf_counter() - t:.1f} s")
for name, h in (("one by one", f), ("compiled", g)):
    t = time.perf_counter()
    for _ in range(10): h(x)
    print(f"{name:10} {(time.perf_counter() - t) / 10 * 1e3:.0f} ms")
print("same:", torch.allclose(f(x), g(x), atol=1e-5))
```
```text
first call 0.8 s
one by one 33 ms
compiled   19 ms
same: True
```

This was one core of a 2.3 GHz Xeon. On a graphics card the reasons are the same, the numbers differ.

## What it does

<div class="lab" data-lab="fuse"></div>

Without it, every operation reads all the numbers, writes all the numbers, and the next one reads them again. The compiler sees that all six work place by place. So it goes through the list once and does all six at each place. This is called **fusion**.

It has three parts, and it helps to know their names, because they turn up in the messages. **Dynamo** watches your Python and writes down the operations. **AOTAutograd** adds the way back. **Inductor** turns both into code, in C++ for a processor and in Triton for a card.

## Where it has to stop

The recorder does not see numbers, only shapes. If your code asks *is it larger than zero?*, it does not know which way to go.

```python
import torch
def f(x):
    x = x * 2
    if x.sum() > 0:             # needs a real number
        x = x - 1
    return x.relu()

def better(x):
    x = x * 2
    return torch.where(x.sum() > 0, x - 1, x).relu()

for h in (f, better):
    r = torch._dynamo.explain(h)(torch.ones(3))
    print(h.__name__, "pieces:", r.graph_count, " breaks:", r.graph_break_count)
try:
    torch.compile(f, fullgraph=True, backend="eager")(torch.ones(3))
except Exception as e:
    print(str(e).splitlines()[0])
```
```text
f pieces: 2  breaks: 1
better pieces: 1  breaks: 0
Data-dependent branching
```

Use `fullgraph=True` while you develop. Then a break is an error with an explanation, not just a slower run. For a branch that you really need there is `torch.cond`.

## Why it starts again

What was compiled holds under conditions, the **guards**: this shape, this type, this Python number. If one of them does not fit, it compiles anew. After eight tries it gives up and runs the normal way.

<div class="lab" data-lab="guards"></div>

```python
import torch
count = 0
def spy(graph, inputs):                      # a compiler that only counts
    global count; count += 1
    return graph.forward

f = torch.compile(lambda x, k: x * k, backend=spy)
for k in range(5): f(torch.ones(3), float(k))
print("normal number:", count); count = 0
f = torch.compile(lambda x, k: x * k, backend=spy)
for k in range(5): f(torch.ones(3), torch.tensor(float(k)))
print("as a tensor:  ", count)
```
```text
normal number: 2
as a tensor:   1
```

The first number was taken as fixed. When it changed, the compiler noticed and made it variable, so there are two versions and not five. It does the same with lengths. With things that cannot vary smoothly, such as a true-or-false option or another type, there is one version for each.

For lengths that vary, fill up to a few fixed sizes, such as 128, 256 and 512, or say `dynamic=True`.

## Which switches

| | |
| --- | --- |
| `torch.compile(model)` | The normal case. `model.compile()` does it in place and keeps the names in the state dict |
| `mode="reduce-overhead"` | Small models on a card: replays the orders without Python |
| `mode="max-autotune"` | Tries several ways. Takes longer to compile, for long runs |
| Compile the block, not the model | If a model has 80 equal blocks, one compilation is enough. Much quicker to start |
| `@torch.compiler.disable` | Leave this function alone |
| `torch.compiler.set_stance("force_eager")` | Everything off, to see if the compiler is to blame |

## When something is wrong

First find out which part it is. `backend="eager"` records only. `backend="aot_eager"` adds the way back. The default does everything. Whichever is the first to fail is the one to blame.

A real case where you should not use it: programs that run for seconds, code that is different every time, and the day on which you hunt another bug.
