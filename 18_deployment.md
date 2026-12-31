---
title: Out of the notebook
dek: The net works on your desk. Now it has to run on a server, in a phone or in a browser, without your code and maybe without Python. Export writes it down as a plain list of operations that others can read.
quiz:
  - q: "What do you send a colleague who wants to go on training?"
    a: "The state dict and the code of the model. An exported file is for running, not for changing."
  - q: "Export worked with one picture and fails with a batch of eight. Why?"
    a: "The size of the example was taken as fixed. Mark the axis as free with `Dim`."
  - q: "TorchScript is in an old tutorial. Should you learn it?"
    a: "No. `torch.jit.script` and `trace` warned in 2.14 and are gone in 2.16. Use `torch.export`, and from there ONNX, AOTInductor or ExecuTorch."
ten: |
  You have invented a dance. You can show it to your friends, because you are there. If someone in another country is to dance it, you have to write it down: step left, turn, clap. Then it works without you.

  Exporting a net is writing down the dance. In the end there is a list of steps that another computer can follow, even if it has never heard of you or your language.
try: "Write down how to tie shoelaces, for someone who has never seen it. Give the paper to somebody, and let them do exactly what it says and nothing else."
src: [torch-export, onnx-export, onnxruntime, aoti, executorch, torchao, torch-serve-limited, safetensors]
---
```python
import torch
from torch.export import export, Dim
from digits import Net, x
net = Net().eval()
prog = export(net, (x[:2],), dynamic_shapes={"x": {0: Dim("batch")}})
for n in prog.graph.nodes:
    if n.op == "call_function": print(n.name, "←", *[a.name for a in n.all_input_nodes])
torch.export.save(prog, "digits.pt2")
back = torch.export.load("digits.pt2").module()
print(torch.equal(back(x[:7]), net(x[:7])))
```
```text
linear ← x p_inp_weight p_inp_bias
relu ← linear
linear_1 ← relu p_out_weight p_out_bias
True
```

This is the whole net: three operations, and the four tensors they need. No class, no `forward`, no Python. Whoever wants to run it needs only this list.

`export` is stricter than `compile`. Where the compiler takes a break and goes on, export stops. Everything has to be one graph. And whatever you do not mark as free is fixed to the size of your example.

<div class="lab" data-lab="ways"></div>

## ONNX: for everybody

ONNX is a format that many programs can read, on Windows, in a browser, on small devices.

```python
import torch, onnxruntime
from digits import Net, x
net = Net().eval()
torch.onnx.export(net, (x[:2],), "digits.onnx", dynamic_shapes={"x": {0: "batch"}}, verbose=False)

run = onnxruntime.InferenceSession("digits.onnx")
theirs = run.run(None, {run.get_inputs()[0].name: x[:7].numpy()})[0]
print(theirs.shape, "largest difference below 0.00001:", abs(theirs - net(x[:7]).detach().numpy()).max() < 1e-5)
```
```text
(7, 10) largest difference below 0.00001: True
```

Always run this last line. Compare on real inputs, not on random ones, and not with one example only.

## Compiled in advance

**AOTInductor** does what `torch.compile` does, but beforehand, and puts the result into a file. You can load it from Python or from C++, and nothing has to be compiled at the start.

```python
import torch
from torch.export import export, Dim
from digits import Net, x
net = Net().eval()
prog = export(net, (x[:2],), dynamic_shapes={"x": {0: Dim("batch", min=1, max=256)}})
path = torch._inductor.aoti_compile_and_package(prog, package_path="digits_fast.pt2")
fast = torch._inductor.aoti_load_package(path)
print(torch.allclose(fast(x[:7]), net(x[:7]), atol=1e-5))
```
```text
True
```

## Smaller

For answering you can store the weights with 8 or 4 bits. In PyTorch this is done by a library of its own, `torchao`:

`quantize_(model, Int8WeightOnlyConfig())`

`torch.ao.quantization`, which you find in older tutorials, is being retired. What is lost, and how to check it, takes a [guide of its own](https://divine-benevolence.github.io/quantization/).

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

<details class="walk" id="walk-dynamic" data-walk="calib/dynamic"><summary>Dynamic quantization: the scale is measured while the model runs</summary></details>

## Before it goes out

1. `net.eval()`. The number one reason for *it was better in the notebook*.
2. The same preparation of the input, down to the order of the colours. Best is to put it into the exported program.
3. `with torch.inference_mode():`.
4. A handful of inputs with their expected answers, checked at every start.
5. Try the ugly ones: an empty batch, a single picture, one that is far too large, one that is not a picture.
6. Weights as `safetensors` or loaded with `weights_only=True`, never a pickled object from a stranger.

A web server around it is ordinary software: [the software guide](https://divine-benevolence.github.io/software/) has the steps. TorchServe, once the usual answer, is no longer developed. For language models use a server made for them, such as vLLM or SGLang.
