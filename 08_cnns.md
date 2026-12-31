---
title: Pictures
dek: A linear layer learns every place anew. A convolution learns a small pattern once and looks for it everywhere, and that is most of what there is to know about nets for pictures.
quiz:
  - q: "A picture is 32 by 32. Kernel 5, stride 1, no padding. How large is the result?"
    a: "28 by 28. The window of 5 has 32 − 5 + 1 = 28 places where it fits. With padding 2 it stays 32."
  - q: "Two layers of 3 by 3, or one of 5 by 5. What is the difference?"
    a: "Both see 5 by 5. Two small ones need 18 weights in place of 25, and they have a bend in the middle."
  - q: "Your picture has the shape [28, 28, 3] and the layer complains. Why?"
    a: "PyTorch wants the colours first: [batch, 3, 28, 28]. Use `permute(2, 0, 1)` and add the batch. Do not use reshape. It would accept, and scramble the picture."
ten: |
  Take a piece of card and cut a small window into it. Slide it over a page of a book and look for the letter e. You do not need to learn a new e for each place on the page. It is the same everywhere.

  A computer looks at pictures in this way. It has many small windows. One looks for edges, one for corners, one for curves. Later windows look at what the first ones have found: two circles and a line, that could be an 8.
try: "Make such a window, two fingers wide, and slide it over a photograph. Can someone else guess what is in it from what you tell them about each place? How large must the window be?"
src: [torch-conv, conv-guide, resnet, batchnorm, convnext, torchvision-models]
---
If you shift a digit by one dot, every input of a linear layer gets another number. For it this is a completely new picture. For you it is the same 3. A convolution sees it as you do.

## A window that slides

<div class="lab" data-lab="conv"></div>

At each place the nine numbers in the window are multiplied by the nine numbers of the **kernel** and added up. A large result means: here it looks like my pattern. The kernel is learned, and the same nine numbers are used everywhere.

```python
import torch
from torch import nn
from digits import x
pic = x[:1].reshape(1, 1, 8, 8)                     # batch, colours, height, width
for name, layer in {"plain": nn.Conv2d(1, 16, 3), "padded": nn.Conv2d(1, 16, 3, padding=1),
                    "stride 2": nn.Conv2d(1, 16, 3, stride=2, padding=1)}.items():
    print(f"{name:9}", list(layer(pic).shape), sum(p.numel() for p in layer.parameters()), "numbers")
print("linear   ", sum(p.numel() for p in nn.Linear(64, 16 * 64).parameters()), "for the same output")
```
```text
plain     [1, 16, 6, 6] 160 numbers
padded    [1, 16, 8, 8] 160 numbers
stride 2  [1, 16, 4, 4] 160 numbers
linear    66560 for the same output
```

The size of the output: `(size + 2 · padding − kernel) / stride + 1`, rounded down. You will need it for ever.

<details class="walk" id="walk-conv2d" data-walk="vision/conv2d"><summary>Convolution: one small window, moved over the image</summary></details>

## A net for digits

```python
import torch
from torch import nn
from digits import Net, x, y, fit, accuracy, test
torch.manual_seed(0)

cnn = nn.Sequential(
    nn.Unflatten(1, (1, 8, 8)),                       # 64 dots back into a picture
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),   # half as wide, half as high
    nn.AdaptiveAvgPool2d(2), nn.Flatten(),            # four places are enough
    nn.Linear(128, 10))
flat = Net(74)                                        # nearly as many numbers

shifted = torch.zeros(360, 8, 8)
shifted[:, :, 1:] = x[test].reshape(-1, 8, 8)[:, :, :-1]     # one dot to the right
for name, net in (("flat", flat), ("cnn", cnn)):
    fit(net); right = (net(shifted.flatten(1)).argmax(1) == y[test]).float().mean()
    n = sum(p.numel() for p in net.parameters())
    print(f"{name:4} {n:5} numbers  {accuracy(net):.1%} right, one dot to the side: {right:.1%}")
```
```text
flat  5560 numbers  97.5% right, one dot to the side: 48.9%
cnn   6090 numbers  97.8% right, one dot to the side: 71.4%
```

Nobody has shown either of them a shifted picture. The second line is what you get from building in what you know.

## How far does it see?

The first layer sees 3 by 3 dots. The next one sees 3 by 3 of its results, and those have seen more. Click a place and follow it back to the picture.

<div class="lab" data-lab="field"></div>

What lies outside of this **receptive field** cannot influence the answer. If your things are 200 dots wide and the net sees 60, it can only guess. Stride and pooling make the field grow quickly.

## Deep nets need a way around

Many layers in a row are hard to train. On the way back the gradient is multiplied at each of them, so it dies out or explodes. The trick that changed everything is a plus sign. Let the input pass by, and let the layers learn only the difference:

```python
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                               nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
    def forward(self, x):
        return (x + self.f(x)).relu()                  # around, and through

class Plain(Block):
    def forward(self, x):
        return self.f(x).relu()

for kind in (Plain, Block):
    torch.manual_seed(0)
    net = nn.Sequential(*[kind(8) for _ in range(40)])
    x = torch.randn(4, 8, 8, 8, requires_grad=True)
    (net(x) * torch.randn(4, 8, 8, 8)).mean().backward()
    first, last = (net[i].f[0].weight.grad.norm() for i in (0, -1))
    print(f"{kind.__name__:5} gradient in the first layer {first:.1e}, in the last {last:.1e}")
```
```text
Plain gradient in the first layer 3.3e+04, in the last 2.8e-01
Block gradient in the first layer 7.2e+00, in the last 3.3e-01
```

Forty layers without the way around: the first one gets a gradient a hundred thousand times larger than the last. No learning rate fits both.

**BatchNorm** brings each colour of the batch to middle 0 and spread 1. It has no use for the bias of the layer before it, so save it. With very small batches its averages are poor; take `GroupNorm` there.

## Cheaper windows

A normal kernel looks at all colours at once. You can split the work: first one window for each colour alone, `groups=channels`, then a 1 by 1 layer that mixes the colours.

```python
from torch import nn
n = lambda m: sum(p.numel() for p in m.parameters())
print(n(nn.Conv2d(256, 256, 3, padding=1)))
print(n(nn.Conv2d(256, 256, 3, padding=1, groups=256)) + n(nn.Conv2d(256, 256, 1)))
```
```text
590080
68352
```

A ninth of the numbers, for nearly the same quality. Nets for phones are built from this, and ConvNeXt uses it with windows of 7 by 7.

<details class="walk" id="walk-dwsep" data-walk="net/dwsep"><summary>Depthwise-separable convolution: filter first, mix afterwards</summary></details>

## In practice

Do not start from zero. Take a net that has seen a million pictures and teach it yours: [chapter 12](11_transfer_learning.md). Vision transformers, which cut the picture into tiles and treat them as words, are at least as good when there is a lot of data. For small data and small devices convolutions are still hard to beat.
