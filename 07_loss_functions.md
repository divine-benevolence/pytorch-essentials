---
title: Losses
dek: A net learns exactly what you measure, and nothing else. The loss is the only sentence in which you can tell it what you want.
quiz:
  - q: "Your net ends with a softmax and you use CrossEntropyLoss. Is that wrong?"
    a: "Yes, and it does not complain. The loss does a softmax itself, so now there are two. Scores can no longer get far apart, and the loss cannot get near zero. Give it the raw scores."
  - q: "Your model answers a question right with 55%, another with 99%. Which one still pushes the weights?"
    a: "Both, but the first one much more. The gradient on the right score is the chance minus 1: −0.45 and −0.01."
  - q: "One house in your table costs 90 million by a typing error. Which loss minds less, squared or absolute?"
    a: "Absolute. Squaring makes the one mistake larger than all the others together, and the whole model bends towards it. Huber is a good middle."
ten: |
  You play hot and cold. Your friend hides something, and you walk around. If the friend only says "wrong", you learn nothing. If the friend says warm, warmer, cold, you find it.

  A loss says warm and cold to a computer. It is one number: large is cold, zero is found. You have to choose well what makes it warm. If you say "warm" for the wrong things, the computer will go there with great energy.
try: "Play hot and cold with numbers from 1 to 100. First only say right or wrong. Then say how far away the guess is. Count the guesses both times."
src: [torch-losses, torch-ce, focal, label-smoothing, infonce, clip, hinton-distill]
---
The net gives ten scores for a picture. The label says 7. How bad was that? You need one number, it has to be smaller when the answer is better, and it has to change smoothly, so that there is a slope to follow. That is why nobody trains on "percent right": it jumps, and between the jumps it is flat.

## Which one is it?

<div class="lab" data-lab="ce"></div>

First the scores become chances: **softmax** makes them positive and lets them add up to 1. Then you look at the chance of the right answer and take minus its logarithm. That is **cross-entropy**. A chance of 1 costs nothing, a half costs 0.69, a thousandth costs 6.9.

```python
import torch
from torch.nn import functional as F
scores = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
right = torch.tensor([0])
loss = F.cross_entropy(scores, right)
print(loss.item(), -scores.softmax(1)[0, 0].log().item())
loss.backward()
print(scores.grad)                          # chances minus the truth
print(scores.softmax(1).detach() - F.one_hot(right, 3))
```
```text
0.24131132662296295 0.24131131172180176
tensor([[-0.2144,  0.1753,  0.0391]])
tensor([[-0.2144,  0.1753,  0.0391]])
```

The gradient could hardly be simpler: what you said minus what was true.

`F.cross_entropy` wants **raw scores**, often called logits. It does the softmax itself, and in a way that does not break with large numbers:

```python
import torch
from torch.nn import functional as F
s = torch.tensor([[200.0, 0.0]])
print(-torch.log(s.softmax(1))[0, 1].item())          # by hand
print(F.cross_entropy(s, torch.tensor([1])).item())   # in one go
```
```text
inf
200.0
```

By hand, the small chance rounds to zero and its logarithm is infinite. The same goes for yes-or-no questions: use `binary_cross_entropy_with_logits`, not a sigmoid followed by `binary_cross_entropy`.

| Question | Last layer | Loss |
| --- | --- | --- |
| One of many | one score each, raw | `cross_entropy` |
| Yes or no, or several may be true | one score each, raw | `binary_cross_entropy_with_logits` |
| How much | one number | `mse_loss`, `l1_loss`, `huber_loss` |
| Next word | one score per word, raw | `cross_entropy`, after flattening |
| Which two belong together | a vector each | InfoNCE, see below |

## How much?

For numbers you can square the distance, take it as it is, or do both: square it when it is small and not when it is large. The last one is called Huber. Drag the point that has gone astray:

<div class="lab" data-lab="outlier"></div>

The squared loss aims for the average, the absolute one for the middle. That is a real choice, and it depends on whether your outliers are mistakes or the thing you care about.

<details class="walk" id="walk-lmloss" data-walk="lm/lmloss"><summary>The language-model loss: how surprised was the model?</summary></details>

## Some examples count more, some not at all

```python
import torch
from torch.nn import functional as F
torch.manual_seed(0)
scores = torch.randn(2, 4, 6)             # 2 sentences, 4 words, 6 words to choose from
right = torch.tensor([[1, 4, 2, 5], [3, 0, -100, -100]])    # the second one is shorter
print(F.cross_entropy(scores.flatten(0, 1), right.flatten()))
print(F.cross_entropy(scores.flatten(0, 1), right.flatten(), reduction="none"))
```
```text
tensor(1.5762)
tensor([3.0088, 1.3163, 1.0640, 0.7192, 2.4277, 0.9213, 0.0000, 0.0000])
```

`-100` is the number that means *do not count this*. The average is taken over the other six. If all are left out, you divide by zero and get `nan`.

`reduction` says what happens with the list: `mean` gives the average, `sum` adds up, `none` leaves it to you. If you later change the batch size, `sum` changes the size of your steps with it.

If one class is rare, `weight=` lets it count more. **Label smoothing**, `label_smoothing=0.1`, asks for 91% in place of 100% when there are ten classes, so that the net does not shout.

## Which two belong together?

Give the net pictures and sentences, and ask it to put matching ones close and all others far apart. With a batch of pairs you get a table of similarities, and the right answers are on the diagonal. So it is a cross-entropy again:

```python
import torch
from torch.nn import functional as F
torch.manual_seed(0)
a = F.normalize(torch.randn(4, 16), dim=1)                      # four pictures
b = F.normalize(a + 0.3 * torch.randn(4, 16), dim=1)           # and their sentences
table = a @ b.T / 0.2                                          # small number: be strict
right = torch.arange(4)
print((table.softmax(1) * 100).round().int())
print((F.cross_entropy(table, right) + F.cross_entropy(table.T, right)) / 2)
```
```text
tensor([[66,  1,  1, 32],
        [ 3, 55, 32, 10],
        [ 8, 24, 67,  1],
        [ 4,  4,  4, 88]], dtype=torch.int32)
tensor(0.3848)
```

This is the loss of CLIP, in three lines. More partners in a batch make the question harder and the net better, which is why these batches are huge.

<details class="walk" id="walk-contrastive" data-walk="lm/contrastive"><summary>CLIP: match pictures and sentences in one table</summary></details>

## Learning from another net

A large net does not only know that this is a 7. It also thinks that it looks a bit like a 1. Learning from such soft answers is called **distillation**. `kl_div` measures how far two lists of chances are apart, and it has the strangest signature in the library: the student comes first, as logarithms.

```python
import torch
from torch.nn import functional as F
student, teacher = torch.randn(8, 10, requires_grad=True), torch.randn(8, 10)
T = 2.0                                          # softer: small chances become visible
loss = F.kl_div((student / T).log_softmax(1), (teacher / T).log_softmax(1),
                log_target=True, reduction="batchmean") * T * T
print(loss >= 0)
```
```text
tensor(True)
```

`batchmean` is right, the default `mean` divides by the number of classes too. That is an old decision that cannot be changed any more.

<details class="walk" id="walk-kdlogit" data-walk="kd/kdlogit"><summary>Logit distillation: learn from the teacher’s doubts</summary></details>

## Your own

A loss is a normal function. Use operations from PyTorch, return one number, and the tape does the rest. Three things to watch:

- A `sqrt` or `norm` at exactly zero has no slope. You get `nan`. Add something tiny inside.
- `log(0)` is minus infinity. Work with the scores and `log_softmax`, not with chances.
- `argmax`, `round` and `>` pass nothing back. If your loss goes through one of them, the net does not learn, and no error tells you.
