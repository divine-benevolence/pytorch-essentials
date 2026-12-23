---
title: Sequences
dek: A recurrent net reads one item at a time and carries a small note along. It was the standard for language for years. It is still the right idea when things arrive one by one.
quiz:
  - q: "Your LSTM gives garbage, though the code runs. The data has the shape [batch, time, features]. What did you forget?"
    a: "`batch_first=True`. Without it the first axis is time, and the net reads across your sentences. No error, because the shapes fit."
  - q: "Why do gradients vanish in a long sequence?"
    a: "At each step back they are multiplied by the same table again. If it makes things a little smaller, after a hundred steps nothing is left. If it makes them larger, they explode."
  - q: "Why pack the sequences of a batch?"
    a: "Short ones are filled up with zeros. Without packing the net also reads the filling, and the last note you take is the one after the zeros."
ten: |
  Somebody tells you a long story. You cannot remember every word. You keep a small picture in your head of what has happened so far. With each sentence you change it a little.

  At the end you can answer questions, but only about what is still in the picture. Something from the very beginning may be lost. So good listeners decide what to keep, what to forget and what to say. That is exactly what an LSTM has three little doors for.
try: "Play whispers with one extra rule: each player may pass on only five words, whatever they heard. How long does the meaning survive? What did people keep?"
src: [lstm, gru, torch-lstm, bptt, mamba, colah-lstm]
---
Our digits have eight rows. So far the net saw them all at once. Now it gets one row at a time, as if the picture came out of a printer, and has to say at the end what it was.

## One step

```python
import torch
from torch import nn
torch.manual_seed(0)
cell = nn.RNNCell(8, 16)                       # a row of 8 dots, a note of 16 numbers
row, note = torch.randn(1, 8), torch.randn(1, 16)
mine = torch.tanh(row @ cell.weight_ih.T + cell.bias_ih + note @ cell.weight_hh.T + cell.bias_hh)
print(torch.allclose(mine, cell(row, note)))
```
```text
True
```

New note = squeeze(row × table + old note × other table). The same two tables at every step. That is all a simple recurrent net does.

<div class="lab" data-lab="rnn"></div>

## Why it forgets

On the way back the gradient passes the second table once for each step. Here is what arrives at the first item, by the length of the sequence:

```python
import torch
from torch import nn
for kind in (nn.RNN, nn.LSTM):
    out = []
    for steps in (10, 50, 200):
        torch.manual_seed(0)
        net = kind(8, 32, batch_first=True)
        if kind is nn.LSTM: net.bias_ih_l0.data[32:64] = 4      # begin with: keep it
        x = torch.randn(16, steps, 8, requires_grad=True)
        net(x)[0][:, -1].sum().backward()
        out.append(f"{x.grad[:, 0].norm():.0e}")
    print(f"{kind.__name__:4}", *out)
```
```text
RNN  2e-02 3e-13 0e+00
LSTM 1e+00 3e+00 3e+00
```

An **LSTM** carries a second note that is not squeezed at every step. Three doors decide: what to forget, what to write, what to say. While the first door is open, the gradient passes through nearly unharmed. A **GRU** does nearly the same with two doors and one note, and it is a little cheaper.

The line with the 4 opens the door at the start. It is an old trick and it still matters, because PyTorch begins with the doors half closed.

## Reading digits row by row

```python
import torch
from torch import nn
from digits import fit, accuracy

class Rows(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(8, 32, batch_first=True)
        self.out = nn.Linear(32, 10)
    def forward(self, x):
        all_notes, (last, _) = self.rnn(x.reshape(-1, 8, 8))     # 8 steps of 8 dots
        return self.out(last[-1])

torch.manual_seed(0)
print(f"{accuracy(fit(Rows())):.1%}")
```
```text
93.1%
```

You get two things back: the note after every step, `[batch, time, 32]`, and the last one of each layer, `[layers, batch, 32]`. Note the order of axes in the second one. `batch_first` does not change it.

## Sentences of different length

```python
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
torch.manual_seed(0)
words = [torch.randn(n, 8) for n in (5, 2, 3)]
lengths = torch.tensor([5, 2, 3])
batch = pad_sequence(words, batch_first=True)                # filled up with zeros
print(batch.shape)

net = nn.GRU(8, 4, batch_first=True)
alone = net(words[1][None])[1][0, 0]                         # the short one by itself
filled = net(batch)[1][0, 1]
packed = net(pack_padded_sequence(batch, lengths, batch_first=True, enforce_sorted=False))[1][0, 1]
print("the filling was read:", not torch.allclose(alone, filled))
print("packed is the same as alone:", torch.allclose(alone, packed, atol=1e-6))
```
```text
torch.Size([3, 5, 8])
the filling was read: True
packed is the same as alone: True
```

## Sequences without an end

For a stream you cannot go back to the beginning of time. Cut it into pieces, carry the note over, and cut the tape:

```python
import torch
from torch import nn
net = nn.GRU(8, 16, batch_first=True); note = None
for piece in torch.randn(1, 400, 8).split(100, dim=1):
    out, note = net(piece, note)
    out.mean().backward()
    note = note.detach()              # keep the content, forget how it came about
print(note.shape)
```
```text
torch.Size([1, 1, 16])
```

Forget the `detach` and the second round tries to go back through the first one, which is gone. That gives the best-known error of all: *Trying to backward through the graph a second time*.

## Is this still used?

For language, hardly. A transformer looks at all words at once, so it learns faster on a card and does not forget. But it needs more memory with every word. A recurrent net has a note of fixed size, and each new item costs the same. That fits sound, sensors, small devices, and anything that never ends. Newer nets such as Mamba keep the fixed note and can still be trained in one go, and some large language models mix both kinds.
