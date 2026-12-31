---
title: Transformers
dek: Attention is a search. Every word puts a question, every word has a sign that says what it knows, and the answer is a mixture of the best matches. We build it, train it, and look at what it has learned.
quiz:
  - q: "Why do you divide by the root of the width before the softmax?"
    a: "The more numbers you multiply and add, the larger the sums. Without dividing, the softmax would give everything to one word, and then hardly any gradient comes through."
  - q: "What would happen without the mask in a language model?"
    a: "Every word could look at the next one, which is the answer. The loss falls to almost nothing, and when it has to write for itself it is helpless."
  - q: "Why does the second word cost less than the first when a model writes?"
    a: "The keys and values of the earlier words do not change. Keep them (the KV cache), and only the new word has to be computed."
ten: |
  You sit in class and do not know what the word "it" in a sentence means. So you ask everybody at once: who of you could be "it"? The word "cat" raises its hand high, the word "mat" a little, the others not at all. You listen most to the cat.

  A transformer does this for every word at the same time, many times in a row. After that each word knows a lot about the others. This is how a computer can write sentences that make sense.
try: "Take the sentence: The trophy does not fit into the suitcase because it is too big. What is it? Now change big to small. What is it now? Which word did you have to look at?"
src: [attention, torch-sdpa, torch-flex, rope, prenorm, gqa, nanogpt]
---
We need a task that is small and shows what attention does. Here is one: **say it backwards**. The net gets eight letters and has to write them in reverse order. For that, the first letter it writes has to look at the last one, the second at the one before. A net that keeps only a note has a hard time. For attention it is one look.

## The search

```python
import torch
from torch.nn import functional as F
torch.manual_seed(0)
x = torch.randn(1, 5, 16)                       # one sentence, 5 words, 16 numbers each
q, k, v = (x @ torch.randn(16, 16) / 4 for _ in range(3))   # question, sign, content

match = q @ k.transpose(1, 2) / 16 ** 0.5               # every question with every sign
hide = torch.ones(5, 5).tril() == 0                     # later words
share = match.masked_fill(hide, float("-inf")).softmax(-1)
mine = share @ v
print(share[0].round(decimals=2))
print(torch.allclose(mine, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5))
```
```text
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.6300, 0.3700, 0.0000, 0.0000, 0.0000],
        [0.4600, 0.1200, 0.4200, 0.0000, 0.0000],
        [0.0200, 0.9300, 0.0500, 0.0000, 0.0000],
        [0.2300, 0.4700, 0.2100, 0.0400, 0.0500]])
True
```

<div class="lab" data-lab="attn"></div>

`F.scaled_dot_product_attention` does the same with less memory and picks the fastest method for your card. Never write the four lines yourself in real code. For masks that depend on the content there is `flex_attention`, which builds a fast version out of a small function of yours.

<details class="walk" id="walk-attention" data-walk="lm/attention"><summary>Scaled dot-product attention with a causal mask</summary></details>

## A transformer in fifty lines

```python
import torch, math
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)
N, V, D, H = 8, 11, 64, 4                # 8 letters, 10 kinds + "now you", width, heads

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        self.qkv, self.back = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        self.think = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.back(a.transpose(1, 2).reshape(B, T, D))     # ask the others
        return x + self.think(self.n2(x))                         # think it over alone

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.word, self.place = nn.Embedding(V, D), nn.Embedding(2 * N, D)
        for e in (self.word, self.place): nn.init.normal_(e.weight, std=0.02)  # begin quietly
        self.blocks, self.norm = nn.Sequential(Block(), Block()), nn.RMSNorm(D)
    def forward(self, ids):
        x = self.word(ids) + self.place(torch.arange(ids.shape[1]))
        return self.norm(self.blocks(x)) @ self.word.weight.T  # the same table, backwards

def batch(n=128):
    a = torch.randint(0, 10, (n, N))
    s = torch.cat([a, torch.full((n, 1), 10), a.flip(1)], 1)  # letters, "now you", backwards
    return s[:, :-1], s[:, 1:]

net = Tiny(); opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for step in range(401):
    ids, want = batch()
    loss = F.cross_entropy(net(ids)[:, N:].flatten(0, 1), want[:, N:].flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        right = (net(ids)[:, N:].argmax(-1) == want[:, N:]).all(1).float().mean()
        print(f"step {step:3}  loss {loss:.3f}  whole word right {right:.0%}")

ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 10]])
for _ in range(N):
    ids = torch.cat([ids, net(ids)[:, -1:].argmax(-1)], 1)    # write one, read it again
print(ids[0].tolist())
```
```text
step   0  loss 2.432  whole word right 0%
step 100  loss 0.005  whole word right 100%
step 200  loss 0.002  whole word right 100%
step 300  loss 0.001  whole word right 100%
step 400  loss 0.001  whole word right 100%
[1, 2, 3, 4, 5, 6, 7, 8, 10, 8, 7, 6, 5, 4, 3, 2, 1]
```

These are the parts of every large language model. What is different there: more of everything, positions by rotation, several questions sharing one set of signs, and a great deal of text.

## What it has learned

This is the inside of a net trained like this one, with a single head so that there is only one picture to look at. Touch a row: where does this place look?

<div class="lab" data-lab="revmap"></div>

Nobody told it to look backwards. It found out that this makes the loss smaller.

## Heads, and how the shapes run

One search is not enough: a word may want to know who, when and what. So the width is cut into **heads**, each does its own search, and the results are put side by side again. Most errors happen in these two lines:

```python
import torch
B, T, H, D = 2, 5, 4, 64
x = torch.randn(B, T, D)
split = x.view(B, T, H, D // H).transpose(1, 2)          # [batch, heads, time, 16]
print(split.shape)
joined = split.transpose(1, 2).reshape(B, T, D)
print(torch.equal(x, joined), torch.equal(x, split.reshape(B, T, D)))
```
```text
torch.Size([2, 4, 5, 16])
True False
```

The second one has the right shape and is wrong.

<details class="walk" id="walk-mha" data-walk="lm/mha"><summary>Multi-head attention: split, attend, join</summary></details>

## Where is a word?

Attention does not know about order. A sentence is a bag of words to it. In our net a learned table gives each place its own numbers. Most language models of today rotate the questions and signs by an angle that depends on the place (**RoPE**). Then only the distance between two words counts:

```python
import torch
def rope(x, pos):
    f = 1 / 10000 ** (torch.arange(0, x.shape[-1], 2) / x.shape[-1])
    a = pos[:, None] * f                             # an angle for each pair of numbers
    p, r = x[..., 0::2], x[..., 1::2]
    return torch.stack([p * a.cos() - r * a.sin(), p * a.sin() + r * a.cos()], -1).flatten(-2)

torch.manual_seed(0)
q, k = torch.randn(1, 16), torch.randn(1, 16)
for a, b in ((3, 1), (103, 101), (3, 2)):
    print(a, b, f"{(rope(q, torch.tensor([a])) * rope(k, torch.tensor([b]))).sum():.4f}")
```
```text
3 1 -1.8956
103 101 -1.8956
3 2 1.5157
```

<details class="walk" id="walk-rope" data-walk="lm/rope"><summary>Rotary position embedding: turn queries and keys by their position</summary></details>

## Writing without starting over

When a model writes, everything before the new word is already computed. Keep the signs and contents of the old words, the **KV cache**, and compute only one row.

<div class="lab" data-lab="kv"></div>

Reserve the memory for it in advance and fill it in place, `k[:, :, pos] = new`. Then the shapes never change and `torch.compile` has an easy time. What this costs in a large model, and how to share it between users, is the subject of the [inference guide](https://divine-benevolence.github.io/inference/).

<details class="walk" id="walk-kvcache" data-walk="lm/kvcache"><summary>KV cache: do not compute the past again</summary></details>

## What is in the box

`nn.TransformerEncoderLayer` and `nn.MultiheadAttention` are ready-made and fine for small things. They come from 2019: the norm sits after the layer unless you say `norm_first=True`, the shape is time first unless you say `batch_first=True`, and there is no rotation. For anything you want to change, the fifty lines above are the better start.
