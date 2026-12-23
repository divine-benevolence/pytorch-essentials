---
title: Feeding it
dek: The fastest card in the world waits for its next batch. This chapter is about never letting it wait, and about feeding it what you think you feed it.
quiz:
  - q: "Your card is busy 40% of the time. What do you try first?"
    a: "Run ten steps on one batch that already lies on the card. If that is fast, the feeding is slow: more workers, smaller files, less work for each picture. If it is just as slow, it is something else."
  - q: "Why does the training set need shuffling and the test set not?"
    a: "In training every batch should look like the whole. If all the zeros come first, the net learns to say zero and then forgets it. For testing you only add up, and there the order does not matter."
  - q: "The last batch has 3 pictures in place of 64. Is that a problem?"
    a: "Sometimes. A BatchNorm with very few pictures gets a poor average, and compiled code is compiled once more for the odd size. `drop_last=True` leaves it out, in training only."
ten: |
  In a restaurant the cook is very fast. But the vegetables have to be washed and cut first. If one person does it, the cook stands around most of the time.

  So several helpers cut in advance and put full bowls on a shelf. When the cook has finished one, the next one is ready. With computers it is the same. The cook is the graphics card, and it is expensive. The helpers are cheap.
try: "Do the washing-up with someone. One washes, one dries. Who has to wait? Now find out what you must change so that nobody waits."
src: [torch-data, torch-data-tutorial, torch-pinned, torchdata-stateful, torchvision-v2, webdataset]
---
The digits fit into memory a thousand times over. Real data does not. It lies in a million files, each one has to be opened, cut and turned into numbers, and meanwhile the card is waiting.

## One by one

A **dataset** answers two questions: how many are there, and give me number 7.

```python
import torch
from torch.utils.data import Dataset, DataLoader
from digits import x, y

class Digits(Dataset):
    def __init__(self, part): self.x, self.y = x[part], y[part]
    def __len__(self): return len(self.y)
    def __getitem__(self, i):                       # one picture and its answer
        return self.x[i].reshape(1, 8, 8), self.y[i]

data = Digits(slice(0, 1437))
print(len(data), data[7][0].shape, data[7][1])
xb, yb = next(iter(DataLoader(data, batch_size=64, shuffle=True)))
print(xb.shape, yb.shape)
```
```text
1437 torch.Size([1, 8, 8]) tensor(4)
torch.Size([64, 1, 8, 8]) torch.Size([64])
```

The **loader** draws the lots, asks for 64 of them and stacks them. The new axis in front is the batch.

Do the slow work in `__getitem__`, not in `__init__`: it runs in the helpers. And return the same shape each time, because 64 pictures of different sizes cannot be stacked. If your data is like that, write your own way of stacking and pass it as `collate_fn`. For sentences that means padding, and [chapter 10](09_rnns_lstms.md) shows it.

## Helpers

With `num_workers=4` four processes prepare batches in advance.

<div class="lab" data-lab="feed"></div>

How many? Start with the number of processor cores per card, and measure. More helpers need more memory and at some point fight for the disk. Three more switches are worth knowing:

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from digits import x, y

loader = DataLoader(
    TensorDataset(x, y), batch_size=64, shuffle=True, drop_last=True,
    num_workers=2,
    persistent_workers=True,       # do not send the helpers home after each round
    prefetch_factor=2,             # batches that each one keeps ready
    pin_memory=torch.accelerator.is_available(),
)
print(len(loader), "batches of 64 from", len(y), "pictures")
```
```text
28 batches of 64 from 1797 pictures
```

`pin_memory` puts the batch into a part of memory that the card can fetch from by itself. Together with `batch.to(device, non_blocking=True)` the copying happens while the card still works on the last batch. One without the other brings little.

## Is it the feeding?

Before you turn any of these, find out if it is worth it. This test takes a minute:

```python
# timed
import time, torch
from torch.utils.data import DataLoader, Dataset
from digits import Net, x, y

class Slow(Dataset):                             # as if every picture took 1 ms to open
    def __len__(self): return 1280
    def __getitem__(self, i): time.sleep(0.001); return x[i], y[i]

net = Net()
def run(batches):
    t = time.perf_counter(); n = 0
    for xb, yb in batches:
        torch.nn.functional.cross_entropy(net(xb), yb).backward(); n += len(yb)
    return n / (time.perf_counter() - t)

print(f"always the same batch   {run([(x[:64], y[:64])] * 20):9,.0f} pictures a second")
print(f"loader, no helpers      {run(DataLoader(Slow(), 64)):9,.0f}")
print(f"loader, 4 helpers       {run(DataLoader(Slow(), 64, num_workers=4)):9,.0f}")
```
```text
always the same batch     298,408 pictures a second
loader, no helpers            867
loader, 4 helpers           2,973
```

The first line is what the net could do if it never had to wait. The distance to it is what feeding costs you.

## Changing pictures on purpose

A digit that is moved by one dot is still the same digit. If you show the net such changes, it learns what does not matter. This is **augmentation**, and with little data it is often the cheapest way to a better model.

<div class="lab" data-lab="augment"></div>

Two warnings. Change only what may change: a 6 upside down is a 9. And never change the test set.

`torchvision.transforms.v2` has the usual ones for pictures, and it moves boxes and masks along with the picture.

## Data that does not fit

| You have | Do this |
| --- | --- |
| One large table of numbers | `np.memmap` or `torch.load(…, mmap=True)`: opens at once, reads only what you touch |
| A million small files | Pack them into some hundred large ones. Reading in a row is much faster than opening |
| A stream without an end | `IterableDataset`, which has no length and no numbers, only *next* |
| A training that may be interrupted | A loader that remembers where it was: `StatefulDataLoader` from `torchdata` |

With an `IterableDataset` every helper gets the whole stream. Ask `get_worker_info()` who you are, and take your share, or everything comes four times.

## Look at it

The last step before every training, and the one that is always left out: take one batch from the loader, turn it back into pictures or text, and look at it together with its labels. Half of the mysterious failures end here.
