"""Handwritten digits, 8 by 8 dots. The one example that runs through this guide.

python3 digits.py      trains for 20 rounds, a few seconds on a processor
"""
import torch
from torch import nn
from sklearn.datasets import load_digits

torch.manual_seed(0)
_d = load_digits()                                        # 1,797 pictures, comes with scikit-learn
_mix = torch.randperm(len(_d.target))
x = torch.tensor(_d.data, dtype=torch.float32)[_mix] / 16     # [1797, 64], every dot from 0 to 1
y = torch.tensor(_d.target)[_mix]                         # [1797], the digit that was meant
train, test = slice(0, 1437), slice(1437, None)


class Net(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.inp = nn.Linear(64, hidden)
        self.out = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.out(torch.relu(self.inp(x)))          # ten scores, one for each digit


def accuracy(net, part=test):
    net.eval()
    with torch.no_grad():
        right = (net(x[part]).argmax(1) == y[part]).float().mean()
    net.train()
    return right.item()


def fit(net, rounds=20, lr=0.01, batch=64, tell=None):
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for r in range(rounds):
        for ix in torch.randperm(1437).split(batch):
            loss = nn.functional.cross_entropy(net(x[train][ix]), y[train][ix])    # record
            opt.zero_grad()                                                       # wipe
            loss.backward()                                                       # play back
            opt.step()                                                            # adjust
        if tell:
            tell(r + 1, loss.item(), accuracy(net))
    return net


if __name__ == "__main__":
    net = Net()
    fit(net, tell=lambda r, l, a: r in (1, 2, 5, 10, 20) and print(f"round {r:2}  loss {l:.3f}  right {a:.1%}"))
