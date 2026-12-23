"""Twelve small programs that run and are wrong. (title, lines, number of the bad line from 1, why, repair)
tools/make_runs.py runs both versions and writes assets/js/bugs.js."""
H = "import torch\nfrom torch import nn\nfrom digits import Net, x, y, fit, accuracy\ntorch.manual_seed(0)\n"
B = [
("Hardly better than guessing", '''net = Net()
opt = torch.optim.SGD(net.parameters(), lr=0.5)
for k in range(300):
    ix = torch.randperm(1437)[:64]
    loss = nn.functional.cross_entropy(net(x[ix]), y[ix])
    loss.backward()
    opt.step()
print(f"{accuracy(net):.1%} right")''', 6, "Nobody wipes the gradients. Each step uses the sum of all the steps before it.", "    opt.zero_grad(); loss.backward()"),
("It never gets sure", '''net = nn.Sequential(Net(), nn.Softmax(dim=1))
fit(net, rounds=20)
loss = nn.functional.cross_entropy(net(x), y)
print(f"loss {loss:.2f}")''', 1, "cross_entropy does a softmax itself. After two of them the scores can no longer get far apart, and the loss cannot fall below 1.46.", "net = Net()"),
("The layers in the middle do not learn", '''class Deep(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(64, 64) for _ in range(3)]
        self.out = nn.Linear(64, 10)
    def forward(self, x):
        for l in self.layers: x = l(x).relu()
        return self.out(x)
print(sum(p.numel() for p in Deep().parameters()), "numbers learn")''', 4, "A Python list is invisible to the module. Its layers are not in parameters().", "        self.layers = nn.ModuleList(nn.Linear(64, 64) for _ in range(3))"),
("A straight line that will not fit", '''a = torch.linspace(0, 1, 50)[:, None]
b = 3 * a[:, 0] + 1
line = nn.Linear(1, 1)
opt = torch.optim.Adam(line.parameters(), lr=0.1)
for k in range(300):
    loss = ((line(a) - b) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"loss {loss:.3f}, slope {line.weight.item():.2f}")''', 2, "line(a) has the shape [50, 1] and b has [50]. The difference is a table of 50 by 50: every answer is compared with every truth. The best line for that is flat.", "b = 3 * a + 1"),
("Another result each time", '''net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 10))
fit(net, rounds=5)
net.train()
for k in range(3):
    print(f"{(net(x[1437:]).argmax(1) == y[1437:]).float().mean():.1%}", end="  ")''', 3, "The exam is taken in practice mode, so dropout loses half of the numbers each time.", "net.eval()"),
("The new layer stays as it was", '''net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=0.01)
net.out = nn.Linear(32, 10)
before = net.out.weight.clone()
nn.functional.cross_entropy(net(x[:64]), y[:64]).backward()
opt.step()
print("changed:", not torch.equal(before, net.out.weight))''', 3, "The optimizer got its list before the layer was replaced. It still turns the old one.", "net.out = nn.Linear(32, 10); opt = torch.optim.AdamW(net.parameters(), lr=0.01)"),
("Pictures of noise", '''pics = x[:4].reshape(4, 8, 8)
wide = pics.reshape(8, 32)
print("first row of picture 0:", (pics[0, 0] * 9).int().tolist())
print("begin of row 0 of all: ", (wide[0, 8:16] * 9).int().tolist(), "should be", (pics[1, 0] * 9).int().tolist())''', 2, "Four pictures were to stand side by side. reshape only sets new line breaks and does not know what a row is.", "wide = pics.permute(1, 0, 2).reshape(8, 32)"),
("The original has changed", '''first = x[0]
first[first > 0.5] = 0
print("largest dot in the data:", x[0].max().item())''', 1, "x[0] is a window into the same memory. Whoever writes into it writes into the data.", "first = x[0].clone()"),
("Everything is a nine", '''net = Net()
order = y[:1437].argsort()
opt = torch.optim.SGD(net.parameters(), lr=0.1)
for k in range(5):
    for ix in order.split(64):
        loss = nn.functional.cross_entropy(net(x[ix]), y[ix])
        opt.zero_grad(); loss.backward(); opt.step()
print(f"{accuracy(net):.1%} right, last loss {loss:.3f}")''', 2, "The pictures come in order, all the zeros first and all the nines last. At the end it has just seen only nines.", "order = torch.randperm(1437)"),
("The first weights get no gradient", '''net = Net()
h = net.inp(x[:64]).relu()
h = torch.tensor(h.tolist())
loss = nn.functional.cross_entropy(net.out(h), y[:64])
loss.backward()
g = net.inp.weight.grad
print("first layer:", "no gradient" if g is None else f"gradient {g.norm():.3f}")''', 3, "A detour through Python numbers cuts the tape. The same happens with .numpy(), .item() and .detach().", "h = h * 1.0"),
("A round without an effect", '''net = Net()
opt = torch.optim.SGD(net.parameters(), lr=0.1)
net.requires_grad_(False)
w = net.inp.weight.clone()
net.requires_grad_(True)
for k in range(10):
    loss = nn.functional.cross_entropy(net(x[:64]), y[:64])
    loss.backward()
    opt.zero_grad()
    opt.step()
print("changed:", not torch.equal(w, net.inp.weight))''', 9, "First played back, then wiped, then adjusted: with nothing.", "    opt.step(); opt.zero_grad()"),
("Good marks, bad net", '''zeros = torch.where(y == 0, 1, 0)
said = torch.zeros(1797)
right = (said == zeros).float().mean()
print(f"a net that finds zeros: {right:.1%} right")''', 3, "It says no to everything and is right nine times out of ten, because only one picture in ten is a zero. Ask how many of the zeros it found.", "right = (said[zeros == 1] == 1).float().mean()"),
]
