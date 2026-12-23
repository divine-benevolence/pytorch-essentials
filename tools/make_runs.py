#!/usr/bin/env python3
"""The recorded runs behind the labs. python3 tools/make_runs.py writes assets/js/runs.js and assets/js/bugs.js.

--check runs the twelve bugs again and compares what they print. The training curves are written once, with the versions
named in the file; they are not repeated in a check, because another processor rounds differently.
"""
import contextlib, io, json, pathlib, sys
root = pathlib.Path(__file__).resolve().parent.parent; sys.path[:0] = [str(root / "code"), str(root / "tools")]
import torch, torch.nn.functional as F
from torch import nn
from concurrent.futures import ProcessPoolExecutor
import digits as D, bugs
torch.set_num_threads(1); X, Y = D.x[D.train], D.y[D.train]; Xt, Yt = D.x[D.test], D.y[D.test]
def bug(i):
    t, code, line, why, fix = bugs.B[i]; ls = code.split("\n"); out = []; keep = D.x.clone()
    for c in (ls, ls[:line - 1] + [fix] + ls[line:]):
        b = io.StringIO()
        with contextlib.redirect_stdout(b): exec(bugs.H + "\n".join(c), {"__name__": "bug"})
        D.x.copy_(keep); out.append(b.getvalue().rstrip())
    return dict(t=t, code=ls, line=line, why=why, fix=fix.strip(), out=out[0], ok=out[1])
def lrs(a):
    name, lr = a; torch.manual_seed(0); net = D.Net(); opt = getattr(torch.optim, name)(net.parameters(), lr=lr); c = []
    for k in range(200):
        ix = torch.randperm(1437)[:64]; l = F.cross_entropy(net(X[ix]), Y[ix]); opt.zero_grad(); l.backward(); opt.step()
        if k % 5 == 0:
            with torch.no_grad(): v = F.cross_entropy(net(X), Y).item()
            c.append(round(min(v, 1e3), 3) if v == v else 1e3)
    return [name, lr, c, round(D.accuracy(net), 3)]
def over(n):
    torch.manual_seed(0); net = D.Net(128); opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=0); c = []
    for r in range(60):
        for ix in torch.randperm(n).split(32): l = F.cross_entropy(net(X[ix]), Y[ix]); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): c.append([round(F.cross_entropy(net(X[:n]), Y[:n]).item(), 4), round(F.cross_entropy(net(Xt), Yt).item(), 4), round(D.accuracy(net), 3)])
    return [n, c]
def body(): return nn.Sequential(nn.Unflatten(1, (1, 8, 8)), nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten())
def learn(net, groups, X, Y, steps):
    opt = torch.optim.AdamW(groups)
    for _ in range(steps):
        ix = torch.randint(0, len(X), (64,)); l = F.cross_entropy(net(X[ix]), Y[ix]); opt.zero_grad(); l.backward(); opt.step()
def freeze(n):
    low, high = Y < 5, Yt >= 5; few = torch.cat([torch.nonzero(Y == d)[:n, 0] for d in range(5, 10)])
    torch.manual_seed(0); old = nn.Sequential(body(), nn.Linear(256, 10)); learn(old, [{"params": old.parameters(), "lr": 3e-3}], X[low], Y[low], 400); res = []
    for way in range(3):
        got = []
        for seed in range(3):
            torch.manual_seed(seed); b, end = body(), nn.Linear(256, 10)
            if way: b.load_state_dict(old[0].state_dict())
            g = [{"params": end.parameters(), "lr": 3e-3}]
            if way == 1: b.requires_grad_(False)
            else: g.append({"params": b.parameters(), "lr": 3e-4 if way else 3e-3})
            net = nn.Sequential(b, end); learn(net, g, X[few], Y[few], 300); got.append(round((net(Xt[high]).argmax(1) == Yt[high]).float().mean().item(), 3))
        res.append(got)
    return [n, res]
def rows(_):
    class Rows(nn.Module):
        def __init__(s): super().__init__(); s.rnn = nn.LSTM(8, 32, batch_first=True); s.out = nn.Linear(32, 10)
        def forward(s, x): return s.out(s.rnn(x.reshape(-1, 8, 8))[0][:, -1])
    torch.manual_seed(0); net = D.fit(Rows()); pics = json.loads((root / "assets/js/digits.js").read_text().split("window.DIGITS = ")[1].rstrip(";\n"))["pics"]
    with torch.no_grad(): return [[[round(v, 3) for v in r] for r in net.out(net.rnn(torch.tensor(p, dtype=torch.float32).reshape(1, 8, 8) / 16)[0][0]).softmax(-1).tolist()] for _, p in pics]
def rev(_):
    N, V, E = 8, 11, 64; torch.manual_seed(0)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.w, s.p = nn.Embedding(V, E), nn.Embedding(2 * N, E); [nn.init.normal_(e.weight, std=.02) for e in (s.w, s.p)]
            s.q = nn.ModuleList(nn.Linear(E, 3 * E, bias=False) for _ in range(2)); s.o = nn.ModuleList(nn.Linear(E, E, bias=False) for _ in range(2)); s.n = nn.ModuleList(nn.RMSNorm(E) for _ in range(5)); s.m = nn.ModuleList(nn.Sequential(nn.Linear(E, 4 * E), nn.GELU(), nn.Linear(4 * E, E)) for _ in range(2))
        def forward(s, i, keep=None):
            x = s.w(i) + s.p(torch.arange(i.shape[1]))
            for k in range(2):
                q, ky, v = s.q[k](s.n[2 * k](x)).chunk(3, -1); a = (q @ ky.mT / E ** .5).masked_fill(torch.ones(i.shape[1], i.shape[1]).tril() == 0, float("-inf")).softmax(-1)
                if keep is not None: keep.append(a[0])
                x = x + s.o[k](a @ v); x = x + s.m[k](s.n[2 * k + 1](x))
            return s.n[4](x) @ s.w.weight.T
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=3e-3); stages = []; word = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6]); seq = torch.cat([word, torch.tensor([10]), word.flip(0)])[None]
    for k in range(401):
        if k in (0, 50, 100, 400):
            keep = []
            with torch.no_grad(): o = net(seq[:, :-1], keep); stages.append(dict(step=k, a=[[[round(v, 2) for v in r] for r in m.tolist()] for m in keep], said=o[0, N:].argmax(-1).tolist()))
        a = torch.randint(0, 10, (128, N)); s = torch.cat([a, torch.full((128, 1), 10), a.flip(1)], 1); l = F.cross_entropy(net(s[:, :-1])[:, N:].flatten(0, 1), s[:, 1:][:, N:].flatten()); opt.zero_grad(); l.backward(); opt.step()
    return stages
if __name__ == "__main__":
    W = lambda name, var, o, say: (root / "assets/js" / name).write_text(f"/* {say} */\nwindow.{var} = " + json.dumps(o, separators=(",", ":"), ensure_ascii=False) + ";\n")
    with ProcessPoolExecutor(4) as ex:
        b = ex.map(bug, range(len(bugs.B)))
        if "--check" in sys.argv:
            old = json.loads((root / "assets/js/bugs.js").read_text().split("window.BUGS = ")[1].rstrip(";\n")); bad = [o["t"] for o, n in zip(old, b) if o != n]
            print(len(old), "bugs,", "same as on the page" if not bad else f"different: {bad}"); sys.exit(bool(bad))
        l = ex.map(lrs, [(n, r) for n in ("AdamW", "SGD") for r in (1e-4, 1e-3, 1e-2, 1e-1, 1.)]); o = ex.map(over, (50, 200, 1437)); f = ex.map(freeze, (2, 5, 10, 40)); r = ex.submit(rows, 0); v = ex.submit(rev, 0)
        b = list(b); W("bugs.js", "BUGS", b, "written by tools/make_runs.py from tools/bugs.py: twelve programs that are wrong, and what they really printed")
        W("runs.js", "RUNS", dict(torch=torch.__version__.split("+")[0], lrs=list(l), over=list(o), freeze=list(f), rows=r.result(), rev=v.result()), "written by tools/make_runs.py: recorded trainings")
    for x in b: print(x["t"], "|", x["out"].replace("\n", " / "), "|", x["ok"].replace("\n", " / "))
