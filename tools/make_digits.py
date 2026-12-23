#!/usr/bin/env python3
"""Train the net of code/digits.py and write what the pages show of it to assets/js/digits.js.

python3 tools/make_digits.py            write
python3 tools/make_digits.py --check    fail if the numbers have moved (tolerance 0.02 for the loss, 1 point for the rest)
"""
import json, pathlib, sys
root = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(root / "code"))
import torch, torch.nn.functional as F
torch.set_num_threads(1)
import digits as D
R = lambda t, n=3: [round(v, n) for v in t.detach().flatten().tolist()]
torch.manual_seed(0); net = D.Net(); start = {k: v.clone() for k, v in net.state_dict().items()}
# one step, taken apart: the first batch of 64
xb, yb = D.x[:64], D.y[:64]; loss = F.cross_entropy(net(xb), yb); loss.backward()
W0, G0 = net.inp.weight.detach().clone(), net.inp.weight.grad.clone(); opt = torch.optim.AdamW(net.parameters(), lr=.01); opt.step()
step = dict(loss=round(loss.item(), 3), after=round(F.cross_entropy(net(xb), yb).item(), 3), w=R(W0[5, 24:32]), g=R(G0[5, 24:32], 4), w1=R(net.inp.weight[5, 24:32]))
# the whole training, and one without zero_grad
torch.manual_seed(0); net = D.Net(); curve = []; D.fit(net, tell=lambda r, l, a: curve.append([round(F.cross_entropy(net(D.x[D.train]), D.y[D.train]).item(), 3), round(F.cross_entropy(net(D.x[D.test]), D.y[D.test]).item(), 3), round(a, 3)]))
torch.manual_seed(0); bad = D.Net(); opt = torch.optim.SGD(bad.parameters(), lr=.5); lost = []
for k in range(120):
    ix = torch.randperm(1437)[:64]; l = F.cross_entropy(bad(D.x[ix]), D.y[ix]); l.backward(); opt.step(); lost.append(round(min(l.item(), 99), 2))
torch.manual_seed(0); ok = D.Net(); opt = torch.optim.SGD(ok.parameters(), lr=.5); good = []
for k in range(120):
    ix = torch.randperm(1437)[:64]; l = F.cross_entropy(ok(D.x[ix]), D.y[ix]); opt.zero_grad(); l.backward(); opt.step(); good.append(round(l.item(), 2))
pics = []
for d in range(10):
    for i in range(1437, 1797):
        if D.y[i] == d and net(D.x[i]).argmax() == d: pics.append([d, [round(v * 16) for v in D.x[i].tolist()]]); break
wrong = [[int(D.y[i]), int(net(D.x[i]).argmax()), [round(v * 16) for v in D.x[i].tolist()]] for i in range(1437, 1797) if net(D.x[i]).argmax() != D.y[i]][:6]
A, B = net.inp, net.out
o = dict(torch=torch.__version__.split("+")[0], W1=R(A.weight), b1=R(A.bias), W2=R(B.weight), b2=R(B.bias), S1=R(start["inp.weight"]), s1=R(start["inp.bias"]), S2=R(start["out.weight"]), s2=R(start["out.bias"]), pics=pics, wrong=wrong, curve=curve, acc=curve[-1][2], step=step, nozero=lost, zero=good, params=sum(p.numel() for p in net.parameters()))
p = root / "assets/js/digits.js"; s = "/* written by tools/make_digits.py: a net of 2,410 numbers, before and after training, and what happened on the way */\nwindow.DIGITS = " + json.dumps(o, separators=(",", ":")) + ";\n"
if "--check" in sys.argv:
    q = json.loads(p.read_text().split("window.DIGITS = ")[1].rstrip(";\n")); same = abs(q["acc"] - o["acc"]) < .011 and max(abs(a[0] - b[0]) for a, b in zip(q["curve"], curve)) < .02 and q["step"]["loss"] == step["loss"]; print("digits", "agree" if same else "DIFFER"); sys.exit(not same)
p.write_text(s); print(len(s), step, curve[-1], lost[::20], good[::20], [w[:2] for w in wrong])
