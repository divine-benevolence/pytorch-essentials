#!/usr/bin/env python3
"""Ask PyTorch for the answers that assets/js/core.js has to give. Writes tools/fixtures.json."""
import json, pathlib, torch, torch.nn.functional as F
from torch import nn
root = pathlib.Path(__file__).resolve().parent.parent; D = json.loads((root / "assets/js/digits.js").read_text().split("window.DIGITS = ")[1].rstrip(";\n")); L = lambda t: [round(v, 6) for v in t.detach().flatten().tolist()]
torch.set_default_dtype(torch.float64); o = {}
W1, b1, W2, b2 = (torch.tensor(D[k]).reshape(s).requires_grad_() for k, s in (("S1", (32, 64)), ("s1", (32,)), ("S2", (10, 32)), ("s2", (10,))))
x = (torch.tensor(D["pics"][3][1]) / 16).requires_grad_(); s = (x @ W1.T + b1).relu() @ W2.T + b2; l = F.cross_entropy(s[None], torch.tensor([3])); l.backward()
o["net"] = dict(s=L(s), loss=l.item(), gx=L(x.grad), W1=L(W1.grad[:, 28]), W2=L(W2.grad[3]), b1=L(b1.grad))
def walk(kind, lr, n=20):
    p = torch.tensor([-9., 2.6], requires_grad=True); opt = torch.optim.SGD([p], lr=lr, momentum=0 if kind == "SGD" else .9) if kind != "Adam" else torch.optim.Adam([p], lr=lr)
    for _ in range(n): opt.zero_grad(); (.5 * (p[0] ** 2 / 12 + p[1] ** 2)).backward(); opt.step()
    return L(p)
o["walk"] = [[k, lr, walk(k, lr)] for k in ("SGD", "momentum", "Adam") for lr in (.1, .7, 1.9)]
V = [0.1, 1 / 3, -1.0, 65504, 65519, 65520, 70000, 1e-8, 3e-6, 1e-40, 1.003, 300 ** 2, 5.96e-8, 0.0]
o["store"] = [[k, v, str(torch.tensor(v, dtype=torch.float64).to(getattr(torch, k)).to(torch.float64).item())] for k in ("float32", "bfloat16", "float16") for v in V]
k = torch.arange(9.) - 3; pic = torch.tensor(D["pics"][5][1], dtype=torch.float64); o["conv"] = [[st, pad, L(F.conv2d(pic.reshape(1, 1, 8, 8), k.reshape(1, 1, 3, 3), stride=st, padding=pad))] for st in (1, 2) for pad in (0, 1)]
def field(layers, i):
    n = 60; x = torch.zeros(1, 1, n, requires_grad=True); h = x
    for a, b in layers: h = F.conv1d(h, torch.ones(1, 1, a), stride=b)
    h[0, 0, i].backward(); z = x.grad[0, 0].nonzero().flatten(); return [z[0].item(), z[-1].item()]
o["field"] = [[l, i, field(l, i)] for l, i in ([[[3, 1]] * 3, 4], [[[3, 2], [3, 1], [3, 2]], 2], [[[5, 1], [3, 2]], 3])]
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
p = nn.Parameter(torch.zeros(1)); opt = torch.optim.SGD([p], lr=1.); sc = SequentialLR(opt, [LinearLR(opt, .1, total_iters=100), CosineAnnealingLR(opt, 900)], milestones=[100]); r = []
for t in range(1000): r.append(opt.param_groups[0]["lr"]); opt.step(); sc.step()
o["sched"] = [[t, r[t]] for t in (0, 30, 99, 100, 400, 999)]
shapes = [[3, 4], [4], [3, 1], [1], [3], [2, 3, 4], [2, 1, 4], [2, 1, 1]]; o["bcast"] = []
for a in shapes:
    for b in shapes:
        try: q = list(torch.broadcast_shapes(a, b))
        except RuntimeError: q = None
        o["bcast"].append([a, b, q])
class Box(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Linear(4, 4); s.b = [nn.Linear(4, 4)]; s.c = nn.ModuleList([nn.Linear(4, 4)]); s.d = torch.ones(4); s.e = nn.Parameter(torch.ones(4)); s.register_buffer("f", torch.ones(4)); s.g = nn.Dropout(.5); s.register_buffer("h", torch.ones(4), persistent=False)
b = Box(); ps, bs, sd = [{n.split(".")[0] for n in q} for q in (dict(b.named_parameters()), dict(b.named_buffers()), b.state_dict())]; o["signin"] = {k: [k in ps, k in ps or k in bs, k in sd] for k in "abcdefgh"}
(root / "tools/fixtures.json").write_text(json.dumps(o, separators=(",", ":"))); print({k: len(v) for k, v in o.items()}, o["signin"])
