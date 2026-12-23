#!/usr/bin/env python3
"""Run every operation of the Op Wall in PyTorch and write what happened to _data/ops.json.

python3 tools/make_ops.py            write
python3 tools/make_ops.py --check    fail if a run gives something else

For every op: input, output, whether both share memory, the gradient of the sum of the output, and for every number of the
output the numbers of the input it depends on. That last part is asked of autograd, and where there is no gradient, by
changing one input at a time.
"""
import json, pathlib, sys
import torch, torch.nn.functional as F
torch.set_num_threads(1)
X = "torch.tensor([[1., -2., 3., 0.], [4., 0.5, -1., 2.], [-3., 1., 2., 5.]])"
# id | group | input (x) | other names | code | plain words | watch out | chapter
O = r'''
arange|Make|-|-|torch.arange(6)|Counts. Whole numbers, and the end is left out.|Write 6. with a dot and you get decimals.|01_tensors
linspace|Make|-|-|torch.linspace(0, 1, 5)|Five numbers at equal distance, both ends included.|arange leaves the end out, linspace does not.|01_tensors
zeros|Make|-|-|torch.zeros(2, 3)|Nothing but zeros, in the shape you ask for.|torch.empty is quicker and full of rubbish.|01_tensors
eye|Make|-|-|torch.eye(4)|Ones on the diagonal: the matrix that changes nothing.||01_tensors
randn|Make|-|torch.manual_seed(0)|torch.randn(2, 4)|Dice with a bell curve: middle 0, spread 1.|Set a seed if you want the same dice again.|17_debugging
reshape|Shape|X|-|x.reshape(2, 6)|Same numbers in the same order, other line breaks.|Copies only if it has to. view never copies, and complains instead.|01_tensors
flatten|Shape|X|-|x.flatten()|Everything in one row.|For a batch use flatten(1), or the pictures run together.|01_tensors
T|Shape|X|-|x.T|Rows become columns. No number moves in memory.|The result is no longer in order, so view fails on it.|01_tensors
permute|Shape|torch.arange(12.).reshape(2, 3, 2)|-|x.permute(2, 0, 1)|Puts the axes in another order.|reshape to the same shape gives another picture altogether.|01_tensors
unsqueeze|Shape|torch.tensor([1., 2., 3.])|-|x.unsqueeze(1)|Adds an axis of length one.|x[:, None] is the same.|01_tensors
squeeze|Shape|torch.tensor([[1.], [2.], [3.]])|-|x.squeeze(1)|Takes an axis of length one away.|Without the 1 it takes all of them, also the batch if there is one picture.|01_tensors
expand|Shape|torch.tensor([[1.], [2.], [3.]])|-|x.expand(3, 4)|Repeats without copying: four columns, one memory.|Never write into it.|01_tensors
repeat|Shape|torch.tensor([[1., 2.]])|-|x.repeat(2, 2)|Repeats by copying.|Ask first if broadcasting would do.|01_tensors
cat|Shape|torch.tensor([[1., 2.], [3., 4.]])|y = torch.tensor([[7., 8.]])|torch.cat([x, y])|Glues along an axis that is there already.|All other axes have to agree.|01_tensors
stack|Shape|torch.tensor([1., 2., 3.])|y = torch.tensor([7., 8., 9.])|torch.stack([x, y])|Puts them on top of each other: a new axis.|This is how a list of pictures becomes a batch.|04_data_loading
unfold|Shape|torch.arange(6.)|-|x.unfold(0, 3, 1)|A window of three that slides along.|A view: twelve numbers shown, six stored.|01_tensors
flip|Shape|X|-|x.flip(1)|Back to front.|NumPy gives a view here, PyTorch a copy.|04_data_loading
slice|Pick|X|-|x[1:, 1:3]|A window into the same memory.|Write into it and x changes too.|01_tensors
step|Pick|X|-|x[:, ::2]|Every second column.|Negative steps are not allowed. Use flip.|01_tensors
index|Pick|X|-|x[[2, 0]]|These rows, in this order.|A list of numbers copies, a slice does not.|01_tensors
mask|Pick|X|-|x[x > 1]|All that pass a test, in one row.|The shape depends on the numbers. compile does not like that.|01_tensors
where|Pick|X|-|torch.where(x > 0, x, 0.)|One or the other, place by place.|Both sides are computed. A NaN on the unused side can still spoil the gradient.|17_debugging
gather|Pick|X|i = torch.tensor([[2], [0], [3]])|x.gather(1, i)|From each row the one you point at.|This is what cross-entropy does with the right answer.|07_loss_functions
scatter|Pick|torch.tensor([[5.], [6.], [7.]])|i = torch.tensor([[2], [0], [3]])|torch.zeros(3, 4).scatter(1, i, x)|The way back: puts each number into its place.|Two on the same place: who wins is not fixed.|07_loss_functions
topk|Pick|X|-|x.topk(2, dim=1).values|The two largest of each row.|It also returns where they were, as .indices.|10_transformers
argmax|Pick|X|-|x.argmax(1)|Where the largest is, not how large.|No gradient comes through.|05_training_loop
sort|Pick|X|-|x.sort(dim=1).values|Each row in order.|The gradient travels back to the old places.|01_tensors
tril|Pick|X|-|x.tril()|Keeps the lower left corner.|In a language model it hides the future.|10_transformers
diagonal|Pick|X|-|x.diagonal()|The numbers from corner to corner.||01_tensors
broadcast|Each one|X|b = torch.tensor([10., 20., 30., 40.])|x + b|A row is added to every row.|If b had shape [3] you would get an error. With [3, 1] it goes down the side.|01_tensors
mul|Each one|X|w = torch.tensor([[1.], [0.], [2.]])|x * w|Each row times its own number.|The star is place by place. For matrices use @.|01_tensors
relu|Each one|X|-|F.relu(x)|Negative becomes zero.|Where it is zero, no gradient comes through.|03_nn_module
gelu|Each one|X|-|F.gelu(x)|A soft relu. Usual in language models.||10_transformers
sigmoid|Each one|X|-|torch.sigmoid(x)|Squeezes everything between 0 and 1.|Do not put it before cross-entropy with logits.|07_loss_functions
clamp|Each one|X|-|x.clamp(-1, 2)|Cuts off what sticks out.|What was cut off gets no gradient.|07_loss_functions
round|Each one|X|-|(x / 2).round()|To the nearest whole number, halves to the even one.|The gradient is zero everywhere. Quantizing needs a trick.|02_autograd
dropout|Each one|X|torch.manual_seed(1)|F.dropout(x, 0.5)|Loses half of them at random and doubles the rest.|Only while training. That is what eval() is for.|03_nn_module
sum|Fewer|X|-|x.sum()|All in one number.|Every input gets the gradient 1.|02_autograd
sumdim|Fewer|X|-|x.sum(dim=0)|dim=0 disappears: one number per column.|dim names the axis that goes, not the one that stays.|01_tensors
keepdim|Fewer|X|-|x.mean(dim=1, keepdim=True)|One number per row, and the axis stays with length 1.|So that x - mean fits without a thought.|01_tensors
max|Fewer|X|-|x.amax(dim=1)|The largest of each row.|Equal ones share the gradient here. max picks one.|02_autograd
cumsum|Fewer|X|-|x.cumsum(dim=1)|Running totals.||01_tensors
logsumexp|Fewer|X|-|x.logsumexp(dim=1)|A soft maximum that does not overflow.|log(exp(x).sum()) does overflow.|07_loss_functions
var|Fewer|X|-|x.var(dim=1)|How far they are spread.|Divides by n − 1. The BatchNorm of training divides by n.|08_cnns
norm|Fewer|X|-|x.norm()|The length of it all.|This is what gradient clipping measures.|05_training_loop
matmul|Together|torch.tensor([[1., 2., 0.], [0., 1., 3.]])|w = torch.tensor([[1., 0.], [2., 1.], [0., -1.]])|x @ w|Row times column. The inner sizes meet and vanish.|[2, 3] @ [3, 2] gives [2, 2].|01_tensors
outer|Together|torch.tensor([1., 2., 3.])|y = torch.tensor([1., 0., -1., 2.])|torch.outer(x, y)|Everybody with everybody.|Two short lists make a large table: this is low rank.|01_tensors
einsum|Together|X|y = torch.ones(3, 4)|torch.einsum("ij,ij->i", x, y)|Say with letters which axes meet and which stay.|A letter that is missing on the right is summed.|01_tensors
cdist|Together|torch.tensor([[0., 0.], [3., 4.]])|y = torch.tensor([[0., 0.], [0., 4.], [3., 0.]])|torch.cdist(x, y)|All distances between two sets of points.|At distance 0 PyTorch takes 0 as the gradient.|07_loss_functions
softmax|Together|X|-|x.softmax(dim=1)|Each row becomes chances that add up to 1.|All of a row depend on each other. The gradient of the sum is 0.|07_loss_functions
linear|Layers|torch.tensor([[1., 2., 0.], [0., 1., 3.]])|w = torch.tensor([[1., 0., 2.], [0., 1., -1.]]); b = torch.tensor([0., 10.])|F.linear(x, w, b)|x @ w.T + b. The layer that is everywhere.|The weight is stored as [out, in].|03_nn_module
conv1d|Layers|torch.tensor([[[0., 0., 1., 1., 1., 0.]]])|w = torch.tensor([[[-1., 1.]]])|F.conv1d(x, w)|One small pattern slides along. This one finds edges.|Six in, pattern of two, five out.|08_cnns
conv2d|Layers|torch.arange(16.).reshape(1, 1, 4, 4)|w = torch.ones(1, 1, 3, 3) / 9|F.conv2d(x, w)|The same in two directions. Every output sees nine.||08_cnns
maxpool|Layers|torch.tensor([[[1., 5., 2., 0., 3., 4.]]])|-|F.max_pool1d(x, 2)|Of each pair only the larger one goes on.|The other gets no gradient.|08_cnns
upsample|Layers|torch.tensor([[[1., 5., 2.]]])|-|F.interpolate(x, scale_factor=2)|Makes it larger by saying everything twice.||08_cnns
pad|Layers|torch.tensor([[1., 2.], [3., 4.]])|-|F.pad(x, (1, 2))|A border of zeros: one on the left, two on the right.|The last axis comes first in the list.|08_cnns
layernorm|Layers|X|-|F.layer_norm(x, (4,))|Each row gets middle 0 and spread 1.|Does not care about the rest of the batch. BatchNorm does.|10_transformers
embedding|Layers|torch.tensor([[0., 1.], [2., 3.], [4., 5.]])|i = torch.tensor([2, 0, 2])|F.embedding(i, x)|Looks up rows: word 2, word 0, word 2.|Only the rows that were used get a gradient.|10_transformers
attention|Layers|torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 2.]])|-|F.scaled_dot_product_attention(x, x, x, is_causal=True)|Every row looks at the rows above and at itself, and mixes.|The first can only look at itself.|10_transformers
crossentropy|Layers|torch.tensor([[2., 1., 0.], [0., 3., 0.]])|y = torch.tensor([0, 2])|F.cross_entropy(x, y, reduction="none")|How surprised is it by the right answer?|Give it raw scores. It does the softmax itself.|07_loss_functions
detach|Tape|X|-|x.detach()|The same numbers, no longer on the tape.|Still the same memory.|02_autograd
clone|Tape|X|-|x.clone()|A copy that stays on the tape.|detach().clone() is a copy with no past.|02_autograd
half|Tape|torch.tensor([0.1, 1/3, 1000.1, 70000.])|-|x.to(torch.float16)|Half the bits: three good digits, and nothing above 65504.|bfloat16 keeps the range and has even fewer digits.|12_mixed_precision
bf16|Tape|torch.tensor([0.1, 1/3, 1000.1, 70000.])|-|x.to(torch.bfloat16)|Also 16 bits: a wide range, two to three good digits.||12_mixed_precision
'''
def num(v):
    if v == 0: return 0
    if isinstance(v, bool): return int(v)
    return v if v != v or abs(v) == float("inf") else round(v, 4) if abs(v) < 1e4 else round(v)
def lst(t): return [("inf" if num(v) == float("inf") else num(v)) for v in t.detach().flatten().tolist()]
out = []
for row in O.strip().splitlines():
    i, g, inp, other, code, q, w, c = row.split("|")
    env = {"torch": torch, "F": F}
    def run(x):
        e = dict(env); e["x"] = x
        if other != "-": exec(other, e)
        return eval(code, e)
    r = {"id": i, "g": g, "code": code, "q": q, "w": w, "c": c}
    if other != "-": r["with"] = other
    if inp == "-":
        y = run(None); r.update(o=lst(y), os=list(y.shape), dt=str(y.dtype)[6:])
    else:
        x = eval(X if inp == "X" else inp); r["in"] = "x" if inp == "X" else inp; xg = x.clone().requires_grad_(); y = run(xg); n = x.numel(); dep = [set() for _ in range(y.numel())]
        r.update(i=lst(x), **{"is": list(x.shape)}, o=lst(y), os=list(y.shape), dt=str(y.dtype)[6:], sh=int(run(x).untyped_storage().data_ptr() == x.untyped_storage().data_ptr()))
        yf = y.flatten()
        if y.requires_grad:
            for k in range(y.numel()):
                gr = torch.autograd.grad(yf[k], xg, retain_graph=True, allow_unused=True)[0]
                if gr is not None: dep[k] |= {j for j, v in enumerate(gr.flatten().tolist()) if v}
            r["gr"] = lst(torch.autograd.grad(y.sum(), xg)[0])
        for j in range(n):                       # change one input and see which outputs move
            for d in (-9., 9.):
                z = x.clone().flatten(); z[j] += d; z = run(z.reshape(x.shape))
                if z.shape == y.shape and i != "sort":
                    for k in (z.flatten() != yf.detach()).nonzero().flatten().tolist(): dep[k].add(j)
        if i in ("topk", "sort", "maxpool", "max"):   # name the source itself, not all candidates
            dep = [{int((x.flatten() == v).nonzero()[0])} for v in yf.detach().tolist()] if i != "topk" and i != "sort" else [{int((x[k // y.shape[1]] == v).nonzero()[0]) + (k // y.shape[1]) * x.shape[1]} for k, v in enumerate(yf.detach().tolist())]
        if i == "mask": dep = [{int((x.flatten() == v).nonzero()[m])} for v, m in [(v, yf.detach().tolist()[:k].count(v)) for k, v in enumerate(yf.detach().tolist())]]
        r["dep"] = [sorted(d) for d in dep]
    out.append(r)
p = pathlib.Path(__file__).resolve().parent.parent / "_data/ops.json"
s = "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n]\n"
if "--check" in sys.argv: ok = p.read_text() == s; print(len(out), "ops,", "same as on the page" if ok else "DIFFERENT"); sys.exit(not ok)
p.write_text(s); print(len(out), "ops")
