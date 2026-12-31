/* walk-vision.js: images, detection, segmentation, tracking. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, T, dot, mul, range, clip, n, sg, list, norm, softmax, inv } = WALK.h, R = WALK.R18, add = WALK.add;
const N0 = x => n(x, 0), N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), BX = ['x1', 'y1', 'x2', 'y2'];
const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]), inter = (a, b) => area([Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])]), iou = (a, b) => { const i = inter(a, b); return i / (area(a) + area(b) - i); };
const IMG = [[0, 0, 1, 1, 0], [0, 1, 2, 1, 0], [1, 2, 3, 1, 0], [1, 2, 1, 0, 0], [0, 1, 0, 0, 1]];

add('conv2d', {
  t: 'Convolution: one small window, moved over the image',
  task: 'A 3 × 3 kernel slides over a 5 × 5 image. At each place, nine products are added. The kernel finds the same pattern wherever it is.',
  ctl: [{ k: 'k', label: 'Kernel', v: 'edge', data: 1, o: [['edge', 'Vertical edges (Sobel)'], ['blur', 'Blur'], ['r18', 'A real ResNet-18 kernel']] }, { k: 's', label: 'Stride', v: 1, o: [[1, '1'], [2, '2']] }, { k: 'p', label: 'Padding', v: 0, o: [[0, '0'], [1, '1']] }],
  given: c => ({ X: [IMG, 'Image: 5 × 5 pixels.', { d: 0 }], K: [c.k === 'edge' ? [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] : c.k === 'blur' ? range(3).map(() => [0.1, 0.1, 0.1]) : range(3).map(i => R.K[2].slice(3 * i, 3 * i + 3)), 'Kernel.', { d: c.k === 'r18' ? 3 : 1 }], b: [0.5, 'Bias.', { d: 1 }] }),
  run({ X, K, b }, c, s) {
    const P = c.p ? [Array(7).fill(0), ...X.map(r => [0, ...r, 0]), Array(7).fill(0)] : X, H = Math.floor((P.length - 3) / c.s) + 1, win = (i, j) => range(3).map(a => range(3).map(d => P[i * c.s + a][j * c.s + d])), w0 = win(0, 0), p0 = zip(w0, K, (x, y) => x * y), Y = range(H).map(i => range(H).map(j => sum(zip(win(i, j), K, (x, y) => x * y)) + b));
    s('Add a border', c.p ? 'P = X with a frame of zeros' : 'P = X', ['X'], { P: [P, 'image that the window moves over', { d: 0 }] }, `size of the output: ⌊(5 + 2 · ${c.p} − 3) / ${c.s}⌋ + 1 = ${H}`);
    s('Cut out the first window', 'w = P[0..2, 0..2]', ['P'], { w: [w0, 'the pixels under the kernel', { d: 0 }] }, '');
    s('Multiply it with the kernel', 'm = w ⊙ K', ['w', 'K'], { m: [p0, 'nine products', { d: 3 }] }, '', (i, j) => `${N0(w0[i][j])} · (${N3(K[i][j])}) = ${N3(p0[i][j])}`);
    s('Add them up', 'y = Σ m + b', ['m', 'b'], { y: [sum(p0) + b, 'first output pixel'] }, `${N3(sum(p0))} + ${N1(b)} = ${N3(sum(p0) + b)}`);
    s('Move on and repeat', 'Y_{ij} = Σ K ⊙ P[window at (i·s, j·s)] + b', ['K', 'P', 'b'], { Y: [Y, 'feature map'] }, `stride ${c.s}`, (i, j) => `window at row ${i * c.s}, column ${j * c.s}: ${win(i, j).map(r => r.join(' ')).join(' / ')} → ${N3(Y[i][j])}`);
    s('Pool: keep the strongest answer of each 2 × 2 field', 'Q = max over 2 × 2 fields of Y', ['Y'], { Q: [H < 2 ? Y : range(Math.floor(H / 2)).map(i => range(Math.floor(H / 2)).map(j => Math.max(Y[2 * i][2 * j], Y[2 * i][2 * j + 1], Y[2 * i + 1][2 * j], Y[2 * i + 1][2 * j + 1]))), 'smaller map; a shift by one pixel changes little'] }, '');
  }
});

add('iou', {
  t: 'IoU, GIoU, DIoU, CIoU: how well do two boxes agree?',
  task: 'IoU is the shared area divided by the area of both together. It is 0 for all boxes that do not touch, near or far, and then gives a detector nothing to learn from. The later versions add terms that still do.',
  ctl: [{ k: 'c', label: 'Prediction', v: 0, data: 1, o: [[0, 'overlaps'], [1, 'does not touch'], [2, 'same centre, wrong shape']] }],
  given: c => ({ P: [[[2, 2, 7, 6], [8, 7, 11, 9], [4, 1, 6, 8]][c.c], 'Predicted box.', { d: 1, c: BX }], G: [[3, 3, 7, 6], 'True box.', { d: 1, c: BX }] }),
  run({ P, G }, c, s) {
    const I = [Math.max(P[0], G[0]), Math.max(P[1], G[1]), Math.min(P[2], G[2]), Math.min(P[3], G[3])], a = inter(P, G), u = area(P) + area(G) - a, C = [Math.min(P[0], G[0]), Math.min(P[1], G[1]), Math.max(P[2], G[2]), Math.max(P[3], G[3])], v0 = a / u, g = v0 - (area(C) - u) / area(C), ce = b => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], [cp, cg] = [ce(P), ce(G)], r2 = (cp[0] - cg[0]) ** 2 + (cp[1] - cg[1]) ** 2, d2 = (C[2] - C[0]) ** 2 + (C[3] - C[1]) ** 2, di = v0 - r2 / d2, v = 4 / Math.PI ** 2 * (Math.atan((G[2] - G[0]) / (G[3] - G[1])) - Math.atan((P[2] - P[0]) / (P[3] - P[1]))) ** 2, al = v / (1 - v0 + v + 1e-9);
    s('Corners of the overlap', 'I = [max(x1, y1),   min(x2, y2)] of P and G', ['P', 'G'], { I: [I, 'overlap box; if x2 < x1 or y2 < y1 there is none', { d: 1, c: BX }] }, '');
    s('Areas', 'A_i = area(I),   A_u = area(P) + area(G) − A_i', ['I', 'P', 'G'], { 'A_i': [a, 'shared area', { d: 2 }], 'A_u': [u, 'area of both together', { d: 2 }] }, `${N2(area(P))} + ${N2(area(G))} − ${N2(a)} = ${N2(u)}`);
    s('IoU', 'IoU = @{A_i}{A_u}', ['A_i', 'A_u'], { IoU: [v0, 'between 0 and 1'] }, `${N3(v0)}`);
    s('GIoU: punish the empty space', 'GIoU = IoU − @{area(C) − A_u}{area(C)}', ['P', 'G', 'IoU', 'A_u'], { C: [C, 'smallest box around both', { d: 1, c: BX }], GIoU: [g, 'goes down to −1 for boxes far apart'] }, `area(C) = ${N2(area(C))}`);
    s('DIoU: punish the distance of the centres', 'DIoU = IoU − @{ρ^2}{d^2}', ['C', 'IoU'], { 'ρ^2': [r2, 'squared distance of the centres', { d: 2 }], 'd^2': [d2, 'squared diagonal of C', { d: 2 }], DIoU: [di, 'also pulls when the boxes do not touch'] }, `${N3(v0)} − ${N2(r2)}/${N2(d2)} = ${N3(di)}`);
    s('CIoU: punish the wrong shape', 'CIoU = DIoU − α · v,   v = @{4}{π^2} (atan @{w_G}{h_G} − atan @{w_P}{h_P})^2', ['DIoU', 'P', 'G'], { v: [v, 'difference of the aspect ratios', { d: 4 }], CIoU: [di - al * v, 'what most YOLO versions train with; the loss is 1 − CIoU'] }, `α = v / (1 − IoU + v) = ${N3(al)}`);
  }
});

add('nms', {
  t: 'Non-maximum suppression: one box for each object',
  task: 'A detector answers with several boxes for the same object. NMS takes the most confident box, deletes everything that overlaps it too much, and repeats.',
  ctl: [{ k: 't', label: 'IoU threshold', v: 0.5, o: [[0.3, '0.3'], [0.5, '0.5'], [0.8, '0.8']] }],
  given: () => ({ B: [[[10, 10, 50, 60], [12, 11, 52, 58], [60, 20, 90, 70], [14, 20, 48, 66], [62, 24, 94, 72]], 'Five boxes of one class.', { d: 0, r: range(5).map(i => 'box ' + (i + 1)), c: BX }], p: [[0.92, 0.85, 0.78, 0.60, 0.74], 'Confidence of each box.', { d: 2 }] }),
  run({ B, p }, c, s) {
    const bl = range(5).map(i => 'box ' + (i + 1)), S = B.map(a => B.map(b => iou(a, b))); let left = range(5).sort((a, b) => p[b] - p[a]), keep = [], al = Array(5).fill(1), r = 0;
    s('Sort by confidence', 'π = argsort(−p)', ['p'], { π: [left.map(i => i + 1), 'order in which the boxes are looked at', 'int32'], alive: [al, '1 for boxes that are still in the game', { ty: 'bool', c: bl }] }, '');
    s('Overlap of every pair', 'S_{ij} = IoU(B_i, B_j)', ['B'], { S: [S, 'symmetric table', { d: 2, r: bl, c: bl }] }, '', (i, j) => `shared ${N0(inter(B[i], B[j]))}, together ${N0(area(B[i]) + area(B[j]) - inter(B[i], B[j]))} → ${N3(S[i][j])}`);
    while (left.length && r++ < 5) { const k = left[0]; keep.push(k); const dead = left.slice(1).filter(j => S[k][j] > c.t); left = left.slice(1).filter(j => !dead.includes(j)); al = al.map((v, i) => i === k || dead.includes(i) ? 0 : v); s(`Round ${r}: keep box ${k + 1}`, 'keep the best that is alive,   delete every j with S[best, j] > t', ['π', 'S', 'alive'], { out: [keep.map(i => i + 1), 'final detections', 'int32'], alive: [al] }, dead.length ? `deleted: ${dead.map(j => `box ${j + 1} (IoU ${N2(S[k][j])})`).join(', ')}` : 'nothing overlaps it enough'); }
    s('Result', 'D = B[out]', ['B', 'out'], { D: [keep.map(i => B[i]), 'boxes that are returned', { d: 0, r: keep.map(i => 'box ' + (i + 1)), c: BX }] }, `${keep.length} of 5. A high threshold leaves duplicates, a low one deletes neighbours in a crowd.`);
  }
});

add('ap', {
  t: 'Average precision: from ranked boxes to one number',
  task: 'All detections of a class are sorted by confidence. Going down the list, precision and recall are computed after each one. The area under that curve is the average precision.',
  ctl: [{ k: 't', label: 'A hit needs an IoU of', v: 0.5, o: [[0.5, '0.50'], [0.75, '0.75']] }],
  given: () => ({ p: [[0.95, 0.91, 0.85, 0.80, 0.70, 0.62], 'Confidence of the detections, sorted.', { d: 2 }], o: [[0.92, 0.81, 0.30, 0.66, 0.10, 0.78], 'IoU of each with its best free object.', { d: 2 }], G: [5, 'Number of true objects.', 'int32'] }),
  run({ p, o, G }, c, s) {
    const h = o.map(v => v >= c.t ? 1 : 0); let a = 0; const tp = h.map(v => (a += v)), pr = tp.map((v, i) => v / (i + 1)), rc = tp.map(v => v / G), en = pr.map((_, i) => Math.max(...pr.slice(i))), gr = range(11).map(i => i / 10), at = gr.map(r => { const k = rc.findIndex(v => v >= r - 1e-9); return k < 0 ? 0 : en[k]; }), g101 = range(101).map(i => i / 100).map(r => { const k = rc.findIndex(v => v >= r - 1e-9); return k < 0 ? 0 : en[k]; }), cc = { c: p.map((_, i) => 'det ' + (i + 1)) };
    s('Hit or miss?', 'h = [o ≥ t]', ['o'], { h: [h, '1 for a true positive', { ty: 'bool', ...cc }] }, `t = ${c.t}`);
    s('Count the hits so far', 'TP = cumulative sum of h', ['h'], { TP: [tp, 'true positives among the first k', { ty: 'int32', ...cc }] }, '');
    s('Precision and recall', 'P = @{TP}{k},   R = @{TP}{G}', ['TP', 'G'], { P: [pr, 'share of the detections that are right', cc], R: [rc, 'share of the objects that are found', cc] }, '', { P: (i, j) => `${tp[j]} / ${j + 1} = ${N3(pr[j])}`, R: (i, j) => `${tp[j]} / ${G} = ${N3(rc[j])}` });
    s('Remove the zigzag', 'E_k = max_{j ≥ k} P_j', ['P'], { E: [en, 'precision envelope: the best that can be had at this recall or higher', cc] }, '');
    s('Read it at fixed recalls', 'a(r) = E at the first R ≥ r', ['E', 'R'], { a: [at, 'precision at recall 0, 0.1, … 1; 0 where it is never reached', { c: gr.map(N1) }] }, '11 points here; COCO uses 101');
    s('Average', 'AP = mean of a over 101 recalls', ['a'], { AP: [mean(g101), 'average precision'] }, `COCO’s main number is the mean over ten IoU thresholds and all classes. At IoU ${c.t} this class gets ${N3(mean(g101))}`);
  }
});

add('hungarian', {
  t: 'Hungarian matching: every object gets exactly one query',
  task: 'DETR predicts a fixed set of boxes and has to know which prediction is responsible for which object. A cost is computed for every pair, and the assignment with the lowest total is chosen.',
  given: () => ({ P: [[[0.8, 0.1], [0.3, 0.6], [0.4, 0.5]], 'Predicted class probabilities: 3 queries × 2 classes.', { d: 1, r: ['query 1', 'query 2', 'query 3'], c: ['cat', 'boat'] }], L: [[[0.10, 0.90], [0.35, 0.20], [0.15, 0.30]], 'Box distance (L1) from each query to each object.', { d: 2, r: ['query 1', 'query 2', 'query 3'], c: ['object 1', 'object 2'] }], y: [[0, 1], 'Class of each object: cat, boat.', { ty: 'int32', fix: 1 }] }),
  run({ P, L, y }, c, s) {
    const o = { r: ['query 1', 'query 2', 'query 3'], c: ['object 1', 'object 2'] }, C = P.map((p, i) => y.map((k, j) => -p[k] + 5 * L[i][j])), gr = [0, 1].map(j => C.map(r => r[j]).reduce((a, v, i, z) => v < z[a] ? i : a, 0)), al = []; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b) al.push([a, b, C[a][0] + C[b][1]]); const best = al.reduce((a, b) => b[2] < a[2] ? b : a);
    s('Cost of every pair', 'C_{ij} = −P[i, y_j] + 5 · L_{ij}', ['P', 'y', 'L'], { C: [C, 'low if the class is right and the box is near', o] }, '', (i, j) => `−${N1(P[i][y[j]])} + 5 · ${N2(L[i][j])} = ${N3(C[i][j])}`);
    s('What each object would like', 'g_j = argmin_i C_{ij}', ['C'], { g: [gr.map(i => i + 1), 'best query for each object', { ty: 'int32', c: o.c }] }, gr[0] === gr[1] ? 'Both want the same query. Only one can have it.' : 'No conflict in this case.');
    s('Try all assignments', 'total = C[a, 1] + C[b, 2],   a ≠ b', ['C'], { total: [al, 'query for object 1, query for object 2, cost; the lowest is framed', { d: 3, c: ['obj 1', 'obj 2', 'cost'], hl: (i) => al[i] === best }] }, 'The Hungarian algorithm finds the same answer in about n^3 steps, without trying all.');
    s('Assign', 'σ = the best assignment', ['total'], { σ: [[0, 1, 2].map(i => best[0] === i ? 1 : best[1] === i ? 2 : 0), 'object of each query; 0 means “no object”', { ty: 'int32', c: o.r }] }, `total cost ${N3(best[2])}`);
    s('Loss', 'matched queries learn class and box,   the others learn “no object”', ['σ'], { t: [[0, 1, 2].map(i => best[0] === i || best[1] === i ? 1 : 0), '1 if the query is trained on a box', 'bool'] }, 'Since only one query is rewarded for each object, no NMS is needed later.');
  }
});

add('tal', {
  t: 'Task-aligned assignment: let the prediction choose its teachers',
  task: 'A YOLO model has thousands of places that could predict an object. TAL gives the object to those places that already do well at both jobs, naming the class and drawing the box.',
  ctl: [{ k: 'k', label: 'Places for each object', v: 2, o: [[1, '1'], [2, '2'], [3, '3']] }, { k: 'β', label: 'Weight of the box β', v: 6, o: [[1, '1'], [6, '6']] }],
  given: () => ({ s: [[0.70, 0.30, 0.55, 0.90, 0.20], 'Class score of five anchor points for this object.', { d: 2, c: range(5).map(i => 'pt ' + (i + 1)) }], u: [[0.62, 0.85, 0.80, 0.20, 0.78], 'IoU of the box that each point predicts.', { d: 2, c: range(5).map(i => 'pt ' + (i + 1)) }], in: [[1, 1, 1, 0, 1], '1 if the point lies inside the object.', { ty: 'bool', fix: 1 }] }),
  run({ s: sc, u, in: ins }, c, s) {
    const cc = { c: range(5).map(i => 'pt ' + (i + 1)) }, t = sc.map((v, i) => Math.sqrt(v) * u[i] ** c.β * ins[i]), top = range(5).sort((a, b) => t[b] - t[a]).slice(0, c.k).filter(i => t[i] > 0), M = range(5).map(i => top.includes(i) ? 1 : 0), mt = Math.max(...t), mu = Math.max(...top.map(i => u[i])), w = t.map((v, i) => M[i] * v / mt * mu);
    s('Measure the alignment', 't = s^{0.5} · u^{β} · in', ['s', 'u', 'in'], { t: [t, 'high only if class and box are both good', { d: 4, ...cc }] }, `β = ${c.β}`, (i, j) => `${N2(sc[j])}^{0.5} · ${N2(u[j])}^{${c.β}} · ${ins[j]} = ${N4(t[j])}`);
    s('Take the best places', 'M = top-k of t', ['t'], { M: [M, '1 for points that will learn this object', { ty: 'bool', ...cc }] }, `k = ${c.k}. YOLOv8 uses 10. Point 4 has the best class score but lies outside.`);
    s('Soft target for the class', 'y = M · @{t}{max t} · max(u)', ['M', 't', 'u'], { y: [w, 'the best place is asked for a score equal to its IoU', cc] }, 'So the confidence learns to say how good the box is, which is what NMS needs.');
    s('Weight of the box loss', 'L_{box} = @{Σ y · (1 − CIoU)}{Σ y}', ['y', 'u'], { 'L_{box}': [sum(w.map((v, i) => v * (1 - u[i]))) / sum(w), 'box loss, here with plain IoU'] }, 'Well-aligned points count more.');
  }
});

add('dfl', {
  t: 'Distribution focal loss: a box edge as a small histogram',
  task: 'Instead of one number, the network gives a probability for each whole distance from 0 to 7. The edge is the mean of that distribution, so it can lie between two marks and also say how sure it is.',
  given: () => ({ z: [[-1.0, 0.2, 1.5, 2.8, 2.1, 0.3, -0.8, -1.5], 'Logits for the distances 0 … 7 of the left edge.', { d: 1, c: range(8).map(String) }], y: [3.4, 'True distance in units of the stride.', { d: 1 }], S: [8, 'Stride of this feature map in pixels.', 'int32'] }),
  run({ z, y, S }, c, s) {
    const p = softmax(z), d = sum(p.map((v, i) => v * i)), Y = clip(y, 0, 6.999), l = Math.floor(Y), wl = l + 1 - Y, wr = Y - l, L = -(wl * Math.log(p[l]) + wr * Math.log(p[l + 1])), cc = { c: range(8).map(String) }, tg = range(8).map(i => i === l ? wl : i === l + 1 ? wr : 0);
    s('Turn the logits into a distribution', 'p = softmax(z)', ['z'], { p: [p, 'probability of each distance', cc] }, '');
    s('Take the mean', 'd = Σ_i i · p_i', ['p'], { d: [d, 'predicted distance'] }, `${p.map((v, i) => `${i}·${N2(v)}`).join(' + ')} = ${N3(d)}`);
    s('Scale to pixels', 'edge = d · S', ['d', 'S'], { edge: [d * S, 'pixels from the anchor point to the left edge', { d: 2 }] }, `truth: ${N1(y * S)} pixels`);
    s('Split the truth between two marks', 'q_l = r − y,   q_r = y − l', ['y'], { q: [tg, 'target distribution', { d: 2, ...cc }] }, `${N1(Y)} lies between ${l} and ${l + 1}`);
    s('Loss', 'L = −Σ q · ln p', ['q', 'p'], { L: [L, 'pushes probability to the two neighbours of the truth', { d: 4 }] }, `−(${N2(wl)} · ln ${N3(p[l])} + ${N2(wr)} · ln ${N3(p[l + 1])}) = ${N4(L)}`);
  }
});

add('roialign', {
  t: 'RoIAlign: cut a box out of a feature map without rounding',
  task: 'A box in the image falls between the cells of the feature map. Rounding it would shift the features by up to a cell. RoIAlign reads the map at exact positions, by mixing the four nearest cells.',
  given: () => ({ F: [[[1, 2, 4, 7], [3, 5, 6, 8], [2, 4, 9, 5], [0, 1, 3, 2]], 'Feature map with stride 16.', { d: 0 }], B: [[14, 10, 46, 42], 'Box in image pixels.', { d: 0, c: BX }] }),
  run({ F, B }, c, s) {
    const b = B.map(v => v / 16 - 0.5), w = (b[2] - b[0]) / 2, h = (b[3] - b[1]) / 2, P = [0, 1].flatMap(i => [0, 1].map(j => [b[0] + (j + .5) * w, b[1] + (i + .5) * h])), rd = ([x, y]) => { x = clip(x, 0, 3); y = clip(y, 0, 3); const x0 = Math.min(Math.floor(x), 2), y0 = Math.min(Math.floor(y), 2), a = x - x0, d = y - y0; return { w: [(1 - a) * (1 - d), a * (1 - d), (1 - a) * d, a * d], v: [F[y0][x0], F[y0][x0 + 1], F[y0 + 1][x0], F[y0 + 1][x0 + 1]] }; }, Q = P.map(rd), O = Q.map(q => dot(q.w, q.v)), pl = { r: ['bin 1', 'bin 2', 'bin 3', 'bin 4'] };
    s('Express the box in feature cells', 'b = @{B}{16} − ½', ['B'], { b: [b, 'not whole numbers, and they stay that way', { c: BX }] }, 'The ½ is there because a cell stands for its centre.');
    s('Place the sampling points', 'P = centres of the 2 × 2 bins of b', ['b'], { P: [P, 'position (x, y) of one point in each bin', { c: ['x', 'y'], ...pl }] }, 'Mask R-CNN uses four points for each bin and averages them.');
    s('Weights of the four neighbours', 'w = (1 − a)(1 − d),   a(1 − d),   (1 − a)d,   a·d', ['P'], { w: [Q.map(q => q.w), 'a and d are the fractional parts of x and y', { c: ['↖', '↗', '↙', '↘'], ...pl }] }, '');
    s('Values of the four neighbours', 'v = F at the four cells around P', ['F', 'P'], { v: [Q.map(q => q.v), 'cells that are read', { d: 0, c: ['↖', '↗', '↙', '↘'], ...pl }] }, '');
    s('Mix', 'O = Σ w ⊙ v', ['w', 'v'], { O: [[O.slice(0, 2), O.slice(2)], 'fixed-size output for the box head'] }, '', (i, j) => `${Q[2 * i + j].w.map((a, k) => `${N2(a)}·${N0(Q[2 * i + j].v[k])}`).join(' + ')} = ${N3(O[2 * i + j])}`);
  }
});

add('segmetrics', {
  t: 'Dice, IoU and mIoU: grading a mask',
  task: 'Prediction and truth are compared pixel by pixel. Because most pixels are background, plain accuracy looks good even for a useless mask. IoU and Dice look only at the object.',
  given: () => ({ P: [[[0.1, 0.2, 0.7, 0.9], [0.2, 0.6, 0.9, 0.8], [0.1, 0.3, 0.6, 0.4], [0.0, 0.1, 0.2, 0.1]], 'Predicted probability of “object”.', { d: 1 }], Y: [[[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], 'True mask.', 'bool'] }),
  run({ P, Y }, c, s) {
    const M = map(P, v => v > 0.5 ? 1 : 0), D = zip(M, Y, (a, b) => a && b ? 'TP' : a ? 'FP' : b ? 'FN' : 'TN'), k = q => flat(D).filter(v => v === q).length, [tp, fp, fn, tn] = ['TP', 'FP', 'FN', 'TN'].map(k), i1 = tp / (tp + fp + fn), i0 = tn / (tn + fp + fn), it = sum(zip(P, Y, (a, b) => a * b)), sd = (2 * it + 1) / (sum(P) + sum(Y) + 1);
    s('Make a decision for each pixel', 'M = [P > 0.5]', ['P'], { M: [M, 'predicted mask', 'bool'] }, '');
    s('Compare', 'D = compare M with Y', ['M', 'Y'], { D: [D, 'kind of each pixel', { ty: 'label' }], n: [[tp, fp, fn, tn], 'counts', { ty: 'count', c: ['TP', 'FP', 'FN', 'TN'] }] }, '');
    s('IoU and Dice', 'IoU = @{TP}{TP + FP + FN},   Dice = @{2TP}{2TP + FP + FN}', ['n'], { IoU: [i1, 'overlap of the object'], Dice: [2 * tp / (2 * tp + fp + fn), 'the same information on another scale: Dice = 2·IoU / (1 + IoU)'] }, `pixel accuracy would be ${N3((tp + tn) / 16)}`);
    s('Average over the classes', 'mIoU = @{IoU_{object} + IoU_{background}}{2}', ['IoU', 'n'], { mIoU: [(i1 + i0) / 2, 'every class counts the same, however small'] }, `background: ${tn} / ${tn + fp + fn} = ${N3(i0)}`);
    s('Dice as a loss', 'L = 1 − @{2 Σ P ⊙ Y + 1}{Σ P + Σ Y + 1}', ['P', 'Y'], { L: [1 - sd, 'computed from the probabilities, so that it has a gradient', { d: 4 }] }, `Σ P ⊙ Y = ${N2(it)}`);
  }
});

add('kalman', {
  t: 'Kalman filter: guess where the box goes, then correct',
  task: 'A tracker follows one coordinate of a box. It keeps a guess of position and speed and knows how unsure it is. Each new detection pulls the guess towards itself, more strongly if the filter was unsure.',
  ctl: [{ k: 'R', label: 'Noise of the detector', v: 4, o: [[1, '1 (precise)'], [4, '4'], [100, '100 (poor)']] }],
  given: () => ({ x: [[100, 5], 'State: position and speed in pixels.', { d: 1, c: ['position', 'speed'] }], P: [[[10, 0], [0, 4]], 'Uncertainty of the state (covariance).', { d: 2 }], z: [108, 'New detection.', { d: 1 }] }),
  run({ x, P, z }, c, s) {
    const F = [[1, 1], [0, 1]], Q = [[0.25, 0.5], [0.5, 1]], xp = F.map(r => dot(r, x)), Pp = zip(mul(mul(F, P), T(F)), Q, (a, b) => a + b), y = z - xp[0], S = Pp[0][0] + c.R, K = [Pp[0][0] / S, Pp[1][0] / S], xn = xp.map((v, i) => v + K[i] * y), Pn = Pp.map((r, i) => r.map((v, j) => v - K[i] * Pp[0][j])), nm = { c: ['position', 'speed'] };
    s('Predict the state', 'F = [1, 1;  0, 1],   x ← F x', ['x'], { F: [F, 'position grows by speed', { d: 0 }], x: [xp, null, { d: 2, ...nm }] }, `${N1(x[0])} + ${N1(x[1])} = ${N1(xp[0])}`);
    s('Predict the uncertainty', 'P ← F P F^T + Q', ['F', 'P'], { P: [Pp, null, { d: 2 }] }, 'It grows, because the object may speed up or slow down (Q).');
    s('Surprise', 'r = z − x_{position}', ['z', 'x'], { r: [y, 'difference between detection and prediction', { d: 2 }] }, `${N1(z)} − ${N1(xp[0])} = ${N2(y)}`);
    s('How much to trust the detection', 'K = @{P_{:1}}{P_{11} + R}', ['P'], { K: [K, 'Kalman gain: 0 ignores the detection, 1 believes it', nm] }, `R = ${c.R}: ${N2(Pp[0][0])} / (${N2(Pp[0][0])} + ${c.R}) = ${N3(K[0])}`);
    s('Correct the state', 'x ← x + K · r', ['x', 'K', 'r'], { x: [xn] }, 'The speed is corrected too, although only a position was measured.', (i, j) => `${N2(xp[j])} + ${N3(K[j])} · ${N2(y)} = ${N3(xn[j])}`);
    s('Correct the uncertainty', 'P ← (I − K H) P', ['P', 'K'], { P: [Pn] }, 'It shrinks, because something was measured.  H = [1, 0]');
  }
});

add('arcface', {
  t: 'ArcFace: a margin between faces',
  task: 'Faces of one person should lie close together, and far from others. ArcFace compares directions only, and makes the task harder on purpose: the right class must win even after its angle has been enlarged.',
  ctl: [{ k: 'm', label: 'Margin m', v: 0.5, o: [[0, '0 (none)'], [0.3, '0.3'], [0.5, '0.5']] }],
  given: () => ({ f: [[0.9, 0.5, -0.2], 'Embedding of one photo.', { d: 1 }], W: [[[1.0, 0.2, 0.1], [0.6, 0.9, -0.3], [-0.2, 0.4, 1.0]], 'One direction for each person.', { d: 1, r: ['Ada', 'Ben', 'Cho'] }] }),
  run({ f, W }, c, s) {
    const S = 16, y = 0, nm = { c: ['Ada', 'Ben', 'Cho'] }, co = W.map(w => dot(w, f) / norm(w) / norm(f)), th = co.map(v => Math.acos(clip(v, -1, 1))), cm = co.map((v, i) => i === y ? Math.cos(th[i] + c.m) : v), z = cm.map(v => S * v), p = softmax(z), p0 = softmax(co.map(v => S * v));
    s('Compare directions', 'cos θ = @{W f}{‖W‖ ‖f‖}', ['W', 'f'], { 'cos θ': [co, 'similarity with each person', nm] }, '');
    s('Turn into angles', 'θ = arccos(cos θ)', ['cos θ'], { θ: [th, 'in radians', nm] }, `in degrees: ${th.map(v => N0(v * 180 / Math.PI)).join(', ')}`);
    s('Add the margin to the right class', 'c = cos(θ + m)  for the right person,   cos θ  for the others', ['θ'], { c: [cm, 'similarity after the handicap', nm] }, `the photo shows Ada; m = ${c.m}: cos(${N3(th[0])} + ${c.m}) = ${N3(cm[0])}`);
    s('Scale and softmax', 'p = softmax(16 · c)', ['c'], { p: [p, 'probability of each person', nm] }, `without the margin: ${list(p0)}. Real training uses the scale 64.`);
    s('Loss', 'L = −ln p_{Ada}', ['p'], { L: [-Math.log(p[0]), 'stays large until the angle is smaller by the margin', { d: 4 }] }, `without the margin it would already be ${N4(-Math.log(p0[0]))}`);
  }
});

add('vit', {
  t: 'ViT: an image becomes a sentence',
  task: 'The image is cut into square patches. Each patch is flattened and turned into a vector by one matrix. A class token is put in front, and a position vector is added to each, because a transformer does not know the order.',
  given: () => ({ X: [[[0.1, 0.2, 0.8, 0.9], [0.0, 0.3, 0.7, 1.0], [0.5, 0.4, 0.1, 0.0], [0.6, 0.5, 0.2, 0.1]], 'Grey image, 4 × 4 pixels.', { d: 1 }], E: [[[0.5, -0.2, 0.3], [0.1, 0.8, -0.4], [-0.3, 0.6, 0.2], [0.7, 0.1, 0.5]], 'Patch embedding: 4 pixels × 3 numbers.', { d: 1 }], k: [[0.2, -0.1, 0.4], 'Class token, trained.', { d: 1 }], O: [[[0, 0.1, 0], [0.1, 0, 0], [0, 0, 0.1], [-0.1, 0, 0], [0, -0.1, 0]], 'Position vectors, trained.', { d: 1 }] }),
  run({ X, E, k, O }, c, s) {
    const P = [0, 1].flatMap(i => [0, 1].map(j => [X[2 * i][2 * j], X[2 * i][2 * j + 1], X[2 * i + 1][2 * j], X[2 * i + 1][2 * j + 1]])), Z = mul(P, E), Q = [k, ...Z], R0 = zip(Q, O, (a, b) => a + b), pl = range(4).map(i => 'patch ' + (i + 1));
    s('Cut into patches', 'P = patches of X', ['X'], { P: [P, 'four patches of 2 × 2 pixels', { d: 1, ch: [2, 2], r: pl }] }, 'A real ViT cuts 224 × 224 pixels into 196 patches of 16 × 16.');
    s('Turn each patch into a vector', 'Z = P E', ['P', 'E'], { Z: [Z, 'one token for each patch', { r: pl }] }, 'The same as a convolution with kernel and stride equal to the patch size.', (i, j) => `${P[i].map((v, q) => `(${N1(v)})(${N1(E[q][j])})`).join(' + ')} = ${N3(Z[i][j])}`);
    s('Put the class token in front', 'S = [k ; Z]', ['k', 'Z'], { S: [Q, 'five tokens', { r: ['class', ...pl] }] }, 'It collects what the classifier needs.');
    s('Add the positions', 'S ← S + O', ['S', 'O'], { S: [R0] }, 'Without this, shuffled patches would give the same answer.', (i, j) => `${N3(Q[i][j])} ${sg(O[i][j], 1)} = ${N3(R0[i][j])}`);
    s('Count', 'N = @{H · W}{p^2} + 1', [], { N: [[(224 / 32) ** 2 + 1, 197, 28 * 28 + 1], 'tokens for a 224 × 224 image', { ty: 'count', c: ['p = 32', 'p = 16', 'p = 8'] }] }, 'Attention compares every pair, so halving p makes it 16 times as expensive.');
  }
});

add('stereo', {
  t: 'Depth from two cameras: find the shift, then divide',
  task: 'The same line of pixels is seen by two cameras side by side. A near object is shifted more than a far one. The shift is found by comparing small windows, and depth is inversely proportional to it.',
  given: () => ({ L: [[10, 12, 60, 80, 62, 15, 11, 10, 9], 'A row of the left image.', { ty: 'int32' }], R: [[60, 80, 62, 14, 12, 11, 10, 9, 9], 'The same row in the right image.', { ty: 'int32' }], fB: [120, 'Focal length (in pixels) times distance of the cameras (in metres).', { d: 0 }] }),
  run({ L, R: Rr, fB }, c, s) {
    const x = 3, D = [0, 1, 2], w = L.slice(x - 1, x + 2), V = D.map(d => Rr.slice(x - 1 - d, x + 2 - d)), C = V.map(r => sum(r.map((v, i) => Math.abs(v - w[i])))), d = C.indexOf(Math.min(...C)), dc = { r: D.map(v => 'shift ' + v) };
    s('Take a window in the left image', 'w = L[2..4]', ['L'], { w: [w, 'the pixel in question and its neighbours', 'int32'] }, 'The middle pixel is number 3, counted from 0.');
    s('Windows in the right image', 'V_d = R[2 − d .. 4 − d]', ['R'], { V: [V, 'one row for each possible shift', { ty: 'int32', ...dc }] }, 'With aligned cameras, the partner lies in the same row, further left.');
    s('Compare', 'C_d = Σ |V_d − w|', ['V', 'w'], { C: [C, 'matching cost; the framed one is the smallest', { ty: 'int32', c: dc.r, hl: (i, j) => j === d }] }, '', (i, j) => `${V[j].map((v, i) => `|${v} − ${w[i]}|`).join(' + ')} = ${C[j]}`);
    s('Take the best shift', 'd = argmin C', ['C'], { d: [d, 'disparity in pixels', 'int32'] }, '');
    s('Convert to depth', 'Z = @{f · B}{d}', ['fB', 'd'], d ? { Z: [fB / d, 'distance in metres', { d: 1 }], 'δ': [fB / d - fB / (d + 1), 'change of Z if the shift were one pixel larger', { d: 1 }] } : { Z: ['∞', 'no shift: infinitely far away'], 'δ': [0, 'not defined here', { d: 0 }] }, 'The error grows with the square of the distance. That is why stereo works well nearby.');
  }
});

add('flow', {
  t: 'Lucas–Kanade: how far did this patch move?',
  task: 'Two frames show the same patch, slightly moved. If brightness stays constant, the change over time is explained by the slope of the image and the motion. Several pixels give several equations for the two unknowns.',
  given: () => ({ 'I_x': [[4, 6, -2, 3, 5, -1], 'Slope of the image to the right, at six pixels.', { d: 0 }], 'I_y': [[1, -3, 5, 4, 0, -2], 'Slope of the image downwards.', { d: 0 }], 'I_t': [[-2.5, -1.4, -1.2, -3.6, -2.4, 1.3], 'Change from the first frame to the second.', { d: 1 }] }),
  run({ 'I_x': a, 'I_y': b, 'I_t': t }, c, s) {
    const A = a.map((v, i) => [v, b[i]]), M = mul(T(A), A), r = T(A).map(q => -dot(q, t)), Mi = inv(M), u = Mi.map(q => dot(q, r)), tr = M[0][0] + M[1][1], de = M[0][0] * M[1][1] - M[0][1] ** 2, q = Math.sqrt(Math.max(0, tr * tr / 4 - de));
    s('One equation for each pixel', 'I_x · u + I_y · v = −I_t', ['I_x', 'I_y', 'I_t'], { A: [A, 'coefficients of the unknown motion (u, v)', { d: 0, c: ['u', 'v'] }] }, 'One pixel alone cannot tell motion along an edge. Six together can.');
    s('Collect them', 'M = A^T A,   r = −A^T I_t', ['A', 'I_t'], { M: [M, 'structure of the patch', { d: 0 }], r: [r, 'right-hand side', { d: 1 }] }, '');
    s('Is the patch good enough?', 'λ = eigenvalues of M', ['M'], { λ: [[tr / 2 + q, tr / 2 - q], 'both must be large: a corner', { d: 1 }] }, 'One large and one small would mean an edge, two small ones a flat area.');
    s('Solve', '(u, v) = M^{−1} r', ['M', 'r'], { 'M^{−1}': [Mi, 'inverse', { d: 4 }], uv: [u, 'motion in pixels', { c: ['u', 'v'] }] }, `${N2(u[0])} to the right and ${N2(u[1])} down`);
    s('Check', 'e = A (u, v)^T + I_t', ['A', 'uv', 'I_t'], { e: [A.map((q, i) => dot(q, u) + t[i]), 'what the motion does not explain', { d: 2 }] }, 'For larger motions this is done on a small copy of the image first.');
  }
});

add('letterbox', {
  t: 'Letterbox: into the network, and back again',
  task: 'A detector wants a square input. The photo is shrunk without changing its proportions, and the rest is filled with grey. The predicted boxes have to go the same way backwards.',
  ctl: [{ k: 'S', label: 'Network input', v: 640, o: [[320, '320'], [640, '640'], [1280, '1280']] }],
  given: () => ({ wh: [[1920, 1080], 'Width and height of the photo.', { ty: 'int32', c: ['w', 'h'] }], B: [[450, 300, 900, 780], 'A true box in the photo.', { d: 0, c: BX }] }),
  run({ wh, B }, c, s) {
    const g = Math.min(c.S / wh[0], c.S / wh[1]), nw = wh.map(v => Math.round(v * g)), pd = nw.map(v => (c.S - v) / 2), q = B.map((v, i) => v * g + pd[i % 2]), pr = q.map(v => Math.round(v)), bk = pr.map((v, i) => clip((v - pd[i % 2]) / g, 0, wh[i % 2]));
    s('One scale for both sides', 'g = min(@{S}{w}, @{S}{h})', ['wh'], { g: [g, 'the longer side decides', { d: 4 }] }, `min(${N4(c.S / wh[0])}, ${N4(c.S / wh[1])}) = ${N4(g)}`);
    s('New size and border', "wh' = round(g · wh),   p = @{S − wh'}{2}", ['g', 'wh'], { "wh'": [nw, 'size of the photo inside the square', { ty: 'int32', c: ['w', 'h'] }], p: [pd, 'grey border on each side', { d: 1, c: ['left', 'top'] }] }, '');
    s('Move the box along', 'b = g · B + p', ['g', 'B', 'p'], { b: [q, 'box as the network sees it', { d: 1, c: BX }] }, '', (i, j) => `${N4(g)} · ${N0(B[j])} + ${N1(pd[j % 2])} = ${N1(q[j])}`);
    s('Suppose the network finds it, to the pixel', 'b̂ = round(b)', ['b'], { 'b̂': [pr, 'prediction', { ty: 'int32', c: BX }] }, '');
    s('Go back', 'B̂ = @{b̂ − p}{g}', ['b̂', 'p', 'g'], { 'B̂': [bk, 'box in the photo', { d: 1, c: BX }] }, `error ${N1(amax(bk.map((v, i) => v - B[i])))} pixels, only from rounding. Forgetting p would shift every box by ${N0(pd[1] / g)} pixels.`, (i, j) => `(${pr[j]} − ${N1(pd[j % 2])}) / ${N4(g)} = ${N1(bk[j])}`);
  }
});

add('mixup', {
  t: 'MixUp and CutMix: images that are two things at once',
  task: 'Two training images are mixed, and so are their labels. The network learns to be less sure between the classes, which helps on new images.',
  ctl: [{ k: 'm', label: 'Method', v: 'mix', o: [['mix', 'MixUp: blend'], ['cut', 'CutMix: paste a piece']] }, { k: 'λ', label: 'Share of image A', v: 0.75, o: [[0.5, '0.50'], [0.75, '0.75'], [0.9, '0.90 (only MixUp)']] }],
  given: () => ({ A: [[[0.9, 0.8, 0.7, 0.6], [0.8, 0.9, 0.8, 0.7], [0.7, 0.8, 0.9, 0.8], [0.6, 0.7, 0.8, 0.9]], 'Image A: a cat.', { d: 1 }], B: [[[0.1, 0.2, 0.1, 0.2], [0.2, 0.1, 0.2, 0.1], [0.1, 0.2, 0.1, 0.2], [0.2, 0.1, 0.2, 0.1]], 'Image B: a boat.', { d: 1 }], 'y_A': [[1, 0], 'Label of A.', { ty: 'int32', fix: 1, c: ['cat', 'boat'] }], 'y_B': [[0, 1], 'Label of B.', { ty: 'int32', fix: 1, c: ['cat', 'boat'] }] }),
  run({ A, B, 'y_A': ya, 'y_B': yb }, c, s) {
    const cut = c.m === 'cut', w = cut ? 2 : 0, h = cut ? (c.λ === 0.5 ? 4 : 2) : 0, M = map(A, (_, i, j) => cut ? (i < h && j >= 4 - w ? 0 : 1) : c.λ), l = mean(M), X = zip(zip(A, M, (a, m) => a * m), zip(B, M, (b, m) => b * (1 - m)), (a, b) => a + b);
    s('Make the mask', cut ? 'M = 0 inside a rectangle,   1 outside' : 'M = λ everywhere', [], { M: [M, 'how much of A is kept at each pixel', { d: 2 }] }, cut ? `rectangle of ${h} × ${w} pixels` : `λ = ${c.λ}, drawn anew for each pair`);
    s('Mix the images', 'X = M ⊙ A + (1 − M) ⊙ B', ['M', 'A', 'B'], { X: [X, 'training image', { d: 2 }] }, '', (i, j) => `${N2(M[i][j])} · ${N1(A[i][j])} + ${N2(1 - M[i][j])} · ${N1(B[i][j])} = ${N2(X[i][j])}`);
    s('Share of A', 'λ = mean(M)', ['M'], { λ: [l, 'share that decides the label', { d: 3 }] }, '');
    s('Mix the labels', 'y = λ · y_A + (1 − λ) · y_B', ['λ', 'y_A', 'y_B'], { y: [ya.map((v, i) => l * v + (1 - l) * yb[i]), 'soft label', { d: 3, c: ['cat', 'boat'] }] }, 'With cross-entropy this equals mixing the two losses.');
  }
});
})();
