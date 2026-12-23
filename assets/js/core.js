/* The arithmetic behind the labs. No page, no drawing. tools/test_core.js compares it with PyTorch (tools/fixtures.json). */
(function (root) {
  'use strict';
  var M = Math, C = {};
  C.rng = function (seed) { var a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = M.imul(a ^ a >>> 15, 1 | a); t = t + M.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
  C.softmax = function (s) { var m = M.max.apply(null, s), e = s.map(function (v) { return M.exp(v - m); }), z = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (v) { return v / z; }); };
  C.ce = function (s, r) { var p = C.softmax(s), m = M.max.apply(null, s); return { p: p, loss: M.log(s.reduce(function (a, v) { return a + M.exp(v - m); }, 0)) + m - s[r], g: p.map(function (v, i) { return v - (i === r ? 1 : 0); }) }; };

  /* the net of the guide: 64 dots, 32 in the middle, 10 scores. w = {W1, b1, W2, b2}, rows first */
  C.start = function (D) { return { W1: D.S1.slice(), b1: D.s1.slice(), W2: D.S2.slice(), b2: D.s2.slice() }; };
  C.trained = function (D) { return { W1: D.W1.slice(), b1: D.b1.slice(), W2: D.W2.slice(), b2: D.b2.slice() }; };
  C.forward = function (w, x) { var H = w.b1.length, a = [], h = [], s = [], i, j, v; for (i = 0; i < H; i++) { v = w.b1[i]; for (j = 0; j < 64; j++) v += w.W1[i * 64 + j] * x[j]; a.push(v); h.push(M.max(0, v)); } for (i = 0; i < 10; i++) { v = w.b2[i]; for (j = 0; j < H; j++) v += w.W2[i * H + j] * h[j]; s.push(v); } return { a: a, h: h, s: s, p: C.softmax(s) }; };
  C.back = function (w, x, y) {
    var f = C.forward(w, x), H = f.h.length, c = C.ce(f.s, y), g = { W1: [], b1: [], W2: [], b2: c.g.slice() }, i, j, gh = [], gx = [];
    for (i = 0; i < 10; i++) for (j = 0; j < H; j++) g.W2.push(c.g[i] * f.h[j]);
    for (j = 0; j < H; j++) { var v = 0; for (i = 0; i < 10; i++) v += c.g[i] * w.W2[i * H + j]; gh.push(f.a[j] > 0 ? v : 0); }
    for (i = 0; i < H; i++) for (j = 0; j < 64; j++) g.W1.push(gh[i] * x[j]);
    for (j = 0; j < 64; j++) { v = 0; for (i = 0; i < H; i++) v += gh[i] * w.W1[i * 64 + j]; gx.push(v); }
    g.b1 = gh.slice(); return { f: f, loss: c.loss, g: g, gh: gh, gx: gx };
  };
  C.adjust = function (w, g, lr) { var n = {}; for (var k in w) n[k] = w[k].map(function (v, i) { return v - lr * g[k][i]; }); return n; };
  C.top = function (p) { return p.indexOf(M.max.apply(null, p)); };

  /* one row of numbers and a note: which places does a view read, in order? */
  C.places = function (shape, stride, off) { var r = [off || 0]; shape.forEach(function (n, d) { var q = []; r.forEach(function (o) { for (var i = 0; i < n; i++) q.push(o + i * stride[d]); }); r = q; }); return r; };
  C.bcast = function (a, b) { var n = M.max(a.length, b.length), o = [], bad = -1; for (var i = 1; i <= n; i++) { var x = a[a.length - i], y = b[b.length - i]; x = x == null ? 1 : x; y = y == null ? 1 : y; if (x !== y && x !== 1 && y !== 1) bad = bad < 0 ? i : bad; o.unshift(M.max(x, y)); } return { shape: bad < 0 ? o : null, bad: bad }; };

  C.conv = function (x, w, h, k, o) { o = o || {}; var s = o.stride || 1, p = o.pad || 0, kn = M.sqrt(k.length), W = M.floor((w + 2 * p - kn) / s) + 1, H = M.floor((h + 2 * p - kn) / s) + 1, out = []; for (var i = 0; i < H; i++) for (var j = 0; j < W; j++) { var v = 0; for (var a = 0; a < kn; a++) for (var b = 0; b < kn; b++) { var y = i * s + a - p, z = j * s + b - p; if (y >= 0 && z >= 0 && y < h && z < w) v += x[y * w + z] * k[a * kn + b]; } out.push(v); } return { w: W, h: H, o: out }; };
  /* layers = [[kernel, stride], ...]; the stretch of the input that place i of the last layer can see (no padding) */
  C.field = function (layers, i) { var a = i, b = i, tr = [[a, b]]; layers.slice().reverse().forEach(function (l) { a = a * l[1]; b = b * l[1] + l[0] - 1; tr.unshift([a, b]); }); return tr; };

  /* a long valley: steep one way, nearly flat the other */
  C.hill = { f: function (x, y) { return .5 * (x * x / 12 + y * y); }, g: function (x, y) { return [x / 12, y]; } };
  C.walk = function (kind, lr, n) {
    var p = [-9, 2.6], m = [0, 0], v = [0, 0], out = [p.slice()];
    for (var t = 1; t <= n; t++) { var g = C.hill.g(p[0], p[1]); p = p.map(function (q, i) { if (kind === 'SGD') return q - lr * g[i]; if (kind === 'momentum') { m[i] = .9 * m[i] + g[i]; return q - lr * m[i]; } m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] * g[i]; return q - lr * (m[i] / (1 - M.pow(.9, t))) / (M.sqrt(v[i] / (1 - M.pow(.999, t))) + 1e-8); }); out.push(p.slice()); if (M.abs(p[1]) > 1e6) break; }
    return out;
  };
  C.sched = function (kind, t, T, warm) { var w = warm && t < warm ? .1 + .9 * t / warm : 1, u = warm ? M.max(0, t - warm) : t, N = T - (warm || 0); if (w < 1) return w; if (kind === 'cosine') return .5 * (1 + M.cos(M.PI * u / N)); if (kind === 'linear') return 1 - u / N; if (kind === 'steps') return M.pow(.1, M.floor(u / (N / 3))); return 1; };

  /* 32, 16 or "brain" 16 bits: the number that is really kept, and its bits */
  C.fmt = { float32: [8, 23], bfloat16: [8, 7], float16: [5, 10] };
  C.store = function (v, kind) {
    var E = C.fmt[kind][0], F = C.fmt[kind][1], bias = (1 << (E - 1)) - 1, s = v < 0 || Object.is(v, -0) ? 1 : 0, a = M.abs(v), e, f, q, val;
    var even = function (x) { var r = M.floor(x), d = x - r; return d > .5 || (d === .5 && r % 2) ? r + 1 : r; };
    if (a === 0) { e = 0; f = 0; } else { q = M.floor(M.log2(a)); if (M.pow(2, q) > a) q--; if (M.pow(2, q + 1) <= a) q++; if (q < 1 - bias) { e = 0; f = even(a / M.pow(2, 1 - bias - F)); if (f === M.pow(2, F)) { e = 1; f = 0; } } else { f = even((a / M.pow(2, q) - 1) * M.pow(2, F)); e = q + bias; if (f === M.pow(2, F)) { f = 0; e++; } if (e >= (1 << E) - 1) { e = (1 << E) - 1; f = 0; } } }
    val = e === (1 << E) - 1 ? Infinity : e === 0 ? f * M.pow(2, 1 - bias - F) : (1 + f / M.pow(2, F)) * M.pow(2, e - bias); if (s) val = -val;
    return { v: val, bits: String(s) + e.toString(2).padStart(E, '0') + f.toString(2).padStart(F, '0'), E: E, F: F };
  };

  /* helpers that prepare batches and a card that uses them. Times in ms. keep = batches each helper may have ready */
  C.feed = function (o) {
    var k = o.helpers, n = o.n, L = [], G = [], free = [], used = [], t = 0, i;
    if (!k) { for (i = 0; i < n; i++) { L.push([0, t, t + o.load, i]); t += o.load; G.push([t, t + o.step, i]); t += o.step; } }
    else { for (i = 0; i < k; i++) free.push(0); for (i = 0; i < n; i++) { var w = i % k, room = i - k * 2 >= 0 ? used[i - k * 2] : 0, a = M.max(free[w], room), b = a + o.load; free[w] = b; L.push([w, a, b, i]); var g = M.max(t, b); used.push(g); G.push([g, g + o.step, i]); t = g + o.step; } }
    var from = G[M.min(3, n - 1)][0], busy = 0; G.forEach(function (x) { if (x[0] >= from) busy += x[1] - x[0]; }); return { L: L, G: G, end: t, busy: busy / (t - from) };
  };

  /* a straight line through points that hurts least: 'mse', 'l1' or 'huber' (d = 1). Weights are renewed until nothing moves */
  C.line = function (pts, kind) { var a = 0, b = 0, w = pts.map(function () { return 1; }); for (var r = 0; r < (kind === 'mse' ? 1 : 400); r++) { var s = 0, sx = 0, sy = 0, xx = 0, xy = 0; pts.forEach(function (p, i) { s += w[i]; sx += w[i] * p[0]; sy += w[i] * p[1]; xx += w[i] * p[0] * p[0]; xy += w[i] * p[0] * p[1]; }); a = (s * xy - sx * sy) / (s * xx - sx * sx); b = (sy - a * sx) / s; w = pts.map(function (p) { var e = M.abs(p[1] - a * p[0] - b); return kind === 'l1' ? 1 / M.max(e, 1e-6) : 1 / M.max(1, e); }); } return [a, b]; };

  /* memory of a training in GB. m = [billions, layers, width] */
  C.kinds = { '1B': [1.2, 24, 2048], '3B': [3.2, 28, 3072], '8B': [8, 32, 4096], '14B': [14, 40, 5120], '70B': [70, 80, 8192] };
  C.mem = function (o) { var m = C.kinds[o.m], n = m[0], b = o.bits === 16 ? 2 : 4, tok = o.tok, tape = tok * m[1] * m[2] * 13 * b / 1e9; if (o.ckpt) tape = tok * (m[1] + 13) * m[2] * b / 1e9; var lora = o.lora ? .005 : 1; return { weights: n * (o.lora ? b : 4), grads: n * 4 * lora, opt: n * 8 * lora, tape: tape }; };

  /* a chain of n layers; keep only every k-th result. Returns what is held at each moment, and how many layers run in all */
  C.ckpt = function (n, k) { var held = [], keep = {}, runs = 0, log = [], i, snap = function (w) { log.push({ held: Object.keys(keep).map(Number), at: w[1], what: w[0] }); }; for (i = 0; i < n; i++) { runs++; if (!k || i % k === 0) keep[i] = 1; snap(['forward', i]); } for (i = n - 1; i >= 0; i--) { if (!keep[i]) { var s = i - i % k; for (var j = s + 1; j <= i; j++) { runs++; keep[j] = 1; snap(['again', j]); } } snap(['back', i]); delete keep[i]; } return { log: log, peak: M.max.apply(null, log.map(function (l) { return l.held.length; })), runs: runs }; };

  /* Python gives orders, the card works. ms. steps of ops, with trouble switched on */
  C.lanes = function (o) { var py = 0, gpu = 0, P = [], G = []; for (var s = 0; s < 4; s++) { var d = o.slow ? 26 : 2; P.push([py, py + d, 'data']); py += d; var n = o.tiny ? 14 : 4, w = o.tiny ? .7 : 6.5, c = 1.1; for (var k = 0; k < n; k++) { P.push([py, py + c, 'order']); py += c; var a = M.max(py, gpu); G.push([a, a + w, k]); gpu = a + w; if (o.item && k === n - 1) { P.push([py, gpu + .3, 'wait']); py = gpu + .3; } } } var sum = G.reduce(function (a, g) { return a + g[1] - g[0]; }, 0); return { P: P, G: G, end: M.max(py, gpu), busy: sum / (gpu - G[0][0]) }; };

  /* everyone holds n pieces; after 2(n - 1) turns all hold the sums */
  C.ring = function (n, t) { var h = [], i, j, s; for (i = 0; i < n; i++) { h.push([]); for (j = 0; j < n; j++) h[i].push([i]); } var mv = []; for (s = 0; s < t; s++) { mv = []; for (i = 0; i < n; i++) { var c = s < n - 1 ? (i - s + n * 9) % n : (i + 1 - (s - n + 1) + n * 9) % n; mv.push([i, (i + 1) % n, c, h[i][c].slice()]); } mv.forEach(function (m) { h[m[1]][m[2]] = s < n - 1 ? h[m[1]][m[2]].concat(m[3]) : m[3]; }); } return { h: h, mv: mv }; };
  C.sent = function (n) { return 2 * (n - 1) / n; };
  C.speedup = function (n, ms, mb, gbs) { return n * ms / (ms + (n > 1 ? C.sent(n) * mb / gbs : 0)); };   /* MB / (GB/s) = ms */
  C.pipe = function (S, B) { var T = S + B - 1, F = [], i, b; for (i = 0; i < S; i++) for (b = 0; b < B; b++) { F.push([i, i + b, b, 0]); F.push([i, T + (S - 1 - i) + b, b, 1]); } return { cells: F, T: 2 * T, idle: (S - 1) / T }; };

  /* what the compiler does with a row of calls. n = lengths */
  C.guards = function (n, mode) { var seen = {}, c = 0, kinds = 0, lim = 8; return n.map(function (v) { var key = mode === 'pad' ? [16, 32, 64, 128].filter(function (b) { return v <= b; })[0] : v, r; if (mode === 'dynamic') { r = c ? 'run' : 'compile'; c = 1; return { v: v, k: v, r: r }; } if (seen[key]) r = 'run'; else if (kinds >= lim) r = 'slow'; else { seen[key] = 1; kinds++; r = 'compile'; } return { v: v, k: key, r: r }; }); };

  /* turn and move an 8 by 8 picture, reading between the dots */
  C.move = function (x, o) { var a = (o.turn || 0) * M.PI / 180, c = M.cos(a), s = M.sin(a), out = []; for (var i = 0; i < 8; i++) for (var j = 0; j < 8; j++) { var y = i - 3.5 - (o.down || 0), z = j - 3.5 - (o.right || 0), u = c * y - s * z + 3.5, v = s * y + c * z + 3.5; if (o.flip) v = 7 - v; var y0 = M.floor(u), x0 = M.floor(v), t = 0; for (var p = 0; p < 2; p++) for (var q = 0; q < 2; q++) { var yy = y0 + p, xx = x0 + q; if (yy >= 0 && xx >= 0 && yy < 8 && xx < 8) t += x[yy * 8 + xx] * (p ? u - y0 : 1 - u + y0) * (q ? v - x0 : 1 - v + x0); } out.push(t); } return out; };
  C.lora = function (a, b, r) { return { full: a * b, thin: r * (a + b) }; };
  C.cache = function (n, on) { var s = 0; for (var t = 1; t <= n; t++) s += on ? t : t * (t + 1) / 2; return s; };

  root.C = C; if (typeof module !== 'undefined') module.exports = C;
})(typeof window !== 'undefined' ? window : globalThis);
