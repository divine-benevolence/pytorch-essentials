/* Checks core.js against PyTorch (tools/fixtures.json), the data of the wall, the labs, and numbers quoted in chapters. node tools/test_core.js */
const C = require('../assets/js/core.js'), fs = require('fs'), path = require('path'), root = path.join(__dirname, '..'), rd = f => fs.readFileSync(root + '/' + f, 'utf8');
let n = 0, bad = 0; const near = (a, b, t) => Array.isArray(b) ? Array.isArray(a) && a.length === b.length && b.every((v, i) => near(a[i], v, t)) : typeof b === 'number' ? Math.abs(a - b) <= t : a === b;
const eq = (a, b, m, t = 1e-5) => { n++; if (!near(a, b, t)) { bad++; console.log('FAIL', m, JSON.stringify(a)?.slice(0, 160), JSON.stringify(b)?.slice(0, 160)); } };
global.window = global; global.addEventListener = () => {}; for (const f of ['viz', 'digits', 'runs', 'bugs', 'figs', 'figs2']) (0, eval)(rd(`assets/js/${f}.js`));
const X = JSON.parse(rd('tools/fixtures.json')), D = DIGITS, x3 = D.pics[3][1].map(v => v / 16);
/* the net, forwards and back, as in PyTorch */
{ const b = C.back(C.start(D), x3, 3), H = 32; eq(b.f.s, X.net.s, 'scores'); eq(b.loss, X.net.loss, 'loss'); eq(b.gx, X.net.gx, 'gradient of the picture'); eq(b.g.b1, X.net.b1, 'gradient of b1'); eq(Array.from({ length: H }, (_, i) => b.g.W1[i * 64 + 28]), X.net.W1, 'gradient of W1'); eq(b.g.W2.slice(3 * H, 4 * H), X.net.W2, 'gradient of W2'); }
D.pics.forEach(p => eq(C.top(C.forward(C.trained(D), p[1].map(v => v / 16)).p), p[0], 'trained net reads ' + p[0])); D.wrong.forEach(p => eq(C.top(C.forward(C.trained(D), p[2].map(v => v / 16)).p), p[1], 'and errs as recorded'));
eq(D.params, 2410, 'size of the net');
for (const [k, lr, e] of X.walk) eq(C.walk(k, lr, 20).pop(), e, `${k} at ${lr}`, 2e-4 * Math.max(1, ...e.map(Math.abs)));
for (const [k, v, e] of X.store) { const s = C.store(v, k).v; n++; if (!(s === +e || (e === 'inf' && s === Infinity))) { bad++; console.log('FAIL', k, v, s, e); } }
const pic = D.pics[5][1]; for (const [s, p, o] of X.conv) eq(C.conv(pic, 8, 8, [0, 1, 2, 3, 4, 5, 6, 7, 8].map(v => v - 3), { stride: s, pad: p }).o, o, 'conv');
for (const [l, i, e] of X.field) eq(C.field(l, i)[0], e, 'receptive field'); for (const [t, v] of X.sched) eq(C.sched('cosine', t, 1000, 100), v, 'schedule at ' + t);
for (const [a, b, e] of X.bcast) eq(C.bcast(a, b).shape, e, 'broadcast ' + a + ' ' + b); for (const s of V._sign) eq([!!s[2], !!s[3], !!s[4]], X.signin[s[0]], 'signed in: ' + s[1]);
/* the rest by counting */
{ const w = V._views, m = [...Array(12).keys()]; eq(C.places([4, 3], [1, 4], 0), [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11], 'x.T'); eq(C.places([2, 2], [4, 1], 5), [5, 6, 9, 10], 'window'); eq(C.places(w.whole[1], w.whole[2], 0), m, 'whole'); }
for (const k of [0, 2, 3, 4, 6]) { const c = C.ckpt(12, k); const seen = c.log.filter(l => l.what === 'back').map(l => l.at); eq(seen, [...Array(12).keys()].reverse(), 'every layer goes back once'); eq(c.log.every(l => l.what !== 'back' || l.held.includes(l.at)), true, 'and has what it needs'); } eq([C.ckpt(12, 0).peak, C.ckpt(12, 0).runs], [12, 12], 'keep all');
for (let k = 2; k < 8; k++) { const r = C.ring(k, 2 * (k - 1)); eq(r.h.every(c => c.every(p => p.slice().sort().join() === [...Array(k).keys()].join())), true, 'ring of ' + k); }
for (const [s, b] of [[4, 8], [2, 3], [8, 1]]) { const p = C.pipe(s, b), k = new Set(p.cells.map(c => c[0] + ',' + c[1])); eq(k.size, 2 * s * b, 'nobody does two things at once'); eq(1 - 2 * b / p.T, p.idle, 'idle'); }
eq(C.line([[0, 1], [1, 3], [2, 5]], 'mse'), [2, 1], 'line'); eq(C.line([[0, 1], [1, 3], [2, 5], [3, 7], [4, 90]], 'l1'), [2, 1], 'absolute loss ignores one', 1e-3); eq(C.cache(4, 0), 20, 'without cache'); eq(C.cache(4, 1), 10, 'with cache');
eq(C.guards([5, 6, 5, 7], 'plain').map(g => g.r), ['compile', 'compile', 'run', 'compile'], 'guards'); eq(C.guards([1, 2, 3, 4, 5, 6, 7, 8, 9], 'plain').pop().r, 'slow', 'gives up after eight');
{ const f = C.feed({ helpers: 0, load: 90, step: 30, n: 14 }); eq(f.busy, 11 * 30 / (11 * 30 + 10 * 90), 'no helpers'); eq(C.feed({ helpers: 3, load: 90, step: 30, n: 60 }).busy > .97, true, 'enough helpers'); }
eq(C.move(x3, {}), x3, 'not moved'); eq(C.order(['record', 'measure', 'wipe', 'back', 'adjust']), '', 'the right order'); eq(C.order(['wipe', 'record', 'measure', 'back', 'adjust']), '', 'also right'); eq(C.order(['record', 'measure', 'back', 'wipe', 'adjust']) !== '', true, 'wiped too soon');
/* the wall, the bugs, the runs */
const ops = JSON.parse(rd('_data/ops.json')); eq(ops.length, 64, 'ops'); eq(new Set(ops.map(o => o.id)).size, 64, 'ids'); for (const o of ops) { eq(fs.existsSync(`${root}/${o.c}.md`), true, 'chapter of ' + o.id); eq(o.o.length, o.os.reduce((a, b) => a * b, 1), 'numbers of ' + o.id); if (o.i) eq(o.dep.every(d => d.every(j => j < o.i.length)), true, 'sources of ' + o.id); }
eq(BUGS.length, 12, 'bugs'); eq(V._trap.length, 10, 'traps'); V._trap.forEach(q => eq(q[1].length === 3 && q[2] < 3, true, q[0])); BUGS.forEach(b => eq(b.line >= 1 && b.line <= b.code.length && b.out !== b.ok, true, b.t)); eq(D.acc, .969, 'accuracy quoted on the home page', .001); eq(RUNS.lrs.length, 10, 'rates'); eq(D.curve.length * Math.ceil(1437 / 64), 460, 'steps in the Big Picture');
/* a claim in a page: <!--n:expression=value--> */
let claims = 0; for (const f of fs.readdirSync(root).filter(f => f.endsWith('.md'))) for (const m of rd(f).matchAll(/<!--n:(.+?)=(-?[\d.]+)-->/g)) { claims++; eq(eval(m[1]), +m[2], f + ' ' + m[1], .5 * 10 ** -((m[2].split('.')[1] || '').length)); }
const labs = new Set(); for (const f of fs.readdirSync(root).filter(f => /^(\d|app)/.test(f) && f.endsWith('.md'))) for (const m of rd(f).matchAll(/data-lab="(\w+)"/g)) labs.add(m[1]); eq([...labs].sort(), V._ids().labs.sort(), 'every lab is on a page'); eq((rd('labs.md').match(/data-lab/g) || []).length, labs.size, 'labs.md is complete');
{ const c = (rd('big_picture.md').match(/class="stop-card"/g) || []).length, h = [...rd('big_picture.md').matchAll(/<h2>(.*?)<\/h2>/g)].map(m => m[1]), t = [...rd('assets/js/bigpic.js').matchAll(/ add\('(.*?)'/g)].map(m => m[1]); eq(c, 18, 'cards'); eq(h, t, 'cards and pictures have the same names'); }
console.log(bad ? bad + ' failed' : `ok: ${n} checks, ${claims} numbers quoted in chapters`); process.exit(bad ? 1 : 0);
