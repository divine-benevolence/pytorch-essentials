/* The Op Wall: one cassette for each operation. Everything shown comes from _data/ops.json, which PyTorch wrote. */
(function () {
  'use strict';
  var V = window.V, O = window.OPS, h = V.h, M = Math, R = V.rect, T = V.t, box = document.getElementById('ops'), base = (window.KIT || {}).base || '';
  if (!box || !O) return;
  var NAME = { T: 'x.T', slice: 'x[1:, 1:3]', step: 'x[:, ::2]', index: 'x[[2, 0]]', mask: 'x[x > 1]', broadcast: 'x + row', mul: 'x * column', sumdim: 'sum(dim=0)', keepdim: 'mean, keepdim', max: 'amax', matmul: 'x @ w', half: 'float16', bf16: 'bfloat16', crossentropy: 'cross_entropy', layernorm: 'layer_norm', maxpool: 'max_pool1d', upsample: 'interpolate', round: 'round' };
  var SAY = { Make: 'Make', Shape: 'Change the shape', Pick: 'Pick', 'Each one': 'Each one by itself', Fewer: 'Make fewer', Together: 'Bring together', Layers: 'Layers', Tape: 'Tape and type' }, GR = Object.keys(SAY), HUE = [6, 0, 3, 1, 2, 4, 5, 0];
  var cur = null, hov = null, grad = false, q = '';
  function name(o) { return NAME[o.id] || o.id; }
  /* rows and columns of a shape: the last axis lies, the others stand, with a gap between blocks */
  function dims(s) { if (!s.length) return [1, 1, 1]; if (s.length === 1) return [1, s[0], 1]; var r = s.slice(0, -1).reduce(function (a, b) { return a * b; }, 1); return [r, s[s.length - 1], s.length > 2 ? s[s.length - 2] : r]; }
  function hue(j, o) { var d = dims(o.is); return M.floor(j / d[1]) + (d[0] === 1 ? j : 0); }
  function mix(dep, o) { if (!dep) return 'fill:var(--ink-4)'; if (!dep.length) return 'fill:var(--sunk);stroke:var(--rule-2)'; var hs = []; dep.forEach(function (j) { var k = hue(j, o); if (hs.indexOf(k) < 0) hs.push(k); }); return hs.length === 1 ? V.hue(hs[0], 62) : 'fill:color-mix(in oklab,var(--ink) 52%,var(--surface))'; }
  function mini(o, x, y, w, hh, inn) { var s = inn ? o.is : o.os, d = dims(s), n = d[0] * d[1], c = M.min(w / d[1], hh / d[0], 11), g = []; for (var i = 0; i < n; i++) g.push(R((i % d[1]) * c, M.floor(i / d[1]) * c, c - 1, c - 1, '', { style: inn ? V.hue(hue(i, o), 62) : mix(o.dep && o.dep[i], o), rx: 1 })); return V.g(x + (w - d[1] * c) / 2, y + (hh - d[0] * c) / 2, g); }
  function tile(o, gi) {
    var k = [R(1, 1, 118, 78, 'shell', { rx: 6 }), R(8, 7, 104, 17, 'lbl', { rx: 2 }), T(60, 19.5, name(o), 'm b lt'), R(8, 28, 104, 38, 'win', { rx: 3 }), V.path('M30 79l4 -9h52l4 9Z', 'foot')];
    if (o.i) { k.push(mini(o, 12, 31, 42, 32, true), V.path('M57.5 43l5 4l-5 4Z', 'fi')); k.push(mini(o, 66, 31, 42, 32, false)); } else k.push(mini(o, 20, 31, 80, 32, false));
    var b = h('button', { type: 'button', class: 'op l-' + (gi % 6 + 1), 'data-id': o.id, 'aria-label': name(o) + ': ' + o.q }, V.svg(120, 80, k, { class: 'fit' })); b.addEventListener('click', function () { pick(o.id, true); }); b.addEventListener('keydown', function (e) { var d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!d) return; e.preventDefault(); var all = [].slice.call(box.querySelectorAll('.op:not([hidden])')), i = all.indexOf(b) + d; if (all[i]) { all[i].focus(); pick(all[i].dataset.id); } }); return b;
  }
  function num(v) { return v === 'inf' ? 'inf' : M.abs(v) >= 1e4 ? String(v) : String(+(+v).toFixed(2)); }
  function big(o, x, inn, w) {
    var s = inn ? o.is : o.os, d = dims(s), n = d[0] * d[1], c = M.min(46, w / d[1]), hh = M.min(32, 210 / d[0]), g = [], vals = inn ? o.i : o.o, y = 26;
    g.push(T(x, 16, (inn ? 'in ' : 'out ') + '[' + s.join(', ') + ']', 'mo sm dim'));
    for (var i = 0; i < n; i++) (function (i) {
      var r = M.floor(i / d[1]), on = hov == null ? true : inn ? (hov[0] === 'o' ? o.dep[hov[1]].indexOf(i) >= 0 : hov[1] === i) : hov[0] === 'o' ? hov[1] === i : (o.dep && o.dep[i].indexOf(hov[1]) >= 0);
      var gr = inn && grad && o.gr, st = gr ? V.tone(o.gr[i], M.max.apply(null, o.gr.map(M.abs))) : inn ? V.hue(hue(i, o), 42) : o.dep ? (o.dep[i].length ? mix(o.dep[i], o).replace('62%', '42%').replace('52%', '22%') : 'fill:var(--sunk)') : 'fill:var(--sunk)';
      g.push(V.g(x + (i % d[1]) * c, y + r * hh + M.floor(r / d[2]) * 7, [R(0, 0, c - 2, hh - 2, on && hov != null ? 'ln' : '', { style: st, rx: 2 }), T(c / 2 - 1, hh / 2 + 3, num(gr ? o.gr[i] : vals[i]), 'm mo ' + (c < 40 || hh < 24 || String(num(vals[i])).length > 5 ? 'xs' : 'sm'))], { class: 'cellx', opacity: on ? 1 : .22, on: o.dep ? { pointerenter: function () { hov = [inn ? 'i' : 'o', i]; draw(o); }, click: function () { hov = [inn ? 'i' : 'o', i]; draw(o); } } : {} }));
    })(i); return g;
  }
  var stage = h('div', { class: 'op-s' }), card = h('aside', { class: 'op-d', 'aria-live': 'polite' });
  function draw(o) { stage.textContent = ''; var wide = function (s, w) { var d = dims(s); return M.max(M.min(46, w / d[1]) * d[1], 84); }, iw = o.i ? wide(o.is, 200) : 0, ow = wide(o.os, o.i ? 200 : 400), gx = 6 + iw + 14, a = o.i ? big(o, 6, true, 200) : [], b = big(o, o.i ? gx + 26 : 6, false, o.i ? 200 : 400), H = function (s) { var d = dims(s); return 34 + d[0] * M.min(32, 210 / d[0]) + M.floor((d[0] - 1) / d[2]) * 7; }, tall = M.max(H(o.os), o.i ? H(o.is) : 0), all = M.max(360, (o.i ? gx + 26 : 6) + ow + 4), sv = V.svg(all, tall, a.concat(o.i ? [V.path('M' + gx + ' ' + (tall / 2) + 'l12 9l-12 9Z', 'fa')] : [], b), { class: 'fit' }); sv.addEventListener('pointerleave', function () { if (hov) { hov = null; draw(o); } }); stage.appendChild(sv); }
  function show(o) {
    hov = null; card.textContent = ''; var gi = GR.indexOf(o.g); card.className = 'op-d open l-' + (gi % 6 + 1); var nx = O[(O.indexOf(o) + 1) % O.length];
    var tags = []; if (o.i) tags.push(o.sh ? 'Same memory' : 'New memory'); tags.push(o.dt); if (o.i && !o.gr) tags.push(o.id === 'detach' ? 'Off the tape' : 'No gradient');
    card.appendChild(h('div', { class: 'op-h' }, [h('h3', {}, name(o)), h('button', { type: 'button', class: 'op-x', 'aria-label': 'Close', on: { click: function () { card.classList.remove('open'); } } }, '×')]));
    card.appendChild(h('p', { class: 'op-q' }, o.q)); card.appendChild(h('pre', { class: 'x' }, (o['in'] && o['in'] !== 'x' ? 'x = ' + o['in'] + '\n' : '') + (o['with'] ? o['with'].replace(/; /g, '\n') + '\n' : '') + o.code)); card.appendChild(stage); draw(o);
    if (o.gr) card.appendChild(h('div', { class: 'seg', role: 'radiogroup', 'aria-label': 'Show on the left' }, [['0', 'numbers'], ['1', 'gradient']].map(function (p) { return h('button', { type: 'button', role: 'radio', 'aria-checked': String(grad === (p[0] === '1')), on: { click: function () { grad = p[0] === '1'; show(o); } } }, p[1]); })));
    if (o.w) card.appendChild(h('p', { class: 'op-w' }, o.w)); card.appendChild(h('p', { class: 'op-t' }, tags.map(function (t) { return h('span', {}, t); })));
    card.appendChild(h('p', { class: 'op-n' }, [h('a', { href: base + '/' + o.c + '.html' }, 'Read the chapter'), h('button', { type: 'button', on: { click: function () { pick(nx.id); } } }, 'Next: ' + name(nx))]));
  }
  function pick(id, scroll) { var o = O.filter(function (x) { return x.id === id; })[0]; if (!o) return; cur = id; box.querySelectorAll('.op').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.id === id); }); show(o); try { history.replaceState(null, '', '#' + id); } catch (e) {} }
  var find = h('input', { type: 'search', placeholder: 'largest, copy, mask…', 'aria-label': 'Search the wall' }), wall = h('div', { class: 'op-g' });
  find.addEventListener('input', function () { q = find.value.trim().toLowerCase(); var left = 0; box.querySelectorAll('.op').forEach(function (b) { var o = O.filter(function (x) { return x.id === b.dataset.id; })[0], ok = !q || (name(o) + ' ' + o.id + ' ' + o.code + ' ' + o.q + ' ' + o.w + (o.sh ? ' view same memory' : ' copy new memory')).toLowerCase().indexOf(q) >= 0; b.hidden = !ok; left += ok; }); wall.querySelectorAll('section').forEach(function (s) { s.hidden = !s.querySelector('.op:not([hidden])'); }); cnt.textContent = q ? left + ' of ' + O.length : O.length + ' operations'; });
  var cnt = h('span', {}, O.length + ' operations');
  GR.forEach(function (g, i) { wall.appendChild(h('section', { class: 'l-' + (i % 6 + 1) }, [h('h2', {}, SAY[g]), h('div', { class: 'op-r' }, O.filter(function (o) { return o.g === g; }).map(function (o) { return tile(o, i); }))])); });
  box.textContent = ''; box.appendChild(h('div', { class: 'op-c' }, [find, cnt])); box.appendChild(h('div', { class: 'op-b' }, [wall, card]));
  var want = (location.hash || '').slice(1), start = O.some(function (o) { return o.id === want; }) ? want : 'attention'; pick(start); if (innerWidth < 1000 && !want) card.classList.remove('open');
  addEventListener('hashchange', function () { var w = location.hash.slice(1); if (w !== cur) pick(w); });
})();
