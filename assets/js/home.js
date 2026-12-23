/* The recorder on the home page: draw a digit, record, play back, adjust. The net and its start are those of code/digits.py. */
(function () {
  'use strict';
  var V = window.V, C = window.C, h = V.h, M = Math, R = V.rect, T = V.t, D = window.DIGITS, box = document.getElementById('deck'); if (!box) return;
  var w = C.start(D), x = D.pics[3][1].map(function (v) { return v / 16; }), y = 3, st = 'idle', b = null, seen = 0, first = null, turn = 0, best = false, LR = .15;
  var pad = h('div', { class: 'dk-pad' }), win = h('div', { class: 'dk-win' }), out = h('div', { class: 'dk-out' }), say = h('p', { class: 'dk-say', 'aria-live': 'polite' });
  function btn(cls, label, icon, run) { return h('button', { type: 'button', class: 'key ' + cls, on: { click: run } }, [V.svg(24, 24, [V.path(icon, 'ico')], { class: 'fit', 'aria-hidden': 'true' }), h('span', {}, label)]); }
  var kRec = btn('rec', 'Record', 'M12 5a7 7 0 1 0 .01 0Z', record), kBack = btn('', 'Play back', 'M13 5v14L3 12ZM22 5v14L12 12Z', back), kAdj = btn('', 'Adjust', 'M4 7h9v-3h4v3h3v3h-3v3h-4v-3H4ZM4 16h3v-2h4v2h9v3h-9v2H7v-2H4Z', adjust), kAll = btn('', 'All the lessons', 'M3 5v14l8 -7ZM12 5v14l8 -7Z', lessons);
  var digits = h('div', { class: 'dk-d', role: 'radiogroup', 'aria-label': 'It is meant to be a' }, V.rr(10, function (i) { return h('button', { type: 'button', role: 'radio', on: { click: function () { y = i; x = D.pics[i][1].map(function (v) { return v / 16; }); reset(); } } }, String(i)); }));
  function reset() { st = 'idle'; b = null; first = null; paint(); }
  function spin(n) { turn += n; win.querySelectorAll('.spin').forEach(function (g) { g.style.rotate = turn + 'deg'; }); }
  function record() { b = C.back(w, x, y); st = 'rec'; if (first == null) first = b.loss; paint(); spin(360); }
  function back() { if (!b) record(); st = 'back'; paint(); spin(-360); }
  function adjust() { if (!b || st === 'idle') record(); if (st === 'rec') st = 'back'; var was = b.loss; w = C.adjust(w, b.g, LR); seen++; b = C.back(w, x, y); st = 'adj'; b.was = was; paint(); spin(90); }
  function lessons() { w = best ? C.start(D) : C.trained(D); best = !best; seen = 0; first = null; b = C.back(w, x, y); st = 'all'; paint(); spin(best ? 1080 : -1080); }
  var svg, cells = [];
  function drawPad() { svg = V.svg(176, 176, V.rr(64, function (i) { var c = R((i % 8) * 22, M.floor(i / 8) * 22, 21, 21, 'dotx', { rx: 2 }); cells.push(c); return c; }), { class: 'fit' }); pad.appendChild(svg); var down = false, val = 1;
    function at(e) { var r = svg.getBoundingClientRect(), j = M.floor((e.clientX - r.left) / r.width * 8), i = M.floor((e.clientY - r.top) / r.height * 8); return i < 0 || j < 0 || i > 7 || j > 7 ? -1 : i * 8 + j; }
    function put(e) { var k = at(e); if (k < 0) return; if (x[k] !== val) { x = x.slice(); x[k] = val; if (val) [k % 8 < 7 ? k + 1 : -1, k + 8].forEach(function (n) { if (n >= 0 && n < 64 && x[n] < .45) x[n] = .45; }); st = 'idle'; b = null; first = null; paint(); } }
    svg.addEventListener('pointerdown', function (e) { e.preventDefault(); down = true; var k = at(e); val = k >= 0 && x[k] > .8 ? 0 : 1; try { svg.setPointerCapture(e.pointerId); } catch (z) {} put(e); }); svg.addEventListener('pointermove', function (e) { if (down) put(e); }); ['pointerup', 'pointercancel'].forEach(function (n) { svg.addEventListener(n, function () { down = false; }); }); }
  function paint() {
    var heat = st === 'back' && b, m = heat ? M.max.apply(null, b.gx.map(M.abs)) : 1;
    cells.forEach(function (c, i) { c.setAttribute('style', heat ? V.tone(-b.gx[i], m) : V.ink(x[i])); });
    [].forEach.call(digits.children, function (k, i) { k.setAttribute('aria-checked', String(i === y)); });
    win.textContent = ''; var n = st === 'idle' ? 0 : 5, names = ['64 dots', '× W1', 'relu', '× W2', 'loss'], g = [V.reel(56, 62, 48, st === 'rec' || st === 'adj' || st === 'all' ? .3 : 1, turn), V.reel(384, 62, 48, st === 'rec' || st === 'adj' || st === 'all' ? 1 : .3, turn), V.path('M56 112H384', 'strip')];
    names.forEach(function (s, i) { if (i < n) g.push(V.g(102 + i * 48, 100, [R(0, 0, 45, 24, st === 'back' ? 'entry bk' : 'entry', { rx: 2 }), T(22.5, 16, s, 'm b xs onent')])); });
    g.push(T(220, 40, { idle: 'empty tape', rec: 'recorded', back: '◂◂ played back', adj: 'adjusted', all: best ? 'after 20 rounds' : 'untrained again' }[st], 'm mo wtx')); win.appendChild(V.svg(440, 132, g, { class: 'fit' }));
    out.textContent = ''; var f = C.forward(w, x), top = C.top(f.p); out.appendChild(V.svg(210, 176, f.p.map(function (p, i) { return V.g(0, i * 17.6, [T(12, 13, i, 'm mo ' + (i === y ? 'b' : 'dim')), R(24, 3, 146, 12, 'sk'), R(24, 3, 146 * p, 12, st === 'idle' ? 'no' : i === y ? 'f2' : 'fa'), st === 'idle' ? null : T(206, 13, M.round(p * 100) + '%', 'e mo sm')]); }), { class: 'fit' }));
    kAll.lastChild.textContent = best ? 'Forget everything' : 'All the lessons'; kBack.disabled = st === 'idle';
    say.innerHTML = st === 'idle' ? 'Draw into the field, or pick a digit. Then say with the row below what it is meant to be, and press <b>Record</b>.' : st === 'rec' ? 'It says <b>' + top + '</b>, and it should be ' + y + '. Loss ' + V.fmt(b.loss) + '. ' + (b.loss > 1.5 ? 'It is guessing.' : b.loss < .2 ? 'It knows this one.' : '') + ' Now play the tape back.' : st === 'back' ? 'The field now shows blame. More ink on the <b class="up">orange</b> dots would make the loss smaller, on the <b class="dn">blue</b> ones larger. Each of the 2,410 weights got such a number too.' : st === 'adj' ? 'All 2,410 weights moved a little. Loss ' + V.fmt(b.was) + ' → <b>' + (b.loss < .001 ? 'nearly 0' : V.fmt(b.loss, b.loss < .1 ? 3 : 2)) + '</b>. ' + (seen > 4 && !best ? 'It is learning this one picture by heart. Choose another digit: does it still know that one?' : 'Press again.') : best ? 'This is the net after 20 rounds with 1,437 pictures. It reads 97 of 100 digits it has never seen. Draw one yourself.' : 'Back at the random start.';
  }
  drawPad(); box.appendChild(h('div', { class: 'deck' }, [h('div', { class: 'dk-l' }, [pad, digits]), h('div', { class: 'dk-m' }, [win, h('div', { class: 'keys' }, [kRec, kBack, kAdj, kAll]), say]), h('div', { class: 'dk-r' }, [out])])); record();
})();
