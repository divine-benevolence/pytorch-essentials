---
title: PyTorch Essentials
permalink: /
wide: true
bodyclass: is-home no-terms
scripts: [/assets/js/home.js]
---
<section class="ho wide">
<div class="ho-t">
<h1>Record. Play back. Adjust.</h1>
<p>PyTorch writes down what you compute and plays it backwards, to find out what to change. This is a real net with 2,410 numbers. Draw a digit and teach it.</p>
</div>
<div id="deck"><noscript><p style="padding:2rem">The recorder needs JavaScript. The rest of the guide reads fine without it.</p></noscript></div>
</section>
<div class="go2 wide"><a href="big_picture.html">One training in eighteen pictures</a><a class="q" href="ops.html">64 operations on one wall</a><a class="q" href="17_debugging.html#twelve-bugs">Find twelve bugs</a></div>

<div class="idx wide">
{%- for g in site.data.nav %}{% if g.line > 0 %}
<section class="l-{{ g.line }}"><h2>{{ g.part }}</h2><ul>
{%- for p in g.pages %}<li><a href="{{ p.url | remove_first: '/' }}.html"><b>{{ p.n }}</b><span>{{ p.title }}</span>{% if p.tease %}<em>{{ p.tease }}</em>{% endif %}</a></li>{% endfor -%}
</ul></section>
{%- endif %}{% endfor %}
</div>

## What you can rely on

Every example with an output below it was run, on PyTorch 2.16.0 and an ordinary processor. That includes the chapters about many cards: four processes on one machine say the same things to each other as four cards do. What needs a graphics card is described and marked, never measured by guesswork.

One small example goes through the whole guide: 1,797 handwritten digits of 8 by 8 dots, and [forty lines](https://github.com/divine-benevolence/pytorch-essentials/blob/main/code/digits.py) that learn to read them in a few seconds. So you can try everything on a laptop.

```bash
pip install torch scikit-learn
```

```bash
python digits.py
```

## Where to begin

If you are new, take the [Big Picture](./big_picture.md) and then chapters 1 to 8 in order. If you already train nets, begin with the [twelve bugs](./17_debugging.md#twelve-bugs), and go from there to what you missed. If something does not work right now, look into the [thirty traps](./appendix_b_pitfalls.md).

This guide has neighbours. What a net computes and why is in [Mathematics](https://divine-benevolence.github.io/math/), what happens inside the graphics card in [NVIDIA](https://divine-benevolence.github.io/nvidia/), and how a trained language model answers quickly in [Inference](https://divine-benevolence.github.io/inference/).
