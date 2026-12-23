---
title: The Op Wall
dek: Sixty-four operations, each one run. What goes in on the left, what comes out on the right, and the colours show which number came from where.
wide: true
bodyclass: no-terms
scripts: [/assets/js/ops.js]
ten: |
  Here is a wall full of little machines. You put a sheet of numbers in on one side, and another sheet comes out on the other. One turns the sheet on its side. One keeps only the largest. One adds up each row.

  Look at the colours. They tell you where each number came from. If you know these machines, you can build nearly everything that computers learn with.
try: "Take twelve cards with numbers and lay them in three rows of four. Choose a machine from the wall and do by hand what it does. Can someone guess which one you were?"
src: [torch-tensor, torch-views, pytorch-ops, torch-216, tensor-puzzles]
---
<div class="ops wide" id="ops"><noscript>The wall needs JavaScript. The same operations are explained in the chapters.</noscript></div>
<script>window.OPS = {{ site.data.ops | jsonify }};</script>

## How to read it

Touch a number in the open cassette and the ones it depends on light up. This was not drawn by hand: PyTorch was asked, for each number of the output, which numbers of the input it has a gradient for. Where there is no gradient, one input after the other was changed, to see what moves. The script is [`tools/make_ops.py`](https://github.com/divine-benevolence/pytorch-essentials/blob/main/tools/make_ops.py).

*Same memory* means that nothing was copied. *Gradient* is what arrives at the input if you add up the output and play back.
