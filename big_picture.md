---
title: The Big Picture
dek: Follow one picture of a 3 through one training. Every number you see is from a real net, the one that this guide uses throughout.
wide: true
bodyclass: no-terms
scripts: [/assets/js/bigpic.js]
ten: |
  You show a little brother a card with a 3 on it. He says: eight! You say no, three. Next time he looks a bit more carefully at the left side, because there the 3 is open.

  A computer learns in the same way. It guesses. It is told how wrong it was. Then it goes back through everything it did and asks each part: was it you? Each part changes a tiny bit. After some hundred cards it knows its digits, and nobody ever explained to it what a 3 is.
try: "Draw a 3 and an 8 on squared paper, 8 by 8 squares, filling whole squares only. Which squares are different? How few would you have to look at to tell them apart?"
src: [digits-data, torch-216, torch-autograd, torch-optim, torch-module]
---
<div class="tour wide">
<div class="tour-stage"></div>
<div class="tour-cards">
<section class="stop-card"><h2>A picture</h2><p>Somebody wrote a 3. It was scanned with 8 by 8 dots, and each dot is a number from 0 to 16.</p><p>For the computer this is all there is. Not a 3, only 64 numbers. At the end of this page it will know that it is a 3.</p></section>
<section class="stop-card"><h2>One row and a note</h2><p>In memory there are no rows and columns, only one long line. A small note says how to read it. Numbers together with their note are a <strong>tensor</strong>.</p><p class="go-to"><a href="01_tensors.html">Tensors</a></p></section>
<section class="stop-card"><h2>Many at once</h2><p>One picture is a poor teacher, so 64 are taken together: a <strong>batch</strong>. Helpers fetch them in advance, so that nobody has to wait.</p><p class="go-to"><a href="04_data_loading.html">Feeding it</a></p></section>
<section class="stop-card"><h2>2,410 numbers</h2><p>This is the whole net. Two tables and two rows, filled by dice. They belong together, so they live in a box: a <strong>module</strong>.</p><p>Everything the net will ever know has to fit into these colours.</p><p class="go-to"><a href="03_nn_module.html">Modules</a></p></section>
<section class="stop-card"><h2>Multiply, add, cut</h2><p>Each row of the first table is laid over the picture, dot by dot, multiplied and added up. That gives 32 sums. Whatever is below zero is cut.</p><p class="go-to"><a href="03_nn_module.html">Modules</a></p></section>
<section class="stop-card"><h2>Ten scores</h2><p>The second table makes ten numbers out of the 32, one for each digit. A <strong>softmax</strong> turns them into chances.</p><p class="go-to"><a href="07_loss_functions.html">Losses</a></p></section>
<section class="stop-card"><h2>One number</h2><p>How bad was it? Take the chance that it gave to the right answer, and minus its logarithm. That is the <strong>loss</strong>. The only thing the net wants is to make it smaller.</p><p class="go-to"><a href="07_loss_functions.html">Losses</a></p></section>
<section class="stop-card"><h2>It was all recorded</h2><p>While it was computing, PyTorch wrote everything on a tape: which operation, and the numbers it will need for the way back.</p><p class="go-to"><a href="02_autograd.html">Autograd, the tape</a></p></section>
<section class="stop-card"><h2>Play it back</h2><p>Now the tape runs from the end. At each entry the question is: how much did you have to do with it? This share is the <strong>gradient</strong>.</p><p class="go-to"><a href="02_autograd.html">Autograd, the tape</a></p></section>
<section class="stop-card"><h2>Blame for every weight</h2><p>At the end each of the 2,410 numbers knows whether it should have been a little larger or smaller. One recording, one playback, all answers.</p><p class="go-to"><a href="02_autograd.html">Autograd, the tape</a></p></section>
<section class="stop-card"><h2>A small step</h2><p>The <strong>optimizer</strong> moves every weight a little against its blame. You see eight of them, for a real batch. The loss has become a little smaller.</p><p class="go-to"><a href="06_optimizers_schedulers.html">Optimizers</a></p></section>
<section class="stop-card"><h2>Wipe, and again</h2><p>The next batch begins with a clean tape and clean gradients. Five lines, always the same, whether the net has two thousand numbers or two trillion.</p><p class="go-to"><a href="05_training_loop.html">The loop</a></p></section>
<section class="stop-card"><h2>460 steps later</h2><p>Twenty times through all pictures, a few seconds. What counts is the test: pictures that were kept aside from the start.</p><p class="go-to"><a href="05_training_loop.html">The loop</a></p></section>
<section class="stop-card"><h2>What it has learned</h2><p>These are the same 32 rows as before, now laid out as pictures. The dice have turned into patterns. Nobody drew them.</p><p class="go-to"><a href="08_cnns.html">Pictures</a></p></section>
<section class="stop-card"><h2>The exam</h2><p>It is wrong in some cases. Look at them before you change anything: at the pictures, at the labels, at your own code.</p><p class="go-to"><a href="17_debugging.html">Debugging</a></p></section>
<section class="stop-card"><h2>Faster</h2><p>Two ideas do most of it. Shorter numbers, so that more of them fit through the same pipe. And reading all orders first, so that they can be done in one go.</p><p class="go-to"><a href="15_torch_compile.html">torch.compile</a></p></section>
<section class="stop-card"><h2>Four at once</h2><p>Four cards, each with the same net and other pictures. Before every step they average what they have learned, and so they stay the same.</p><p class="go-to"><a href="16_multi_gpu.html">Many cards, one model each</a></p></section>
<section class="stop-card"><h2>Out into the world</h2><p>In the end the net is a short list of operations and its numbers. A server can run it, a browser, or a phone, without knowing you or your code.</p><p>That was all of it. The rest of this guide goes through the same eighteen pictures slowly.</p><p class="go-to"><a href="18_deployment.html">Out of the notebook</a></p></section>
</div>
</div>
