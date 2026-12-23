---
title: Thirty traps
dek: Every one of these has cost somebody a day. Look up what you see, not what you think it is.
quiz:
  - q: "Which of these traps give an error message?"
    a: "About a third. The rest run through and give a number, and that is what makes them expensive."
ten: |
  Everyone who learns to ski falls. The people who teach it know the ten places where everybody falls, and put up a sign there.

  This page is a wall full of such signs. You do not have to learn them. Just remember that they hang here, for the day you sit in the snow and wonder why.
try: "Think of a mistake you have made more than twice. Write a sign for it, with a few words and a drawing, and put it where it happens."
src: [recipe, torch-faq, howto-bugs, torch-repro, torch-ddp-notes]
---
<div class="lab" data-lab="which"></div>

## The loss does not go down

1. **Two softmaxes.** Your net ends with one and `cross_entropy` does another. Give it raw scores.
2. **No `zero_grad`.** You steer with the sum of all past rounds.
3. **Layers in a Python list.** The optimizer does not know them. `nn.ModuleList`.
4. **The optimizer was made before** you replaced the last layer. It still turns the old one.
5. **`[64]` minus `[64, 1]`** gives a table of 64 by 64, and a loss that means nothing.
6. **`reshape` where `permute` was meant.** The shapes are right and the pictures are noise.
7. **A `detach`, `argmax`, `round` or `.item()` in the middle.** Nothing passes back through it.
8. **The learning rate** is wrong by a factor of a hundred. Always possible.

## The result is worse than it should be

9. **`eval()` is missing** in the test. Dropout is still rolling dice.
10. **`train()` is missing** afterwards. The rest of the training runs without dropout.
11. **The test set was mixed in**: the same person in both halves, or a scaling computed over everything.
12. **Another preparation** in training than in use: RGB and BGR, 0 to 1 and 0 to 255.
13. **The loader does not shuffle.** All cats come first, then all dogs.
14. **`strict=False` hid** that half of the weights did not load.
15. **`batch_first`** was forgotten, and the net reads across your sentences.
16. **You kept the last round,** not the best.

## `nan`

17. **`log(0)`, `0/0`, `sqrt` at zero** on the way back. Make the input safe first, then compute.
18. **All labels in a batch are `-100`.** The average of nothing.
19. **float16 without a scaler,** or clipping before `unscale_`.

## The memory is full

20. **`total += loss`** keeps every tape. `total += loss.detach()`.
21. **No `no_grad`** in the test.
22. **A list of outputs** that stays on the card. `.cpu()` first.
23. **A small slice** that holds on to a huge tensor. `clone()`.

## It is slow

24. **`.item()` or `print`** in every step. The card has to stop each time.
25. **`num_workers=0`,** and the pictures are opened one after the other.
26. **It compiles again and again,** because a shape or a number changes.
27. **Your clock lies.** Without `synchronize` you measure giving orders.

## With several cards

28. **No `DistributedSampler`.** All compute the same thing.
29. **One process does something that the others do not.** Everyone waits.
30. **Everyone saves to the same file.** Only number 0 should.

Want to practise? [Twelve of them are programs](17_debugging.md#twelve-bugs) in which you look for the bad line.
