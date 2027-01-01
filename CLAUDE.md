# CLAUDE.md: PyTorch Essentials

Instructions for any assistant (or person) editing this repository.

## Standing rules from the owner

1. **The last page is always the references page.** `sources.md` stays the final entry of `_data/nav.yml`. It is
   generated from `_data/sources.yml`; add a source there and its id to the `src` list of the page that uses it.
2. **The appearance selector is a paint-palette icon, icon only.** Never a label, never "Aa".
3. **Content comes first.** Every chapter has at least one live lab, a "Check yourself", a summary for a ten-year-old
   with something to try, and its sources.
4. **Nothing appears out of nowhere.** The Big Picture comes first. New terms go in `_data/glossary.yml`.
5. **Numbers are honest.** A number was printed by an example that ran, recorded from a real run, computed by
   `assets/js/core.js`, or cited. A lab that simplifies or invents says so. No graphics card was used: say so where it matters.
6. **Plain words.** Short sentences, no hype, no emoji, no small capital labels over headings.

## Build and check

```bash
bundle exec jekyll build --baseurl /pytorch-essentials       # LC_ALL=C.UTF-8
node tools/test_core.js                                      # core.js against PyTorch (fixtures.json), labs, Op Wall, Big Picture
python3 tools/check_site.py                                  # structure, ids, links, sources-last, palette icon
python3 tools/run_snippets.py --check                        # every example prints what the page shows (tools/requirements.txt)
node tools/shoot.js http://localhost:4000/pytorch-essentials # render every page at two widths (Playwright)
```

`run_snippets.py` runs a `python` or `bash` block that is followed at once by a `text` block. Without `--check` it writes the
output into the page. Blocks that start with `# timed` run alone, and only the pattern of their output is compared.
It takes page names, so several can run at the same time.

## Data made by PyTorch

| Script | Writes | What |
| --- | --- | --- |
| `tools/make_ops.py` | `_data/ops.json` | the 64 operations of the Op Wall: numbers, gradients, which input each output depends on |
| `tools/make_digits.py` | `assets/js/digits.js` | the net of `code/digits.py` before and after training, its curves and mistakes |
| `tools/make_runs.py` | `assets/js/runs.js`, `bugs.js` | recorded trainings for the labs; the twelve bugs of `tools/bugs.py`, run both ways |
| `tools/fixtures.py` | `tools/fixtures.json` | answers of PyTorch that `core.js` must reproduce |

## Layout

- One idea carries the guide: record forwards, play back, adjust. One example too: 1,797 digits of 8 × 8 dots, 2,410 numbers.
- File names are URLs and older than the order: the number of a chapter is in `_data/nav.yml`, not in its file name.
- `assets/js/figs.js`: labs of chapters 1 to 8 and helpers (`V.pic`, `V.tone`, `V.reel`); `figs2.js`: the others.
  `labs.md` lists every lab; add a new one there too.
- `assets/js/ops.js` the Op Wall; `bigpic.js` eighteen panels; `home.js` the recorder on the home page.
- `assets/js/viz.js`, `kit.js`, `assets/css/kit.css` are shared with sibling guides; `site.css` is this guide's identity:
  a cassette recorder, record orange, Jost and Newsreader. `warmth.js` is shared byte for byte.

## Footer bar and search tags

- `assets/js/footbar.js` adds Star, Bookmark, Share, Cite and the visitor count after the feedback link. The file is the same
  in every guide: change it everywhere at once.
- `_includes/seo.html` writes the canonical address, preview card and citation tags. The preview picture is
  `assets/social.png` (1200 × 630, a screenshot of the home page): retake it after a redesign.

## Step-by-step walkthroughs

- `<details class="walk" id="walk-ID" data-walk="PACK/ID"><summary>Title</summary></details>` on one line, with a blank line on both sides. It is always
  closed at first. Opened, it lists every step with its formula and variables, then runs the same steps on real tensors: each formula is
  drawn with the tensors in the places of their names, and large tensors as a stack of channels.
- `assets/js/walk.js` is the engine and explains the format at the top; `assets/css/walk.css` its look. Packs here: `walk-calib.js`, `walk-kd.js`, `walk-lm.js`, `walk-net.js`, `walk-qat.js`, `walk-sys.js`, `walk-train.js`, `walk-vision.js`.
  Engine, style, packs and `tools/test_walks.js` are the same files in every guide: change them everywhere at once.
- `node tools/test_walks.js` runs every walkthrough with every setting. Numbers are computed in the page, never typed.

## Languages

- The chapters are written in English only. `assets/js/i18n.js` shows them in Chinese, block by block, from the generated dictionaries in
  `i18n/zh/`. It is the same file in every guide: change it everywhere at once. Never edit a dictionary by hand.
- After an edit the changed paragraph shows in English until the dictionaries are made again. How:
  `scripts/guides-i18n/README.md` in `divine-benevolence.github.io`.
- `translate="no"` on an element keeps it, and all inside it, in English.
