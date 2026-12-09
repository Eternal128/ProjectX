# Paper

`paper.md` is the paper; `seen_or_solved.pdf` is it rendered. Rebuild from the repository root:

```bash
cd src && python -m figures.paper_figs && cd ..   # every figure, from data/
python paper/build.py                             # paper.md -> seen_or_solved.pdf
```

`{{SLOTS}}` in `paper.md` take their numbers from `numbers.json`, which is written from the analysis
outputs in `data/results/`. A slot with no result yet prints as a red "pending" note; nothing is
estimated by hand. The build needs pandoc, the Node Playwright with Chromium and KaTeX (`npm install -g
katex@0.16.11`, then run the build with `NODE_PATH=$(npm root -g)`); no LaTeX.
