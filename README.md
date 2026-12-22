# TopoDraw

**LaTeX-native geometric topology drawing compiler (v1.1)** — Parser, Static Topological Type Checker, Zero-3D Topological IR (TIR), and Vector/TikZ Renderer.

## Live Preview Workbench

Browse all 13 compiled example cases (interactive SVG figures with instant switching across `modern_shaded` / `immersion_xray` / `hatcher_bw`, LaTeX source mode vs. render mode PDFs, TIR JSON, and static diagnostics) online via GitHub Pages:

👉 **https://zhiyuan-another.github.io/TopoDraw/**

## What's New in v1.1

- **3 new topology cases (Cases 11–13)**: Link complement deformation retracts (`\DeformationRetract` with homotopy-type checking `E213`), 5-sheeted cyclic covering space `p: \Sigma_{11} \to \Sigma_3` (`\Cover` / `\Lift` with Riemann–Hurwitz inference), and CW homotopy equivalence sequence `X \to Y \leftarrow Z \to W` (`\Attach`, `\Quotient`, `\MeridianDisk`, tangent chains, and wedge sums).
- **3 global style presets with full style-decoupling**: Built-in `modern_shaded`, translucent `immersion_xray`, and Hatcher-style `hatcher_bw` presets switchable across all 13 cases without modifying `.tex` source.
- **Authentic LaTeX vector labels in SVG**: `topodraw/tex_svg.py` compiles math labels and captions via `latex` + `dvisvgm` into crisp embedded SVG glyph paths.
- **End-to-end architecture guide**: Added `docs/topodraw-rendering-pipeline-v1.1.md` documenting every stage from LaTeX macro entry to SVG/TikZ/PDF/PNG export.

> Looking for the initial 10-case release? See tag `v1.0.0`.

## Project Structure

- `topodraw/` — Compiler front-end (`parser.py`, `typesys.py`, `ir.py`, `lowering.py`), mesh/geometry ops, style engine (`modern_shaded`, `immersion_xray`, `hatcher_bw`), renderer, `tex_svg.py`, CLI (`topodrawc`), and Live Studio server
- `latex/topodraw.sty` — LaTeX package supporting `mode=source` and `mode=render`
- `examples/` — 13 geometric topology cases (Dehn twists, Klein bottle immersion, torus triangulations, higher-genus MCG, non-orientable immersions, prime/torus knots, classic links, braids, link complement retracts, cyclic coverings, CW homotopy sequences) plus custom `.style` presets
- `docs/topodraw-lang-spec-v1.1.md` — TopoDraw v1.1 language specification
- `docs/topodraw-rendering-pipeline-v1.1.md` — TopoDraw v1.1 compiler & rendering pipeline documentation
- `tools/build_preview.py` — Script to rebuild the interactive preview workbench (`preview/`)
- `tests/` — Front-end and back-end test suites

## Quick Start

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests
```

Rebuild the local visual workbench:

```bash
python tools/build_preview.py
```
