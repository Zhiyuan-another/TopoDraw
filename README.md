# TopoDraw

**LaTeX-native geometric topology drawing compiler** — Parser, Static Topological Type Checker, Zero-3D Topological IR (TIR), and Vector/TikZ Renderer.

## Live Preview Workbench

Browse all 10 compiled example cases (interactive SVG/PNG figures, LaTeX source mode vs. render mode PDFs, TIR JSON, and static diagnostics) online via GitHub Pages:

👉 **https://zhiyuan-another.github.io/TopoDraw/**

## Project Structure

- `topodraw/` — Compiler front-end (`parser.py`, `typesys.py`, `ir.py`, `lowering.py`), mesh/geometry ops, style engine, renderer, CLI (`topodrawc`), and server
- `latex/topodraw.sty` — LaTeX package supporting `mode=source` and `mode=render`
- `examples/` — 10 geometric topology cases (Dehn twists, Klein bottle immersion, torus triangulations, higher-genus MCG, non-orientable immersions, prime/torus knots, classic links, braids) plus custom `.style` presets
- `docs/topodraw-lang-spec-v1.0.md` — TopoDraw v1.0 language specification
- `tools/build_preview.py` — Script to rebuild the interactive preview workbench (`preview/`)
- `tests/` — Front-end and back-end pytest suites

## Quick Start

```bash
pip install -e ".[dev]"
pytest
```

Rebuild the local visual workbench:

```bash
python tools/build_preview.py
```
