# TopoDraw v2.0 (Route A — Generalizable Topology Language)

**LaTeX-native generalizable geometric topology compiler** — Compositional Primitives, Declarative Spatial-Topological Constraint Solver, CW-Like Cellular Building-Block Assemblies, General Graph-to-Surface SDF Engine, General 3D Artin Braid Closures, Zero-3D Topological IR (TIR v2.0), and Style-Decoupled 2.5D HLR/Phong/TikZ Renderer.

## Live Preview Workbench

Browse all 12 compiled v2.0 benchmark cases (interactive SVG figures with instant switching across `modern_shaded` / `immersion_xray` / `hatcher_bw`, LaTeX `mode=source` vs. `mode=render` PDFs, TIR v2.0 JSON & visualizers, and static diagnostics) online via GitHub Pages or locally in `preview/index.html`:

👉 **https://zhiyuan-another.github.io/TopoDraw/**

## Design Philosophy (Why v2.0?)

In v1.1, complex textbook figures relied on one-line high-level theorem macros (`\DeformationRetract`, `\Cover`, `\Attach`, `\Quotient`, `\Knot[type=...]`, `\Link[type=...]`) backed by case-specific Python templates and lookup tables.

**TopoDraw v2.0** removes all overfitted case templates, knot/link catalogs, and per-case camera hacks in favor of **6 orthogonal, genuinely generalizable engines**:

1. **Declarative Spatial-Topological Constraint Blocks (`\begin{construct} ... \end{construct}`)** (`topodraw/constraint_solver.py`):
   - Simple algebraic objects stay clean one-liners; complex spatial configurations compose universal primitives (`\mathbb{S}^2`, `\mathbb{T}^2`, `\Disk`, `\mathbb{S}^1`, `\Arc`, `\Point`) with universal constraints (`\Inside`, `\Outside`, `\Disjoint`, `\Tangent`, `\On`, `\Pin`, `\Connect`, `\CoreIn`, `\Thread`, `\Link`, `\MeridianCut`).
   - Solved continuously via damped gradient descent, exact tangency projection, automatic pinched-balloon adaptation when $\ge 3$ exterior spheres share a contact point, obstacle-avoiding 1-cell arc routing, and discrete Gauss linking verification.
2. **CW-Like Cellular Building-Block Assemblies (`\begin{assemble} ... \end{assemble}`)** (`topodraw/cell_analysis.py`, `topodraw/cell_solver.py`):
   - Construct arbitrary orientable topological objects Lego-style from explicit 0-, 1-, 2-, and 3-skeletons (`\Vertex`, `\Edge`, `\Arc`, `\Loop`, `\mathbb{S}^1`, planar tiles `\Tri`, `\Quad`, `\Face`, `\FlatDisk`/`\Disk`, `\Annulus`, `\Plate`, curved tiles `\Dome`, `\Cone`, `\Strip`, `\Saddle`, `\Tube`/`\Cylinder`, `\Arch`, `\Pants`, `\Hub[genus=g]`/`\Patch`, wedge-boundary tiles `\WedgeCap`/`\WedgeDome`, homotopy cobordisms `\Homotopy`/`\PinchTube`, 3-cells `\Ball`, `\Solid`, plus `\Skeleton(X, k)`).
   - Exact compile-time Stiefel–Whitney orientability verification ($w_1 = 0$), boundary-walk closure, and 3D embeddability checks (`E230`–`E232`): non-orientable or unhandleable constructions return structured compile errors immediately.
3. **General Graph-to-Surface Handlebody & Covering Engine** (`topodraw/graph_surface.py`):
   - `\Graph\langle (u_1, v_1), \dots \rangle`, `\CoveringGraph[sheets=n, perm=...](G, e)`, `\Thickening(G)`, `\EdgeLoop[cut](S)`.
   - Converts *any* finite connected multigraph $G=(V,E)$ (including $K_4$ tetrahedra, $Q_3$ cubes, bouquets, cyclic or irregular Schreier covering graphs) via 3D Kamada–Kawai layout + $C^2$ SDF Dual Surface Nets into a smooth orientable surface $\partial N(G) \cong \Sigma_g$ of exact genus $g = |E| - |V| + 1$.
4. **Zero-Catalog 1D Knots, Links & Artin Braids** (`topodraw/geometry.py`):
   - Arbitrary `\TorusKnot(p, q)` / `\TorusLink(p, q)` / `\Curve(M, p, q)`, arbitrary Artin braids `\Braid[strands=n]\langle \dots \rangle`, **true general 3D Alexander `\BraidClosure(\beta)`** with elastic ropelength relaxation, `\Mirror`, and general connected sum $K_1 \# K_2$.
5. **Combinatorial Surfaces, Geodesic Lattices, Fundamental Polygons & Möller Self-Intersections** (`topodraw/geometry.py`, `topodraw/mesh_ops.py`):
   - Arbitrary $\Sigma_{g,b}$ handlebodies, Dehn twists $T_\alpha^k(\beta)$ (`\Dehn_\alpha^k(\beta)`), $SL(2,\mathbb{Z})$ sheared torus triangulations `\LatticeTriangulate`, arbitrary fundamental polygon gluing words `\Polygon\langle \dots \rangle`, and mechanical Möller triangle-triangle `\SelfInt`.
6. **Geometry-Driven Auto-Camera & Style-Decoupled Vector Renderer** (`topodraw/geometry.py`, `topodraw/renderer.py`, `topodraw/style_engine.py`):
   - `_optimize_camera_from_geometry(scene)` scores viewpoints purely from 3D geometry (silhouette area, anchor separation, 3D aspect ratio) — zero case checks.
   - All examples switch freely across `modern_shaded`, `immersion_xray`, and `hatcher_bw`, with authentic LaTeX SVG labels (`topodraw/tex_svg.py`) and dual-mode `latex/topodraw.sty` (`mode=source` / `mode=render`).

## Project Structure

- `topodraw/` — Parser (`grammar/topodraw.lark`, `grammar/style.lark`, `parser.py`), static type, constraint & cell-complex checker (`typesys.py`, `cell_analysis.py`), Zero-3D TIR v2.0 (`ir.py`, `lowering.py`), general geometry engines (`scene_types.py`, `constraint_solver.py`, `cell_solver.py`, `graph_surface.py`, `geometry.py`, `mesh_ops.py`), style & HLR renderer (`style_engine.py`, `styles/*.style`, `renderer.py`, `tex_svg.py`), CLI (`cli.py`), and Live Studio (`server.py`)
- `latex/topodraw.sty` — Dual-mode LaTeX package supporting `topodraw`, `construct`, `assemble`, `topofigure`, and `panel`
- `examples/` — 12 generalizable benchmark cases (including Case 8 proving zero-compiler-edit generalization on 3 unseen 3D constraint assemblies, and Cases 9–12 showcasing CW-like `\begin{assemble}` cellular building blocks & grand modular assemblies) plus `demo_source_mode.tex` and `demo_render_mode.tex`
- `docs/topodraw-lang-spec-v2.0.md` — TopoDraw v2.0 language specification (Route A grammar, static type/constraint/cell-complex checker, TIR v2.0 schema, and style system)
- `docs/topodraw-rendering-pipeline-v2.0.md` — TopoDraw v2.0 end-to-end compiler, 6-engine geometric solver, and 2.5D/3D rendering pipeline guide
- `tools/build_preview.py` — Rebuilds the interactive visual workbench (`preview/index.html`) along with both `preview/demo_source_mode.pdf` (`mode=source`) and `preview/demo_render_mode.pdf` (`mode=render`)
- `tests/` — Front-end, static-error (`E101`–`E301`), constraint-solver, cellular-assembly, graph-surface, and back-end verification suites

## Quick Start

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests
python tools/build_preview.py
```

Launch the interactive local Live Studio (real-time LaTeX editing, multi-preset SVG rendering, and `mode=source` formula preview):

```bash
python -m topodraw.cli serve --open
```

Precompile all figures in a LaTeX paper for `mode=render`:

```bash
python -m topodraw.cli precompile examples/demo_render_mode.tex
```
