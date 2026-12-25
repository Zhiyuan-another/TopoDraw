"""Build the TopoDraw v2.0 Visual Workbench (preview/index.html).

Compiles all 12 v2.0 generalizable example .tex files through:
  1. TopoDraw Stage-1 front-end compiler (parser -> static type checker -> TIR v2.0 JSON)
  2. LaTeX `mode=source` compilation (pdflatex -> tightly cropped PNGs + full demo_source_mode.pdf)
  3. Stage-2 + Stage-3 multi-preset SVG rendering (`modern_shaded`, `immersion_xray`, `hatcher_bw`)
     + TikZ precompilation & LaTeX `mode=render` PDF generation (demo_render_mode.pdf)
  4. Curated Stage-1 static error diagnostics (E101 - E301)

Usage (from repository root):
  .\\.venv\\Scripts\\python.exe tools\\build_preview.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topodraw import TopoDrawError, compile_source, parse_style
from topodraw.cli import extract_topodraw_blocks
from topodraw.renderer import export_svg, export_tikz, render_ir_figure
from topodraw.style_engine import (
    BUILTIN_STYLE_PRESETS,
    DEFAULT_STYLE_PRESET,
    STYLE_PRESET_META,
    _BUILTIN_STYLES_DIR,
)

EXAMPLES_DIR = ROOT / "examples"
PREVIEW_DIR = ROOT / "preview"
TEX_TMP_DIR = PREVIEW_DIR / "_tex"
RENDERS_DIR = PREVIEW_DIR / "renders"
FIGURES_DIR = PREVIEW_DIR / "figures"


@dataclass(frozen=True)
class ExampleSpec:
    id: str
    badge: str
    title: str
    subtitle: str
    tex_file: str
    style_file: Optional[str]
    highlights: List[str]


EXAMPLES: List[ExampleSpec] = [
    ExampleSpec(
        id="case1",
        badge="Case 1 · MCG",
        title="Orientable Surfaces, Connected Sum & Dehn Twists",
        subtitle="裤子分解图 Σ_{2,1} 与连通和 T²#T²#T² + 规范曲线、高次与逆向 Dehn 扭转及内蕴测地松弛",
        tex_file="case1_surface_mcg.tex",
        style_file=None,
        highlights=[
            "OrientableSurface Σ_{2,1} (χ = -3) & T²#T²#T² (χ = -4) via general PantsDecompositionGraph",
            "Canonical meridians, longitudes, separating waists, and open boundary cuffs",
            "Exact Dehn-Thurston algebra: T_α(β), T³ → t=+3, T⁻¹(T³) → t=+2 + geodesic relaxation",
            "100% parametric over arbitrary genus g, boundary count b, and twist power k",
        ],
    ),
    ExampleSpec(
        id="case2",
        badge="Case 2 · Lattice",
        title="SL(2,Z) Sheared Torus Geodesic Lattices",
        subtitle="平直环面 R²/Λ 上的任意 (m, n, shear, diag) 六正则商格三角剖分、测地松弛与全 0/1/2 骨架抽取",
        tex_file="case2_torus_geodesic_lattices.tex",
        style_file=None,
        highlights=[
            "General LatticeQuotient: 3×6 (s=1), 4×8 (s=2), and 3×5 (s=-1, diag=neg)",
            "Exact combinatorial half-edge closure with uniform vertex degree 6",
            "Full 0/1/2-skeleton extraction via \\Vertices, \\Edges, and \\Faces",
            "Zero visual params in source — switches cleanly across all global presets",
        ],
    ),
    ExampleSpec(
        id="case3",
        badge="Case 3 · Immersions",
        title="Non-Orientable Immersions, Möller SelfInt & Polygons",
        subtitle="任意基本多边形粘合词（克莱因瓶、Dyck 曲面、亏格 2 八边形）+ 解析沉浸 + 通用 Möller 三角面自交线提取",
        tex_file="case3_immersions_and_polygons.tex",
        style_file=None,
        highlights=[
            "Arbitrary fundamental polygon gluing words \\Polygon\\langle ... \\rangle (orientability & χ inferred)",
            "Figure-8 Klein bottle & Boy's surface RP² immersions into R³",
            "General mechanical Möller triangle-triangle \\SelfInt extractor (double curves + triple point)",
            "Zero hardcoded complement spines — purely algorithmic mesh intersection",
        ],
    ),
    ExampleSpec(
        id="case4",
        badge="Case 4 · 1D",
        title="Torus Curves, Artin Braids & General 3D Braid Closures",
        subtitle="零纽结/环链目录：任意环面曲线 T(p,q)、任意 Artin 辫群词、通用 3D 闭辫生成器与通用一维连通和",
        tex_file="case4_torus_knots_and_braids.tex",
        style_file=None,
        highlights=[
            "Zero KNOT_CATALOG / LINK_CATALOG tables — every knot/link is mathematically constructed",
            "Arbitrary (p,q) torus curves \\Curve(M, 3, 4) & torus knots \\TorusKnot(p, q)",
            "True general 3D Alexander \\BraidClosure for any Artin braid word in B_n (e.g. (σ₁σ₂⁻¹)³)",
            "General \\Mirror & 1D connected sum T(2,3) # m(T(2,3)) with elastic repulsion",
        ],
    ),
    ExampleSpec(
        id="case5",
        badge="Case 5 · Graphs",
        title="General Graph-to-Surface Handlebodies & Covering Graphs",
        subtitle="通用有限多重图 \\Graph + 任意单值置换覆叠图 \\CoveringGraph + 光滑 SDF 增厚曲面 \\Thickening 与边经圈 \\EdgeLoop",
        tex_file="case5_graph_surfaces_and_covers.tex",
        style_file=None,
        highlights=[
            "Tetrahedral handlebody ∂N(K₄) ≅ Σ₃ in true 3D tetrahedral symmetry (unseen in v1.1)",
            "5-sheeted cyclic covering graph over 3-loop bouquet → exact Σ₁₁ (g = 1 + 5·2) + ray-marched cut lifts",
            "Cubic handlebody ∂N(Q₃) ≅ Σ₅ in 3D cubic symmetry — all from one Graph-to-Surface SDF engine",
            "Exact combinatorial invariants: g = |E| - |V| + 1, χ = 2|V| - 2|E|",
        ],
    ),
    ExampleSpec(
        id="case6",
        badge="Case 6 · Construct",
        title="Spatial Constraint Assemblies: Link Complement Retracts",
        subtitle="Route A 声明式构造块 \\begin{construct}：仅用通用原语与空间约束表达非环链与霍普夫链补空间形变收缩构型",
        tex_file="case6_spatial_construct_retracts.tex",
        style_file=None,
        highlights=[
            "Zero \\DeformationRetract / [link=hopf] template macros — 100% composable spatial constraints",
            "Unlinked bouquet: \\Tangent(S₁,S₂,x₀), \\Inside, \\Pin, and Gauss-verified \\Link",
            "Linked torus-in-sphere wedge: \\Inside(T,S), \\Tangent(T,S,x₀), \\CoreIn(A,T), \\Outside & \\Thread(B,T)",
            "Continuous energy solver + exact tangency snapping + geometry-driven auto-camera",
        ],
    ),
    ExampleSpec(
        id="case7",
        badge="Case 7 · Construct",
        title="Spatial Constraint Assemblies: CW Homotopy Sequence",
        subtitle="用通用约束块重构 X → Y ← Z → W：经圆盘截切 \\MeridianCut、球相切环、球相切链 + 避障 1-胞腔弧与单点楔和",
        tex_file="case7_cw_homotopy_constructs.tex",
        style_file=None,
        highlights=[
            "Zero hardcoded \\Attach / \\Quotient string-matching branches",
            "X: \\MeridianCut(D₁..D₄, T) distributes 4 meridian disks around T²",
            "Y & Z: General tangency graph solver relaxes 4-cycle ring & 4-chain + obstacle-avoiding \\Connect arc",
            "W: Shared tangency point degree ≥ 3 automatically adapts into pinched balloon spheres + free S¹ loop",
        ],
    ),
    ExampleSpec(
        id="case8",
        badge="Case 8 · Unseen",
        title="Generalization Proof: Three Unseen Constraint Scenes",
        subtitle="零修改编译器后端试金石：三张全新未见拓扑图（球内居中环面、3D 四面体相切球+桥弧、三分支花束）直接组合求解",
        tex_file="case8_unseen_generalization_scenes.tex",
        style_file=None,
        highlights=[
            "Scene 1: Centered solid torus & dual threading link inside B³ (removing \\Tangent centers T cleanly)",
            "Scene 2: Complete K₄ pairwise \\Tangent(S_i, S_j) lifts automatically into a 3D regular tetrahedron + arc",
            "Scene 3: 3-component unlinked bouquet auto-adapts to 3 pinched spheres with 3 pinned linking loops",
            "All 3 unseen scenes compiled with ZERO new Python code in the backend",
        ],
    ),
    ExampleSpec(
        id="case9",
        badge="Case 9 · Assemble",
        title="CW-Like Cellular Building Blocks: Planar, Curved & 3D Cells",
        subtitle="全新 \\begin{assemble} 积木拼装模块：按 0/1/2/3 维骨架组合平面块（\\Tri, \\Quad, \\Annulus）、曲面块（\\Dome, \\Saddle, \\Tube）与三维胞腔（\\Ball）",
        tex_file="case9_cellular_building_blocks.tex",
        style_file=None,
        highlights=[
            "Two glued 3-ball tetrahedra B₁ ∪_{f₀} B₂ with visible interior dividing 2-face (χ = 5 - 9 + 7 - 2 = 1)",
            "Mixed planar + curved assembly: 5 planar \\Quad walls seamlessly topped by a curved \\Dome roof",
            "Curved 6-arc hyperbolic Monkey Saddle patch \\Saddle(e₁, ..., e₆) with smooth saddle shading",
            "Flanged cap combining planar \\Annulus brim + curved \\Tube crown + curved \\Dome top",
        ],
    ),
    ExampleSpec(
        id="case10",
        badge="Case 10 · Curved Lego",
        title="Curved Modular Seam Assemblies & 2-Chamber 3-Complex",
        subtitle="纯曲面拼图块自由拼装：三管环面、裤子+拱柄+穹顶环面、双裤子亏格 2 曲面与穹顶+圆锥+内隔盘双室三维胞腔",
        tex_file="case10_curved_and_3d_assemblies.tex",
        style_file=None,
        highlights=[
            "3-Tube Ring Torus T² snapped from 3 curved \\Tube pieces along 3 seam circles (χ = 0)",
            "1-Handle Torus from \\Pants + \\Arch + \\Dome with exact C¹ seam continuity",
            "Genus-2 closed surface Σ₂ assembled from 2 curved \\Pants glued along 3 seam circles (χ = -2)",
            "Curved 2-chamber 3-complex: \\Dome + \\Cone + interior \\FlatDisk septum + 2 \\Ball 3-cells",
        ],
    ),
    ExampleSpec(
        id="case11",
        badge="Case 11 · Wedge & n-S¹",
        title="Wedge-Boundary Caps, Homotopy Cobordisms & n-Boundary Tiles",
        subtitle="扩展积木库：免冗余顶点的 S¹∨S¹ 与 S¹∨S¹∨S¹ 花束圆盘 \\WedgeCap、同伦配边 \\Homotopy、平面多孔盘 \\Plate 与曲面 n 边界 \\Hub",
        tex_file="case11_wedge_homotopy_and_nboundary_tiles.tex",
        style_file=None,
        highlights=[
            "Vertex-free bouquet bindings B := S¹ ∨ S¹ & B := S¹ ∨ S¹ ∨ S¹ (zero dummy \\Vertex declarations)",
            "Exact zero-crossing embedded k-petal polar clover geometry for k ≥ 2 bouquets & homotopies",
            "\\Plate(c₀, c₁, c₂) + \\Arch: planar n-boundary perforated plate snapped to a handle → Σ_{1,1}",
            "\\Hub(c₁, ..., c₅) ≅ Σ_{0,5} & \\Hub[genus=1](c₁, c₂, c₃) ≅ Σ_{1,3}: arbitrary n-boundary curved tiles",
        ],
    ),
    ExampleSpec(
        id="case12",
        badge="Case 12 · Grand Lego",
        title="Grand Modular Assemblies: Genus-5 Cathedral, 12-Block Coral & Hybrid Citadel",
        subtitle="用基础积木自由拼装大型复杂拓扑结构：9 块拼成四重对称亏格 5 闭曲面 Σ₅、12 块异构同伦珊瑚与 9 块跨 8 类积木的平面-曲面混合城堡",
        tex_file="case12_grand_modular_assemblies.tex",
        style_file=None,
        highlights=[
            "Genus-5 Modular Cathedral Σ₅ (χ = -8): 1 central \\Hub[genus=1] + 4 \\Pants + 4 outer \\Arch bridges along 12 seams",
            "12-Block Homotopy Coral (χ = -9): combines Hub, 4 Pants, 2 Arches, Tube, Cone, Dome & both 2/3-petal Homotopies",
            "Planar-Curved Hybrid Citadel (χ = -1): 9 blocks spanning 8 tile kinds (Plate, Dome, Arch, Tubes, Annulus, Cone, Homotopy, WedgeCap)",
            "100% vertex-free algebraic formulas solved by a single general multi-hub & multi-step BFS Lego engine",
        ],
    ),
]


ERROR_DEMOS: List[Dict[str, str]] = [
    {
        "title": "禁止裸反斜杠集合差 (E101)",
        "expected": "E101",
        "note": "LaTeX 规范要求使用 \\setminus，防止裸 \\ 破坏词法或排版",
        "code": r"\begin{topodraw}" "\n" r"  U \coloneqq \mathbb{R}^3 \ K" "\n" r"\end{topodraw}",
    },
    {
        "title": "禁止裸 T_α 简写 (E104)",
        "expected": "E104",
        "note": "强制写作 \\Dehn_{\\alpha}(\\beta)，在 mode=source 中仍原样排版为 T_α(β)",
        "code": (
            "\\begin{topodraw}\n"
            "  S \\coloneqq \\Sigma_{2,1} \\\\\n"
            "  \\alpha \\coloneqq \\Meridian(S, 1) \\\\\n"
            "  \\beta \\coloneqq \\Longitude(S, 1) \\\\\n"
            "  \\gamma \\coloneqq T_{\\alpha}(\\beta)\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "沿单侧曲线做 Dehn 扭转 (E201)",
        "expected": "E201",
        "note": "莫比乌斯带核心曲线是单侧曲线（邻域为莫比乌斯带而非环带），静态类型系统编译期拦截",
        "code": (
            "\\begin{topodraw}\n"
            "  M \\coloneqq \\MobiusBand \\\\\n"
            "  c \\coloneqq \\Core(M) \\\\\n"
            "  \\gamma \\coloneqq \\Dehn_{c}(c)\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "跨曲面作用映射类 (E202)",
        "expected": "E202",
        "note": "扭转轴 α 在 S₁ 上，目标曲线 β 在 S₂ 上，宿主流形不匹配被拦截",
        "code": (
            "\\begin{topodraw}\n"
            "  S_1 \\coloneqq \\Sigma_{2,0} \\\\\n"
            "  S_2 \\coloneqq \\Sigma_{2,0} \\\\\n"
            "  \\alpha \\coloneqq \\Meridian(S_1, 1) \\\\\n"
            "  \\beta \\coloneqq \\Longitude(S_2, 1) \\\\\n"
            "  \\gamma \\coloneqq \\Dehn_{\\alpha}(\\beta)\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "闭不可定向曲面嵌入 R³ (E203)",
        "expected": "E203",
        "note": "由 Alexander 对偶定理，闭不可定向曲面（如克莱因瓶）无法嵌入 R³，必须改用 \\Immerse",
        "code": "\\begin{topodraw}\n  K \\coloneqq \\Embed(\\KleinBottle, \\mathbb{R}^3)\n\\end{topodraw}",
    },
    {
        "title": "对抽象流形直接取 R³ 补空间 (E204)",
        "expected": "E204",
        "note": "补空间依赖具体三维实现（\\Embed 或 \\Immerse），不能对抽象流形直接写 R³ \\setminus K",
        "code": "\\begin{topodraw}\n  U \\coloneqq \\mathbb{R}^3 \\setminus \\KleinBottle\n\\end{topodraw}",
    },
    {
        "title": "非法多边形粘合词：边出现三次 (E208)",
        "expected": "E208",
        "note": "二维流形每条粘合边度数不能超过 2，组合分析器直接报错",
        "code": "\\begin{topodraw}\n  X \\coloneqq \\Polygon\\langle a, a, a, b \\rangle\n\\end{topodraw}",
    },
    {
        "title": "非单纯环面格点剖分 m < 3 (E209)",
        "expected": "E209",
        "note": "环面上的单纯三角剖分要求经纬格数均满足 m ≥ 3, n ≥ 3，防止出现重边或自环",
        "code": "\\begin{topodraw}\n  T \\coloneqq \\LatticeTriangulate[m=2, n=4](\\mathbb{T}^2)\n\\end{topodraw}",
    },
    {
        "title": "Artin 辫群生成元下标越界 (E211)",
        "expected": "E211",
        "note": "3 股辫群 B₃ 仅有生成元 σ₁ 与 σ₂，出现 σ₃ 在静态分析期立即报错",
        "code": (
            "\\begin{topodraw}\n"
            "  \\beta \\coloneqq \\Braid[strands=3]\\langle \\sigma_1, \\sigma_3^{-1} \\rangle\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "环面纽结非互素参数 gcd(p,q) > 1 (E212)",
        "expected": "E212",
        "note": "(2,4) 产生 2 分支环链而非单分支纽结，静态检查器拦截并提示改用 \\TorusLink(2, 4)",
        "code": "\\begin{topodraw}\n  K \\coloneqq \\TorusKnot(2, 4)\n\\end{topodraw}",
    },
    {
        "title": "覆叠图单值置换非双射 (E214)",
        "expected": "E214",
        "note": "\\CoveringGraph[sheets=3] 的置换参数必须是 {1,2,3} 上的双射，非双射 {1,1,2} 在编译期拦截",
        "code": (
            "\\begin{topodraw}\n"
            "  G \\coloneqq \\Graph\\langle (1,1), (1,1) \\rangle \\\\\n"
            "  H \\coloneqq \\CoveringGraph[sheets=3, perm={1,1,2}](G, 1)\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "空间包含约束存在循环依赖 (E220)",
        "expected": "E220",
        "note": "\\Inside(A, B) 与 \\Inside(B, A) 构成严格包含环路，静态 DAG 检测立即拦截",
        "code": (
            "\\begin{construct}[name={C_1}]\n"
            "  A, B \\coloneqq \\mathbb{S}^2 \\\\\n"
            "  \\Inside(A, B) \\\\\n"
            "  \\Inside(B, A)\n"
            "\\end{construct}"
        ),
    },
    {
        "title": "空间内外约束自相矛盾 (E221)",
        "expected": "E221",
        "note": "同一对对象同时声明 \\Inside(A, B) 与 \\Outside(A, B)，静态一致性检查直接拦截",
        "code": (
            "\\begin{construct}[name={C_2}]\n"
            "  A, B \\coloneqq \\mathbb{S}^2 \\\\\n"
            "  \\Inside(A, B) \\\\\n"
            "  \\Outside(A, B)\n"
            "\\end{construct}"
        ),
    },
    {
        "title": "约束操作数拓扑类型不匹配 (E222)",
        "expected": "E222",
        "note": "\\CoreIn(A, S) 要求第二个参数为环面 \\mathbb{T}^2，传入球面 \\mathbb{S}^2 在编译期拦截",
        "code": (
            "\\begin{construct}[name={C_3}]\n"
            "  S \\coloneqq \\mathbb{S}^2 \\\\\n"
            "  A \\coloneqq \\mathbb{S}^1 \\\\\n"
            "  \\CoreIn(A, S)\n"
            "\\end{construct}"
        ),
    },
    {
        "title": "不可定向积木拼装：克莱因瓶 / 莫比乌斯带 (E230)",
        "expected": "E230",
        "note": "\\begin{assemble} 严格校验可定向性（w₁ = 0）；同向自粘合或带半扭转的闭环直接报错拦截",
        "code": (
            "\\begin{assemble}[name=K]\n"
            "  c_1, c_2 \\coloneqq \\mathbb{S}^1 \\\\\n"
            "  T_1 \\coloneqq \\Tube(c_1, c_2) \\\\\n"
            "  T_2 \\coloneqq \\Tube(c_2^{-1}, c_1)\n"
            "\\end{assemble}"
        ),
    },
    {
        "title": "三维胞腔边界不闭合 (E231)",
        "expected": "E231",
        "note": "\\Ball / \\Solid 的二维边界面必须围成无缺口的闭合定向曲面，缺面立即在编译期报错",
        "code": (
            "\\begin{assemble}[name=B]\n"
            "  c \\coloneqq \\mathbb{S}^1 \\\\\n"
            "  D \\coloneqq \\Dome(c) \\\\\n"
            "  S \\coloneqq \\Ball(D)\n"
            "\\end{assemble}"
        ),
    },
    {
        "title": "三维球胞腔 \\Ball 边界非球面 χ ≠ 2 (E232)",
        "expected": "E232",
        "note": "\\Ball 严格要求边界为二维球面（χ = 2），传入环面边界（χ = 0）将被拦截并提示改用 \\Solid",
        "code": (
            "\\begin{assemble}[name=T]\n"
            "  c_1, c_2 \\coloneqq \\mathbb{S}^1 \\\\\n"
            "  T_1 \\coloneqq \\Tube(c_1, c_2^{-1}) \\\\\n"
            "  T_2 \\coloneqq \\Tube(c_2, c_1^{-1}) \\\\\n"
            "  B \\coloneqq \\Ball(T_1, T_2)\n"
            "\\end{assemble}"
        ),
    },
    {
        "title": "拓扑源码中混入视觉样式参数 (E301)",
        "expected": "E301",
        "note": "严格执行语义与样式分离，禁止在 topodraw / construct 环境中写 color / stroke / width 等属性",
        "code": "\\begin{topodraw}[color=blue]\n  S \\coloneqq \\Sigma_{2,1}\n\\end{topodraw}",
    },
]


def _make_standalone_tex(example_filename: str) -> str:
    return (
        "\\documentclass[11pt,preview,border=14pt,varwidth=16.5cm]{standalone}\n"
        "\\usepackage[mode=source]{../../latex/topodraw}\n"
        "\\begin{document}\n"
        f"\\input{{../../examples/{example_filename}}}\n"
        "\\end{document}\n"
    )


def prepare_tex_wrappers() -> List[Path]:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    TEX_TMP_DIR.mkdir(parents=True, exist_ok=True)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    wrappers: List[Path] = []
    for spec in EXAMPLES:
        wrapper = TEX_TMP_DIR / f"{spec.id}.tex"
        wrapper.write_text(_make_standalone_tex(spec.tex_file), encoding="utf-8")
        wrappers.append(wrapper)
    return wrappers


def run_pdflatex_all() -> None:
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise RuntimeError("pdflatex not found on PATH.")
    # 1. Compile unified benchmark PDF
    res = subprocess.run(
        [
            pdflatex,
            "-interaction=nonstopmode",
            f"-output-directory={PREVIEW_DIR}",
            "demo_source_mode.tex",
        ],
        cwd=EXAMPLES_DIR,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pdflatex failed on demo_source_mode.tex:\n{res.stdout}\n{res.stderr}")
    # Clean auxiliary files in preview/
    for ext in (".aux", ".log"):
        aux = PREVIEW_DIR / f"demo_source_mode{ext}"
        if aux.exists():
            aux.unlink()

    # 2. Compile tightly-cropped standalone PDF for each case
    for spec in EXAMPLES:
        wrapper = TEX_TMP_DIR / f"{spec.id}.tex"
        res = subprocess.run(
            [
                pdflatex,
                "-interaction=nonstopmode",
                f"-output-directory={TEX_TMP_DIR}",
                wrapper.name,
            ],
            cwd=TEX_TMP_DIR,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"pdflatex failed on {wrapper.name}:\n{res.stdout}\n{res.stderr}")


def rasterize_pdfs() -> Dict[str, List[str]]:
    pdftoppm = shutil.which("pdftoppm")
    rendered: Dict[str, List[str]] = {}
    if not pdftoppm:
        return rendered
    for spec in EXAMPLES:
        pdf_path = TEX_TMP_DIR / f"{spec.id}.pdf"
        if not pdf_path.exists():
            continue
        # Remove old renders for this case
        for old in RENDERS_DIR.glob(f"{spec.id}*.png"):
            old.unlink()
        prefix = RENDERS_DIR / spec.id
        subprocess.run(
            [pdftoppm, "-png", "-r", "180", str(pdf_path), str(prefix)],
            check=True,
            capture_output=True,
            text=True,
        )
        imgs = sorted(p.name for p in RENDERS_DIR.glob(f"{spec.id}-*.png"))
        rendered[spec.id] = [f"renders/{name}" for name in imgs]
    return rendered


def build_render_mode_pdf(default_rfigs: Optional[Dict[str, Any]] = None) -> Optional[Path]:
    """Precompile demo_render_mode.tex into TikZ cache and compile preview/demo_render_mode.pdf."""
    pdflatex = shutil.which("pdflatex")
    demo_tex = EXAMPLES_DIR / "demo_render_mode.tex"
    if not pdflatex or not demo_tex.exists():
        return None

    cache_dir = EXAMPLES_DIR / ".topodraw-cache"
    asset_dir = cache_dir / "assets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)
    for old_tex in cache_dir.glob("demo_render_mode-fig*.tex"):
        old_tex.unlink()
    for old_png in asset_dir.glob("demo_render_mode_fig*.png"):
        old_png.unlink()

    blocks = extract_topodraw_blocks(demo_tex.read_text(encoding="utf-8"), base_dir=EXAMPLES_DIR)
    for i, (src_text, blk_dir) in enumerate(blocks, start=1):
        rfig = None
        if default_rfigs is not None and i <= len(EXAMPLES):
            spec = EXAMPLES[i - 1]
            spec_src = (EXAMPLES_DIR / spec.tex_file).read_text(encoding="utf-8")
            if src_text.strip() == spec_src.strip():
                rfig = default_rfigs.get(spec.id)
        if rfig is None:
            _, _, ir = compile_source(src_text)
            rfig = render_ir_figure(ir, base_dir=blk_dir, style_override=DEFAULT_STYLE_PRESET)
        tikz = export_tikz(rfig, asset_dir=asset_dir, asset_prefix=f"demo_render_mode_fig{i}")
        (cache_dir / f"demo_render_mode-fig{i}.tex").write_text(tikz, encoding="utf-8")

    res = subprocess.run(
        [
            pdflatex,
            "-interaction=nonstopmode",
            f"-output-directory={PREVIEW_DIR}",
            demo_tex.name,
        ],
        cwd=EXAMPLES_DIR,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pdflatex failed on demo_render_mode.tex:\n{res.stdout[-2500:]}\n{res.stderr}")
    for ext in (".aux", ".log"):
        aux = PREVIEW_DIR / f"demo_render_mode{ext}"
        if aux.exists():
            aux.unlink()
    return PREVIEW_DIR / "demo_render_mode.pdf"


def compile_payload(rendered_images: Dict[str, List[str]]) -> Dict[str, Any]:
    cases_data: List[Dict[str, Any]] = []
    default_rfigs: Dict[str, Any] = {}
    for spec in EXAMPLES:
        tex_path = EXAMPLES_DIR / spec.tex_file
        src = tex_path.read_text(encoding="utf-8")
        _, check_res, ir = compile_source(src)

        symbols: List[Dict[str, Any]] = []
        for sym, rec in check_res.symbols.items():
            meta_clean: Dict[str, Any] = {}
            for k, v in rec.metadata.items():
                if k == "polygon":
                    meta_clean["polygon"] = {
                        "num_vertices": v.num_vertices,
                        "num_edges": v.num_edges,
                        "boundary_count": v.boundary_count,
                        "orientable": v.orientable,
                        "euler_char": v.euler_char,
                    }
                elif k == "braid" and v is not None:
                    meta_clean["braid"] = {
                        "strands": v.strands,
                        "crossings": list(v.crossings),
                        "permutation": list(v.permutation),
                        "closure_components": v.closure_components,
                        "writhe": v.writhe,
                    }
                elif k == "graph" and v is not None:
                    meta_clean["graph"] = {
                        "num_vertices": v.num_vertices,
                        "num_edges": len(v.edges),
                        "betti_1": v.betti_1,
                        "components": v.components,
                    }
                elif k == "handle_graph" and v is not None:
                    meta_clean["handle_graph"] = {
                        "num_vertices": v.num_vertices,
                        "num_edges": len(v.edges),
                        "betti_1": v.betti_1,
                    }
                elif k == "cell_complex" and v is not None:
                    meta_clean["cell_complex"] = {
                        "dim": v.dim,
                        "f_vector": list(v.f_vector),
                        "euler_char": v.euler_char,
                        "orientable": v.orientable,
                        "closed": v.closed,
                    }
                else:
                    meta_clean[k] = v
            symbols.append(
                {
                    "symbol": sym.display(),
                    "kind": rec.kind,
                    "dim": rec.dim,
                    "orientable": rec.orientable,
                    "closed": rec.closed,
                    "euler_char": rec.euler_char,
                    "boundary_count": rec.boundary_count,
                    "genus_or_crosscaps": rec.genus_or_crosscaps,
                    "ambient": rec.ambient,
                    "sidedness": rec.sidedness,
                    "metadata": meta_clean,
                }
            )

        style_info: Optional[Dict[str, Any]] = None
        if spec.style_file:
            spath = EXAMPLES_DIR / spec.style_file
            stext = spath.read_text(encoding="utf-8")
            sheet = parse_style(stext)
            style_info = {
                "path": f"examples/{spec.style_file}",
                "source": stext,
                "presets": [
                    {
                        "name": p.name,
                        "extends": p.extends,
                        "rule_count": len(p.rules),
                    }
                    for p in sheet.presets
                ],
            }

        # Stage 2 + Stage 3 real geometric vector rendering across ALL built-in presets
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        stem = tex_path.stem
        style_svgs: Dict[str, str] = {}
        for preset in BUILTIN_STYLE_PRESETS:
            svg_p = FIGURES_DIR / f"{stem}_{preset}.svg"
            rfig_p = render_ir_figure(ir, base_dir=tex_path.parent, style_override=preset)
            svg_text = export_svg(rfig_p)
            svg_p.write_text(svg_text, encoding="utf-8")
            style_svgs[preset] = f"figures/{svg_p.name}"
            if preset == DEFAULT_STYLE_PRESET:
                default_rfigs[spec.id] = rfig_p
                (FIGURES_DIR / f"{stem}.svg").write_text(svg_text, encoding="utf-8")

        png_candidate = FIGURES_DIR / f"{stem}.png"

        cases_data.append(
            {
                "id": spec.id,
                "badge": spec.badge,
                "title": spec.title,
                "subtitle": spec.subtitle,
                "tex_path": f"examples/{spec.tex_file}",
                "source": src,
                "highlights": spec.highlights,
                "style": style_info,
                "images": rendered_images.get(spec.id, []),
                "figure_svg": style_svgs[DEFAULT_STYLE_PRESET],
                "figure_png": f"figures/{png_candidate.name}" if png_candidate.exists() else None,
                "style_svgs": style_svgs,
                "symbols": symbols,
                "ir": ir.to_dict(),
            }
        )

    errors_data: List[Dict[str, Any]] = []
    for demo in ERROR_DEMOS:
        try:
            compile_source(demo["code"])
            diag = {"code": "UNEXPECTED_OK", "name": "NoError", "message": "Expected error did not trigger.", "hint": "", "line": None, "col": None}
        except TopoDrawError as err:
            diag = {
                "code": err.code,
                "name": err.name,
                "message": err.message,
                "hint": err.hint or "",
                "line": err.span.line if err.span else None,
                "col": err.span.column if err.span else None,
                "formatted": str(err),
            }
        errors_data.append(
            {
                "title": demo["title"],
                "note": demo["note"],
                "code": demo["code"],
                "diagnostic": diag,
            }
        )

    builtin_styles: List[Dict[str, Any]] = []
    for preset in BUILTIN_STYLE_PRESETS:
        spath = _BUILTIN_STYLES_DIR / f"{preset}.style"
        stext = spath.read_text(encoding="utf-8") if spath.exists() else ""
        sheet = parse_style(stext) if stext else None
        meta = STYLE_PRESET_META.get(preset, {})
        builtin_styles.append(
            {
                "id": preset,
                "label": meta.get("label", preset),
                "short": meta.get("short", preset),
                "desc": meta.get("desc", ""),
                "is_default": preset == DEFAULT_STYLE_PRESET,
                "path": f"topodraw/styles/{preset}.style",
                "source": stext,
                "presets": [
                    {"name": p.name, "extends": p.extends, "rule_count": len(p.rules)}
                    for p in (sheet.presets if sheet else [])
                ],
            }
        )

    render_pdf = build_render_mode_pdf(default_rfigs)
    if render_pdf is not None:
        print(f"[render] Compiled mode=render PDF -> {render_pdf}")

    demo_src = (EXAMPLES_DIR / "demo_source_mode.tex").read_text(encoding="utf-8")
    return {
        "cases": cases_data,
        "errors": errors_data,
        "global_default_preset": DEFAULT_STYLE_PRESET,
        "builtin_styles": builtin_styles,
        "demo_source_mode_tex": demo_src,
        "has_full_pdf": (PREVIEW_DIR / "demo_source_mode.pdf").exists(),
        "has_render_pdf": (PREVIEW_DIR / "demo_render_mode.pdf").exists(),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TopoDraw v2.0 — Generalizable LaTeX Topology Compiler & Constraint Workbench</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2064%2064'%3E%3Cdefs%3E%3ClinearGradient%20id='td-bg'%20x1='0%25'%20y1='0%25'%20x2='100%25'%20y2='100%25'%3E%3Cstop%20offset='0%25'%20stop-color='%233C83ED'/%3E%3Cstop%20offset='52%25'%20stop-color='%234A67E7'/%3E%3Cstop%20offset='100%25'%20stop-color='%234F45DA'/%3E%3C/linearGradient%3E%3Cpath%20id='td-arm'%20d='M44.09%2024.62C44.13%2019.88%2042.77%2015.52%2040.24%2012.47C37.71%209.41%2034.01%207.82%2030.31%208.47C26.64%209.13%2023.55%2011.86%2021.76%2015.63C19.96%2019.41%2019.45%2024.2%2020.33%2029.06C21.21%2033.93%2023.48%2038.76%2026.74%2042.65C28.08%2041.86%2029.41%2040.82%2030.63%2039.59C27.98%2036.45%2026.07%2032.52%2025.29%2028.63C24.5%2024.73%2024.85%2021.01%2026%2018.28C27.15%2015.52%2028.98%2013.95%2030.7%2013.46C32.39%2012.98%2034.22%2013.4%2035.86%2015.01C37.5%2016.62%2038.82%2019.44%2039.09%2023C40.82%2023.4%2042.5%2023.94%2044.09%2024.62Z'/%3E%3C/defs%3E%3Crect%20width='64'%20height='64'%20rx='18'%20fill='url(%23td-bg)'/%3E%3Cg%20fill='%23FFFFFF'%3E%3Cuse%20href='%23td-arm'/%3E%3Cuse%20href='%23td-arm'%20transform='rotate(120%2032%2033.7)'/%3E%3Cuse%20href='%23td-arm'%20transform='rotate(240%2032%2033.7)'/%3E%3C/g%3E%3C/svg%3E" />
  <script>
    (function () {
      try {
        var t = localStorage.getItem("topodraw-theme");
        if (!t) t = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", t);
      } catch (e) { document.documentElement.setAttribute("data-theme", "light"); }
    })();
  </script>
  <style>
    :root {
      --bg: #f4f6fa;
      --surface: #ffffff;
      --surface-alt: #f3f5f9;
      --surface-hover: #eef2f8;
      --border: #e3e8ef;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-2: #334155;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-soft: #eef4ff;
      --accent-text: #1e40af;
      --code-bg: #0d1424;
      --code-fg: #e2e8f0;
      --code-ln: #4b5a73;
      --code-hover: rgba(148, 163, 184, 0.08);
      --stage-bg: #eceff5;
      --stage-dot: rgba(100, 116, 139, 0.18);
      --paper: #ffffff;
      --ok-bg: #ecfdf5;
      --ok-fg: #047857;
      --ok-border: #a7f3d0;
      --err-bg: #fef2f2;
      --err-fg: #b91c1c;
      --err-border: #fecaca;
      --warn-bg: #fffbeb;
      --warn-fg: #b45309;
      --warn-border: #fde68a;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 6px 20px rgba(15, 23, 42, 0.05);
      --shadow-lg: 0 20px 50px rgba(15, 23, 42, 0.22);
      --radius: 12px;
      --header-h: 56px;
      --sidebar-w: 288px;
      --mono: "Cascadia Code", "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
      color-scheme: light;
    }
    [data-theme="dark"] {
      --bg: #0a0f1c;
      --surface: #111827;
      --surface-alt: #172033;
      --surface-hover: #1c2740;
      --border: #243149;
      --border-strong: #334563;
      --text: #e6edf7;
      --text-2: #c3cede;
      --muted: #8b9ab3;
      --accent: #60a5fa;
      --accent-hover: #93c5fd;
      --accent-soft: rgba(59, 130, 246, 0.15);
      --accent-text: #93c5fd;
      --code-bg: #080d18;
      --code-fg: #e2e8f0;
      --code-ln: #3e4c66;
      --stage-bg: #151d2e;
      --stage-dot: rgba(148, 163, 184, 0.12);
      --ok-bg: rgba(16, 185, 129, 0.13);
      --ok-fg: #6ee7b7;
      --ok-border: rgba(16, 185, 129, 0.32);
      --err-bg: rgba(239, 68, 68, 0.13);
      --err-fg: #fca5a5;
      --err-border: rgba(239, 68, 68, 0.32);
      --warn-bg: rgba(245, 158, 11, 0.13);
      --warn-fg: #fcd34d;
      --warn-border: rgba(245, 158, 11, 0.32);
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.3);
      --shadow: 0 1px 3px rgba(0, 0, 0, 0.3), 0 8px 24px rgba(0, 0, 0, 0.25);
      --shadow-lg: 0 24px 60px rgba(0, 0, 0, 0.55);
      color-scheme: dark;
    }
    * { box-sizing: border-box; }
    html { scroll-padding-top: calc(var(--header-h) + 12px); }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }
    code { font-family: var(--mono); font-size: 0.92em; }
    a { color: var(--accent); }
    button { font-family: inherit; }
    :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 10px; border: 2px solid transparent; background-clip: content-box; }
    ::-webkit-scrollbar-track { background: transparent; }
    .hidden { display: none !important; }
    .icon { width: 16px; height: 16px; flex: 0 0 auto; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }

    /* ---------- Top bar ---------- */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      height: var(--header-h);
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 0 16px;
      background: color-mix(in srgb, var(--surface) 86%, transparent);
      backdrop-filter: saturate(180%) blur(10px);
      -webkit-backdrop-filter: saturate(180%) blur(10px);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      text-decoration: none;
      color: inherit;
      min-width: 0;
    }
    .brand-logo {
      width: 32px;
      height: 32px;
      border-radius: 9px;
      display: grid;
      place-items: center;
      box-shadow: 0 2px 10px rgba(74, 103, 231, 0.34);
      flex: 0 0 auto;
    }
    .brand-logo svg {
      display: block;
      width: 100%;
      height: 100%;
    }
    .brand-text { display: flex; flex-direction: column; min-width: 0; line-height: 1.2; }
    .brand-text strong { font-size: 15px; letter-spacing: -0.2px; }
    .brand-text span { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .ver {
      font-size: 11px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-text);
      flex: 0 0 auto;
    }
    .topbar-spacer { flex: 1; }
    .topbar-actions { display: flex; align-items: center; gap: 6px; }

    /* ---------- Buttons ---------- */
    .btn {
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-2);
      height: 32px;
      padding: 0 12px;
      border-radius: 8px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
      transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    }
    .btn:hover { border-color: var(--border-strong); background: var(--surface-hover); color: var(--text); }
    .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    [data-theme="dark"] .btn-primary { color: #0b1220; }
    .btn-primary:hover { background: var(--accent-hover); border-color: var(--accent-hover); color: #fff; }
    [data-theme="dark"] .btn-primary:hover { color: #0b1220; }
    .btn-sm { height: 28px; padding: 0 10px; font-size: 12px; }
    .icon-btn {
      width: 32px;
      height: 32px;
      border-radius: 8px;
      border: 1px solid transparent;
      background: transparent;
      color: var(--muted);
      display: inline-grid;
      place-items: center;
      cursor: pointer;
      text-decoration: none;
      transition: background 0.15s ease, color 0.15s ease;
      flex: 0 0 auto;
    }
    .icon-btn:hover { background: var(--surface-hover); color: var(--text); }
    .icon-btn:disabled { opacity: 0.35; cursor: default; background: transparent; }
    .icon-btn.sm { width: 28px; height: 28px; }
    .only-mobile { display: none; }

    /* ---------- Layout ---------- */
    .layout {
      display: grid;
      grid-template-columns: var(--sidebar-w) minmax(0, 1fr);
      min-height: calc(100vh - var(--header-h));
    }
    .sidebar {
      position: sticky;
      top: var(--header-h);
      height: calc(100vh - var(--header-h));
      display: flex;
      flex-direction: column;
      border-right: 1px solid var(--border);
      background: var(--surface);
      z-index: 30;
    }
    .sidebar-search {
      position: relative;
      padding: 14px 14px 8px;
    }
    .sidebar-search .icon { position: absolute; left: 25px; top: 50%; margin-top: 3px; transform: translateY(-50%); color: var(--muted); }
    .sidebar-search input {
      width: 100%;
      height: 34px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      padding: 0 34px 0 32px;
      font-size: 13px;
      font-family: inherit;
      outline: none;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .sidebar-search input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); background: var(--surface); }
    .kbd {
      font-family: var(--mono);
      font-size: 10.5px;
      line-height: 1;
      padding: 3px 6px;
      border-radius: 5px;
      border: 1px solid var(--border);
      border-bottom-width: 2px;
      background: var(--surface);
      color: var(--muted);
    }
    .sidebar-search .kbd { position: absolute; right: 22px; top: 50%; margin-top: 3px; transform: translateY(-50%); }
    .sidebar-scroll { flex: 1; overflow-y: auto; padding: 4px 8px 12px; }
    .side-label {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 8px 6px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--muted);
    }
    .case-item {
      width: 100%;
      display: grid;
      grid-template-columns: 28px minmax(0, 1fr);
      gap: 10px;
      align-items: start;
      text-align: left;
      padding: 8px 8px;
      margin-bottom: 2px;
      border: 1px solid transparent;
      border-radius: 9px;
      background: transparent;
      color: var(--text-2);
      cursor: pointer;
      transition: background 0.12s ease, border-color 0.12s ease;
    }
    .case-item:hover { background: var(--surface-hover); }
    .case-item .num {
      width: 28px;
      height: 28px;
      border-radius: 8px;
      display: grid;
      place-items: center;
      font-size: 12px;
      font-weight: 700;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .case-item .ci-title { display: block; font-size: 13px; font-weight: 600; color: var(--text); line-height: 1.35; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .case-item .ci-sub { display: block; font-size: 11.5px; color: var(--muted); line-height: 1.35; margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .case-item.active { background: var(--accent-soft); border-color: color-mix(in srgb, var(--accent) 30%, transparent); }
    .case-item.active .num { background: var(--accent); border-color: var(--accent); color: #fff; }
    [data-theme="dark"] .case-item.active .num { color: #0b1220; }
    .case-item.active .ci-title { color: var(--accent-text); }
    .case-item.err .num { color: var(--err-fg); background: var(--err-bg); border-color: var(--err-border); }
    .case-item.err.active { background: var(--err-bg); border-color: var(--err-border); }
    .case-item.err.active .num { background: var(--err-fg); border-color: var(--err-fg); color: #fff; }
    .case-item.err.active .ci-title { color: var(--err-fg); }
    .side-empty { padding: 16px 10px; font-size: 12.5px; color: var(--muted); text-align: center; }
    .sidebar-footer {
      border-top: 1px solid var(--border);
      padding: 10px 14px 12px;
      font-size: 11.5px;
      color: var(--muted);
    }
    .sidebar-footer .cmd {
      margin-top: 6px;
      display: flex;
      align-items: center;
      gap: 6px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 4px 4px 4px 8px;
    }
    .sidebar-footer .cmd code { flex: 1; font-size: 11px; color: var(--text-2); overflow-x: auto; white-space: nowrap; scrollbar-width: none; }
    .scrim { display: none; }

    main {
      min-width: 0;
      padding: 20px 24px 40px;
    }
    .main-inner { max-width: 1680px; margin: 0 auto; }

    /* ---------- Case banner ---------- */
    .case-banner {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 20px;
      margin-bottom: 16px;
      box-shadow: var(--shadow);
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
    }
    .banner-main { min-width: 0; }
    .eyebrow { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 6px; }
    .case-banner h2 { margin: 0 0 4px; font-size: 20px; letter-spacing: -0.3px; line-height: 1.3; }
    .subtitle { margin: 0; font-size: 13.5px; color: var(--muted); }
    .banner-side { display: flex; flex-direction: column; align-items: flex-end; gap: 10px; flex: 0 0 auto; }
    .pager {
      display: inline-flex;
      align-items: center;
      gap: 2px;
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 2px;
      background: var(--surface-alt);
    }
    .pager span { font-size: 12px; font-weight: 600; color: var(--muted); padding: 0 6px; font-variant-numeric: tabular-nums; min-width: 52px; text-align: center; }
    .path-tag { font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
    .highlights { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
    .chip {
      font-size: 11.5px;
      padding: 2px 8px;
      border-radius: 6px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--text-2);
      font-family: var(--mono);
    }
    .pill {
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--muted);
      font-weight: 600;
      white-space: nowrap;
    }
    .pill-accent { background: var(--accent-soft); border-color: transparent; color: var(--accent-text); font-weight: 700; }
    .badge-ok, .badge-warn, .badge-err {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
    }
    .badge-ok { background: var(--ok-bg); color: var(--ok-fg); border: 1px solid var(--ok-border); }
    .badge-warn { background: var(--warn-bg); color: var(--warn-fg); border: 1px solid var(--warn-border); }
    .badge-err { background: var(--err-bg); color: var(--err-fg); border: 1px solid var(--err-border); }

    /* ---------- Split panes ---------- */
    .split-grid {
      display: grid;
      grid-template-columns: minmax(340px, 0.82fr) minmax(0, 1.18fr);
      gap: 16px;
      align-items: start;
    }
    .split-grid.source-collapsed { grid-template-columns: minmax(0, 1fr); }
    .split-grid.source-collapsed #sourcePane { display: none; }
    .pane {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
      min-width: 0;
    }
    #sourcePane {
      position: sticky;
      top: calc(var(--header-h) + 16px);
      max-height: calc(100vh - var(--header-h) - 32px);
      display: flex;
      flex-direction: column;
    }
    .pane-header {
      min-height: 46px;
      padding: 7px 10px 7px 12px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .pane-header .tabs { overflow-x: auto; scrollbar-width: none; }
    .pane-header .tabs::-webkit-scrollbar { display: none; }
    .tabs { display: flex; gap: 2px; }
    .tab {
      position: relative;
      border: none;
      background: transparent;
      color: var(--muted);
      height: 32px;
      padding: 0 11px;
      border-radius: 7px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background 0.12s ease, color 0.12s ease;
    }
    .tab:hover { color: var(--text); background: var(--surface-hover); }
    .tab.active { color: var(--accent-text); background: var(--accent-soft); }
    .tab .tab-sub { font-weight: 500; font-size: 11px; color: var(--muted); font-family: var(--mono); max-width: 180px; overflow: hidden; text-overflow: ellipsis; }
    .tab .count { font-size: 10.5px; font-weight: 700; padding: 0 6px; border-radius: 999px; background: var(--surface-alt); color: var(--muted); line-height: 17px; }
    .tab.active .count { background: var(--accent); color: #fff; }
    [data-theme="dark"] .tab.active .count { color: #0b1220; }
    .pane-actions { display: flex; align-items: center; gap: 4px; flex: 0 0 auto; }
    .source-scroll { flex: 1; overflow: auto; background: var(--code-bg); min-height: 0; }
    .source-meta {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      padding: 6px 14px;
      font-size: 11.5px;
      color: var(--muted);
      background: var(--surface-alt);
      border-top: 1px solid var(--border);
      font-family: var(--mono);
    }
    .source-meta span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

    /* ---------- Code ---------- */
    .code-wrap {
      background: var(--code-bg);
      color: var(--code-fg);
      overflow-x: auto;
      padding: 12px 0;
      font-family: var(--mono);
      font-size: 12.5px;
      line-height: 1.65;
      tab-size: 2;
    }
    .source-scroll .code-wrap { overflow: visible; min-width: max-content; min-height: 100%; }
    .code-line { display: flex; padding: 0 14px 0 0; }
    .code-line:hover { background: var(--code-hover); }
    .ln {
      user-select: none;
      width: 46px;
      flex: 0 0 46px;
      text-align: right;
      padding-right: 14px;
      color: var(--code-ln);
      font-variant-numeric: tabular-nums;
    }
    .lc { white-space: pre; }
    .tok-comment { color: #64748b; font-style: italic; }
    .tok-env { color: #38bdf8; font-weight: 600; }
    .tok-op { color: #c084fc; font-weight: 600; }
    .tok-view { color: #fbbf24; font-weight: 600; }
    .tok-type { color: #34d399; }
    .tok-sym { color: #f472b6; }
    .tok-opt { color: #93c5fd; }
    .json-key { color: #93c5fd; }
    .json-str { color: #86efac; }
    .json-num { color: #fbbf24; }
    .json-lit { color: #f472b6; font-weight: 600; }

    /* ---------- Output pane ---------- */
    .pane-body { padding: 14px; }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px 12px;
      margin-bottom: 12px;
    }
    .toolbar-group { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
    .toolbar-note { font-size: 12px; color: var(--muted); }
    .divider { width: 1px; height: 20px; background: var(--border); margin: 0 4px; }
    .segmented {
      display: inline-flex;
      gap: 2px;
      padding: 3px;
      border-radius: 9px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      flex-wrap: wrap;
    }
    .seg {
      border: none;
      background: transparent;
      color: var(--muted);
      height: 28px;
      padding: 0 11px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      white-space: nowrap;
      transition: background 0.12s ease, color 0.12s ease, box-shadow 0.12s ease;
    }
    .seg:hover { color: var(--text); }
    .seg.active { background: var(--surface); color: var(--accent-text); box-shadow: var(--shadow-sm), 0 0 0 1px var(--border); }
    .seg .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
    .zoom-readout {
      min-width: 54px;
      height: 28px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-2);
      border-radius: 7px;
      font-size: 12px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      cursor: pointer;
    }
    .zoom-readout:hover { border-color: var(--border-strong); }

    .viewer-shell { display: flex; flex-direction: column; }
    .viewer {
      position: relative;
      overflow: auto;
      border: 1px solid var(--border);
      border-radius: 10px;
      background-color: var(--stage-bg);
      background-image: radial-gradient(var(--stage-dot) 1px, transparent 1px);
      background-size: 16px 16px;
      padding: 18px;
      min-height: 320px;
      max-height: calc(100vh - var(--header-h) - 190px);
      overscroll-behavior: contain;
    }
    .viewer.is-zoomed { cursor: grab; }
    .viewer.is-panning { cursor: grabbing; user-select: none; }
    .viewer-content { margin: 0 auto; }
    .viewer-content img {
      display: block;
      width: 100%;
      height: auto;
      background: var(--paper);
      border-radius: 6px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08), 0 8px 28px rgba(15, 23, 42, 0.12);
      -webkit-user-drag: none;
      user-select: none;
      opacity: 1;
      transition: opacity 0.2s ease;
    }
    .viewer-content img + img { margin-top: 14px; }
    .viewer-content img.loading { opacity: 0; }
    .viewer-content.is-loading { min-height: 280px; border-radius: 6px; background: linear-gradient(90deg, var(--surface) 25%, var(--surface-alt) 50%, var(--surface) 75%); background-size: 200% 100%; animation: shimmer 1.2s infinite linear; }
    @keyframes shimmer { from { background-position: 200% 0; } to { background-position: -200% 0; } }
    .compare-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
    .compare-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--surface);
      overflow: hidden;
      cursor: pointer;
      text-align: left;
      padding: 0;
      color: inherit;
      transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
    }
    .compare-card:hover { border-color: var(--accent); box-shadow: var(--shadow); transform: translateY(-1px); }
    .compare-card .cc-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; padding: 8px 10px; font-size: 12.5px; font-weight: 700; border-bottom: 1px solid var(--border); }
    .compare-card .cc-body { padding: 10px; background: var(--stage-bg); }
    .compare-card img { box-shadow: none; }
    .dual-stack {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .dual-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      box-shadow: var(--shadow-sm);
    }
    .dual-card-head {
      padding: 8px 12px;
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 12px;
      font-weight: 700;
      color: var(--text-2);
    }
    .dual-card-head-left {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }
    .dual-card-body {
      padding: 14px;
      background: var(--paper);
    }
    .viewer-content .dual-card-body img {
      box-shadow: none;
      border-radius: 4px;
    }
    .dual-card-body .compare-grid {
      background: var(--stage-bg);
      padding: 10px;
      border-radius: 8px;
    }
    .dual-card-body .empty {
      margin: 0;
      background: var(--surface);
    }
    .dual-solo-btn {
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      height: 24px;
      padding: 0 8px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
    }
    .dual-solo-btn:hover {
      background: var(--surface-hover);
      border-color: var(--border-strong);
      color: var(--text);
    }
    .caption { margin: 10px 2px 0; font-size: 12px; color: var(--muted); }
    .viewer-shell:fullscreen { background: var(--bg); padding: 16px; }
    .viewer-shell:fullscreen .viewer { flex: 1; max-height: none; }
    .viewer-shell:-webkit-full-screen { background: var(--bg); padding: 16px; }
    .viewer-shell:-webkit-full-screen .viewer { flex: 1; max-height: none; }

    /* ---------- Tables & cards ---------- */
    .table-wrap { overflow: auto; border: 1px solid var(--border); border-radius: 10px; max-height: calc(100vh - var(--header-h) - 170px); }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }
    tbody tr:last-child td { border-bottom: none; }
    tbody tr:hover td { background: var(--surface-alt); }
    th {
      position: sticky;
      top: 0;
      z-index: 1;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      background: var(--surface-alt);
      white-space: nowrap;
    }
    td.mono { font-family: var(--mono); font-size: 12px; }
    .ir-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 12px;
      background: var(--surface);
    }
    .ir-card:last-child { margin-bottom: 0; }
    .ir-card h4 {
      margin: 0 0 6px;
      font-size: 13.5px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .ir-card p.desc { margin: 0 0 10px; font-size: 12px; color: var(--muted); }
    .ir-card table { border: 1px solid var(--border); border-radius: 8px; }
    .svg-box {
      width: 100%;
      overflow-x: auto;
      background-color: var(--stage-bg);
      background-image: radial-gradient(var(--stage-dot) 1px, transparent 1px);
      background-size: 16px 16px;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      display: flex;
      justify-content: center;
      color: var(--text);
    }
    .json-pre {
      background: var(--code-bg);
      color: var(--code-fg);
      padding: 14px 16px;
      border-radius: 10px;
      overflow: auto;
      max-height: calc(100vh - var(--header-h) - 210px);
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.55;
      margin: 0;
    }
    .empty {
      padding: 36px 16px;
      text-align: center;
      color: var(--muted);
      font-size: 13px;
      border: 1px dashed var(--border-strong);
      border-radius: 10px;
    }

    /* ---------- Error lab ---------- */
    .error-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(440px, 1fr));
      gap: 14px;
    }
    .err-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      box-shadow: var(--shadow);
      display: flex;
      flex-direction: column;
    }
    .err-card-head {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .err-card-head strong { font-size: 13px; }
    .err-note { margin: 0; padding: 8px 14px; font-size: 12px; color: var(--muted); background: var(--surface-alt); border-bottom: 1px solid var(--border); }
    .err-diag {
      margin: 12px 14px 14px;
      padding: 10px 12px;
      border-radius: 8px;
      background: var(--err-bg);
      border: 1px solid var(--err-border);
      border-left-width: 3px;
      color: var(--err-fg);
      font-family: var(--mono);
      font-size: 12px;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .err-filter { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }

    /* ---------- Overlays ---------- */
    .modal {
      position: fixed;
      inset: 0;
      z-index: 80;
      display: grid;
      place-items: center;
      background: rgba(2, 6, 23, 0.45);
      backdrop-filter: blur(3px);
      padding: 16px;
    }
    .modal-card {
      width: min(460px, 100%);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: var(--shadow-lg);
      overflow: hidden;
    }
    .modal-head { display: flex; justify-content: space-between; align-items: center; padding: 12px 14px 12px 18px; border-bottom: 1px solid var(--border); font-weight: 700; font-size: 14px; }
    .shortcut-list { list-style: none; margin: 0; padding: 8px 18px 16px; }
    .shortcut-list li { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 7px 0; font-size: 13px; color: var(--text-2); border-bottom: 1px dashed var(--border); }
    .shortcut-list li:last-child { border-bottom: none; }
    .shortcut-list .keys { display: flex; gap: 4px; }
    .toast {
      position: fixed;
      left: 50%;
      bottom: 24px;
      transform: translate(-50%, 16px);
      z-index: 90;
      background: var(--text);
      color: var(--bg);
      padding: 8px 14px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      box-shadow: var(--shadow-lg);
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.18s ease, transform 0.18s ease;
    }
    .toast.show { opacity: 1; transform: translate(-50%, 0); }

    /* ---------- Responsive ---------- */
    @media (max-width: 1180px) {
      .split-grid { grid-template-columns: minmax(0, 1fr); }
      #sourcePane { position: static; max-height: 460px; }
      .brand-text span { display: none; }
    }
    @media (max-width: 960px) {
      .only-mobile { display: inline-grid; }
      .layout { grid-template-columns: minmax(0, 1fr); }
      .sidebar {
        position: fixed;
        top: var(--header-h);
        left: 0;
        bottom: 0;
        height: auto;
        width: min(var(--sidebar-w), 86vw);
        transform: translateX(-100%);
        transition: transform 0.2s ease;
        box-shadow: var(--shadow-lg);
      }
      body.sidebar-open .sidebar { transform: none; }
      body.sidebar-open .scrim { display: block; position: fixed; inset: var(--header-h) 0 0 0; background: rgba(2, 6, 23, 0.4); z-index: 25; }
      main { padding: 14px 12px 32px; }
      .btn .lbl-long { display: none; }
    }
    @media (max-width: 640px) {
      .case-banner { flex-direction: column; }
      .banner-side { flex-direction: row; align-items: center; justify-content: space-between; width: 100%; }
      .error-grid { grid-template-columns: 1fr; }
      .topbar-actions .btn { padding: 0 8px; }
      .topbar-actions .btn .lbl { display: none; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { transition: none !important; animation: none !important; }
    }
  </style>
</head>
<body>
  <svg width="0" height="0" style="position:absolute" aria-hidden="true">
    <defs>
      <symbol id="i-menu" viewBox="0 0 24 24"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></symbol>
      <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></symbol>
      <symbol id="i-moon" viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></symbol>
      <symbol id="i-keyboard" viewBox="0 0 24 24"><rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7 14h10"/></symbol>
      <symbol id="i-file" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></symbol>
      <symbol id="i-image" viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></symbol>
      <symbol id="i-code" viewBox="0 0 24 24"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></symbol>
      <symbol id="i-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></symbol>
      <symbol id="i-left" viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></symbol>
      <symbol id="i-right" viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></symbol>
      <symbol id="i-zoom-in" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></symbol>
      <symbol id="i-zoom-out" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/></symbol>
      <symbol id="i-max" viewBox="0 0 24 24"><path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3"/></symbol>
      <symbol id="i-ext" viewBox="0 0 24 24"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></symbol>
      <symbol id="i-download" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></symbol>
      <symbol id="i-copy" viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></symbol>
      <symbol id="i-panel" viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/></symbol>
      <symbol id="i-x" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></symbol>
      <symbol id="i-check" viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></symbol>
      <symbol id="i-alert" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></symbol>
    </defs>
  </svg>

  <header class="topbar">
    <button id="menuBtn" class="icon-btn only-mobile" type="button" aria-label="打开案例列表"><svg class="icon"><use href="#i-menu"/></svg></button>
    <a class="brand" href="#" id="brandLink">
      <div class="brand-logo" aria-hidden="true">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
          <defs>
            <linearGradient id="td-logo-bg" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#3C83ED"/>
              <stop offset="52%" stop-color="#4A67E7"/>
              <stop offset="100%" stop-color="#4F45DA"/>
            </linearGradient>
            <path id="td-logo-arm" d="M44.09 24.62C44.13 19.88 42.77 15.52 40.24 12.47C37.71 9.41 34.01 7.82 30.31 8.47C26.64 9.13 23.55 11.86 21.76 15.63C19.96 19.41 19.45 24.2 20.33 29.06C21.21 33.93 23.48 38.76 26.74 42.65C28.08 41.86 29.41 40.82 30.63 39.59C27.98 36.45 26.07 32.52 25.29 28.63C24.5 24.73 24.85 21.01 26 18.28C27.15 15.52 28.98 13.95 30.7 13.46C32.39 12.98 34.22 13.4 35.86 15.01C37.5 16.62 38.82 19.44 39.09 23C40.82 23.4 42.5 23.94 44.09 24.62Z"/>
          </defs>
          <rect width="64" height="64" rx="18" fill="url(#td-logo-bg)"/>
          <g fill="#FFFFFF">
            <use href="#td-logo-arm"/>
            <use href="#td-logo-arm" transform="rotate(120 32 33.7)"/>
            <use href="#td-logo-arm" transform="rotate(240 32 33.7)"/>
          </g>
        </svg>
      </div>
      <div class="brand-text">
        <strong>TopoDraw</strong>
      </div>
      <span class="ver">v2.0</span>
    </a>
    <div class="topbar-spacer"></div>
    <div class="topbar-actions">
      <a id="renderPdfLink" class="btn btn-primary" href="demo_render_mode.pdf" target="_blank" rel="noopener" title="打开图片版 PDF（mode=render，渲染矢量拓扑图）">
        <svg class="icon"><use href="#i-image"/></svg><span class="lbl">图片 PDF</span>
      </a>
      <a id="fullPdfLink" class="btn" href="demo_source_mode.pdf" target="_blank" rel="noopener" title="打开代码版 PDF（mode=source，LaTeX 公式代码排版）">
        <svg class="icon"><use href="#i-code"/></svg><span class="lbl">代码 PDF</span>
      </a>
      <button id="helpBtn" class="icon-btn" type="button" title="键盘快捷键 (?)" aria-label="键盘快捷键"><svg class="icon"><use href="#i-keyboard"/></svg></button>
      <button id="themeBtn" class="icon-btn" type="button" title="切换深色 / 浅色 (T)" aria-label="切换主题"><svg class="icon"><use id="themeIcon" href="#i-moon"/></svg></button>
    </div>
  </header>

  <div class="layout">
    <aside id="sidebar" class="sidebar" aria-label="案例导航">
      <div class="sidebar-search">
        <svg class="icon"><use href="#i-search"/></svg>
        <input id="caseSearch" type="search" placeholder="搜索案例、构造或关键词…" autocomplete="off" />
        <span class="kbd">/</span>
      </div>
      <div class="sidebar-scroll">
        <div class="side-label"><span>示例案例</span><span id="caseCount"></span></div>
        <nav id="caseNav"></nav>
        <div id="caseEmpty" class="side-empty hidden">没有匹配的案例</div>
        <div class="side-label"><span>编译器诊断</span></div>
        <nav id="errorNav"></nav>
      </div>
      <div class="sidebar-footer">
        实时编辑出图（Live Studio）
        <div class="cmd">
          <code id="serveCmd">.\.venv\Scripts\python.exe -m topodraw.cli serve --open</code>
          <button id="copyCmdBtn" class="icon-btn sm" type="button" title="复制命令" aria-label="复制命令"><svg class="icon"><use href="#i-copy"/></svg></button>
        </div>
      </div>
    </aside>
    <div id="scrim" class="scrim"></div>

    <main id="main">
      <div class="main-inner">
        <div id="caseView">
          <section class="case-banner">
            <div class="banner-main">
              <div class="eyebrow">
                <span id="caseBadge" class="pill pill-accent"></span>
                <span id="caseStatus" class="badge-ok"></span>
                <span id="casePath" class="path-tag"></span>
              </div>
              <h2 id="caseTitle"></h2>
              <p id="caseSubtitle" class="subtitle"></p>
              <div id="caseHighlights" class="highlights"></div>
            </div>
            <div class="banner-side">
              <div class="pager">
                <button id="prevCaseBtn" class="icon-btn sm" type="button" title="上一个案例 (←)" aria-label="上一个案例"><svg class="icon"><use href="#i-left"/></svg></button>
                <span id="casePos"></span>
                <button id="nextCaseBtn" class="icon-btn sm" type="button" title="下一个案例 (→)" aria-label="下一个案例"><svg class="icon"><use href="#i-right"/></svg></button>
              </div>
              <button id="toggleSourceBtn" class="btn btn-sm" type="button" title="显示 / 隐藏源码面板 (S)">
                <svg class="icon"><use href="#i-panel"/></svg><span id="toggleSourceLabel">隐藏源码</span>
              </button>
            </div>
          </section>

          <div id="splitGrid" class="split-grid">
            <!-- Left Pane: LaTeX Source + Stylesheet -->
            <section id="sourcePane" class="pane">
              <div class="pane-header">
                <div class="tabs" id="sourceTabs" role="tablist">
                  <button class="tab active" type="button" role="tab" data-src="tex">LaTeX 源码</button>
                  <button class="tab" type="button" role="tab" data-src="style" id="styleTabBtn">样式表 <span id="styleTabSub" class="tab-sub"></span></button>
                </div>
                <div class="pane-actions">
                  <button id="copySourceBtn" class="icon-btn" type="button" title="复制当前内容" aria-label="复制"><svg class="icon"><use href="#i-copy"/></svg></button>
                </div>
              </div>
              <div class="source-scroll">
                <div id="sourceCode" class="code-wrap"></div>
                <div id="styleCode" class="code-wrap hidden"></div>
              </div>
              <div class="source-meta">
                <span id="sourceMetaPath"></span>
                <span id="sourceMetaInfo"></span>
              </div>
            </section>

            <!-- Right Pane: Synchronized Output Views -->
            <section class="pane" id="outputPane">
              <div class="pane-header">
                <div class="tabs" id="viewTabs" role="tablist">
                  <button class="tab active" type="button" role="tab" data-tab="dual">双览对照</button>
                  <button class="tab" type="button" role="tab" data-tab="figure">渲染拓扑图</button>
                  <button class="tab" type="button" role="tab" data-tab="latex">公式排版</button>
                  <button class="tab" type="button" role="tab" data-tab="irviz">TIR 结构图</button>
                  <button class="tab" type="button" role="tab" data-tab="types">类型检查 <span id="typesCount" class="count"></span></button>
                  <button class="tab" type="button" role="tab" data-tab="json">TIR JSON</button>
                </div>
              </div>

              <div class="pane-body">
                <div id="tab-dual">
                  <div class="viewer-shell" id="dualShell">
                    <div class="toolbar">
                      <div id="dualStyleSwitcher" class="segmented" role="tablist" aria-label="渲染风格"></div>
                      <div class="toolbar-group">
                        <span class="zoom-tools" id="dualZoomTools" style="display:inline-flex; gap:4px; align-items:center;">
                          <button class="icon-btn sm" type="button" data-viewer="dual" data-zoom-act="out" title="缩小 (-)" aria-label="缩小"><svg class="icon"><use href="#i-zoom-out"/></svg></button>
                          <button class="zoom-readout" type="button" data-viewer="dual" data-zoom-act="fit" id="dualZoomLabel" title="适应宽度 (0)">100%</button>
                          <button class="icon-btn sm" type="button" data-viewer="dual" data-zoom-act="in" title="放大 (+)" aria-label="放大"><svg class="icon"><use href="#i-zoom-in"/></svg></button>
                          <span class="divider"></span>
                        </span>
                        <button id="dualFullscreenBtn" class="icon-btn sm" type="button" title="全屏查看 (F)" aria-label="全屏"><svg class="icon"><use href="#i-max"/></svg></button>
                        <a id="dualOpenSvgLink" class="icon-btn sm" href="#" target="_blank" rel="noopener" title="在新标签页打开 SVG" aria-label="打开 SVG"><svg class="icon"><use href="#i-ext"/></svg></a>
                        <a id="dualDownloadSvgLink" class="icon-btn sm" href="#" download title="下载 SVG" aria-label="下载 SVG"><svg class="icon"><use href="#i-download"/></svg></a>
                      </div>
                    </div>
                    <div id="dualViewer" class="viewer">
                      <div id="dualContent" class="viewer-content dual-stack">
                        <article class="dual-card">
                          <div class="dual-card-head">
                            <div class="dual-card-head-left">
                              <span>渲染拓扑图 (SVG Vector)</span>
                              <span id="dualStyleTag" class="pill"></span>
                            </div>
                            <button class="dual-solo-btn" type="button" data-jump-tab="figure" title="切换到单独渲染拓扑图视图">独览</button>
                          </div>
                          <div class="dual-card-body">
                            <div id="dualFigureSlot"></div>
                          </div>
                        </article>
                        <article class="dual-card">
                          <div class="dual-card-head">
                            <div class="dual-card-head-left">
                              <span>公式排版 (LaTeX <code>mode=source</code>)</span>
                              <span class="pill">pdflatex</span>
                            </div>
                            <button class="dual-solo-btn" type="button" data-jump-tab="latex" title="切换到单独公式排版视图">独览</button>
                          </div>
                          <div class="dual-card-body">
                            <div id="dualLatexSlot"></div>
                          </div>
                        </article>
                      </div>
                    </div>
                  </div>
                  <p id="dualCaption" class="caption"></p>
                </div>

                <div id="tab-figure" class="hidden">
                  <div class="viewer-shell" id="figureShell">
                    <div class="toolbar">
                      <div id="styleSwitcher" class="segmented" role="tablist" aria-label="渲染风格"></div>
                      <div class="toolbar-group">
                        <span class="zoom-tools" id="figZoomTools" style="display:inline-flex; gap:4px; align-items:center;">
                          <button class="icon-btn sm" type="button" data-viewer="figure" data-zoom-act="out" title="缩小 (-)" aria-label="缩小"><svg class="icon"><use href="#i-zoom-out"/></svg></button>
                          <button class="zoom-readout" type="button" data-viewer="figure" data-zoom-act="fit" id="figZoomLabel" title="适应宽度 (0)">100%</button>
                          <button class="icon-btn sm" type="button" data-viewer="figure" data-zoom-act="in" title="放大 (+)" aria-label="放大"><svg class="icon"><use href="#i-zoom-in"/></svg></button>
                          <span class="divider"></span>
                        </span>
                        <button id="fullscreenBtn" class="icon-btn sm" type="button" title="全屏查看 (F)" aria-label="全屏"><svg class="icon"><use href="#i-max"/></svg></button>
                        <a id="openSvgLink" class="icon-btn sm" href="#" target="_blank" rel="noopener" title="在新标签页打开 SVG" aria-label="打开 SVG"><svg class="icon"><use href="#i-ext"/></svg></a>
                        <a id="downloadSvgLink" class="icon-btn sm" href="#" download title="下载 SVG" aria-label="下载 SVG"><svg class="icon"><use href="#i-download"/></svg></a>
                      </div>
                    </div>
                    <div id="figureViewer" class="viewer">
                      <div id="figureContent" class="viewer-content"></div>
                    </div>
                  </div>
                  <p id="figureCaption" class="caption"></p>
                </div>

                <div id="tab-latex" class="hidden">
                  <div class="toolbar">
                    <span class="toolbar-note">由 <code>pdflatex</code> + <code>topodraw.sty [mode=source]</code> 实际编译生成</span>
                    <div class="toolbar-group">
                      <button class="icon-btn sm" type="button" data-viewer="latex" data-zoom-act="out" title="缩小 (-)" aria-label="缩小"><svg class="icon"><use href="#i-zoom-out"/></svg></button>
                      <button class="zoom-readout" type="button" data-viewer="latex" data-zoom-act="fit" id="latexZoomLabel" title="适应宽度 (0)">100%</button>
                      <button class="icon-btn sm" type="button" data-viewer="latex" data-zoom-act="in" title="放大 (+)" aria-label="放大"><svg class="icon"><use href="#i-zoom-in"/></svg></button>
                    </div>
                  </div>
                  <div id="latexViewer" class="viewer">
                    <div id="latexStage" class="viewer-content"></div>
                  </div>
                </div>

                <div id="tab-irviz" class="hidden"></div>

                <div id="tab-types" class="hidden">
                  <div class="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>符号</th>
                          <th>静态拓扑类型</th>
                          <th>维数</th>
                          <th>可定向</th>
                          <th>欧拉示性数 χ</th>
                          <th>边界 / 宿主环境</th>
                        </tr>
                      </thead>
                      <tbody id="typesTableBody"></tbody>
                    </table>
                  </div>
                </div>

                <div id="tab-json" class="hidden">
                  <div class="toolbar">
                    <div id="irStats" class="highlights" style="margin-top:0;"></div>
                    <button id="copyJsonBtn" class="btn btn-sm" type="button"><svg class="icon"><use href="#i-copy"/></svg>复制 JSON</button>
                  </div>
                  <pre id="jsonPre" class="json-pre"></pre>
                </div>
              </div>
            </section>
          </div>
        </div>

        <div id="errorView" class="hidden">
          <section class="case-banner">
            <div class="banner-main">
              <div class="eyebrow"><span class="pill pill-accent">Error Lab</span><span id="errorCountBadge" class="badge-err"></span></div>
              <h2>Stage 1 静态拓扑错误拦截实验室</h2>
              <p class="subtitle">以下每一条错误均由当前仓库的 <code>topodraw</code> 编译器现场运行捕获：在进入任何 3D 几何计算之前，直接拦截非法拓扑构造、越界手术或样式泄漏。</p>
            </div>
          </section>
          <div id="errorFilter" class="err-filter"></div>
          <div id="errorGrid" class="error-grid"></div>
        </div>
      </div>
    </main>
  </div>

  <div id="helpModal" class="modal hidden" role="dialog" aria-modal="true" aria-labelledby="helpTitle">
    <div class="modal-card">
      <div class="modal-head">
        <span id="helpTitle">键盘快捷键</span>
        <button id="helpClose" class="icon-btn sm" type="button" aria-label="关闭"><svg class="icon"><use href="#i-x"/></svg></button>
      </div>
      <ul class="shortcut-list">
        <li><span>上一个 / 下一个案例</span><span class="keys"><span class="kbd">←</span><span class="kbd">→</span></span></li>
        <li><span>切换输出视图</span><span class="keys"><span class="kbd">1</span><span class="kbd">…</span><span class="kbd">6</span></span></li>
        <li><span>切换渲染风格</span><span class="keys"><span class="kbd">[</span><span class="kbd">]</span></span></li>
        <li><span>放大 / 缩小 / 适应宽度</span><span class="keys"><span class="kbd">+</span><span class="kbd">-</span><span class="kbd">0</span></span></li>
        <li><span>全屏查看图形</span><span class="keys"><span class="kbd">F</span></span></li>
        <li><span>显示 / 隐藏源码面板</span><span class="keys"><span class="kbd">S</span></span></li>
        <li><span>搜索案例</span><span class="keys"><span class="kbd">/</span></span></li>
        <li><span>切换深色 / 浅色</span><span class="keys"><span class="kbd">T</span></span></li>
        <li><span>图形内缩放 / 平移</span><span class="keys"><span class="kbd">Ctrl</span><span class="kbd">滚轮</span><span class="kbd">拖拽</span></span></li>
      </ul>
    </div>
  </div>
  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <script>
    const DATA = __PAYLOAD_JSON__;

    const STYLE_IDS = (DATA.builtin_styles || []).map(s => s.id);
    const DEFAULT_PRESET = DATA.global_default_preset || STYLE_IDS[0] || "modern_shaded";
    const COMPARE = "__compare__";
    const TABS = ["dual", "figure", "latex", "irviz", "types", "json"];
    let activeMode = "case";
    let activeCaseIdx = 0;
    let activeRightTab = "dual";
    let activeSourceTab = "tex";
    let activeStylePreset = DEFAULT_PRESET;
    let errorFilter = "all";
    let renderedTabs = new Set();
    let lastRenderedCase = -1;
    const $ = (id) => document.getElementById(id);

    function esc(s) {
      return String(s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function highlightLatexLine(line) {
      const commentIdx = line.search(/(?<!\\)%/);
      const codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
      const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : "";
      let h = esc(codePart);
      h = h.replace(/(\\(?:begin|end)\{(?:topofigure|topodraw|construct|assemble|panel)\})/g, '<span class="tok-env">$1</span>');
      h = h.replace(/(\\(?:Render|Annotate|Focus|Export|Arrow))/g, '<span class="tok-view">$1</span>');
      h = h.replace(/(\\(?:SimpleClosedCurve|TwoSidedCurve|OneSidedCurve|CurveManifold|Triangulation|SpatialGraph|CellComplex|Assembly|Manifold|Surface))/g, '<span class="tok-type">$1</span>');
      h = h.replace(/(\\(?:LatticeTriangulate|CoveringGraph|PlanarDiagram|BraidClosure|GeodesicMesh|SurfaceGraph|KleinBottle|Triangulate|MobiusBand|PantsGraph|Thickening|DualGraph|TorusKnot|TorusLink|Longitude|Meridian|Puncture|Geodesic|Vertices|EdgeLoop|Cylinder|FlatDisk|Skeleton|WedgeDome|PinchTube|WedgeCap|Homotopy|CapDisk|Annulus|Equator|Immerse|Polygon|Surgery|SelfInt|Bridge|Mirror|Points|Vertex|Saddle|Braid|Embed|Edges|Faces|Graph|Pants|Patch|Plate|Point|Relax|Waist|Curve|Strip|Solid|Core|Cuff|Dehn|Disk|Glue|Dome|Cone|Tube|Arch|Quad|Face|Loop|Edge|Ball|Arc|Cut|Hub|Tri|MeridianCut|Disjoint|Tangent|Outside|Connect|Inside|CoreIn|Thread|Link|Pin|On))/g, '<span class="tok-op">$1</span>');
      h = h.replace(/(\\(?:mathbb\{[A-Za-z]+\}|Sigma|coloneqq|conn|setminus|sqcup|vee|mathcal\{[A-Z]\}|alpha|beta|gamma|Gamma|delta|sigma|omega|partial))/g, '<span class="tok-sym">$1</span>');
      if (commentPart) {
        h += '<span class="tok-comment">' + esc(commentPart) + '</span>';
      }
      return h;
    }

    function renderCodeBlock(container, text, isLatex = true) {
      const lines = text.replace(/\r\n/g, "\n").trimEnd().split("\n");
      container.innerHTML = lines.map((ln, idx) => {
        const content = isLatex ? highlightLatexLine(ln) : esc(ln);
        return `<div class="code-line"><span class="ln">${idx + 1}</span><span class="lc">${content || " "}</span></div>`;
      }).join("");
    }

    // --- Stage 1 Combinatorial SVG Visualizers (Zero 3D coords, pure TIR JSON) ---

    function renderPantsGraphSVG(surf) {
      const pdg = surf.repr_data;
      const pants = pdg.pants || [];
      const seams = pdg.seams || [];
      const openB = pdg.open_boundaries || [];
      if (!pants.length) {
        return `<svg width="360" height="86" viewBox="0 0 360 86">
          <rect x="20" y="18" width="320" height="50" rx="10" fill="none" stroke="#3b82f6" stroke-width="2" stroke-dasharray="5 3"/>
          <text x="180" y="47" text-anchor="middle" fill="currentColor" font-size="13" font-weight="600">base_topology = "${esc(pdg.base_topology)}" (χ = ${surf.invariants.euler_char})</text>
        </svg>`;
      }
      const n = pants.length;
      const dx = 112;
      const padX = 64;
      const w = Math.max(420, padX * 2 + (n - 1) * dx);
      const h = 224;
      const cy = 122;
      const pos = pants.map((p, i) => ({ id: p.pant_id, x: padX + i * dx, y: cy }));
      let edgesSvg = "";

      seams.forEach((s, idx) => {
        const p1 = pos[s.cuff_a[0]];
        const p2 = pos[s.cuff_b[0]];
        if (!p1 || !p2) return;
        if (p1.id === p2.id) {
          // Self-loop handle seam on one pant
          const x = p1.x;
          const topY = cy - 68;
          edgesSvg += `<path d="M ${x - 14} ${cy - 20} C ${x - 36} ${topY}, ${x + 36} ${topY}, ${x + 14} ${cy - 20}" fill="none" stroke="#0ea5e9" stroke-width="2.4"/>`;
          edgesSvg += `<text x="${x}" y="${topY + 4}" text-anchor="middle" fill="#0284c7" font-size="11" font-weight="700">seam ${s.seam_id}</text>`;
        } else if (Math.abs(p1.id - p2.id) === 1) {
          // Adjacent pants seam; offset if multiple seams connect same pair
          const dupCount = seams.slice(0, idx).filter(o =>
            (o.cuff_a[0] === s.cuff_a[0] && o.cuff_b[0] === s.cuff_b[0]) ||
            (o.cuff_a[0] === s.cuff_b[0] && o.cuff_b[0] === s.cuff_a[0])
          ).length;
          const midX = (p1.x + p2.x) / 2;
          const curveY = dupCount === 0 ? cy : cy - 52 * dupCount;
          edgesSvg += `<path d="M ${p1.x} ${cy} Q ${midX} ${curveY} ${p2.x} ${cy}" fill="none" stroke="#2563eb" stroke-width="2.4"/>`;
          edgesSvg += `<text x="${midX}" y="${(cy + curveY) / 2 - 6}" text-anchor="middle" fill="#2563eb" font-size="11" font-weight="700">s${s.seam_id}</text>`;
        } else {
          // Long arc handle seam
          const midX = (p1.x + p2.x) / 2;
          const span = Math.abs(p2.x - p1.x);
          const arcY = cy + Math.min(82, 42 + span * 0.14);
          edgesSvg += `<path d="M ${p1.x} ${cy + 18} Q ${midX} ${arcY} ${p2.x} ${cy + 18}" fill="none" stroke="#8b5cf6" stroke-width="2.2" stroke-dasharray="5 3"/>`;
          edgesSvg += `<text x="${midX}" y="${arcY - 4}" text-anchor="middle" fill="#7c3aed" font-size="11" font-weight="700">seam ${s.seam_id}</text>`;
        }
      });

      let cuffsSvg = "";
      openB.forEach((ob, idx) => {
        const p = pos[ob.pant_id];
        if (!p) return;
        const bx = p.x + (idx % 2 === 0 ? 44 : -44);
        const by = cy - 48;
        cuffsSvg += `<line x1="${p.x}" y1="${cy - 18}" x2="${bx}" y2="${by}" stroke="#d97706" stroke-width="2.2" stroke-dasharray="3 2"/>`;
        cuffsSvg += `<circle cx="${bx}" cy="${by}" r="8" fill="#fef3c7" stroke="#d97706" stroke-width="2"/>`;
        cuffsSvg += `<text x="${bx}" y="${by - 12}" text-anchor="middle" fill="#d97706" font-size="11" font-weight="700">∂${ob.boundary_index}</text>`;
      });

      const nodesSvg = pos.map(p => `
        <g>
          <circle cx="${p.x}" cy="${p.y}" r="22" fill="#1d4ed8" stroke="#ffffff" stroke-width="2.5"/>
          <text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="#ffffff" font-size="12" font-weight="700">P${p.id}</text>
        </g>
      `).join("");

      return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
        ${edgesSvg}${cuffsSvg}${nodesSvg}
      </svg>`;
    }

    function renderPolygonMeshSVG(surf) {
      const hes = surf.repr_data.half_edges || [];
      const m = hes.length;
      if (m < 2) return "";
      const cx = 180, cy = 128, R = 82;
      const palette = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#db2777", "#0891b2"];
      const pairColor = {};
      let colorIdx = 0;
      hes.forEach(he => {
        const key = he.twin !== null ? Math.min(he.he_id, he.twin) + "-" + Math.max(he.he_id, he.twin) : "b-" + he.he_id;
        if (!(key in pairColor)) {
          pairColor[key] = he.orientation_flip ? "#dc2626" : palette[colorIdx++ % palette.length];
        }
      });

      const pts = [];
      for (let i = 0; i < m; i++) {
        const ang = -Math.PI / 2 + (2 * Math.PI * i) / m;
        pts.push([cx + R * Math.cos(ang), cy + R * Math.sin(ang)]);
      }

      let body = "";
      if (m === 2) {
        // 2-gon (RP^2) drawn as two curved semicircular arcs
        const [x0, y0] = pts[0], [x1, y1] = pts[1];
        body += `<path d="M ${x0} ${y0} A ${R} ${R} 0 0 1 ${x1} ${y1}" fill="rgba(220,38,38,0.08)" stroke="#dc2626" stroke-width="3" stroke-dasharray="6 3"/>`;
        body += `<path d="M ${x1} ${y1} A ${R} ${R} 0 0 1 ${x0} ${y0}" fill="rgba(220,38,38,0.08)" stroke="#dc2626" stroke-width="3" stroke-dasharray="6 3"/>`;
        body += `<text x="${cx + R + 16}" y="${cy}" fill="#dc2626" font-size="11.5" font-weight="700">he0 (flip)</text>`;
        body += `<text x="${cx - R - 16}" y="${cy}" text-anchor="end" fill="#dc2626" font-size="11.5" font-weight="700">he1 (flip)</text>`;
      } else {
        const polyPts = pts.map(p => p.join(",")).join(" ");
        body += `<polygon points="${polyPts}" fill="rgba(59,130,246,0.07)" stroke="none"/>`;
        hes.forEach((he, i) => {
          const [x1, y1] = pts[i];
          const [x2, y2] = pts[(i + 1) % m];
          const key = he.twin !== null ? Math.min(he.he_id, he.twin) + "-" + Math.max(he.he_id, he.twin) : "b-" + he.he_id;
          const col = pairColor[key];
          const dash = he.orientation_flip ? 'stroke-dasharray="6 3"' : "";
          body += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-width="2.8" ${dash}/>`;
          // Midpoint arrow
          const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
          const dx = x2 - x1, dy = y2 - y1;
          const len = Math.hypot(dx, dy) || 1;
          const ux = dx / len, uy = dy / len;
          const ax = mx + ux * 6, ay = my + uy * 6;
          const lx = mx - ux * 5 - uy * 4.5, ly = my - uy * 5 + ux * 4.5;
          const rx = mx - ux * 5 + uy * 4.5, ry = my - uy * 5 - ux * 4.5;
          body += `<polygon points="${ax},${ay} ${lx},${ly} ${rx},${ry}" fill="${col}"/>`;
          // Outward label
          const ox = mx - cx, oy = my - cy;
          const olen = Math.hypot(ox, oy) || 1;
          const tx = mx + (ox / olen) * 20;
          const ty = my + (oy / olen) * 18 + 4;
          const tag = he.twin !== null ? `e${he.he_id}↔${he.twin}${he.orientation_flip ? "↻" : ""}` : `∂e${he.he_id}`;
          body += `<text x="${tx}" y="${ty}" text-anchor="middle" fill="${col}" font-size="10.5" font-weight="700">${tag}</text>`;
        });
      }

      const verts = pts.map((p, i) => `
        <circle cx="${p[0]}" cy="${p[1]}" r="4.5" fill="#1e293b" stroke="#fff" stroke-width="1.5"/>
      `).join("");

      const flips = hes.filter(h => h.orientation_flip).length;
      return `<svg width="360" height="256" viewBox="0 0 360 256">
        ${body}${verts}
        <text x="180" y="246" text-anchor="middle" fill="currentColor" font-size="11.5">
          ${m}-gon · V=${surf.repr_data.vertices.length}, flips=${flips} (${surf.invariants.orientable ? "可定向" : "不可定向"}, χ=${surf.invariants.euler_char})
        </text>
      </svg>`;
    }

    function renderLatticeSVG(tri) {
      const lat = tri.lattice;
      if (!lat) return "";
      const m = lat.m, n = lat.n;
      const shear = lat.period_matrix[0][1];
      const W = 400, H = 220;
      const padL = 44, padR = 26, padT = 26, padB = 38;
      const gw = W - padL - padR;
      const gh = H - padT - padB;
      const cellW = gw / n;
      const cellH = gh / m;

      // Determine diagonal orientation from first face in mesh
      const faces = tri.mesh.faces || [];
      const hes = tri.mesh.half_edges || [];
      let isPosDiag = true;
      if (faces.length > 0 && hes.length >= 3) {
        const f0 = faces[0].edge_start;
        const v0 = hes[f0].origin, v1 = hes[f0 + 1].origin, v2 = hes[f0 + 2].origin;
        // pos uses (v00, v10, v11); neg uses (v00, v10, v01)
        const expectedPosV2 = (1 % m) * n + (1 % n);
        isPosDiag = (v2 === expectedPosV2);
      }

      let svg = "";
      // Shaded alternating triangles
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          const x0 = padL + j * cellW, x1 = padL + (j + 1) * cellW;
          const y0 = padT + (m - i) * cellH, y1 = padT + (m - i - 1) * cellH;
          if (isPosDiag) {
            svg += `<polygon points="${x0},${y0} ${x1},${y0} ${x1},${y1}" fill="rgba(37,99,235,0.12)" stroke="#2563eb" stroke-width="1.1"/>`;
            svg += `<polygon points="${x0},${y0} ${x1},${y1} ${x0},${y1}" fill="rgba(14,165,233,0.06)" stroke="#2563eb" stroke-width="1.1"/>`;
          } else {
            svg += `<polygon points="${x0},${y0} ${x1},${y0} ${x0},${y1}" fill="rgba(37,99,235,0.12)" stroke="#2563eb" stroke-width="1.1"/>`;
            svg += `<polygon points="${x1},${y0} ${x1},${y1} ${x0},${y1}" fill="rgba(14,165,233,0.06)" stroke="#2563eb" stroke-width="1.1"/>`;
          }
        }
      }
      // Periodic boundary highlight
      svg += `<rect x="${padL}" y="${padT}" width="${gw}" height="${gh}" fill="none" stroke="#1e3a8a" stroke-width="2.2"/>`;

      // Vertices (0..m, 0..n) including top/right periodic wrap IDs showing Dehn shear
      for (let i = 0; i <= m; i++) {
        for (let j = 0; j <= n; j++) {
          const x = padL + j * cellW;
          const y = padT + (m - i) * cellH;
          const wraps = Math.floor(i / m);
          const im = ((i % m) + m) % m;
          const jm = ((j + wraps * shear) % n + n) % n;
          const vid = im * n + jm;
          const isWrap = (i === m || j === n);
          svg += `<circle cx="${x}" cy="${y}" r="${isWrap ? 3.5 : 4.2}" fill="${isWrap ? '#d97706' : '#0f172a'}" stroke="#ffffff" stroke-width="1.2"/>`;
          if (m * n <= 36) {
            if (!isWrap) {
              svg += `<text x="${x + 5}" y="${y - 4}" fill="currentColor" opacity="0.78" font-size="9">${vid}</text>`;
            } else if (i === m && j < n) {
              svg += `<text x="${x + 4}" y="${y - 6}" fill="#d97706" font-size="9" font-weight="700">${vid}</text>`;
            }
          }
        }
      }

      svg += `<text x="${padL + gw / 2}" y="${H - 12}" text-anchor="middle" fill="currentColor" font-size="11.5" font-weight="600">
        T² Fundamental Domain (${m}×${n}, shear=${shear}, diag=${isPosDiag ? "pos" : "neg"}) · V=${m*n}, E=${3*m*n}, F=${2*m*n}, deg≡6
      </text>`;
      svg += `<text x="16" y="${padT + gh / 2}" text-anchor="middle" fill="#64748b" font-size="11" transform="rotate(-90 16 ${padT + gh / 2})">u (meridian)</text>`;
      return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${svg}</svg>`;
    }

    function renderIRVisualizations(c) {
      const container = document.getElementById("tab-irviz");
      const ents = Object.values(c.ir.entities || {});
      let html = "";

      // 1. Surfaces (PantsDecompositionGraph or SignHalfEdgeMesh)
      const surfs = ents.filter(e => e.kind === "Surface");
      surfs.forEach(s => {
        if (s.repr_format === "PantsDecompositionGraph") {
          const pdg = s.repr_data;
          html += `<div class="ir-card">
            <h4><span>裤子分解图 PantsDecompositionGraph · <code>${esc(s.id)}</code></span>
              <span class="badge-ok">g=${s.invariants.genus_or_crosscaps}, b=${s.invariants.boundary_count}, χ=${s.invariants.euler_char}</span>
            </h4>
            <p class="desc">零三维组合拓扑表示：${(pdg.pants||[]).length} 个裤子单元 (Pants)、${(pdg.seams||[]).length} 条缝合边 (Seams)、${(pdg.open_boundaries||[]).length} 个开边界袖口 (Cuffs)。</p>
            <div class="svg-box">${renderPantsGraphSVG(s)}</div>
          </div>`;
        } else if (s.repr_format === "SignHalfEdgeMesh") {
          html += `<div class="ir-card">
            <h4><span>基本多边形粘合图 SignHalfEdgeMesh · <code>${esc(s.id)}</code></span>
              <span class="${s.invariants.orientable ? 'badge-ok' : 'badge-warn'}">${s.invariants.orientable ? '可定向' : '不可定向'} · χ=${s.invariants.euler_char}</span>
            </h4>
            <p class="desc">红色虚线表示 <code>orientation_flip = true</code>（定向翻转粘合），彩色实线表示定向保持粘合。</p>
            <div class="svg-box">${renderPolygonMeshSVG(s)}</div>
          </div>`;
        } else if (s.repr_format === "HandleGraph") {
          const rd = s.repr_data || {};
          html += `<div class="ir-card">
            <h4><span>通用图增厚曲面 HandleGraph · <code>${esc(s.id)}</code></span>
              <span class="badge-ok">|V|=${esc(rd.num_vertices || "?")}, |E|=${esc((rd.edges || []).length)}, g=${s.invariants.genus_or_crosscaps}, χ=${s.invariants.euler_char}</span>
            </h4>
            <p class="desc">由通用有限多重图 G = (V, E) 自动做 3D 应力布局与 SDF 光滑融合生成（无需预置模板），亏格严格等于第一贝蒂数 β₁ = |E| − |V| + 1 = ${s.invariants.genus_or_crosscaps}。</p>
          </div>`;
        }
      });

      // 1B. Declarative Spatial-Topological Constraint Assemblies (Route A)
      const asms = ents.filter(e => e.kind === "ConstraintAssembly");
      if (asms.length) {
        let asmHtml = "";
        asms.forEach(a => {
          const mList = (a.members || []).map(m => `${m.symbol}:${m.prim_kind}`).join(", ");
          const cList = (a.constraints || []).map(x => `${x.kind}(${(x.args || []).length})`).join(", ");
          asmHtml += `<div style="margin-bottom:10px;">
            <strong>${esc(a.name || a.id)}</strong> · ConstraintAssembly
            <span class="badge-ok">${(a.members || []).length} primitives · ${(a.constraints || []).length} constraints</span>
            <div style="font-size:12px;color:var(--muted);margin-top:4px;">Primitives: <code>${esc(mList)}</code></div>
            <div style="font-size:12px;color:var(--muted);margin-top:2px;">Constraints: <code>${esc(cList)}</code></div>
          </div>`;
        });
        html += `<div class="ir-card">
          <h4><span>声明式空间-拓扑约束装配 (ConstraintAssembly)</span><span class="badge-ok">${asms.length} 个零三维约束图</span></h4>
          ${asmHtml}
        </div>`;
      }

      // 1C. CW-Like Cellular Building-Block Complexes (\begin{assemble})
      const cxs = ents.filter(e => e.kind === "CellComplex");
      if (cxs.length) {
        let cxHtml = "";
        cxs.forEach(cx => {
          const inv = cx.invariants || {};
          const fv = inv.f_vector || [0, 0, 0, 0];
          const tiles = (cx.faces || []).map(f => `${f.symbol}:${f.tile_kind}`).join(", ");
          const sols = (cx.solids || []).map(s => `${s.symbol}:${s.solid_kind}`).join(", ");
          cxHtml += `<div style="margin-bottom:10px;">
            <strong>${esc(cx.name || cx.id)}</strong> · CellComplex
            <span class="badge-ok">dim=${inv.dim} · f=(${fv.join(",")}) · χ=${inv.euler_char} · orientable</span>
            ${tiles ? `<div style="font-size:12px;color:var(--muted);margin-top:4px;">2-Cells: <code>${esc(tiles)}</code></div>` : ""}
            ${sols ? `<div style="font-size:12px;color:var(--muted);margin-top:2px;">3-Cells: <code>${esc(sols)}</code></div>` : ""}
          </div>`;
        });
        html += `<div class="ir-card">
          <h4><span>类 CW 胞腔积木拼装 (CellComplex · \\begin{assemble})</span><span class="badge-ok">${cxs.length} 个零三维胞腔复形</span></h4>
          ${cxHtml}
        </div>`;
      }

      // 2. Curves & Dehn-Thurston Coordinates
      const curves = ents.filter(e => e.kind === "CurveOnSurface");
      if (curves.length) {
        const rows = curves.map(cv => {
          const dtStr = (cv.dehn_thurston || []).map(d => `(seam=${d.seam_or_cuff_id}, m=${d.intersection_m}, t=${d.twist_t})`).join(", ");
          return `<tr>
            <td class="mono">${esc(cv.id)}</td>
            <td class="mono">${esc(cv.host_surface)}</td>
            <td>${esc(cv.sidedness)}</td>
            <td class="mono">${esc(dtStr)}</td>
            <td><span class="${cv.relax_flow === 'geodesic' ? 'badge-ok' : 'pill'}">${esc(cv.relax_flow)}</span></td>
          </tr>`;
        }).join("");
        html += `<div class="ir-card">
          <h4><span>曲面曲线与 Dehn-Thurston 坐标演化</span><span class="badge-ok">${curves.length} 条曲线实体</span></h4>
          <p class="desc">Dehn 扭转在 Stage 1 中以 O(1) 整数代数规则 <code>t' = t + k · m</code> 精确更新，无需三维网格。</p>
          <div style="overflow-x:auto;">
            <table><thead><tr><th>Entity ID</th><th>Host</th><th>Sidedness</th><th>Dehn-Thurston (seam, m, t)</th><th>Relax Flow</th></tr></thead><tbody>${rows}</tbody></table>
          </div>
        </div>`;
      }

      // 3. Triangulations (LatticeQuotient)
      const seenLat = new Set();
      const tris = ents.filter(e => e.kind === "Triangulation" && e.lattice);
      // Prefer relaxed geodesic version when duplicate lattice exists
      const chosenTris = [];
      tris.forEach(t => {
        const sig = `${t.lattice.m}x${t.lattice.n}_s${t.lattice.period_matrix[0][1]}`;
        const existingIdx = chosenTris.findIndex(x => `${x.lattice.m}x${x.lattice.n}_s${x.lattice.period_matrix[0][1]}` === sig);
        if (existingIdx < 0) chosenTris.push(t);
        else if (t.relax_mode === "geodesic") chosenTris[existingIdx] = t;
      });
      chosenTris.forEach(t => {
        const pm = t.lattice.period_matrix;
        html += `<div class="ir-card">
          <h4><span>平直环面商格三角剖分 LatticeQuotient · <code>${esc(t.id)}</code></span>
            <span class="badge-ok">SL(2,Z) = [[${pm[0][0]}, ${pm[0][1]}], [${pm[1][0]}, ${pm[1][1]}]] · ${esc(t.relax_mode)}</span>
          </h4>
          <p class="desc">由 TIR 半边网格精确生成：共 ${t.mesh.vertices.length} 个顶点、${t.mesh.faces.length} 个三角面、${t.mesh.half_edges.length} 条半边（全顶点度数严格为 6）。</p>
          <div class="svg-box">${renderLatticeSVG(t)}</div>
        </div>`;
      });

      // 4. Realizations (Self-Intersections), Complements & Planar Diagrams (PD-Code)
      const reals = ents.filter(e => e.kind === "Realization");
      const comps = ents.filter(e => e.kind === "Complement3D");
      const pdiags = ents.filter(e => e.kind === "PlanarDiagram");
      if (reals.length || comps.length || pdiags.length) {
        let details = "";
        reals.forEach(r => {
          const sis = (r.self_intersections || []).map(si =>
            `<span class="badge-warn">${esc(si.locus_type)}: ${esc(si.locus_id)} (${esc(si.preimage_refs.join(" ↔ "))})</span>`
          ).join(" ");
          details += `<div style="margin-bottom:8px;">
            <strong>${esc(r.id)}</strong> · ${esc(r.map_kind)} → <code>${esc(r.template_id)}</code> in ${esc(r.ambient)}
            ${sis ? "<div style='margin-top:4px;'>" + sis + "</div>" : " <span class='pill'>无自交</span>"}
          </div>`;
        });
        comps.forEach(cp => {
          const clist = (cp.components || []).map(x => `${x.region_id} (${x.bounded ? "有界" : "无界"}: ${x.homotopy_spine_type})`).join(" · ");
          details += `<div style="margin-bottom:8px;"><strong>${esc(cp.id)}</strong> · R³ 补空间连通分支：<code>${esc(clist)}</code></div>`;
        });
        pdiags.forEach(pd => {
          const cs = (pd.crossings || []).map(x => `X[${x.arcs.join(",")}]`).join("  ");
          details += `<div style="margin-bottom:8px;">
            <strong>${esc(pd.id)}</strong> · PlanarDiagram (minimized=${pd.minimized}, 交叉数=<strong>${pd.crossing_number}</strong>)<br/>
            <code style="font-size:11.5px; color:var(--muted);">${esc(cs)}</code>
          </div>`;
        });
        html += `<div class="ir-card">
          <h4><span>三维实现模板、自交轨迹与 PD-Code 化简</span><span class="badge-ok">Zero-3D Contract</span></h4>
          ${details}
        </div>`;
      }

      // 4B. 1D Knots, Links & Artin Braids (Zero-3D Topological Invariants & PD-Codes)
      const knots = ents.filter(e => e.kind === "KnotLink");
      const braids = ents.filter(e => e.kind === "Braid");
      if (knots.length || braids.length) {
        let kbHtml = "";
        braids.forEach(br => {
          const wStr = (br.word || []).map(x => x.sign > 0 ? `σ_${x.generator}` : `σ_${x.generator}⁻¹`).join(" · ");
          kbHtml += `<div style="margin-bottom:10px;">
            <strong>${esc(br.id)}</strong> · Artin Braid in <code>B_${br.strands}</code>
            <span class="badge-ok">perm=[${(br.permutation||[]).map(x=>x+1).join(",")}] · closure=${br.closure_components} comp · w=${br.writhe}</span><br/>
            <code style="font-size:11.5px; color:var(--muted);">${esc(wStr)}</code>
          </div>`;
        });
        knots.forEach(kn => {
          const inv = kn.invariants || {};
          const tags = [
            kn.rolfsen ? `Rolfsen=${kn.rolfsen}` : null,
            `comps=${kn.components}`,
            `c=${kn.crossing_number}`,
            inv.determinant !== undefined ? `|det|=${inv.determinant}` : null,
            inv.seifert_genus !== undefined && inv.seifert_genus !== null ? `g=${inv.seifert_genus}` : null,
            inv.alexander_poly ? `Δ(t)=${inv.alexander_poly}` : null,
            inv.brunnian ? "Brunnian" : null,
            inv.ribbon_slice ? "Ribbon/Slice" : null,
          ].filter(Boolean).map(x => `<span class="chip">${esc(x)}</span>`).join(" ");
          const lkStr = (kn.linking_matrix && kn.linking_matrix.length)
            ? `<div style="margin-top:4px; font-size:11.5px; color:var(--muted);">Linking matrix: <code>${esc(JSON.stringify(kn.linking_matrix))}</code></div>`
            : "";
          const pdStr = (kn.pd_crossings && kn.pd_crossings.length)
            ? `<div style="margin-top:4px;"><code style="font-size:11px; color:var(--muted);">${esc(kn.pd_crossings.map(x => `X[${x.arcs.join(",")}]`).join("  "))}</code></div>`
            : "";
          kbHtml += `<div style="margin-bottom:10px; padding-bottom:8px; border-bottom:1px dashed var(--border);">
            <strong>${esc(kn.id)}</strong> · ${esc(kn.family)} <code>${esc(kn.name)}</code>${kn.mirror ? ' <span class="badge-warn">mirror</span>' : ''}
            <div class="highlights" style="margin-top:4px;">${tags}</div>
            ${lkStr}${pdStr}
          </div>`;
        });
        html += `<div class="ir-card">
          <h4><span>一维纽结、环链与 Artin 辫群拓扑不变量</span><span class="badge-ok">${knots.length + braids.length} 个 1D 实体</span></h4>
          ${kbHtml}
        </div>`;
      }

      // 5. Figure Panel Summary
      const fig = (c.ir.figures || [])[0];
      if (fig) {
        const pRows = fig.panels.map((p, i) => `<tr>
          <td>Panel ${i + 1}</td>
          <td>${esc(p.title_latex || p.caption_latex || "(Default)")}</td>
          <td class="mono">${esc(p.style_preset || fig.style_preset)}</td>
          <td class="mono">${esc(p.items.map(it => `${it.entity}[${it.role}]`).join(", "))}</td>
        </tr>`).join("");
        const arrHtml = (fig.arrows && fig.arrows.length)
          ? `<div class="highlights" style="margin-top:8px;">` + fig.arrows.map(a =>
              `<span class="chip">Panel ${a.src_panel + 1} → Panel ${a.dst_panel + 1}${a.label_latex ? " (" + esc(a.label_latex) + ")" : ""}</span>`
            ).join("") + `</div>`
          : "";
        html += `<div class="ir-card">
          <h4><span>多面板视图绑定 · layout=${esc(fig.layout)}${fig.show_frames === false ? " · frameless" : ""}</span><span class="pill">preset=${esc(fig.style_preset)}</span></h4>
          <div style="overflow-x:auto;">
            <table><thead><tr><th>Panel</th><th>Title / Caption</th><th>Style</th><th>Semantic Items</th></tr></thead><tbody>${pRows}</tbody></table>
          </div>
          ${arrHtml}
        </div>`;
      }

      container.innerHTML = html || "<div class='empty'>暂无可视化结构。</div>";
    }

    // ------------------------------------------------------------------
    // UI helpers
    // ------------------------------------------------------------------
    function toast(msg) {
      const t = $("toast");
      t.textContent = msg;
      t.classList.add("show");
      clearTimeout(toast._timer);
      toast._timer = setTimeout(() => t.classList.remove("show"), 1600);
    }

    async function copyText(text, label) {
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          ta.remove();
        }
        toast(`已复制${label ? " " + label : ""} ✓`);
      } catch (err) {
        toast("复制失败，请手动选择文本复制");
      }
    }

    function styleMeta(id) {
      return (DATA.builtin_styles || []).find(s => s.id === id);
    }

    function figureSrc(c, preset) {
      return (c.style_svgs && c.style_svgs[preset]) || c.figure_svg;
    }

    // Zoom / pan viewer: Ctrl + wheel zoom at cursor, drag to pan, double-click to toggle fit.
    function createViewer(viewerEl, contentEl, labelEl) {
      const v = { scale: 1, min: 0.25, max: 8, disabled: false };
      function sync() {
        if (labelEl) labelEl.textContent = Math.round(v.scale * 100) + "%";
        const scrollable = viewerEl.scrollWidth > viewerEl.clientWidth + 1 || viewerEl.scrollHeight > viewerEl.clientHeight + 1;
        viewerEl.classList.toggle("is-zoomed", !v.disabled && scrollable);
      }
      function setScale(next, anchor) {
        if (v.disabled) return;
        next = Math.min(v.max, Math.max(v.min, next));
        const r = viewerEl.getBoundingClientRect();
        const ax = anchor ? anchor.x - r.left : viewerEl.clientWidth / 2;
        const ay = anchor ? anchor.y - r.top : viewerEl.clientHeight / 2;
        const cw = contentEl.offsetWidth || 1;
        const ch = contentEl.offsetHeight || 1;
        const fx = (viewerEl.scrollLeft + ax - contentEl.offsetLeft) / cw;
        const fy = (viewerEl.scrollTop + ay - contentEl.offsetTop) / ch;
        v.scale = next;
        contentEl.style.width = (next * 100) + "%";
        viewerEl.scrollLeft = contentEl.offsetLeft + fx * contentEl.offsetWidth - ax;
        viewerEl.scrollTop = contentEl.offsetTop + fy * contentEl.offsetHeight - ay;
        sync();
      }
      v.sync = sync;
      v.zoomIn = (a) => setScale(v.scale * 1.25, a);
      v.zoomOut = (a) => setScale(v.scale / 1.25, a);
      v.fit = () => {
        v.scale = 1;
        contentEl.style.width = "100%";
        viewerEl.scrollTop = 0;
        viewerEl.scrollLeft = 0;
        sync();
      };

      viewerEl.addEventListener("wheel", (e) => {
        if (v.disabled || !(e.ctrlKey || e.metaKey)) return;
        e.preventDefault();
        setScale(v.scale * Math.exp(-e.deltaY * 0.0018), { x: e.clientX, y: e.clientY });
      }, { passive: false });

      let pan = null;
      viewerEl.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || e.pointerType === "touch" || v.disabled) return;
        if (e.target && e.target.closest("button, a, input, select, textarea")) return;
        if (!viewerEl.classList.contains("is-zoomed")) return;
        pan = { x: e.clientX, y: e.clientY, sl: viewerEl.scrollLeft, st: viewerEl.scrollTop };
        viewerEl.setPointerCapture(e.pointerId);
        viewerEl.classList.add("is-panning");
      });
      viewerEl.addEventListener("pointermove", (e) => {
        if (!pan) return;
        viewerEl.scrollLeft = pan.sl - (e.clientX - pan.x);
        viewerEl.scrollTop = pan.st - (e.clientY - pan.y);
      });
      const endPan = () => { pan = null; viewerEl.classList.remove("is-panning"); };
      viewerEl.addEventListener("pointerup", endPan);
      viewerEl.addEventListener("pointercancel", endPan);
      viewerEl.addEventListener("dblclick", (e) => {
        if (v.disabled || (e.target && e.target.closest("button, a, input, select, textarea"))) return;
        if (Math.abs(v.scale - 1) > 0.01) v.fit();
        else setScale(2, { x: e.clientX, y: e.clientY });
      });
      window.addEventListener("resize", sync);
      return v;
    }

    const dualViewer = createViewer($("dualViewer"), $("dualContent"), $("dualZoomLabel"));
    const figViewer = createViewer($("figureViewer"), $("figureContent"), $("figZoomLabel"));
    const latexViewer = createViewer($("latexViewer"), $("latexStage"), $("latexZoomLabel"));
    const viewers = { dual: dualViewer, figure: figViewer, latex: latexViewer };

    function loadImages(contentEl, viewer, srcs, alt) {
      contentEl.classList.add("is-loading");
      contentEl.innerHTML = srcs.map(s =>
        `<img class="loading" src="${esc(s)}" alt="${esc(alt)}" draggable="false" decoding="async" />`
      ).join("");
      const imgs = Array.from(contentEl.querySelectorAll("img"));
      let pending = imgs.length;
      const done = () => {
        pending -= 1;
        if (pending <= 0) {
          contentEl.classList.remove("is-loading");
          if (viewer) viewer.sync();
        }
      };
      imgs.forEach(img => {
        const finish = () => { img.classList.remove("loading"); done(); };
        if (img.complete && img.naturalWidth) {
          finish();
        } else {
          img.addEventListener("load", finish, { once: true });
          img.addEventListener("error", () => {
            img.classList.remove("loading");
            img.alt = "图片加载失败：" + img.getAttribute("src");
            done();
          }, { once: true });
        }
      });
    }

    // ------------------------------------------------------------------
    // Case rendering
    // ------------------------------------------------------------------
    function currentStyleInfo() {
      const c = DATA.cases[activeCaseIdx];
      const preset = activeStylePreset === COMPARE ? DEFAULT_PRESET : activeStylePreset;
      return styleMeta(preset) || c.style;
    }

    function renderBanner() {
      const c = DATA.cases[activeCaseIdx];
      $("caseBadge").textContent = c.badge;
      $("caseTitle").textContent = c.title;
      $("caseSubtitle").textContent = c.subtitle;
      $("caseStatus").innerHTML = `<svg class="icon" style="width:12px;height:12px"><use href="#i-check"/></svg>${c.symbols.length} 符号通过校验 · ${Object.keys(c.ir.entities).length} 个 TIR 实体`;
      $("casePath").textContent = c.tex_path;
      $("caseHighlights").innerHTML = (c.highlights || []).map(h => `<span class="chip">${esc(h)}</span>`).join("");
      $("casePos").textContent = `${activeCaseIdx + 1} / ${DATA.cases.length}`;
      $("prevCaseBtn").disabled = activeCaseIdx === 0;
      $("nextCaseBtn").title = activeCaseIdx === DATA.cases.length - 1 ? "前往错误拦截实验室 (→)" : "下一个案例 (→)";
      $("typesCount").textContent = c.symbols.length;
      document.title = `${c.badge} · ${c.title} — TopoDraw v2.0 Workbench`;
    }

    function renderSource() {
      const c = DATA.cases[activeCaseIdx];
      const info = currentStyleInfo();
      const hasStyle = !!(info && info.source);
      $("styleTabBtn").classList.toggle("hidden", !hasStyle);
      if (!hasStyle && activeSourceTab === "style") activeSourceTab = "tex";
      $("styleTabSub").textContent = hasStyle ? String(info.path).split("/").pop() : "";
      renderCodeBlock($("sourceCode"), c.source, true);
      if (hasStyle) renderCodeBlock($("styleCode"), info.source, false);
      syncSourceTab();
    }

    function syncSourceTab() {
      const c = DATA.cases[activeCaseIdx];
      document.querySelectorAll("#sourceTabs .tab").forEach(b => {
        const on = b.dataset.src === activeSourceTab;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      $("sourceCode").classList.toggle("hidden", activeSourceTab !== "tex");
      $("styleCode").classList.toggle("hidden", activeSourceTab !== "style");
      if (activeSourceTab === "tex") {
        $("sourceMetaPath").textContent = c.tex_path;
        $("sourceMetaInfo").textContent = `${c.source.replace(/\r\n/g, "\n").trimEnd().split("\n").length} 行`;
      } else {
        const info = currentStyleInfo();
        $("sourceMetaPath").textContent = info.path;
        $("sourceMetaInfo").textContent = (info.presets || []).map(p =>
          `@preset ${p.name}${p.extends ? " ⟵ " + p.extends : ""} (${p.rule_count})`
        ).join(" · ");
      }
    }

    function renderStyleSwitcher() {
      const styles = DATA.builtin_styles || [];
      const btns = styles.map(st => {
        const on = st.id === activeStylePreset;
        return `<button class="seg ${on ? "active" : ""}" type="button" role="tab" aria-selected="${on}" data-preset="${esc(st.id)}" title="${esc(st.desc || st.label)}${st.is_default ? "（全局默认）" : ""}">${esc(st.label)}${st.is_default ? '<span class="dot"></span>' : ""}</button>`;
      }).join("");
      const cmp = styles.length > 1
        ? `<button class="seg ${activeStylePreset === COMPARE ? "active" : ""}" type="button" role="tab" data-preset="${COMPARE}" title="并排对比所有内置风格">并排对比</button>`
        : "";
      const markup = btns + cmp;
      $("styleSwitcher").innerHTML = markup;
      if ($("dualStyleSwitcher")) $("dualStyleSwitcher").innerHTML = markup;
    }

    function renderDual(opts = {}) {
      const c = DATA.cases[activeCaseIdx];
      const figSlot = $("dualFigureSlot");
      const latexSlot = $("dualLatexSlot");
      const isCompare = activeStylePreset === COMPARE;
      renderStyleSwitcher();

      if (!opts.keepView) dualViewer.fit();
      dualViewer.disabled = false;

      if (isCompare) {
        figSlot.classList.remove("is-loading");
        const styles = DATA.builtin_styles || [];
        figSlot.innerHTML = `<div class="compare-grid">` + styles.map(st => `
          <button class="compare-card" type="button" data-preset="${esc(st.id)}" title="切换到 ${esc(st.label)}">
            <div class="cc-head"><span>${esc(st.label)}</span><span class="path-tag">${esc(st.id)}</span></div>
            <div class="cc-body"><img src="${esc(figureSrc(c, st.id))}" alt="${esc(c.title)} · ${esc(st.label)}" loading="lazy" draggable="false" /></div>
          </button>`).join("") + `</div>`;
        const def = figureSrc(c, DEFAULT_PRESET);
        $("dualStyleTag").textContent = "并排对比";
        $("dualOpenSvgLink").href = def;
        $("dualDownloadSvgLink").href = def;
        $("dualDownloadSvgLink").setAttribute("download", def.split("/").pop());
        $("dualCaption").innerHTML = `双览对照 · 上方并排对比 ${styles.length} 种内置风格，下方为 <code>pdflatex [mode=source]</code> 公式排版；点击任意风格卡片可切换。`;
      } else {
        const src = figureSrc(c, activeStylePreset);
        const existing = figSlot.querySelector(":scope > img");
        if (opts.keepView && existing) {
          const pre = new Image();
          pre.onload = pre.onerror = () => { existing.src = src; existing.alt = c.title; dualViewer.sync(); };
          pre.src = src;
        } else {
          loadImages(figSlot, dualViewer, [src], c.title);
        }
        const meta = styleMeta(activeStylePreset);
        const defTag = activeStylePreset === DEFAULT_PRESET ? " · 全局默认" : "";
        $("dualStyleTag").textContent = meta ? meta.label : activeStylePreset;
        $("dualOpenSvgLink").href = src;
        $("dualDownloadSvgLink").href = src;
        $("dualDownloadSvgLink").setAttribute("download", src.split("/").pop());
        $("dualCaption").innerHTML =
          `双览对照 · 当前风格 <code>${esc(activeStylePreset)}</code>（${esc(meta ? meta.label : activeStylePreset)}${defTag}），下方同步呈现 <code>mode=source</code> 公式排版。<span style="opacity:.8">Ctrl + 滚轮缩放 · 拖拽平移 · 双击切换适应 / 200%</span>`;
      }

      if (!opts.figureOnly) {
        if (c.images && c.images.length) {
          loadImages(latexSlot, dualViewer, c.images, c.title);
        } else {
          latexSlot.classList.remove("is-loading");
          latexSlot.innerHTML = `<div class="empty">未找到预编译 PNG，请在本机运行 <code>.\\.venv\\Scripts\\python.exe tools\\build_preview.py</code> 生成。</div>`;
        }
      }
      requestAnimationFrame(dualViewer.sync);
    }

    function renderFigure(opts = {}) {
      const c = DATA.cases[activeCaseIdx];
      const content = $("figureContent");
      const isCompare = activeStylePreset === COMPARE;
      renderStyleSwitcher();
      $("figZoomTools").classList.toggle("hidden", isCompare);

      if (isCompare) {
        figViewer.fit();
        figViewer.disabled = true;
        figViewer.sync();
        content.classList.remove("is-loading");
        const styles = DATA.builtin_styles || [];
        content.innerHTML = `<div class="compare-grid">` + styles.map(st => `
          <button class="compare-card" type="button" data-preset="${esc(st.id)}" title="切换到 ${esc(st.label)}">
            <div class="cc-head"><span>${esc(st.label)}</span><span class="path-tag">${esc(st.id)}</span></div>
            <div class="cc-body"><img src="${esc(figureSrc(c, st.id))}" alt="${esc(c.title)} · ${esc(st.label)}" loading="lazy" draggable="false" /></div>
          </button>`).join("") + `</div>`;
        $("figureCaption").innerHTML = `并排对比 ${styles.length} 种内置风格 — 同一份 <code>.tex</code> 源码零修改渲染；点击任意卡片切换到该风格并放大查看。`;
        const def = figureSrc(c, DEFAULT_PRESET);
        $("openSvgLink").href = def;
        $("downloadSvgLink").href = def;
        $("downloadSvgLink").setAttribute("download", def.split("/").pop());
        return;
      }

      figViewer.disabled = false;
      const src = figureSrc(c, activeStylePreset);
      const existing = content.querySelector(":scope > img");
      if (opts.keepView && existing) {
        const pre = new Image();
        pre.onload = pre.onerror = () => { existing.src = src; existing.alt = c.title; figViewer.sync(); };
        pre.src = src;
      } else {
        figViewer.fit();
        loadImages(content, figViewer, [src], c.title);
      }
      $("openSvgLink").href = src;
      $("downloadSvgLink").href = src;
      $("downloadSvgLink").setAttribute("download", src.split("/").pop());
      const meta = styleMeta(activeStylePreset);
      const defTag = activeStylePreset === DEFAULT_PRESET ? " · 全局默认" : "";
      $("figureCaption").innerHTML =
        `当前风格 <code>${esc(activeStylePreset)}</code>（${esc(meta ? meta.label : activeStylePreset)}${defTag}）${meta && meta.desc ? " — " + esc(meta.desc) : ""}。<span style="opacity:.8">Ctrl + 滚轮缩放 · 拖拽平移 · 双击切换适应 / 200%</span>`;
    }

    function renderLatexTab(c) {
      const stage = $("latexStage");
      latexViewer.fit();
      if (c.images && c.images.length) {
        loadImages(stage, latexViewer, c.images, c.title);
      } else {
        stage.classList.remove("is-loading");
        stage.innerHTML = `<div class="empty">未找到预编译 PNG，请在本机运行 <code>.\\.venv\\Scripts\\python.exe tools\\build_preview.py</code> 生成。</div>`;
      }
    }

    function renderTypes(c) {
      $("typesTableBody").innerHTML = c.symbols.map(s => {
        const ori = s.orientable === null ? "—" : (s.orientable ? '<span class="badge-ok">可定向</span>' : '<span class="badge-warn">不可定向</span>');
        const chi = s.euler_char === null ? "—" : String(s.euler_char);
        const extra = [];
        if (s.boundary_count !== null && s.boundary_count > 0) extra.push(`b=${s.boundary_count}`);
        if (s.genus_or_crosscaps !== null) extra.push(s.orientable ? `g=${s.genus_or_crosscaps}` : `k=${s.genus_or_crosscaps}`);
        if (s.ambient) extra.push(`ambient=${s.ambient}`);
        if (s.sidedness) extra.push(s.sidedness);
        return `<tr>
          <td class="mono"><strong>${esc(s.symbol)}</strong></td>
          <td class="mono">${esc(s.kind)}</td>
          <td>${s.dim === null ? "—" : s.dim}</td>
          <td>${ori}</td>
          <td class="mono">${chi}</td>
          <td class="mono">${esc(extra.join(" · ") || "—")}</td>
        </tr>`;
      }).join("") || `<tr><td colspan="6" style="text-align:center; color:var(--muted);">无符号</td></tr>`;
    }

    function highlightJson(str) {
      return esc(str).replace(
        /(&quot;(?:\\(?:&quot;|.)|[^&\\]|&(?!quot;))*&quot;)(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
        (m, s, colon, lit, num) => {
          if (s) return colon ? `<span class="json-key">${s}</span>${colon}` : `<span class="json-str">${s}</span>`;
          if (lit) return `<span class="json-lit">${lit}</span>`;
          return `<span class="json-num">${num}</span>`;
        }
      );
    }

    function renderJson(c) {
      const kindCounts = {};
      Object.values(c.ir.entities).forEach(e => { kindCounts[e.kind] = (kindCounts[e.kind] || 0) + 1; });
      $("irStats").innerHTML =
        `<span class="chip">TIR v${esc(c.ir.ir_version)}</span>` +
        Object.entries(kindCounts).map(([k, v]) => `<span class="chip">${esc(k)}: ${v}</span>`).join("");
      $("jsonPre").innerHTML = highlightJson(JSON.stringify(c.ir, null, 2));
      $("jsonPre").scrollTop = 0;
    }

    function ensureTabRendered(tab) {
      if (renderedTabs.has(tab)) return;
      const c = DATA.cases[activeCaseIdx];
      if (tab === "dual") renderDual();
      else if (tab === "figure") renderFigure();
      else if (tab === "latex") renderLatexTab(c);
      else if (tab === "irviz") renderIRVisualizations(c);
      else if (tab === "types") renderTypes(c);
      else if (tab === "json") renderJson(c);
      renderedTabs.add(tab);
    }

    function renderActiveCase() {
      renderedTabs = new Set();
      lastRenderedCase = activeCaseIdx;
      renderBanner();
      renderSource();
      document.querySelector(".source-scroll").scrollTop = 0;
      syncRightTab();
      const c = DATA.cases[activeCaseIdx];
      clearTimeout(renderActiveCase._prefetch);
      renderActiveCase._prefetch = setTimeout(() => {
        STYLE_IDS.forEach(id => { if (id !== activeStylePreset) { const im = new Image(); im.src = figureSrc(c, id); } });
      }, 1200);
    }

    // ------------------------------------------------------------------
    // Error lab
    // ------------------------------------------------------------------
    function errorCodes() {
      return Array.from(new Set(DATA.errors.map(e => e.diagnostic.code))).sort();
    }

    function renderErrors() {
      const codes = errorCodes();
      $("errorCountBadge").textContent = `${DATA.errors.length} 类真实拦截示例`;
      const opts = [["all", `全部 ${DATA.errors.length}`]].concat(codes.map(cd => [cd, cd]));
      $("errorFilter").innerHTML = `<div class="segmented">` + opts.map(([k, l]) =>
        `<button class="seg ${errorFilter === k ? "active" : ""}" type="button" data-code="${esc(k)}">${esc(l)}</button>`
      ).join("") + `</div>`;
      const list = DATA.errors.filter(e => errorFilter === "all" || e.diagnostic.code === errorFilter);
      $("errorGrid").innerHTML = list.map(e => {
        const d = e.diagnostic;
        const lines = e.code.split("\n").map((ln, idx) =>
          `<div class="code-line"><span class="ln">${idx + 1}</span><span class="lc">${highlightLatexLine(ln) || " "}</span></div>`
        ).join("");
        return `<article class="err-card">
          <div class="err-card-head">
            <strong>${esc(e.title)}</strong>
            <span class="badge-err">${esc(d.code)} · ${esc(d.name)}</span>
          </div>
          <p class="err-note">${esc(e.note)}</p>
          <div class="code-wrap" style="padding:10px 0;">${lines}</div>
          <div class="err-diag">${esc(d.formatted || d.message)}</div>
        </article>`;
      }).join("");
    }

    // ------------------------------------------------------------------
    // Navigation, routing & state sync
    // ------------------------------------------------------------------
    function buildNav() {
      const q = $("caseSearch").value.trim().toLowerCase();
      let shown = 0;
      $("caseNav").innerHTML = DATA.cases.map((c, idx) => {
        const hay = [c.badge, c.title, c.subtitle, c.id, c.tex_path].concat(c.highlights || []).join(" ").toLowerCase();
        if (q && !hay.includes(q)) return "";
        shown += 1;
        const num = (String(c.badge).match(/\d+/) || [String(idx + 1)])[0];
        const on = activeMode === "case" && activeCaseIdx === idx;
        return `<button class="case-item ${on ? "active" : ""}" type="button" data-idx="${idx}" title="${esc(c.badge + " — " + c.title)}" ${on ? 'aria-current="page"' : ""}>
          <span class="num">${esc(num)}</span>
          <span style="min-width:0"><span class="ci-title">${esc(c.title)}</span><span class="ci-sub">${esc(c.subtitle)}</span></span>
        </button>`;
      }).join("");
      $("caseEmpty").classList.toggle("hidden", shown > 0);
      $("caseCount").textContent = q ? `${shown} / ${DATA.cases.length}` : String(DATA.cases.length);
      const codes = errorCodes();
      const range = codes.length ? (codes.length > 1 ? `${codes[0]} – ${codes[codes.length - 1]}` : codes[0]) : "";
      $("errorNav").innerHTML = `<button class="case-item err ${activeMode === "errors" ? "active" : ""}" type="button" data-kind="errors" ${activeMode === "errors" ? 'aria-current="page"' : ""}>
          <span class="num"><svg class="icon" style="width:14px;height:14px"><use href="#i-alert"/></svg></span>
          <span style="min-width:0"><span class="ci-title">静态错误拦截实验室</span><span class="ci-sub">${DATA.errors.length} 类真实诊断${range ? " · " + esc(range) : ""}</span></span>
        </button>`;
    }

    function writeHash() {
      const p = new URLSearchParams();
      if (activeMode === "errors") {
        p.set("view", "errors");
      } else {
        p.set("case", DATA.cases[activeCaseIdx].id);
        if (activeRightTab !== "dual") p.set("tab", activeRightTab);
        if (activeStylePreset !== DEFAULT_PRESET) p.set("style", activeStylePreset);
      }
      const h = "#" + p.toString();
      if (location.hash !== h) {
        try { history.replaceState(null, "", h); } catch (err) { /* file:// in some browsers */ }
      }
    }

    function readHash() {
      const p = new URLSearchParams(location.hash.replace(/^#/, ""));
      if (p.get("view") === "errors") {
        activeMode = "errors";
        return;
      }
      activeMode = "case";
      const i = DATA.cases.findIndex(c => c.id === p.get("case"));
      activeCaseIdx = i >= 0 ? i : 0;
      const t = p.get("tab");
      activeRightTab = TABS.includes(t) ? t : "dual";
      const s = p.get("style");
      activeStylePreset = s && (STYLE_IDS.includes(s) || s === COMPARE) ? s : DEFAULT_PRESET;
    }

    function syncMode() {
      buildNav();
      $("caseView").classList.toggle("hidden", activeMode !== "case");
      $("errorView").classList.toggle("hidden", activeMode !== "errors");
      if (activeMode === "case") {
        if (lastRenderedCase !== activeCaseIdx) renderActiveCase();
        else syncRightTab();
        document.title = `${DATA.cases[activeCaseIdx].badge} · ${DATA.cases[activeCaseIdx].title} — TopoDraw v2.0 Workbench`;
      } else {
        document.title = "Error Lab — TopoDraw v2.0 Workbench";
      }
      writeHash();
      const act = document.querySelector("#sidebar .case-item.active");
      if (act) act.scrollIntoView({ block: "nearest" });
    }

    function selectCase(idx) {
      const modeChanged = activeMode !== "case";
      if (idx >= DATA.cases.length) { selectErrors(); return; }
      activeMode = "case";
      activeCaseIdx = Math.max(0, Math.min(DATA.cases.length - 1, idx));
      syncMode();
      closeSidebar();
      if (modeChanged) window.scrollTo({ top: 0 });
    }

    function selectErrors() {
      const modeChanged = activeMode !== "errors";
      activeMode = "errors";
      syncMode();
      closeSidebar();
      if (modeChanged) window.scrollTo({ top: 0 });
    }

    function syncRightTab() {
      document.querySelectorAll("#viewTabs .tab").forEach(b => {
        const on = b.dataset.tab === activeRightTab;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      TABS.forEach(t => $("tab-" + t).classList.toggle("hidden", t !== activeRightTab));
      if (activeMode === "case") ensureTabRendered(activeRightTab);
      const vw = viewers[activeRightTab];
      if (vw) requestAnimationFrame(vw.sync);
      writeHash();
    }

    function setRightTab(tab) {
      if (!TABS.includes(tab)) return;
      activeRightTab = tab;
      syncRightTab();
    }

    function setStyle(preset, announce) {
      if (preset === activeStylePreset) return;
      const wasCompare = activeStylePreset === COMPARE;
      activeStylePreset = preset;
      if (activeRightTab === "dual") {
        renderDual({ keepView: !wasCompare && preset !== COMPARE, figureOnly: true });
        renderedTabs.delete("figure");
      } else if (activeRightTab === "figure") {
        renderFigure({ keepView: !wasCompare && preset !== COMPARE });
        renderedTabs.delete("dual");
      } else {
        renderedTabs.delete("figure");
        renderedTabs.delete("dual");
      }
      renderSource();
      writeHash();
      if (announce) {
        const m = styleMeta(preset);
        toast(preset === COMPARE ? "并排对比所有风格" : `风格：${m ? m.label : preset}`);
      }
    }

    function cycleStyle(dir) {
      if (!STYLE_IDS.length) return;
      let i = STYLE_IDS.indexOf(activeStylePreset);
      if (i < 0) i = 0;
      const next = STYLE_IDS[(i + dir + STYLE_IDS.length) % STYLE_IDS.length];
      if (activeRightTab !== "figure" && activeRightTab !== "dual") setRightTab("dual");
      setStyle(next, true);
    }

    function setSourceCollapsed(collapsed) {
      $("splitGrid").classList.toggle("source-collapsed", collapsed);
      $("toggleSourceLabel").textContent = collapsed ? "显示源码" : "隐藏源码";
      try { localStorage.setItem("topodraw-source-collapsed", collapsed ? "1" : "0"); } catch (err) { /* ignore */ }
      Object.values(viewers).forEach(vw => requestAnimationFrame(vw.sync));
    }

    function applyTheme(t) {
      document.documentElement.setAttribute("data-theme", t);
      $("themeIcon").setAttribute("href", t === "dark" ? "#i-sun" : "#i-moon");
    }

    function toggleTheme() {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try { localStorage.setItem("topodraw-theme", next); } catch (err) { /* ignore */ }
    }

    function toggleFullscreen() {
      if (document.fullscreenElement) {
        document.exitFullscreen();
        return;
      }
      if (activeMode !== "case") return;
      if (activeRightTab !== "figure" && activeRightTab !== "dual") setRightTab("dual");
      const el = activeRightTab === "figure" ? $("figureShell") : $("dualShell");
      if (el && el.requestFullscreen) el.requestFullscreen().catch(() => toast("当前浏览器不支持全屏"));
      else toast("当前浏览器不支持全屏");
    }

    function openSidebar() { document.body.classList.add("sidebar-open"); }
    function closeSidebar() { document.body.classList.remove("sidebar-open"); }
    function isMobile() { return window.matchMedia("(max-width: 960px)").matches; }
    function openHelp() { $("helpModal").classList.remove("hidden"); $("helpClose").focus(); }
    function closeHelp() { $("helpModal").classList.add("hidden"); }

    // ------------------------------------------------------------------
    // Event wiring
    // ------------------------------------------------------------------
    $("caseNav").addEventListener("click", (e) => {
      const btn = e.target.closest(".case-item");
      if (btn) selectCase(Number(btn.dataset.idx));
    });
    $("errorNav").addEventListener("click", (e) => {
      if (e.target.closest(".case-item")) selectErrors();
    });
    $("caseSearch").addEventListener("input", buildNav);
    $("caseSearch").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        const first = $("caseNav").querySelector(".case-item");
        if (first) { selectCase(Number(first.dataset.idx)); $("caseSearch").blur(); }
      }
    });
    $("brandLink").addEventListener("click", (e) => { e.preventDefault(); selectCase(0); });
    $("prevCaseBtn").addEventListener("click", () => selectCase(activeCaseIdx - 1));
    $("nextCaseBtn").addEventListener("click", () => selectCase(activeCaseIdx + 1));
    $("toggleSourceBtn").addEventListener("click", () => setSourceCollapsed(!$("splitGrid").classList.contains("source-collapsed")));

    document.querySelectorAll("#viewTabs .tab").forEach(btn => {
      btn.addEventListener("click", () => setRightTab(btn.dataset.tab));
    });
    document.querySelectorAll("#sourceTabs .tab").forEach(btn => {
      btn.addEventListener("click", () => { activeSourceTab = btn.dataset.src; syncSourceTab(); });
    });
    $("styleSwitcher").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-preset]");
      if (btn) setStyle(btn.dataset.preset);
    });
    $("dualStyleSwitcher").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-preset]");
      if (btn) setStyle(btn.dataset.preset);
    });
    $("figureContent").addEventListener("click", (e) => {
      const card = e.target.closest(".compare-card");
      if (card) setStyle(card.dataset.preset);
    });
    $("dualFigureSlot").addEventListener("click", (e) => {
      const card = e.target.closest(".compare-card");
      if (card) setStyle(card.dataset.preset);
    });
    document.querySelectorAll("[data-jump-tab]").forEach(btn => {
      btn.addEventListener("click", () => setRightTab(btn.dataset.jumpTab));
    });
    document.querySelectorAll("[data-zoom-act]").forEach(btn => {
      btn.addEventListener("click", () => {
        const vw = viewers[btn.dataset.viewer];
        const act = btn.dataset.zoomAct;
        if (act === "in") vw.zoomIn();
        else if (act === "out") vw.zoomOut();
        else vw.fit();
      });
    });
    $("fullscreenBtn").addEventListener("click", toggleFullscreen);
    $("dualFullscreenBtn").addEventListener("click", toggleFullscreen);
    document.addEventListener("fullscreenchange", () => {
      requestAnimationFrame(() => { dualViewer.sync(); figViewer.sync(); });
    });
    $("errorFilter").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-code]");
      if (btn) { errorFilter = btn.dataset.code; renderErrors(); }
    });

    $("copySourceBtn").addEventListener("click", () => {
      if (activeSourceTab === "style") {
        const info = currentStyleInfo();
        copyText(info.source, "样式表");
      } else {
        copyText(DATA.cases[activeCaseIdx].source, "LaTeX 源码");
      }
    });
    $("copyJsonBtn").addEventListener("click", () => copyText(JSON.stringify(DATA.cases[activeCaseIdx].ir, null, 2), "TIR JSON"));
    $("copyCmdBtn").addEventListener("click", () => copyText($("serveCmd").textContent, "命令"));
    $("themeBtn").addEventListener("click", toggleTheme);
    $("helpBtn").addEventListener("click", openHelp);
    $("helpClose").addEventListener("click", closeHelp);
    $("helpModal").addEventListener("click", (e) => { if (e.target === $("helpModal")) closeHelp(); });
    $("menuBtn").addEventListener("click", () => {
      if (document.body.classList.contains("sidebar-open")) closeSidebar(); else openSidebar();
    });
    $("scrim").addEventListener("click", closeSidebar);

    window.addEventListener("hashchange", () => {
      const prevStyle = activeStylePreset;
      readHash();
      if (activeMode === "case" && prevStyle !== activeStylePreset) lastRenderedCase = -1;
      syncMode();
    });

    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      const onChange = (ev) => {
        let saved = null;
        try { saved = localStorage.getItem("topodraw-theme"); } catch (err) { /* ignore */ }
        if (!saved) applyTheme(ev.matches ? "dark" : "light");
      };
      if (mq.addEventListener) mq.addEventListener("change", onChange);
    }

    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName || "").toLowerCase();
      const typing = tag === "input" || tag === "textarea" || (e.target && e.target.isContentEditable);
      if (e.key === "Escape") {
        if (!$("helpModal").classList.contains("hidden")) { closeHelp(); return; }
        if (document.body.classList.contains("sidebar-open")) { closeSidebar(); return; }
        if (typing) { e.target.blur(); return; }
        return;
      }
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (k === "/") {
        e.preventDefault();
        if (isMobile()) openSidebar();
        $("caseSearch").focus();
        $("caseSearch").select();
        return;
      }
      if (k === "?") { openHelp(); return; }
      if (k === "t" || k === "T") { toggleTheme(); return; }
      if (activeMode === "errors") {
        if (k === "ArrowLeft") { e.preventDefault(); selectCase(DATA.cases.length - 1); }
        return;
      }
      if (k === "ArrowLeft" || k === "ArrowRight") {
        e.preventDefault();
        selectCase(activeCaseIdx + (k === "ArrowRight" ? 1 : -1));
      } else if (/^[1-6]$/.test(k)) {
        setRightTab(TABS[Number(k) - 1]);
      } else if (k === "[" || k === "]") {
        cycleStyle(k === "]" ? 1 : -1);
      } else if (k === "f" || k === "F") {
        toggleFullscreen();
      } else if (k === "s" || k === "S") {
        setSourceCollapsed(!$("splitGrid").classList.contains("source-collapsed"));
      } else if (k === "+" || k === "=" || k === "-" || k === "_" || k === "0") {
        const vw = viewers[activeRightTab];
        if (!vw || vw.disabled) return;
        e.preventDefault();
        if (k === "0") vw.fit();
        else if (k === "-" || k === "_") vw.zoomOut();
        else vw.zoomIn();
      }
    });

    // ------------------------------------------------------------------
    // Boot
    // ------------------------------------------------------------------
    applyTheme(document.documentElement.getAttribute("data-theme") || "light");
    if (!DATA.has_full_pdf) $("fullPdfLink").classList.add("hidden");
    if (!DATA.has_render_pdf) $("renderPdfLink").classList.add("hidden");
    let savedCollapsed = false;
    try { savedCollapsed = localStorage.getItem("topodraw-source-collapsed") === "1"; } catch (err) { /* ignore */ }
    setSourceCollapsed(savedCollapsed);
    readHash();
    renderErrors();
    syncMode();
  </script>
</body>
</html>
"""


def write_workbench_html(payload: Dict[str, Any]) -> Path:
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)
    out = PREVIEW_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build TopoDraw v2.0 visual preview workbench (SVGs, source/render PDFs, and HTML)"
    )
    parser.add_argument(
        "--stage",
        choices=["all", "prep", "latex", "render"],
        default="all",
        help="Run all stages (default), or split prep / pdflatex / rasterize+html",
    )
    args = parser.parse_args(argv)

    if args.stage in ("all", "prep"):
        wrappers = prepare_tex_wrappers()
        print(f"[prep] Prepared {len(wrappers)} standalone LaTeX wrappers in {TEX_TMP_DIR}")

    if args.stage in ("all", "latex"):
        run_pdflatex_all()
        print(f"[latex] Compiled demo_source_mode.pdf and {len(EXAMPLES)} standalone case PDFs")

    if args.stage in ("all", "render"):
        images = rasterize_pdfs()
        payload = compile_payload(images)
        out = write_workbench_html(payload)
        print(f"[render] Rendered {sum(len(v) for v in images.values())} PNG(s) and wrote {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
