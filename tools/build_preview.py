"""Build the TopoDraw v1.0 Stage-1 Visual Workbench (preview/index.html).

Compiles all example .tex files through:
  1. TopoDraw Stage-1 front-end compiler (parser -> static type checker -> TIR v1.0 JSON)
  2. LaTeX `mode=source` compilation (pdflatex -> tightly cropped PNGs + full demo_source_mode.pdf)
  3. Curated Stage-1 static error diagnostics (E101 - E301)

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
from topodraw.renderer import export_svg, render_ir_figure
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
        badge="Case 1",
        title="Farb-Margalit Σ_{2,1} Dehn Twist",
        subtitle="裤子分解图 (3 Pants, 4 Seams, 1 Cuff) + 右手 Dehn 扭转 Dehn-Thurston 坐标更新",
        tex_file="case1_dehn_twist.tex",
        style_file=None,
        highlights=[
            "OrientableSurface χ = -3 (g=2, b=1)",
            "PantsDecompositionGraph (3 pants, 4 seams, 1 open boundary)",
            "Dehn-Thurston update: (m=1, t=0) → (m=1, t=1) + Geodesic relax",
            "1x2 multi-panel topofigure (style-agnostic)",
        ],
    ),
    ExampleSpec(
        id="case2",
        badge="Case 2",
        title="Klein Bottle Immersion & Complement Spine",
        subtitle="基本多边形粘合 (SignHalfEdgeMesh) + R³ 8字形沉浸自交圆 + 双分量补空间骨架与 Solomon 环链化简",
        tex_file="case2_klein_complement.tex",
        style_file=None,
        highlights=[
            "NonOrientableSurface via Polygon<a, b, a, b⁻¹> (2 orientation flips, χ = 0)",
            "Figure-8 immersion with DoubleCurve self-intersection locus Γ",
            "R³ complement spine G = C_in ⊔ C_ext (|lk| = 2) with 3D crossing gaps",
            "Reidemeister I simplification: 5 crossings → Solomon's link 4_1^2 (c = 4)",
        ],
    ),
    ExampleSpec(
        id="case3",
        badge="Case 3",
        title="Shaded Torus Geodesic Triangulation",
        subtitle="平直环面 3×6 六正则商格三角剖分 (V=18, E=54, F=36) + SL(2,Z) 剪切与本征测地松弛",
        tex_file="case3_torus_triangulation.tex",
        style_file=None,
        highlights=[
            "Standard R³ torus embedding (χ = 0)",
            "LatticeQuotient 3×6, shear=1 → period matrix [[1, 1], [0, 1]]",
            "108 half-edges, every vertex degree = 6, intrinsic_uv coords",
            "Zero visual params in source — freely switches across all global presets",
        ],
    ),
    ExampleSpec(
        id="case4",
        badge="Case 4 · New",
        title="Genus-3 Multi-Boundary MCG & Connected Sum",
        subtitle="高亏格带边界曲面 Σ_{3,2} + 连通和 T²#T²#T² + 显式静态类型注解 + 高次/逆向 Dehn 扭转抵消",
        tex_file="case4_higher_genus_mcg.tex",
        style_file=None,
        highlights=[
            "Σ_{3,2} (χ = -6: 6 pants, 8 seams, 2 cuffs) & T²#T²#T² (χ = -4: 4 pants, 6 seams)",
            "Explicit static type annotations (: Surface, : TwoSidedCurve, : SimpleClosedCurve)",
            "Waist separating curves ω₁, ω₂ and dual boundary cuffs δ₁, δ₂",
            "Multi-power & inverse twists: T³ → t=+3, T⁻² → t=-2, T⁻¹(T³) → t=+2",
        ],
    ),
    ExampleSpec(
        id="case5",
        badge="Case 5 · New",
        title="Non-Orientable Immersions & Fundamental Polygons",
        subtitle="RP² Boy 曲面（双重点曲线 + 三重点）vs 经典克莱因瓶（RP²#RP²）vs Dyck 曲面六边形与亏格 2 八边形",
        tex_file="case5_nonorientable_immersions.tex",
        style_file=None,
        highlights=[
            "RP² Boy's surface immersion: DoubleCurve + TriplePoint self-intersection loci",
            "Algebraic connected sum RP² # RP² → classic bottle immersion & complement spine",
            "Dyck's surface N_{3,0} 6-gon (6 orientation flips, χ = -1) vs Σ₂ 8-gon (0 flips, χ = -2)",
            "Color-coded dual complement spine C_in ⊔ C_ext across all built-in styles",
        ],
    ),
    ExampleSpec(
        id="case6",
        badge="Case 6",
        title="Multi-Panel SL(2,Z) Sheared Torus Lattices",
        subtitle="双面板对比正/负 Dehn 剪切商格 (4×8 s=2 vs 3×5 s=-1) 与全 0/1/2 骨架抽取",
        tex_file="case6_torus_sheared_lattices.tex",
        style_file=None,
        highlights=[
            "Panel 1: 4×8 shear=2 (V=32, E=96, F=64, 192 half-edges)",
            "Panel 2: 3×5 shear=-1, diag=neg (V=15, E=45, F=30, 90 half-edges)",
            "Full 0/1/2-skeleton extraction via Vertices, Edges, and Faces",
            "Shared host manifold M — switchable across modern_shaded / immersion_xray / hatcher_bw",
        ],
    ),
    ExampleSpec(
        id="case7",
        badge="Case 7 · 1D",
        title="Prime Knots (3₁, 4₁, 5₂) & Planar Diagrams",
        subtitle="一维素纽结 S¹ ↪ R³ 嵌入（三叶结、八字结、三扭结）+ 3D 体积管渲染 vs 黑白白缝 HLR + Reidemeister-I 化简",
        tex_file="case7_prime_knots.tex",
        style_file=None,
        highlights=[
            "1D Prime Knots: 3₁ (|det|=3), 4₁ (hyperbolic, |det|=5), 5₂ (|det|=7)",
            "Reidemeister I kink removal: crossing number 4 → 3 in TIR PD-Code",
            "Style decoupling: 3D glossy volumetric tubes ↔ translucent X-ray ↔ B/W HLR white-gaps",
            "2x2 multi-panel figure with dual minimal planar knot diagrams (3₁ vs. 4₁)",
        ],
    ),
    ExampleSpec(
        id="case8",
        badge="Case 8 · 1D",
        title="Torus Knots T(p,q) ⊂ T² & Cinquefoil 5₁",
        subtitle="曲面与一维纽结的桥梁：环面上的互素 (p,q) 简单闭曲线 T(2,3) 与 T(3,4)=8₁₉ + 独立五叶结 T(2,5) 平面图",
        tex_file="case8_torus_knots.tex",
        style_file=None,
        highlights=[
            "Exact (p,q) torus curves via \\Curve(M, 2, 3) & \\Curve(M, 3, 4) with gcd(p,q)=1 check",
            "Frosted-glass translucent T² host showing front solid & back dashed strands",
            "Non-alternating torus knot T(3,4) = 8₁₉ (c=8, g=3) & cinquefoil T(2,5) = 5₁ (c=5)",
            "Zero-3D TIR invariants: Seifert genus g=(p-1)(q-1)/2 & PD-Code",
        ],
    ),
    ExampleSpec(
        id="case9",
        badge="Case 9 · 1D",
        title="Classic Multi-Component Links (Hopf, Whitehead, Borromean)",
        subtitle="多分支一维闭流形 S¹ ⊔ S¹ 与 S¹ ⊔ S¹ ⊔ S¹ 嵌入 R³：霍普夫环链、怀特海德环链与布鲁尼安博罗梅安环",
        tex_file="case9_classic_links.tex",
        style_file=None,
        highlights=[
            "Static component-count verification for S¹ ⊔ S¹ (2 comps) & S¹ ⊔ S¹ ⊔ S¹ (3 comps)",
            "Hopf 2₁² (lk=1, |det|=2), Whitehead 5₁² (lk=0, non-split, |det|=8)",
            "Borromean Rings 6₂³ (Brunnian: pairwise lk=0, collectively inseparable, |det|=16)",
            "Per-component volumetric tube colors (sapphire / terracotta / emerald) ↔ pure B/W HLR",
        ],
    ),
    ExampleSpec(
        id="case10",
        badge="Case 10 · 1D",
        title="Artin Braids B₃, Braid Closure & Square vs. Granny Knot",
        subtitle="Artin 辫群 B₃ 生成元词 σ₁σ₂⁻¹σ₁σ₂⁻¹、Alexander 闭辫 4₁、镜像对称与一维连通和（方结 vs 奶奶结）",
        tex_file="case10_braids_and_composite_knots.tex",
        style_file=None,
        highlights=[
            "Artin braid β = σ₁σ₂⁻¹σ₁σ₂⁻¹ ∈ B₃: static generator range & 3-cycle permutation analysis",
            "Alexander braid closure β̂ ≅ 4₁ (statically inferred as 1-component Knot)",
            "1D Connected sum & mirror: Square Knot 3₁ # 3̄₁ (amphichiral, w=0, ribbon slice)",
            "Granny Knot 3₁ # 3₁ (chiral, w=+6, |det|=9) with seamless 3D Hermite bridge",
        ],
    ),
    ExampleSpec(
        id="case11",
        badge="Case 11 · 3D",
        title="Link Complement Retracts: Unlinked vs. Linked Circles in R³",
        subtitle="双面板对比 R³\\(A∪B) 的形变收缩：非环链 A, B 收缩至 S¹∨S¹∨S²∨S² (π₁ ≅ Z*Z) vs 霍普夫环链 A, B 收缩至 S²∨(S¹×S¹) (π₁ ≅ Z×Z)",
        tex_file="case11_link_complement_retracts.tex",
        style_file=None,
        highlights=[
            "Unlinked A ∪ B: R³ \\ (A ∪ B) ≃ S¹ ∨ S¹ ∨ S² ∨ S² (χ = 1, π₁ ≅ Z * Z) at exact wedge point x₀",
            "Linked A ∪ B (Hopf): R³ \\ (A ∪ B) ≃ S² ∨ (S¹ × S¹) (χ = 1, π₁ ≅ Z × Z) with exact S² ∩ T² = {x₀}",
            "Static homotopy verification via \\DeformationRetract(U, target) (catches mismatched retracts with E213)",
            "Original 3D horizontal-ring / vertical-bouquet & horizontal-torus layout across all 3 global presets",
        ],
    ),
    ExampleSpec(
        id="case12",
        badge="Case 12 · Cover",
        title="5-Sheeted Cyclic Covering Space p: Σ₁₁ → Σ₃",
        subtitle="C₅ 旋转对称高亏格覆盖曲面（黎曼–赫尔维茨 g = 1 + 5(3−1) = 11）、5 条原像提升圆 C₁…C₅ 与无框竖直映射箭头 p",
        tex_file="case12_cyclic_covering.tex",
        style_file=None,
        highlights=[
            "Riemann-Hurwitz static inference: Cover[sheets=5](Σ₃, C) → Σ₁₁ (g=11, χ=-20)",
            "C₅-symmetric implicit SDF surface (1 central hub + 5 radial 2-handle arms)",
            "Exact ray-marched preimage lifts C₁, …, C₅ = p⁻¹(C) with front-solid / back-dashed HLR",
            "Frameless 2x1 diagram layout with adaptive row heights and downward projection arrow p",
        ],
    ),
    ExampleSpec(
        id="case13",
        badge="Case 13 · CW",
        title="CW Homotopy Equivalence Sequence X → Y ← Z → W",
        subtitle="环面粘接 4 个经圆盘 (X) → 压扁圆盘得 4 球环 (Y) ← 4 球链附 1-胞腔弧 (Z) → 楔和 (⋁₄ S²) ∨ S¹ (W)，全程 χ = 4",
        tex_file="case13_cw_homotopy_sequence.tex",
        style_file=None,
        highlights=[
            "Unified Euler characteristic verification: χ(X) = χ(Y) = χ(Z) = χ(W) = 4",
            "Cell attachment \\Attach, quotient \\Quotient, and wedge sum S² ∨ S² ∨ S² ∨ S² ∨ S¹",
            "3-state external opaque masking in Y (front spheres cleanly cull rear sphere equators)",
            "Frameless 1x4 diagram with bidirectional arrows (X → Y ← Z → W) and math captions",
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
        "note": "v1.0 强制写作 \\Dehn_{\\alpha}(\\beta)，但在 mode=source 中仍原样排版为 T_α(β)",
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
        "note": "3 股辫群 B₃ 仅有生成元 σ₁ 与 σ₂，出现 σ₃ 在静态词法/拓扑分析期立即报错",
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
        "title": "环链嵌入分支数不匹配 (E212)",
        "expected": "E212",
        "note": "博罗梅安环需要 3 个 S¹ 分支，传入 S¹ ⊔ S¹（仅 2 个分支）被编译期拦截",
        "code": (
            "\\begin{topodraw}\n"
            "  C \\coloneqq \\mathbb{S}^1 \\sqcup \\mathbb{S}^1 \\\\\n"
            "  L \\coloneqq \\Embed[link=borromean](C, \\mathbb{R}^3)\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "循环覆盖基曲面亏格不足 g < 2 (E200)",
        "expected": "E200",
        "note": "\\Cover[sheets=n] 构造高亏格对称星形循环覆盖要求闭可定向基曲面满足 g ≥ 2，环面 T² (g=1) 在编译期被拦截",
        "code": "\\begin{topodraw}\n  \\widetilde{T} \\coloneqq \\Cover[sheets=3](\\mathbb{T}^2)\n\\end{topodraw}",
    },
    {
        "title": "覆盖提升页码越界 (E206)",
        "expected": "E206",
        "note": "3 叶循环覆盖仅有第 1..3 条提升曲线，\\Lift 请求第 4 页在静态检查阶段被立即拦截",
        "code": (
            "\\begin{topodraw}\n"
            "  S \\coloneqq \\Sigma_3 \\\\\n"
            "  C \\coloneqq \\Meridian(S, 3) \\\\\n"
            "  \\widetilde{S} \\coloneqq \\Cover[sheets=3](S, C) \\\\\n"
            "  C_4 \\coloneqq \\Lift(\\widetilde{S}, C, 4)\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "补空间形变收缩同伦型不匹配 (E213)",
        "expected": "E213",
        "note": "霍普夫环链的补空间形变收缩为 S² ∨ (S¹ × S¹)（π₁ ≅ Z×Z），声明其收缩为非环链的 S¹ ∨ S¹ ∨ S² ∨ S² 在编译期被拦截",
        "code": (
            "\\begin{topodraw}\n"
            "  L \\coloneqq \\Embed[link=hopf](\\mathbb{S}^1 \\sqcup \\mathbb{S}^1, \\mathbb{R}^3) \\\\\n"
            "  U \\coloneqq \\mathbb{R}^3 \\setminus L \\\\\n"
            "  R \\coloneqq \\DeformationRetract(U, \\mathbb{S}^1 \\vee \\mathbb{S}^1 \\vee \\mathbb{S}^2 \\vee \\mathbb{S}^2)\n"
            "\\end{topodraw}"
        ),
    },
    {
        "title": "拓扑源码中混入视觉样式参数 (E301)",
        "expected": "E301",
        "note": "严格执行语义与样式分离，禁止在 topodraw 环境中写 color / stroke / width 等属性",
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


def compile_payload(rendered_images: Dict[str, List[str]]) -> Dict[str, Any]:
    cases_data: List[Dict[str, Any]] = []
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
  <title>TopoDraw v1.1 — Full-Stack LaTeX Topology Compiler & Vector Renderer Workbench</title>
  <style>
    :root {
      --bg: #f6f8fb;
      --surface: #ffffff;
      --surface-alt: #f0f4f9;
      --border: #dce3ee;
      --text: #152238;
      --muted: #5a6a85;
      --accent: #1d4ed8;
      --accent-soft: #e8f0fe;
      --accent-text: #1e40af;
      --code-bg: #0f172a;
      --code-fg: #e2e8f0;
      --ok-bg: #ecfdf5;
      --ok-fg: #047857;
      --ok-border: #a7f3d0;
      --err-bg: #fef2f2;
      --err-fg: #b91c1c;
      --err-border: #fecaca;
      --warn-bg: #fffbeb;
      --warn-fg: #b45309;
      --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
    }
    [data-theme="dark"] {
      --bg: #0b1120;
      --surface: #111827;
      --surface-alt: #1e293b;
      --border: #263349;
      --text: #e5ecf6;
      --muted: #94a3b8;
      --accent: #60a5fa;
      --accent-soft: rgba(59, 130, 246, 0.16);
      --accent-text: #93c5fd;
      --code-bg: #090e1a;
      --code-fg: #e2e8f0;
      --ok-bg: rgba(16, 185, 129, 0.14);
      --ok-fg: #6ee7b7;
      --ok-border: rgba(16, 185, 129, 0.35);
      --err-bg: rgba(239, 68, 68, 0.14);
      --err-fg: #fca5a5;
      --err-border: rgba(239, 68, 68, 0.35);
      --warn-bg: rgba(245, 158, 11, 0.14);
      --warn-fg: #fcd34d;
      --shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand-logo {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      background: linear-gradient(135deg, #1d4ed8, #0ea5e9);
      color: #fff;
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 16px;
      letter-spacing: -0.5px;
    }
    .brand h1 {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
    }
    .brand p {
      margin: 0;
      font-size: 12px;
      color: var(--muted);
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .btn {
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      padding: 6px 12px;
      border-radius: 7px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s ease;
    }
    .btn:hover { border-color: var(--accent); color: var(--accent); }
    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }
    .btn-primary:hover { opacity: 0.92; color: #fff; }
    .case-nav {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 8px 20px;
      display: flex;
      gap: 8px;
      overflow-x: auto;
      align-items: center;
    }
    .case-tab {
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      padding: 7px 12px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 12.5px;
      font-weight: 600;
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s ease;
    }
    .case-tab:hover { border-color: var(--accent); color: var(--text); }
    .case-tab.active {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent-text);
    }
    .case-tab.error-tab.active {
      background: var(--err-bg);
      border-color: var(--err-fg);
      color: var(--err-fg);
    }
    .pill {
      font-size: 10.5px;
      padding: 1px 6px;
      border-radius: 999px;
      background: var(--surface-alt);
      color: var(--muted);
      font-weight: 700;
    }
    .case-tab.active .pill {
      background: var(--accent);
      color: #fff;
    }
    main {
      max-width: 1640px;
      margin: 0 auto;
      padding: 16px 20px 32px;
    }
    .case-banner {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
      margin-bottom: 14px;
      box-shadow: var(--shadow);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
    }
    .case-banner h2 {
      margin: 0 0 4px;
      font-size: 18px;
    }
    .case-banner .subtitle {
      margin: 0;
      font-size: 13px;
      color: var(--muted);
    }
    .highlights {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 10px;
    }
    .chip {
      font-size: 11.5px;
      padding: 3px 9px;
      border-radius: 6px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--text);
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    }
    .split-grid {
      display: grid;
      grid-template-columns: minmax(380px, 1fr) minmax(420px, 1.15fr);
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 1080px) {
      .split-grid { grid-template-columns: 1fr; }
    }
    .pane {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .pane-header {
      padding: 10px 14px;
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .pane-title {
      font-size: 13px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .code-wrap {
      background: var(--code-bg);
      color: var(--code-fg);
      overflow-x: auto;
      padding: 14px 0;
      font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
      font-size: 12.5px;
      line-height: 1.62;
    }
    .code-line {
      display: flex;
      padding: 0 14px;
    }
    .code-line:hover { background: rgba(148, 163, 184, 0.08); }
    .ln {
      user-select: none;
      width: 34px;
      flex: 0 0 34px;
      text-align: right;
      padding-right: 12px;
      color: #64748b;
    }
    .lc { white-space: pre; }
    .tok-comment { color: #64748b; font-style: italic; }
    .tok-env { color: #38bdf8; font-weight: 600; }
    .tok-op { color: #c084fc; font-weight: 600; }
    .tok-view { color: #fbbf24; font-weight: 600; }
    .tok-type { color: #34d399; }
    .tok-sym { color: #f472b6; }
    .tok-opt { color: #93c5fd; }
    .view-tabs {
      display: flex;
      gap: 4px;
      flex-wrap: wrap;
    }
    .vtab {
      border: 1px solid transparent;
      background: transparent;
      color: var(--muted);
      padding: 5px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .vtab:hover { color: var(--text); background: var(--surface); }
    .vtab.active {
      background: var(--surface);
      border-color: var(--border);
      color: var(--accent);
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    }
    .pane-body {
      padding: 16px;
    }
    .latex-stage {
      background: #e9eef5;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      overflow: auto;
      text-align: center;
    }
    [data-theme="dark"] .latex-stage {
      background: #1b2436;
    }
    .latex-stage img {
      height: auto;
      background: #ffffff;
      border-radius: 6px;
      box-shadow: 0 4px 18px rgba(15, 23, 42, 0.16);
      transition: width 0.15s ease;
    }
    .zoom-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
      font-size: 12px;
      color: var(--muted);
      gap: 8px;
      flex-wrap: wrap;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
    }
    th {
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      background: var(--surface-alt);
    }
    td.mono { font-family: "Cascadia Code", Consolas, monospace; font-size: 12px; }
    .badge-ok {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      background: var(--ok-bg);
      color: var(--ok-fg);
      border: 1px solid var(--ok-border);
    }
    .badge-warn {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      background: var(--warn-bg);
      color: var(--warn-fg);
    }
    .badge-err {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      background: var(--err-bg);
      color: var(--err-fg);
      border: 1px solid var(--err-border);
    }
    .ir-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      margin-bottom: 14px;
      background: var(--surface);
    }
    .ir-card h4 {
      margin: 0 0 6px;
      font-size: 13.5px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .ir-card p.desc {
      margin: 0 0 10px;
      font-size: 12px;
      color: var(--muted);
    }
    .svg-box {
      width: 100%;
      overflow-x: auto;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      display: flex;
      justify-content: center;
    }
    .json-pre {
      background: var(--code-bg);
      color: var(--code-fg);
      padding: 14px;
      border-radius: 8px;
      overflow: auto;
      max-height: 620px;
      font-family: "Cascadia Code", Consolas, monospace;
      font-size: 12px;
      line-height: 1.5;
      margin: 0;
    }
    .style-drawer {
      border-top: 1px solid var(--border);
    }
    .style-drawer summary {
      padding: 10px 14px;
      background: var(--surface-alt);
      cursor: pointer;
      font-size: 12.5px;
      font-weight: 700;
      color: var(--text);
      list-style: none;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .error-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(460px, 1fr));
      gap: 14px;
    }
    @media (max-width: 600px) {
      .error-grid { grid-template-columns: 1fr; }
    }
    .err-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      box-shadow: var(--shadow);
    }
    .err-card-head {
      padding: 10px 14px;
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .err-diag {
      margin: 12px 14px 14px;
      padding: 10px 12px;
      border-radius: 8px;
      background: var(--err-bg);
      border: 1px solid var(--err-border);
      color: var(--err-fg);
      font-family: "Cascadia Code", Consolas, monospace;
      font-size: 12px;
      white-space: pre-wrap;
    }
    .hidden { display: none !important; }
    .cmd-hint {
      font-family: "Cascadia Code", Consolas, monospace;
      font-size: 11.5px;
      color: var(--muted);
      background: var(--surface-alt);
      padding: 4px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-logo">TD</div>
      <div>
        <h1>TopoDraw v1.1 · 全栈几何拓扑绘图工作台 (Stage 1 + 2 + 3)</h1>
        <p>左侧查看 LaTeX 源码与样式表 · 右侧直接查看渲染出的矢量拓扑图、一键切换风格、mode=source 排版、静态类型检查与零三维 TIR</p>
      </div>
    </div>
    <div class="header-actions">
      <span class="cmd-hint">实时编辑出图：.\.venv\Scripts\python.exe -m topodraw.cli serve --open</span>
      <a id="renderPdfLink" class="btn btn-primary" href="demo_render_mode.pdf" target="_blank">打开真图论文 PDF (mode=render)</a>
      <a id="fullPdfLink" class="btn" href="demo_source_mode.pdf" target="_blank">公式源码 PDF (mode=source)</a>
      <button id="themeBtn" class="btn" type="button">切换深色/浅色</button>
    </div>
  </header>

  <nav id="caseNav" class="case-nav"></nav>

  <main>
    <div id="caseView">
      <div class="case-banner">
        <div>
          <h2 id="caseTitle"></h2>
          <p id="caseSubtitle" class="subtitle"></p>
          <div id="caseHighlights" class="highlights"></div>
        </div>
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <span id="caseStatus" class="badge-ok"></span>
          <span id="casePath" class="cmd-hint"></span>
        </div>
      </div>

      <div class="split-grid">
        <!-- Left Pane: LaTeX Source + Optional Stylesheet -->
        <section class="pane">
          <div class="pane-header">
            <div class="pane-title">
              <span>LaTeX 源码</span>
              <span id="sourceFileTag" class="pill"></span>
            </div>
            <button id="copySourceBtn" class="btn" type="button">复制源码</button>
          </div>
          <div id="sourceCode" class="code-wrap"></div>
          <details id="styleDrawer" class="style-drawer hidden" open>
            <summary>
              <span id="styleDrawerTitle"></span>
              <span id="stylePresetBadge" class="badge-ok"></span>
            </summary>
            <div id="styleCode" class="code-wrap"></div>
          </details>
        </section>

        <!-- Right Pane: Synchronized Output Views -->
        <section class="pane">
          <div class="pane-header">
            <div class="view-tabs" id="viewTabs">
              <button class="vtab active" data-tab="figure">渲染拓扑图 (SVG / PDF)</button>
              <button class="vtab" data-tab="latex">公式排版 (mode=source)</button>
              <button class="vtab" data-tab="irviz">TIR 组合结构图</button>
              <button class="vtab" data-tab="types">静态类型检查</button>
              <button class="vtab" data-tab="json">TIR JSON</button>
            </div>
            <button id="copyJsonBtn" class="btn hidden" type="button">复制 JSON</button>
          </div>

          <div class="pane-body">
            <div id="tab-figure">
              <div class="zoom-bar">
                <span id="figureCaption">全局默认风格渲染输出 · 任意图均可在所有内置风格间零修改切换</span>
                <div style="display:flex; gap:6px; flex-wrap:wrap; align-items:center;">
                  <div id="styleSwitcher" class="view-tabs" style="gap:4px;"></div>
                  <a id="openSvgLink" class="btn" href="#" target="_blank">单独打开 SVG</a>
                </div>
              </div>
              <div id="figureStage" class="latex-stage"></div>
            </div>

            <div id="tab-latex" class="hidden">
              <div class="zoom-bar">
                <span>由 TeX Live 2025 <code>pdflatex</code> + <code>topodraw.sty [mode=source]</code> 实际编译生成</span>
                <div style="display:flex; gap:6px;">
                  <button class="btn zoom-btn" data-zoom="100%">适应宽度</button>
                  <button class="btn zoom-btn" data-zoom="130%">放大 130%</button>
                </div>
              </div>
              <div id="latexStage" class="latex-stage"></div>
            </div>

            <div id="tab-irviz" class="hidden"></div>

            <div id="tab-types" class="hidden">
              <div style="overflow-x:auto;">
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
              <div id="irStats" class="highlights" style="margin-top:0; margin-bottom:10px;"></div>
              <pre id="jsonPre" class="json-pre"></pre>
            </div>
          </div>
        </section>
      </div>
    </div>

    <div id="errorView" class="hidden">
      <div class="case-banner">
        <div>
          <h2>Stage 1 静态拓扑错误拦截实验室（E101 – E301）</h2>
          <p class="subtitle">以下每一条错误均由当前仓库的 <code>topodraw</code> 编译器现场运行捕获：在进入任何 3D 几何计算之前，直接拦截非法拓扑构造、越界手术或样式泄漏。</p>
        </div>
        <span class="badge-err">12 类真实拦截示例</span>
      </div>
      <div id="errorGrid" class="error-grid"></div>
    </div>
  </main>

  <script>
    const DATA = __PAYLOAD_JSON__;

    let activeMode = "case";
    let activeCaseIdx = 0;
    let activeRightTab = "figure";
    let zoomPct = "100%";
    let activeStylePreset = DATA.global_default_preset || "modern_shaded";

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
      h = h.replace(/(\\(?:begin|end)\{(?:topofigure|topodraw|panel)\})/g, '<span class="tok-env">$1</span>');
      h = h.replace(/(\\(?:Render|Annotate|Focus|Export))/g, '<span class="tok-view">$1</span>');
      h = h.replace(/(\\(?:SimpleClosedCurve|TwoSidedCurve|OneSidedCurve|CurveManifold|Triangulation|SpatialGraph|Manifold|Surface))/g, '<span class="tok-type">$1</span>');
      h = h.replace(/(\\(?:LatticeTriangulate|DeformationRetract|MinimalCrossing|PlanarDiagram|BraidClosure|GeodesicMesh|SurfaceGraph|KleinBottle|Triangulate|MobiusBand|PantsGraph|DualGraph|TorusKnot|TorusLink|Longitude|Meridian|Puncture|Geodesic|Vertices|CapDisk|Annulus|Immerse|Polygon|Surgery|SelfInt|Bridge|Mirror|Points|Braid|Embed|Edges|Faces|Pants|Point|Relax|Spine|Waist|Curve|Core|Cuff|Dehn|Glue|Knot|Link|Cut))/g, '<span class="tok-op">$1</span>');
      h = h.replace(/(\\(?:mathbb\{[A-Za-z]+\}|Sigma|coloneqq|conn|setminus|sqcup|mathcal\{[A-Z]\}|alpha|beta|gamma|Gamma|delta|sigma|omega|partial))/g, '<span class="tok-sym">$1</span>');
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
        } else if (s.repr_format === "SymmetricCoveringSurface") {
          const rd = s.repr_data || {};
          html += `<div class="ir-card">
            <h4><span>循环覆盖曲面 SymmetricCoveringSurface · <code>${esc(s.id)}</code></span>
              <span class="badge-ok">C_${esc(rd.sheets || "?")} 对称 · g=${s.invariants.genus_or_crosscaps}, χ=${s.invariants.euler_char}</span>
            </h4>
            <p class="desc">由基曲面 <code>${esc(rd.base_surface || "S")}</code>（g=${esc(rd.base_genus || "?")}）经 ${esc(rd.sheets || "?")} 叶循环覆盖生成：1 个中央枢孔 + ${esc(rd.sheets || "?")} 条径向悬臂，每臂含 ${esc(rd.arm_handles || "?")} 个环柄（黎曼–赫尔维茨公式）。</p>
          </div>`;
        }
      });

      // 1B. 3-Manifolds, Meridian Disks & CW Complexes
      const m3s = ents.filter(e => e.kind === "Manifold3D");
      const disks = ents.filter(e => e.kind === "SubmanifoldDisk");
      const cws = ents.filter(e => e.kind === "CWComplex");
      if (m3s.length || disks.length || cws.length) {
        let cwHtml = "";
        m3s.forEach(m => {
          cwHtml += `<div style="margin-bottom:8px;">
            <strong>${esc(m.id)}</strong> · 3-Manifold <code>${esc(m.topology)}</code>
            <span class="badge-ok">dim=3 · ∂=${esc(m.boundary_count)} · χ=${esc(m.euler_char)}</span>
          </div>`;
        });
        disks.forEach(d => {
          cwHtml += `<div style="margin-bottom:8px;">
            <strong>${esc(d.id)}</strong> · SubmanifoldDisk on <code>${esc(d.host_surface)}</code>
            <span class="pill">count=${esc(d.multiplicity)}</span>
          </div>`;
        });
        cws.forEach(cw => {
          const pstr = Object.entries(cw.params || {}).map(([k, v]) => `${k}=${v}`).join(", ");
          cwHtml += `<div style="margin-bottom:8px;">
            <strong>${esc(cw.id)}</strong> · CWComplex (<code>${esc(cw.cw_kind)}</code>)
            <span class="badge-ok">χ=${esc(cw.euler_char)}</span>
            ${pstr ? `<span class="chip" style="margin-left:6px;">${esc(pstr)}</span>` : ""}
          </div>`;
        });
        html += `<div class="ir-card">
          <h4><span>三维流形容器与 CW 复形构造</span><span class="badge-ok">${m3s.length + disks.length + cws.length} 个实体</span></h4>
          ${cwHtml}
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

      container.innerHTML = html || "<p class='subtitle'>暂无可视化结构。</p>";
    }

    function renderActiveCase() {
      const c = DATA.cases[activeCaseIdx];
      document.getElementById("caseTitle").textContent = `${c.badge} — ${c.title}`;
      document.getElementById("caseSubtitle").textContent = c.subtitle;
      document.getElementById("caseStatus").textContent = `✓ ${c.symbols.length} 符号通过校验 · ${Object.keys(c.ir.entities).length} 个 TIR 实体`;
      document.getElementById("casePath").textContent = c.tex_path;
      document.getElementById("sourceFileTag").textContent = c.tex_path;
      document.getElementById("caseHighlights").innerHTML = c.highlights.map(h => `<span class="chip">${esc(h)}</span>`).join("");

      renderCodeBlock(document.getElementById("sourceCode"), c.source, true);

      const drawer = document.getElementById("styleDrawer");
      const activeStyleInfo = (DATA.builtin_styles || []).find(s => s.id === activeStylePreset) || c.style;
      if (activeStyleInfo && activeStyleInfo.source) {
        drawer.classList.remove("hidden");
        document.getElementById("styleDrawerTitle").textContent = `当前激活样式表：${activeStyleInfo.path}`;
        const pInfo = activeStyleInfo.presets.map(p => `@preset ${p.name}${p.extends ? " extends " + p.extends : ""} (${p.rule_count} rules)`).join(", ");
        document.getElementById("stylePresetBadge").textContent = `✓ ${pInfo}`;
        renderCodeBlock(document.getElementById("styleCode"), activeStyleInfo.source, false);
      } else {
        drawer.classList.add("hidden");
      }

      // Tab 0: Real Rendered Topology Vector Figure (Stage 2 + Stage 3, free style switching)
      const figStage = document.getElementById("figureStage");
      const activeSvg = (c.style_svgs && c.style_svgs[activeStylePreset]) || c.figure_svg;
      const styleMeta = (DATA.builtin_styles || []).find(s => s.id === activeStylePreset);
      const defTag = activeStylePreset === DATA.global_default_preset ? " · 全局默认" : "";
      document.getElementById("figureCaption").innerHTML =
        `当前风格：<code>${esc(activeStylePreset)}</code>（${esc(styleMeta ? styleMeta.label : activeStylePreset)}${defTag}）— 任意图形均可零修改自由切换`;
      const switcher = document.getElementById("styleSwitcher");
      switcher.innerHTML = (DATA.builtin_styles || []).map(st => {
        const isAct = st.id === activeStylePreset;
        const badge = st.is_default ? "（默认）" : "";
        return `<button class="vtab ${isAct ? "active" : ""}" type="button" data-preset="${esc(st.id)}" title="${esc(st.desc)}">${esc(st.label)}${badge}</button>`;
      }).join("");
      switcher.querySelectorAll("button[data-preset]").forEach(btn => {
        btn.addEventListener("click", () => {
          activeStylePreset = btn.dataset.preset;
          renderActiveCase();
        });
      });
      document.getElementById("openSvgLink").href = activeSvg;
      figStage.innerHTML = `<img src="${esc(activeSvg)}" alt="${esc(c.title)}" style="width:100%; max-width:960px;" />`;

      // Tab 1: LaTeX rendered PNGs (mode=source)
      const stage = document.getElementById("latexStage");
      if (c.images && c.images.length) {
        stage.innerHTML = c.images.map(src =>
          `<img src="${esc(src)}" alt="${esc(c.title)}" style="width:${zoomPct}; margin-bottom:12px;" />`
        ).join("");
      } else {
        stage.innerHTML = `<p class="subtitle">未找到预编译 PNG，请在本机运行 <code>.\\.venv\\Scripts\\python.exe tools\\build_preview.py</code> 生成。</p>`;
      }

      // Tab 2: Combinatorial IR SVG visualizer
      renderIRVisualizations(c);

      // Tab 3: Static type-check table
      document.getElementById("typesTableBody").innerHTML = c.symbols.map(s => {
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
      }).join("");

      // Tab 4: Raw TIR JSON
      const kindCounts = {};
      Object.values(c.ir.entities).forEach(e => { kindCounts[e.kind] = (kindCounts[e.kind] || 0) + 1; });
      document.getElementById("irStats").innerHTML =
        `<span class="chip">TIR v${esc(c.ir.ir_version)}</span>` +
        Object.entries(kindCounts).map(([k, v]) => `<span class="chip">${esc(k)}: ${v}</span>`).join("");
      document.getElementById("jsonPre").textContent = JSON.stringify(c.ir, null, 2);
    }

    function renderErrors() {
      const grid = document.getElementById("errorGrid");
      grid.innerHTML = DATA.errors.map(e => {
        const d = e.diagnostic;
        const lines = e.code.split("\n").map((ln, idx) =>
          `<div class="code-line"><span class="ln">${idx + 1}</span><span class="lc">${highlightLatexLine(ln)}</span></div>`
        ).join("");
        return `<article class="err-card">
          <div class="err-card-head">
            <strong style="font-size:13px;">${esc(e.title)}</strong>
            <span class="badge-err">${esc(d.code)} · ${esc(d.name)}</span>
          </div>
          <p style="margin:8px 14px; font-size:12px; color:var(--muted);">${esc(e.note)}</p>
          <div class="code-wrap" style="padding:10px 0;">${lines}</div>
          <div class="err-diag">${esc(d.formatted || d.message)}</div>
        </article>`;
      }).join("");
    }

    function buildNav() {
      const nav = document.getElementById("caseNav");
      const caseBtns = DATA.cases.map((c, idx) => `
        <button class="case-tab ${activeMode === 'case' && activeCaseIdx === idx ? 'active' : ''}" data-kind="case" data-idx="${idx}">
          <span class="pill">${esc(c.badge)}</span>
          <span>${esc(c.title)}</span>
        </button>
      `).join("");
      const errBtn = `
        <button class="case-tab error-tab ${activeMode === 'errors' ? 'active' : ''}" data-kind="errors">
          <span class="pill">Error Lab</span>
          <span>静态错误拦截 (${DATA.errors.length})</span>
        </button>
      `;
      nav.innerHTML = caseBtns + errBtn;
      nav.querySelectorAll(".case-tab").forEach(btn => {
        btn.addEventListener("click", () => {
          if (btn.dataset.kind === "errors") {
            activeMode = "errors";
          } else {
            activeMode = "case";
            activeCaseIdx = Number(btn.dataset.idx);
          }
          syncMode();
        });
      });
    }

    function syncMode() {
      buildNav();
      document.getElementById("caseView").classList.toggle("hidden", activeMode !== "case");
      document.getElementById("errorView").classList.toggle("hidden", activeMode !== "errors");
      if (activeMode === "case") renderActiveCase();
    }

    function syncRightTab() {
      document.querySelectorAll("#viewTabs .vtab").forEach(b => {
        b.classList.toggle("active", b.dataset.tab === activeRightTab);
      });
      ["figure", "latex", "irviz", "types", "json"].forEach(t => {
        document.getElementById("tab-" + t).classList.toggle("hidden", t !== activeRightTab);
      });
      document.getElementById("copyJsonBtn").classList.toggle("hidden", activeRightTab !== "json");
    }

    document.querySelectorAll("#viewTabs .vtab").forEach(btn => {
      btn.addEventListener("click", () => {
        activeRightTab = btn.dataset.tab;
        syncRightTab();
      });
    });

    document.querySelectorAll(".zoom-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        zoomPct = btn.dataset.zoom;
        document.querySelectorAll("#latexStage img").forEach(img => { img.style.width = zoomPct; });
      });
    });

    document.getElementById("copySourceBtn").addEventListener("click", async (ev) => {
      await navigator.clipboard.writeText(DATA.cases[activeCaseIdx].source);
      ev.target.textContent = "已复制 ✓";
      setTimeout(() => { ev.target.textContent = "复制源码"; }, 1200);
    });

    document.getElementById("copyJsonBtn").addEventListener("click", async (ev) => {
      await navigator.clipboard.writeText(JSON.stringify(DATA.cases[activeCaseIdx].ir, null, 2));
      ev.target.textContent = "已复制 ✓";
      setTimeout(() => { ev.target.textContent = "复制 JSON"; }, 1200);
    });

    document.getElementById("themeBtn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
    });

    if (!DATA.has_full_pdf) {
      document.getElementById("fullPdfLink").classList.add("hidden");
    }
    if (!DATA.has_render_pdf) {
      document.getElementById("renderPdfLink").classList.add("hidden");
    }

    renderErrors();
    syncRightTab();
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
    parser = argparse.ArgumentParser(description="Build TopoDraw Stage-1 visual preview workbench")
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
