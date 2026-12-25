"""Static topological type system and compile-time invariant checker (TopoDraw v2.0).

Route A: 100% generalizable static checks for:
  - Combinatorial surfaces, connected sums, polygons, triangulations, Dehn twists
  - General finite multigraphs, covering graphs (with arbitrary monodromy permutations), and thickenings
  - General torus knots/links and arbitrary Artin braids & closures (zero knot/link catalogs)
  - Declarative spatial-topological constraint assemblies (\\begin{construct}) with cycle & contradiction detection
  - CW-like cellular building-block assemblies (\\begin{assemble}) with orientability & 3-cell checks (cell_analysis.py)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .ast_nodes import (
    AssembleBlock,
    BBSymbolExpr,
    BinaryExpr,
    BindingStmt,
    CallExpr,
    ConstraintStmt,
    ConstructBlock,
    DirectiveStmt,
    Expr,
    IdentExpr,
    IntervalLitExpr,
    NumberExpr,
    OpMacroExpr,
    PanelBlock,
    PrimeExpr,
    Program,
    SetLitExpr,
    SigmaExpr,
    SubscriptExpr,
    SuperscriptExpr,
    SymbolKey,
    TextLitExpr,
    TopodrawBlock,
    TopofigureBlock,
    TupleLitExpr,
    UnaryExpr,
)
from .cell_analysis import (
    TILE_SPECS,
    CellComplexAnalysis,
    CellEdgeSpec,
    CellFaceSpec,
    CellSolidSpec,
    CellVertexSpec,
    analyze_cell_complex,
)
from .errors import SourceSpan, TopoDrawError


# ============================================================================
# Static Type Hierarchy & Topological Invariant Descriptors
# ============================================================================


_SUBTYPE_PARENTS: Dict[str, Tuple[str, ...]] = {
    "TopoObj": (),
    "AmbientSpace": ("TopoObj",),
    "Assembly": ("TopoObj",),
    "CellComplex": ("TopoObj",),
    "Cell0": ("TopoObj",),
    "Cell1": ("TopoObj",),
    "Cell2": ("TopoObj",),
    "Cell3": ("TopoObj",),
    "CombinatorialGraph": ("TopoObj",),
    "Manifold": ("TopoObj",),
    "PointSet": ("Manifold",),
    "CurveManifold": ("Manifold",),
    "Surface": ("Manifold",),
    "OrientableSurface": ("Surface",),
    "NonOrientableSurface": ("Surface",),
    "Open3Manifold": ("Manifold",),
    "RealizedManifold": ("TopoObj",),
    "EmbeddedManifold": ("RealizedManifold",),
    "ImmersedManifold": ("RealizedManifold",),
    "Knot": ("EmbeddedManifold", "SpatialGraph"),
    "Link": ("EmbeddedManifold", "SpatialGraph"),
    "Braid": ("RealizedManifold", "SpatialGraph"),
    "Submanifold": ("TopoObj",),
    "VertexSet": ("Submanifold",),
    "CurveOn": ("Submanifold",),
    "SimpleClosedCurve": ("CurveOn",),
    "TwoSidedCurve": ("SimpleClosedCurve",),
    "OneSidedCurve": ("SimpleClosedCurve",),
    "EssentialArc": ("CurveOn",),
    "Graph": ("Submanifold",),
    "SpatialGraph": ("Graph",),
    "Triangulation": ("Submanifold",),
    "PantsDecomposition": ("Submanifold",),
    "PlanarDiagram": ("TopoObj",),
    "MappingClass": ("TopoObj",),
    "Scalar": ("TopoObj",),
    "Text": ("TopoObj",),
    "Set": ("TopoObj",),
    "Tuple": ("TopoObj",),
}


def is_subtype(child: str, parent: str) -> bool:
    if child == parent:
        return True
    stack = list(_SUBTYPE_PARENTS.get(child, ()))
    visited: Set[str] = set()
    while stack:
        curr = stack.pop()
        if curr == parent:
            return True
        if curr not in visited:
            visited.add(curr)
            stack.extend(_SUBTYPE_PARENTS.get(curr, ()))
    return False


@dataclass(frozen=True)
class TypeRecord:
    """Static type and topological invariant metadata tracked before 3D realization."""

    kind: str
    dim: Optional[int] = None
    orientable: Optional[bool] = None
    closed: Optional[bool] = None
    boundary_count: Optional[int] = None
    genus_or_crosscaps: Optional[int] = None
    euler_char: Optional[int] = None
    ambient: Optional[str] = None
    map_kind: Optional[str] = None
    simple: Optional[bool] = None
    sidedness: Optional[str] = None
    host_surface: Optional[str] = None
    immersion_model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_surface_view(self) -> Optional["TypeRecord"]:
        if is_subtype(self.kind, "Surface"):
            return self
        if is_subtype(self.kind, "RealizedManifold") and self.dim == 2:
            s_kind = "OrientableSurface" if self.orientable else "NonOrientableSurface"
            return TypeRecord(
                kind=s_kind,
                dim=2,
                orientable=self.orientable,
                closed=self.closed,
                boundary_count=self.boundary_count,
                genus_or_crosscaps=self.genus_or_crosscaps,
                euler_char=self.euler_char,
                ambient=self.ambient,
                metadata=dict(self.metadata),
            )
        return None


# ============================================================================
# Exact Combinatorial Fundamental Polygon Analyzer
# ============================================================================


@dataclass(frozen=True)
class PolygonEdgeToken:
    label: str
    sign: int  # +1 or -1


@dataclass(frozen=True)
class PolygonAnalysis:
    edges: Tuple[PolygonEdgeToken, ...]
    num_vertices: int
    num_edges: int
    boundary_count: int
    euler_char: int
    orientable: bool
    genus_or_crosscaps: int


def analyze_polygon_word(
    arg_exprs: Tuple[Expr, ...], span: Optional[SourceSpan]
) -> PolygonAnalysis:
    """Validate and compute exact topological invariants of \\Polygon\\langle w_1, ..., w_m \\rangle."""
    if len(arg_exprs) < 2:
        raise TopoDrawError(
            code="E208",
            name="InvalidPolygonWord",
            message="Fundamental polygon requires at least 2 oriented edges.",
            span=span,
        )

    tokens: List[PolygonEdgeToken] = []
    for expr in arg_exprs:
        if isinstance(expr, IdentExpr):
            tokens.append(PolygonEdgeToken(label=expr.name, sign=1))
        elif isinstance(expr, SubscriptExpr) and isinstance(expr.base, IdentExpr):
            sub_str = ",".join(
                a.raw if isinstance(a, NumberExpr) else a.name if isinstance(a, IdentExpr) else str(a)
                for a in expr.args
            )
            tokens.append(PolygonEdgeToken(label=f"{expr.base.name}_{sub_str}", sign=1))
        elif isinstance(expr, SuperscriptExpr):
            if len(expr.args) != 1:
                raise TopoDrawError(
                    code="E208",
                    name="InvalidPolygonWord",
                    message="Polygon edge exponent must be +1 or -1.",
                    span=expr.span or span,
                )
            exp = expr.args[0]
            sign: Optional[int] = None
            if isinstance(exp, NumberExpr) and exp.value == 1:
                sign = 1
            elif (
                isinstance(exp, UnaryExpr)
                and exp.op == "-"
                and isinstance(exp.operand, NumberExpr)
                and exp.operand.value == 1
            ):
                sign = -1
            if sign is None:
                raise TopoDrawError(
                    code="E208",
                    name="InvalidPolygonWord",
                    message="Polygon edge label exponent must be +1 or -1.",
                    hint="Write inverse orientation as a^{-1}.",
                    span=expr.span or span,
                )
            base = expr.base
            if isinstance(base, IdentExpr):
                lbl = base.name
            elif isinstance(base, SubscriptExpr) and isinstance(base.base, IdentExpr):
                sub_str = ",".join(
                    a.raw if isinstance(a, NumberExpr) else a.name if isinstance(a, IdentExpr) else str(a)
                    for a in base.args
                )
                lbl = f"{base.base.name}_{sub_str}"
            else:
                raise TopoDrawError(
                    code="E208",
                    name="InvalidPolygonWord",
                    message="Polygon edge label must be a simple identifier.",
                    span=expr.span or span,
                )
            tokens.append(PolygonEdgeToken(label=lbl, sign=sign))
        else:
            raise TopoDrawError(
                code="E208",
                name="InvalidPolygonWord",
                message="Invalid polygon gluing word element.",
                hint="Use oriented edge symbols such as \\Polygon\\langle a, b, a^{-1}, b^{-1} \\rangle.",
                span=expr.span or span,
            )

    by_label: Dict[str, List[int]] = {}
    for idx, tok in enumerate(tokens):
        by_label.setdefault(tok.label, []).append(idx)

    m = len(tokens)
    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    orientable = True
    unpaired_indices: List[int] = []
    num_unique_edges = len(by_label)

    for lbl, occs in by_label.items():
        if len(occs) > 2:
            raise TopoDrawError(
                code="E208",
                name="InvalidPolygonWord",
                message=f"Edge label '{lbl}' appears {len(occs)} times; a 2-manifold requires degree <= 2 per edge.",
                span=span,
            )
        if len(occs) == 1:
            unpaired_indices.append(occs[0])
        else:
            i, j = occs
            ti, tj = tokens[i], tokens[j]
            si, ei = (i, (i + 1) % m) if ti.sign == 1 else ((i + 1) % m, i)
            sj, ej = (j, (j + 1) % m) if tj.sign == 1 else ((j + 1) % m, j)
            union(si, sj)
            union(ei, ej)
            if ti.sign == tj.sign:
                orientable = False

    v_classes = {find(k) for k in range(m)}
    num_vertices = len(v_classes)
    euler_char = num_vertices - num_unique_edges + 1

    boundary_count = 0
    if unpaired_indices:
        adj: Dict[int, List[int]] = {}
        for idx in unpaired_indices:
            u = find(idx)
            v = find((idx + 1) % m)
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        seen: Set[int] = set()
        for node in adj:
            if node not in seen:
                boundary_count += 1
                stack = [node]
                while stack:
                    cur = stack.pop()
                    if cur not in seen:
                        seen.add(cur)
                        stack.extend(adj.get(cur, ()))

    if orientable:
        num = 2 - euler_char - boundary_count
        if num < 0 or num % 2 != 0:
            raise TopoDrawError(
                code="E208",
                name="InvalidPolygonWord",
                message=f"Polygon quotient yields invalid orientable Euler characteristic chi={euler_char}, b={boundary_count}.",
                span=span,
            )
        genus_or_crosscaps = num // 2
    else:
        k = 2 - euler_char - boundary_count
        if k < 1:
            raise TopoDrawError(
                code="E208",
                name="InvalidPolygonWord",
                message=f"Polygon quotient yields invalid non-orientable crosscap count k={k}.",
                span=span,
            )
        genus_or_crosscaps = k

    return PolygonAnalysis(
        edges=tuple(tokens),
        num_vertices=num_vertices,
        num_edges=num_unique_edges,
        boundary_count=boundary_count,
        euler_char=euler_char,
        orientable=orientable,
        genus_or_crosscaps=genus_or_crosscaps,
    )


# ============================================================================
# General Finite Multigraph & Covering Graph Combinatorial Analyzer
# ============================================================================


@dataclass(frozen=True)
class GraphAnalysis:
    num_vertices: int
    edges: Tuple[Tuple[int, int], ...]  # 0-indexed (u, v)
    cut_edges: Tuple[int, ...] = ()
    components: int = 1
    betti_1: int = 0
    euler_char: int = 1
    covering_sheets: Optional[int] = None
    sheet_of_vertex: Optional[Tuple[int, ...]] = None


def _count_graph_components(num_vertices: int, edges: Tuple[Tuple[int, int], ...]) -> int:
    if num_vertices <= 0:
        return 0
    parent = list(range(num_vertices))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    return len({find(i) for i in range(num_vertices)})


def analyze_graph_edges(
    arg_exprs: Tuple[Expr, ...],
    explicit_vertices: Optional[int],
    span: Optional[SourceSpan],
) -> GraphAnalysis:
    """Validate \\Graph\\langle (u_1, v_1), ... \\rangle and compute exact combinatorial invariants."""
    if not arg_exprs:
        raise TopoDrawError(
            code="E214",
            name="InvalidGraphSpec",
            message="\\Graph requires at least one edge tuple (u, v).",
            hint="Example: \\Graph\\langle (1,2), (2,3), (3,1) \\rangle.",
            span=span,
        )

    def eval_pos_int(e: Expr) -> Optional[int]:
        if isinstance(e, NumberExpr) and isinstance(e.value, int) and e.value >= 1:
            return e.value
        return None

    raw_edges: List[Tuple[int, int]] = []
    max_v = 0
    for expr in arg_exprs:
        if not isinstance(expr, TupleLitExpr) or len(expr.elements) != 2:
            raise TopoDrawError(
                code="E214",
                name="InvalidGraphSpec",
                message="Each edge in \\Graph\\langle ... \\rangle must be an integer pair (u, v).",
                span=expr.span or span,
            )
        u = eval_pos_int(expr.elements[0])
        v = eval_pos_int(expr.elements[1])
        if u is None or v is None:
            raise TopoDrawError(
                code="E214",
                name="InvalidGraphSpec",
                message="Graph vertex indices must be positive integers >= 1.",
                span=expr.span or span,
            )
        raw_edges.append((u - 1, v - 1))
        max_v = max(max_v, u, v)

    nv = max(max_v, explicit_vertices or 0)
    if explicit_vertices is not None and explicit_vertices < max_v:
        raise TopoDrawError(
            code="E214",
            name="InvalidGraphSpec",
            message=f"Declared vertices={explicit_vertices} is smaller than max vertex index {max_v}.",
            span=span,
        )

    edges_t = tuple(raw_edges)
    comps = _count_graph_components(nv, edges_t)
    betti_1 = len(edges_t) - nv + comps
    chi = nv - len(edges_t)
    return GraphAnalysis(
        num_vertices=nv,
        edges=edges_t,
        cut_edges=(),
        components=comps,
        betti_1=betti_1,
        euler_char=chi,
    )


def parse_covering_permutation(raw: Any, sheets: int, span: Optional[SourceSpan]) -> Tuple[int, ...]:
    """Parse a monodromy permutation over 1..sheets into a 0-indexed bijection tuple."""
    if raw is None:
        # Default cyclic shift: 0->1->2->...->(sheets-1)->0
        return tuple((s + 1) % sheets for s in range(sheets))
    text = str(raw).strip()
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    try:
        vals = [int(p) for p in parts]
    except ValueError as exc:
        raise TopoDrawError(
            code="E214",
            name="InvalidCoveringPermutation",
            message=f"Covering permutation '{text}' must be a comma-separated list of integers 1..{sheets}.",
            span=span,
        ) from exc
    if len(vals) != sheets or set(vals) != set(range(1, sheets + 1)):
        raise TopoDrawError(
            code="E214",
            name="InvalidCoveringPermutation",
            message=f"Covering permutation {vals} must be a bijection on 1..{sheets}.",
            hint=f"Example for sheets={sheets}: perm={{2,3,...,1}}.",
            span=span,
        )
    return tuple(v - 1 for v in vals)


def build_covering_graph_analysis(
    base: GraphAnalysis,
    sheets: int,
    cut_edge_1based: int,
    perm: Tuple[int, ...],
    span: Optional[SourceSpan],
) -> GraphAnalysis:
    """Combinatorially construct the exact n-sheeted covering graph over `base`."""
    if sheets < 2:
        raise TopoDrawError(
            code="E214",
            name="InvalidCoveringSpec",
            message=f"\\CoveringGraph requires sheets >= 2 (got sheets={sheets}).",
            span=span,
        )
    if not (1 <= cut_edge_1based <= len(base.edges)):
        raise TopoDrawError(
            code="E206",
            name="IndexOutOfRange",
            message=f"Cut edge index {cut_edge_1based} out of range 1..{len(base.edges)}.",
            span=span,
        )
    cut_idx = cut_edge_1based - 1
    n_base_v = base.num_vertices
    new_nv = sheets * n_base_v
    new_edges: List[Tuple[int, int]] = []
    lifted_cut_indices: List[int] = []

    for e_i, (u, v) in enumerate(base.edges):
        for s in range(sheets):
            if e_i == cut_idx:
                t = perm[s]
                lifted_cut_indices.append(len(new_edges))
                new_edges.append((s * n_base_v + u, t * n_base_v + v))
            else:
                new_edges.append((s * n_base_v + u, s * n_base_v + v))

    edges_t = tuple(new_edges)
    comps = _count_graph_components(new_nv, edges_t)
    betti_1 = len(edges_t) - new_nv + comps
    chi = new_nv - len(edges_t)
    sheet_of_v = tuple(s for s in range(sheets) for _ in range(n_base_v))
    return GraphAnalysis(
        num_vertices=new_nv,
        edges=edges_t,
        cut_edges=tuple(lifted_cut_indices),
        components=comps,
        betti_1=betti_1,
        euler_char=chi,
        covering_sheets=sheets,
        sheet_of_vertex=sheet_of_v,
    )


# ============================================================================
# Supported Analytic Non-Orientable Immersion Models
# ============================================================================

_IMMERSION_MODELS: Dict[Tuple[bool, int, int], Set[str]] = {
    (False, 2, 0): {"bottle", "figure_8", "lawson"},
    (False, 1, 0): {"boys_surface", "cross_cap", "roman_surface"},
}


# ============================================================================
# Exact Combinatorial Artin Braid Analyzer
# ============================================================================


@dataclass(frozen=True)
class BraidAnalysis:
    strands: int
    crossings: Tuple[Tuple[int, int], ...]
    permutation: Tuple[int, ...]
    closure_components: int
    writhe: int


def analyze_braid_word(
    strands: int,
    arg_exprs: Tuple[Expr, ...],
    span: Optional[SourceSpan],
) -> BraidAnalysis:
    """Validate and analyze Artin braid word \\Braid[strands=n]\\langle \\sigma_1, \\sigma_2^{-1}, ... \\rangle."""
    if strands < 2:
        raise TopoDrawError(
            code="E211",
            name="InvalidBraidWord",
            message=f"Artin braid group B_n requires strands >= 2 (got strands={strands}).",
            span=span,
        )

    def eval_int_local(e: Expr) -> Optional[int]:
        if isinstance(e, NumberExpr) and isinstance(e.value, int):
            return e.value
        if isinstance(e, UnaryExpr) and e.op == "-":
            inner = eval_int_local(e.operand)
            return -inner if inner is not None else None
        return None

    crossings: List[Tuple[int, int]] = []
    for expr in arg_exprs:
        exp_val = 1
        base_expr = expr
        if isinstance(expr, SuperscriptExpr):
            if len(expr.args) != 1:
                raise TopoDrawError(
                    code="E211",
                    name="InvalidBraidWord",
                    message="Braid generator exponent must be a single non-zero integer.",
                    span=expr.span or span,
                )
            ev = eval_int_local(expr.args[0])
            if ev is None or ev == 0:
                raise TopoDrawError(
                    code="E211",
                    name="InvalidBraidWord",
                    message="Braid generator exponent must be a non-zero integer (e.g. \\sigma_1^{-1}, \\sigma_1^3).",
                    span=expr.span or span,
                )
            exp_val = ev
            base_expr = expr.base

        if (
            isinstance(base_expr, SubscriptExpr)
            and isinstance(base_expr.base, IdentExpr)
            and base_expr.base.name == "\\sigma"
            and len(base_expr.args) == 1
        ):
            gen_idx = eval_int_local(base_expr.args[0])
        else:
            raise TopoDrawError(
                code="E211",
                name="InvalidBraidWord",
                message="Braid word entries must be Artin generators \\sigma_i or \\sigma_i^{k}.",
                hint="Example: \\Braid[strands=3]\\langle \\sigma_1, \\sigma_2^{-1}, \\sigma_1, \\sigma_2^{-1} \\rangle.",
                span=expr.span or span,
            )

        if gen_idx is None or not (1 <= gen_idx <= strands - 1):
            raise TopoDrawError(
                code="E211",
                name="InvalidBraidWord",
                message=f"Artin generator index \\sigma_{{{gen_idx}}} out of range for B_{{{strands}}} (valid: 1..{strands - 1}).",
                hint=f"For strands={strands}, use generators \\sigma_1 through \\sigma_{{{strands - 1}}}.",
                span=expr.span or span,
            )

        sign = 1 if exp_val > 0 else -1
        for _ in range(abs(exp_val)):
            crossings.append((gen_idx, sign))

    cols = list(range(strands))
    for gen_idx, _ in crossings:
        cols[gen_idx - 1], cols[gen_idx] = cols[gen_idx], cols[gen_idx - 1]
    perm = [0] * strands
    for bottom_col, start_strand in enumerate(cols):
        perm[start_strand] = bottom_col

    visited: Set[int] = set()
    cycles = 0
    for i in range(strands):
        if i not in visited:
            cycles += 1
            cur = i
            while cur not in visited:
                visited.add(cur)
                cur = perm[cur]

    writhe = sum(sgn for _, sgn in crossings)
    return BraidAnalysis(
        strands=strands,
        crossings=tuple(crossings),
        permutation=tuple(perm),
        closure_components=cycles,
        writhe=writhe,
    )


# ============================================================================
# Type Checker
# ============================================================================


@dataclass
class CheckResult:
    symbols: Dict[SymbolKey, TypeRecord]
    expr_types: Dict[int, TypeRecord]
    assemble_analyses: Dict[int, CellComplexAnalysis] = field(default_factory=dict)


_CELL_ONLY_MACROS = frozenset(
    {
        "\\Vertex",
        "\\Edge",
        "\\Loop",
        "\\Tri",
        "\\Quad",
        "\\Face",
        "\\FlatDisk",
        "\\Dome",
        "\\Cone",
        "\\Strip",
        "\\Saddle",
        "\\Tube",
        "\\Arch",
        "\\WedgeCap",
        "\\Homotopy",
        "\\Hub",
        "\\Plate",
        "\\Solid",
        "\\Ball",
    }
)

_MACRO_TO_TILE_KIND: Dict[str, str] = {
    "\\Tri": "tri",
    "\\Quad": "quad",
    "\\Face": "face",
    "\\FlatDisk": "flat_disk",
    "\\Disk": "flat_disk",
    "\\Annulus": "annulus",
    "\\Dome": "dome",
    "\\Cone": "cone",
    "\\Strip": "strip",
    "\\Saddle": "saddle",
    "\\Tube": "tube",
    "\\Arch": "arch",
    "\\Pants": "pants",
    "\\WedgeCap": "wedge_cap",
    "\\Homotopy": "homotopy",
    "\\Hub": "hub",
    "\\Plate": "plate",
}


class TypeChecker:
    """Static topological & spatial-constraint type checker (TopoDraw v2.0)."""

    def __init__(self) -> None:
        self.env: Dict[SymbolKey, TypeRecord] = {}
        self.expr_types: Dict[int, TypeRecord] = {}
        self.assemble_analyses: Dict[int, CellComplexAnalysis] = {}

    def check_program(self, program: Program) -> CheckResult:
        for unit in program.units:
            if isinstance(unit, TopodrawBlock):
                self._check_block_stmts(unit.statements, dict(self.env), commit=True, in_construct=False)
            elif isinstance(unit, ConstructBlock):
                self._check_construct_block(unit, dict(self.env), commit=True)
            elif isinstance(unit, AssembleBlock):
                self._check_assemble_block(unit, dict(self.env), commit=True)
            elif isinstance(unit, TopofigureBlock):
                fig_env = dict(self.env)
                for shared in unit.shared_blocks:
                    if isinstance(shared, ConstructBlock):
                        fig_env = self._check_construct_block(shared, fig_env, commit=True)
                    elif isinstance(shared, AssembleBlock):
                        fig_env = self._check_assemble_block(shared, fig_env, commit=True)
                    else:
                        fig_env = self._check_block_stmts(shared.statements, fig_env, commit=True, in_construct=False)
                for panel in unit.panels:
                    self._check_block_stmts(panel.statements, dict(fig_env), commit=False, in_construct=False)
        return CheckResult(
            symbols=dict(self.env),
            expr_types=dict(self.expr_types),
            assemble_analyses=dict(self.assemble_analyses),
        )

    def _parse_oriented_cell_ref(
        self,
        expr: Expr,
        expected_dim: int,
        cell_dim_map: Dict[SymbolKey, Tuple[int, str]],
        span: Optional[SourceSpan],
    ) -> Tuple[str, int]:
        """Parse `e` (+1) or `e^{-1}` (-1) referencing a declared k-cell inside \\begin{assemble}."""
        sign = 1
        base = expr
        if isinstance(expr, SuperscriptExpr):
            if len(expr.args) != 1:
                raise TopoDrawError("E231", "InvalidCellBoundary", "Cell orientation exponent must be +1 or -1.", span=expr.span or span)
            ev = self._eval_int(expr.args[0])
            if ev not in (1, -1):
                raise TopoDrawError(
                    "E231",
                    "InvalidCellBoundary",
                    f"Cell orientation exponent must be +1 or -1 (got {ev}); write e^{{-1}} to reverse orientation.",
                    span=expr.span or span,
                )
            sign = ev
            base = expr.base
        key = self._try_extract_symbol_key(base)
        if key is None or key not in cell_dim_map:
            raise TopoDrawError(
                "E231",
                "InvalidCellBoundary",
                f"Undefined {expected_dim}-cell reference '{key.display() if key else base}' inside \\begin{{assemble}}.",
                hint=f"Declare all {expected_dim}-cells before referencing them in higher-dimensional cells.",
                span=expr.span or span,
            )
        dim, cid = cell_dim_map[key]
        if dim != expected_dim:
            raise TopoDrawError(
                "E231",
                "InvalidCellBoundary",
                f"Expected a {expected_dim}-cell, but '{key.display()}' is a {dim}-cell.",
                span=expr.span or span,
            )
        return cid, sign

    def _is_s1_expr(self, expr: Expr) -> bool:
        return (
            isinstance(expr, SuperscriptExpr)
            and isinstance(expr.base, BBSymbolExpr)
            and expr.base.canonical == "S"
            and len(expr.args) == 1
            and self._eval_int(expr.args[0]) == 1
        )

    def _flatten_wedge_expr(self, expr: Expr) -> List[Expr]:
        if isinstance(expr, BinaryExpr) and expr.op == "\\vee":
            return self._flatten_wedge_expr(expr.left) + self._flatten_wedge_expr(expr.right)
        return [expr]

    def _resolve_wedge_elements(
        self,
        raw_els: Sequence[Expr],
        cell_dim_map: Dict[SymbolKey, Tuple[int, str]],
        vertices: List[CellVertexSpec],
        edges: List[CellEdgeSpec],
        span: Optional[SourceSpan],
        prefix: str = "w",
    ) -> Tuple[Tuple[str, int], ...]:
        """Resolve `a \\vee b \\vee ...` or `\\mathbb{S}^1 \\vee \\mathbb{S}^1 \\vee ...` into a loop bouquet sharing one base vertex."""
        if len(raw_els) < 2:
            raise TopoDrawError("E231", "InvalidCellBoundary", "Wedge sum \\vee requires at least 2 circle/loop operands.", span=span)

        edge_index = {e.cell_id: idx for idx, e in enumerate(edges)}
        parsed: List[Tuple[str, int]] = []
        existing_bases: Set[str] = set()

        for j, el in enumerate(raw_els):
            if self._is_s1_expr(el):
                cid = f"e{len(edges)}"
                edges.append(CellEdgeSpec(cell_id=cid, symbol=f"{prefix}_{j + 1}", kind="circle", src=None, dst=None, span=el.span or span))
                edge_index[cid] = len(edges) - 1
                parsed.append((cid, 1))
            else:
                eid, sgn = self._parse_oriented_cell_ref(el, 1, cell_dim_map, el.span or span)
                ed = edges[edge_index[eid]]
                if ed.kind not in {"circle", "loop"}:
                    raise TopoDrawError(
                        "E231",
                        "InvalidCellBoundary",
                        f"Wedge sum \\vee operand '{ed.symbol}' must be a closed circle (\\mathbb{{S}}^1) or \\Loop.",
                        span=el.span or span,
                    )
                if ed.src is not None:
                    existing_bases.add(ed.src)
                parsed.append((eid, sgn))

        if len(existing_bases) > 1:
            raise TopoDrawError(
                "E231",
                "InvalidCellBoundary",
                "All loops in a wedge bouquet must share the same base vertex.",
                hint="Declare circles as \\mathbb{S}^1 (then combine with \\vee) or anchor all \\Loop(v) at the same vertex v.",
                span=span,
            )

        if existing_bases:
            base_vid = next(iter(existing_bases))
        else:
            base_vid = f"v{len(vertices)}"
            vertices.append(CellVertexSpec(cell_id=base_vid, symbol=f"_w{len(vertices)}", implicit=True, span=span))

        # Promote any free S^1 circles participating in this wedge to loops anchored at base_vid
        for eid, _ in parsed:
            idx = edge_index[eid]
            ed = edges[idx]
            if ed.kind == "circle":
                edges[idx] = CellEdgeSpec(
                    cell_id=ed.cell_id,
                    symbol=ed.symbol,
                    kind="loop",
                    src=base_vid,
                    dst=base_vid,
                    span=ed.span,
                )

        return tuple(parsed)

    def _parse_boundary_cycle_arg(
        self,
        arg: Expr,
        cell_dim_map: Dict[SymbolKey, Tuple[int, str]],
        bouquet_map: Dict[SymbolKey, Tuple[Tuple[str, int], ...]],
        vertices: List[CellVertexSpec],
        edges: List[CellEdgeSpec],
        span: Optional[SourceSpan],
    ) -> Tuple[Tuple[str, int], ...]:
        """Parse a closed 1-cell `c`/`c^{-1}`, named bouquet `B`/`B^{-1}`, wedge `a \\vee b`, or cycle tuple."""
        # Named bouquet reference: B or B^{-1}
        if isinstance(arg, SuperscriptExpr) and len(arg.args) == 1:
            bkey = self._try_extract_symbol_key(arg.base)
            if bkey is not None and bkey in bouquet_map:
                ev = self._eval_int(arg.args[0])
                if ev not in (1, -1):
                    raise TopoDrawError("E231", "InvalidCellBoundary", "Bouquet orientation exponent must be +1 or -1.", span=arg.span or span)
                cyc = bouquet_map[bkey]
                return cyc if ev == 1 else tuple((eid, -s) for eid, s in reversed(cyc))
        else:
            bkey = self._try_extract_symbol_key(arg)
            if bkey is not None and bkey in bouquet_map:
                return bouquet_map[bkey]

        if isinstance(arg, SuperscriptExpr) and isinstance(arg.base, (TupleLitExpr, BinaryExpr)):
            ev = self._eval_int(arg.args[0]) if len(arg.args) == 1 else None
            if ev not in (1, -1):
                raise TopoDrawError("E231", "InvalidCellBoundary", "Cycle orientation exponent must be +1 or -1.", span=arg.span or span)
            if isinstance(arg.base, BinaryExpr) and arg.base.op == "\\vee":
                items = list(self._resolve_wedge_elements(self._flatten_wedge_expr(arg.base), cell_dim_map, vertices, edges, arg.span or span))
            else:
                raw_els = arg.base.elements if isinstance(arg.base, TupleLitExpr) else self._flatten_wedge_expr(arg.base)
                items = [self._parse_oriented_cell_ref(el, 1, cell_dim_map, arg.span or span) for el in raw_els]
            if ev == -1:
                items = [(eid, -s) for eid, s in reversed(items)]
            return tuple(items)
        if isinstance(arg, BinaryExpr) and arg.op == "\\vee":
            return self._resolve_wedge_elements(self._flatten_wedge_expr(arg), cell_dim_map, vertices, edges, arg.span or span)
        if isinstance(arg, TupleLitExpr):
            return tuple(self._parse_oriented_cell_ref(el, 1, cell_dim_map, arg.span or span) for el in arg.elements)
        return (self._parse_oriented_cell_ref(arg, 1, cell_dim_map, arg.span or span),)

    def _check_assemble_block(
        self,
        blk: AssembleBlock,
        outer_scope: Dict[SymbolKey, TypeRecord],
        commit: bool,
    ) -> Dict[SymbolKey, TypeRecord]:
        local_scope = dict(outer_scope)
        cell_dim_map: Dict[SymbolKey, Tuple[int, str]] = {}
        bouquet_map: Dict[SymbolKey, Tuple[Tuple[str, int], ...]] = {}
        vertices: List[CellVertexSpec] = []
        edges: List[CellEdgeSpec] = []
        faces: List[CellFaceSpec] = []
        solids: List[CellSolidSpec] = []

        for stmt in blk.statements:
            if isinstance(stmt, ConstraintStmt):
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"Spatial constraint {stmt.macro} is not valid inside \\begin{{assemble}}.",
                    hint="Use \\begin{construct} for spatial constraints, or glue cells along shared 0/1/2-skeletons inside \\begin{assemble}.",
                    span=stmt.span,
                )
            if isinstance(stmt, DirectiveStmt):
                self._check_directive(stmt, local_scope)
                continue
            if not isinstance(stmt, BindingStmt):
                continue

            val = stmt.value
            sp = stmt.span

            # --- 0-cells: \Vertex or \Point ---
            if isinstance(val, OpMacroExpr) and val.name in {"\\Vertex", "\\Point"}:
                rec = TypeRecord(kind="Cell0", dim=0, orientable=True, closed=True, euler_char=1)
                self._record(val, rec)
                if stmt.type_annot is not None:
                    self._check_type_annot(stmt.type_annot, rec)
                for tgt in stmt.targets:
                    cid = f"v{len(vertices)}"
                    vertices.append(CellVertexSpec(cell_id=cid, symbol=tgt.display(), span=sp))
                    cell_dim_map[tgt] = (0, cid)
                    local_scope[tgt] = rec
                continue

            # --- Free closed 1-cell seam circle: \mathbb{S}^1 ---
            if self._is_s1_expr(val):
                rec = TypeRecord(kind="Cell1", dim=1, orientable=True, closed=True, euler_char=0)
                self._record(val, rec)
                if stmt.type_annot is not None:
                    self._check_type_annot(stmt.type_annot, rec)
                for tgt in stmt.targets:
                    cid = f"e{len(edges)}"
                    edges.append(CellEdgeSpec(cell_id=cid, symbol=tgt.display(), kind="circle", src=None, dst=None, span=sp))
                    cell_dim_map[tgt] = (1, cid)
                    local_scope[tgt] = rec
                continue

            # --- First-class 1-skeleton wedge bouquet: B := \mathbb{S}^1 \vee \mathbb{S}^1 (or a \vee b) ---
            if isinstance(val, BinaryExpr) and val.op == "\\vee":
                raw_els = self._flatten_wedge_expr(val)
                rec = TypeRecord(kind="Cell1", dim=1, orientable=True, closed=True, euler_char=1 - len(raw_els))
                self._record(val, rec)
                if stmt.type_annot is not None:
                    self._check_type_annot(stmt.type_annot, rec)
                for tgt in stmt.targets:
                    cyc = self._resolve_wedge_elements(
                        raw_els, cell_dim_map, vertices, edges, sp, prefix=tgt.display()
                    )
                    bouquet_map[tgt] = cyc
                    local_scope[tgt] = rec
                continue

            # --- Call-based 1-cells, 2-cells, and 3-cells ---
            if isinstance(val, CallExpr) and isinstance(val.callee, OpMacroExpr):
                op_name = val.callee.name
                args = val.args

                # 1-cells: \Edge(u,v), \Arc(u,v), \Loop(v)
                if op_name in {"\\Edge", "\\Arc"}:
                    if len(args) != 2:
                        raise TopoDrawError("E231", "InvalidCellBoundary", f"{op_name} expects 2 vertex arguments (u, v).", span=sp)
                    u_id, u_sgn = self._parse_oriented_cell_ref(args[0], 0, cell_dim_map, sp)
                    v_id, v_sgn = self._parse_oriented_cell_ref(args[1], 0, cell_dim_map, sp)
                    if u_sgn != 1 or v_sgn != 1:
                        raise TopoDrawError("E231", "InvalidCellBoundary", f"{op_name} vertex endpoints cannot carry inverse exponents.", span=sp)
                    rec = TypeRecord(kind="Cell1", dim=1, orientable=True, closed=False, euler_char=1)
                    self._record(val, rec)
                    if stmt.type_annot is not None:
                        self._check_type_annot(stmt.type_annot, rec)
                    ekind = "edge" if op_name == "\\Edge" else "arc"
                    for tgt in stmt.targets:
                        cid = f"e{len(edges)}"
                        edges.append(CellEdgeSpec(cell_id=cid, symbol=tgt.display(), kind=ekind, src=u_id, dst=v_id, span=sp))
                        cell_dim_map[tgt] = (1, cid)
                        local_scope[tgt] = rec
                    continue

                if op_name == "\\Loop":
                    if len(args) != 1:
                        raise TopoDrawError("E231", "InvalidCellBoundary", "\\Loop expects 1 base vertex argument (v).", span=sp)
                    v_id, v_sgn = self._parse_oriented_cell_ref(args[0], 0, cell_dim_map, sp)
                    if v_sgn != 1:
                        raise TopoDrawError("E231", "InvalidCellBoundary", "\\Loop base vertex cannot carry an exponent.", span=sp)
                    rec = TypeRecord(kind="Cell1", dim=1, orientable=True, closed=True, euler_char=0)
                    self._record(val, rec)
                    if stmt.type_annot is not None:
                        self._check_type_annot(stmt.type_annot, rec)
                    for tgt in stmt.targets:
                        cid = f"e{len(edges)}"
                        edges.append(CellEdgeSpec(cell_id=cid, symbol=tgt.display(), kind="loop", src=v_id, dst=v_id, span=sp))
                        cell_dim_map[tgt] = (1, cid)
                        local_scope[tgt] = rec
                    continue

                # 2-cells: planar & curved building-block tiles
                if op_name in _MACRO_TO_TILE_KIND:
                    tile_kind = _MACRO_TO_TILE_KIND[op_name]
                    topo, is_curved, exp_b, _, _ = TILE_SPECS[tile_kind]
                    apex_id: Optional[str] = None
                    genus_val = 0
                    boundaries: Tuple[Tuple[Tuple[str, int], ...], ...]

                    if tile_kind == "hub":
                        raw_g = val.callee.options.get("genus", val.callee.options.get("g", 0))
                        try:
                            genus_val = int(raw_g)
                        except (TypeError, ValueError):
                            raise TopoDrawError("E231", "InvalidCellBoundary", f"\\Hub genus must be a non-negative integer; got {raw_g!r}.", span=sp)

                    if topo == "cone":
                        if len(args) == 0:
                            raise TopoDrawError("E231", "InvalidCellBoundary", "\\Cone expects (rim_cycle) or (apex_vertex, rim_cycle).", span=sp)
                        k0 = self._try_extract_symbol_key(args[0])
                        has_explicit_apex = (
                            len(args) >= 2
                            and k0 is not None
                            and k0 in cell_dim_map
                            and cell_dim_map[k0][0] == 0
                        )
                        if has_explicit_apex:
                            apex_id, a_sgn = self._parse_oriented_cell_ref(args[0], 0, cell_dim_map, sp)
                            if a_sgn != 1:
                                raise TopoDrawError("E231", "InvalidCellBoundary", "\\Cone apex cannot carry an exponent.", span=sp)
                            rim_args = args[1:]
                        else:
                            apex_id = f"v{len(vertices)}"
                            vertices.append(CellVertexSpec(cell_id=apex_id, symbol=f"_ap{len(vertices)}", implicit=True, span=sp))
                            rim_args = args
                        if len(rim_args) == 1:
                            boundaries = (self._parse_boundary_cycle_arg(rim_args[0], cell_dim_map, bouquet_map, vertices, edges, sp),)
                        else:
                            boundaries = (tuple(self._parse_oriented_cell_ref(a, 1, cell_dim_map, sp) for a in rim_args),)
                    elif exp_b is None:
                        # Variable-arity multi-boundary tiles: \Hub(c_1, ..., c_n), \Plate(c_0, c_1, ..., c_m)
                        if len(args) == 0:
                            raise TopoDrawError("E231", "InvalidCellBoundary", f"{op_name} requires at least 1 boundary cycle.", span=sp)
                        boundaries = tuple(self._parse_boundary_cycle_arg(a, cell_dim_map, bouquet_map, vertices, edges, sp) for a in args)
                    elif exp_b == 1:
                        if len(args) == 0:
                            raise TopoDrawError("E231", "InvalidCellBoundary", f"{op_name} requires at least 1 boundary 1-cell.", span=sp)
                        if len(args) == 1:
                            boundaries = (self._parse_boundary_cycle_arg(args[0], cell_dim_map, bouquet_map, vertices, edges, sp),)
                        else:
                            boundaries = (tuple(self._parse_oriented_cell_ref(a, 1, cell_dim_map, sp) for a in args),)
                    else:
                        if len(args) != exp_b:
                            raise TopoDrawError(
                                "E231",
                                "InvalidCellBoundary",
                                f"{op_name} expects exactly {exp_b} boundary cycle argument(s), got {len(args)}.",
                                span=sp,
                            )
                        boundaries = tuple(self._parse_boundary_cycle_arg(a, cell_dim_map, bouquet_map, vertices, edges, sp) for a in args)

                    rec = TypeRecord(kind="Cell2", dim=2, orientable=True, metadata={"tile_kind": tile_kind, "is_curved": is_curved, "genus": genus_val})
                    self._record(val, rec)
                    if stmt.type_annot is not None:
                        self._check_type_annot(stmt.type_annot, rec)
                    for tgt in stmt.targets:
                        cid = f"f{len(faces)}"
                        faces.append(
                            CellFaceSpec(
                                cell_id=cid,
                                symbol=tgt.display(),
                                tile_kind=tile_kind,
                                is_curved=is_curved,
                                topology=topo,
                                boundaries=boundaries,
                                apex=apex_id,
                                genus=genus_val,
                                span=sp,
                            )
                        )
                        cell_dim_map[tgt] = (2, cid)
                        local_scope[tgt] = rec
                    continue

                # 3-cells: \Ball(f_1, ...) and \Solid(f_1, ...)
                if op_name in {"\\Ball", "\\Solid"}:
                    if len(args) < 2:
                        raise TopoDrawError("E231", "InvalidCellBoundary", f"{op_name} requires at least 2 boundary 2-cells.", span=sp)
                    b_fids: List[str] = []
                    for a in args:
                        fid, _ = self._parse_oriented_cell_ref(a, 2, cell_dim_map, sp)
                        b_fids.append(fid)
                    skind = "ball" if op_name == "\\Ball" else "solid"
                    rec = TypeRecord(kind="Cell3", dim=3, orientable=True, metadata={"solid_kind": skind})
                    self._record(val, rec)
                    if stmt.type_annot is not None:
                        self._check_type_annot(stmt.type_annot, rec)
                    for tgt in stmt.targets:
                        cid = f"s{len(solids)}"
                        solids.append(
                            CellSolidSpec(
                                cell_id=cid,
                                symbol=tgt.display(),
                                solid_kind=skind,
                                boundary_faces=tuple(b_fids),
                                span=sp,
                            )
                        )
                        cell_dim_map[tgt] = (3, cid)
                        local_scope[tgt] = rec
                    continue

            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message="Unsupported cell constructor inside \\begin{assemble}.",
                hint=(
                    "Use 0-cells (\\Vertex), 1-cells (\\Edge, \\Arc, \\Loop, \\mathbb{S}^1), "
                    "2-cells (\\Tri, \\Quad, \\Face, \\FlatDisk, \\Disk, \\Annulus, \\Dome, \\Cone, \\Strip, \\Saddle, \\Tube, \\Cylinder, \\Arch, \\Pants), "
                    "or 3-cells (\\Ball, \\Solid)."
                ),
                span=sp,
            )

        analysis = analyze_cell_complex(vertices, edges, faces, solids, block_span=blk.span)
        self.assemble_analyses[id(blk)] = analysis

        cx_rec = TypeRecord(
            kind="CellComplex",
            dim=analysis.dim,
            orientable=analysis.orientable,
            closed=analysis.closed,
            boundary_count=analysis.boundary_components,
            euler_char=analysis.euler_char,
            ambient="R3",
            metadata={
                "cell_complex": analysis,
                "f_vector": list(analysis.f_vector),
                "components": analysis.components,
                "vertices": analysis.f_vector[0],
                "edges": analysis.f_vector[1],
                "faces": analysis.f_vector[2],
                "solids": analysis.f_vector[3],
            },
        )
        next_scope = dict(outer_scope)
        if blk.name_symbol is not None:
            next_scope[blk.name_symbol] = cx_rec
            if commit:
                self.env[blk.name_symbol] = cx_rec
        else:
            for k, (_, _) in cell_dim_map.items():
                next_scope[k] = local_scope[k]
                if commit:
                    self.env[k] = local_scope[k]
        return next_scope

    def _check_construct_block(
        self,
        blk: ConstructBlock,
        outer_scope: Dict[SymbolKey, TypeRecord],
        commit: bool,
    ) -> Dict[SymbolKey, TypeRecord]:
        local_scope = dict(outer_scope)
        member_types: Dict[SymbolKey, TypeRecord] = {}
        inside_edges: List[Tuple[SymbolKey, SymbolKey, Optional[SourceSpan]]] = []
        outside_pairs: Set[Tuple[SymbolKey, SymbolKey]] = set()
        constraint_count = 0

        for stmt in blk.statements:
            if isinstance(stmt, BindingStmt):
                rec = self._infer_expr(stmt.value, local_scope)
                if stmt.type_annot is not None:
                    self._check_type_annot(stmt.type_annot, rec)
                for tgt in stmt.targets:
                    local_scope[tgt] = rec
                    member_types[tgt] = rec
            elif isinstance(stmt, ConstraintStmt):
                constraint_count += 1
                self._check_constraint(stmt, local_scope, inside_edges, outside_pairs)
            elif isinstance(stmt, DirectiveStmt):
                self._check_directive(stmt, local_scope)

        # Static cycle & contradiction check on containment DAG
        for a, b, sp in inside_edges:
            if a == b:
                raise TopoDrawError(
                    code="E221",
                    name="ContradictoryConstraint",
                    message=f"Object '{a.display()}' cannot be strictly \\Inside itself.",
                    span=sp,
                )
            if (a, b) in outside_pairs:
                raise TopoDrawError(
                    code="E221",
                    name="ContradictoryConstraint",
                    message=f"Contradictory constraints: '{a.display()}' is declared both \\Inside and \\Outside '{b.display()}'.",
                    span=sp,
                )

        # DFS cycle check on inside_edges (A inside B -> edge A -> B)
        adj: Dict[SymbolKey, List[Tuple[SymbolKey, Optional[SourceSpan]]]] = {}
        for a, b, sp in inside_edges:
            adj.setdefault(a, []).append((b, sp))
        visiting: Set[SymbolKey] = set()
        visited: Set[SymbolKey] = set()

        def dfs(node: SymbolKey) -> None:
            visiting.add(node)
            for nxt, sp in adj.get(node, ()):
                if nxt in visiting:
                    raise TopoDrawError(
                        code="E220",
                        name="CyclicContainment",
                        message=f"Cyclic \\Inside containment involving '{node.display()}' and '{nxt.display()}'.",
                        hint="Containment \\Inside(A, B) must form a strict acyclic hierarchy.",
                        span=sp,
                    )
                if nxt not in visited:
                    dfs(nxt)
            visiting.remove(node)
            visited.add(node)

        for n in list(adj.keys()):
            if n not in visited:
                dfs(n)

        asm_rec = TypeRecord(
            kind="Assembly",
            dim=3,
            ambient="R3",
            metadata={
                "member_count": len(member_types),
                "constraint_count": constraint_count,
                "members": {k.display(): v.kind for k, v in member_types.items()},
            },
        )
        next_scope = dict(outer_scope)
        if blk.name_symbol is not None:
            next_scope[blk.name_symbol] = asm_rec
            if commit:
                self.env[blk.name_symbol] = asm_rec
        else:
            # Standalone construct block: expose its members into top-level check symbols for inspection
            for k, v in member_types.items():
                next_scope[k] = v
                if commit:
                    self.env[k] = v
        return next_scope

    def _is_closed_surface(self, rec: TypeRecord) -> bool:
        sv = rec.as_surface_view()
        return sv is not None and bool(sv.closed)

    def _is_torus(self, rec: TypeRecord) -> bool:
        sv = rec.as_surface_view()
        return sv is not None and bool(sv.orientable) and sv.genus_or_crosscaps == 1 and sv.boundary_count == 0

    def _is_disk(self, rec: TypeRecord) -> bool:
        sv = rec.as_surface_view()
        return sv is not None and bool(sv.orientable) and sv.genus_or_crosscaps == 0 and sv.boundary_count == 1

    def _is_closed_curve(self, rec: TypeRecord) -> bool:
        return (rec.kind == "CurveManifold" and bool(rec.closed)) or is_subtype(rec.kind, "SimpleClosedCurve")

    def _is_open_arc(self, rec: TypeRecord) -> bool:
        return rec.kind == "CurveManifold" and rec.closed is False

    def _is_point(self, rec: TypeRecord) -> bool:
        return rec.kind == "PointSet"

    def _check_constraint(
        self,
        stmt: ConstraintStmt,
        scope: Dict[SymbolKey, TypeRecord],
        inside_edges: List[Tuple[SymbolKey, SymbolKey, Optional[SourceSpan]]],
        outside_pairs: Set[Tuple[SymbolKey, SymbolKey]],
    ) -> None:
        m = stmt.macro
        args = stmt.args
        recs = [self._infer_expr(a, scope) for a in args]
        keys = [self._try_extract_symbol_key(a) for a in args]

        if m == "\\Inside":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Inside expects 2 arguments: (inner, container_surface).", span=stmt.span)
            if not self._is_closed_surface(recs[1]):
                raise TopoDrawError(
                    "E222",
                    "InvalidConstraintOperand",
                    f"\\Inside container must be a closed surface (e.g. \\mathbb{{S}}^2, \\mathbb{{T}}^2); got '{recs[1].kind}'.",
                    span=args[1].span or stmt.span,
                )
            if keys[0] is not None and keys[1] is not None:
                inside_edges.append((keys[0], keys[1], stmt.span))
            return

        if m == "\\Outside":
            if len(args) < 2:
                raise TopoDrawError("E200", "ArityError", "\\Outside expects (target, obstacle_1, ...).", span=stmt.span)
            for idx in range(1, len(args)):
                if not self._is_closed_surface(recs[idx]):
                    raise TopoDrawError(
                        "E222",
                        "InvalidConstraintOperand",
                        f"\\Outside obstacle must be a closed surface; got '{recs[idx].kind}'.",
                        span=args[idx].span or stmt.span,
                    )
                if keys[0] is not None and keys[idx] is not None:
                    outside_pairs.add((keys[0], keys[idx]))
            return

        if m == "\\Disjoint":
            if len(args) < 2:
                raise TopoDrawError("E200", "ArityError", "\\Disjoint expects at least 2 objects.", span=stmt.span)
            return

        if m == "\\Tangent":
            if len(args) not in (2, 3):
                raise TopoDrawError("E200", "ArityError", "\\Tangent expects (S1, S2), (S1, S2, point), or (S, point).", span=stmt.span)
            if recs[0].as_surface_view() is None:
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\Tangent first argument must be a surface; got '{recs[0].kind}'.", span=args[0].span or stmt.span)
            if len(args) == 2:
                if recs[1].as_surface_view() is None and not self._is_point(recs[1]):
                    raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\Tangent second argument must be a surface or \\Point; got '{recs[1].kind}'.", span=args[1].span or stmt.span)
            else:
                if recs[1].as_surface_view() is None:
                    raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\Tangent second argument must be a surface; got '{recs[1].kind}'.", span=args[1].span or stmt.span)
                if not self._is_point(recs[2]):
                    raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\Tangent third argument must be a \\Point; got '{recs[2].kind}'.", span=args[2].span or stmt.span)
            return

        if m == "\\On":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\On expects (point_or_curve, surface).", span=stmt.span)
            if recs[1].as_surface_view() is None:
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\On target must be a surface; got '{recs[1].kind}'.", span=args[1].span or stmt.span)
            return

        if m == "\\Pin":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Pin expects (curve_or_arc, point).", span=stmt.span)
            if not (self._is_closed_curve(recs[0]) or self._is_open_arc(recs[0])):
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\Pin first argument must be a 1D curve or \\Arc; got '{recs[0].kind}'.", span=args[0].span or stmt.span)
            if not self._is_point(recs[1]):
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\Pin second argument must be a \\Point; got '{recs[1].kind}'.", span=args[1].span or stmt.span)
            return

        if m == "\\Connect":
            if len(args) != 3:
                raise TopoDrawError("E200", "ArityError", "\\Connect expects (arc, endpoint_A, endpoint_B).", span=stmt.span)
            if not self._is_open_arc(recs[0]):
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\Connect first argument must be an \\Arc (or \\mathbb{{I}}); got '{recs[0].kind}'.", span=args[0].span or stmt.span)
            return

        if m in {"\\CoreIn", "\\Thread"}:
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", f"{m} expects (circle, torus).", span=stmt.span)
            if not self._is_closed_curve(recs[0]):
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"{m} first argument must be a closed circle \\mathbb{{S}}^1; got '{recs[0].kind}'.", span=args[0].span or stmt.span)
            if not self._is_torus(recs[1]):
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"{m} second argument must be a torus \\mathbb{{T}}^2; got '{recs[1].kind}'.", span=args[1].span or stmt.span)
            return

        if m == "\\Link":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Link expects (circle_1, circle_2).", span=stmt.span)
            if not (self._is_closed_curve(recs[0]) and self._is_closed_curve(recs[1])):
                raise TopoDrawError("E222", "InvalidConstraintOperand", "\\Link requires two closed circles \\mathbb{S}^1.", span=stmt.span)
            return

        if m == "\\MeridianCut":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\MeridianCut expects (disk, torus).", span=stmt.span)
            if not self._is_disk(recs[0]):
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\MeridianCut first argument must be a \\Disk (or \\mathbb{{D}}^2); got '{recs[0].kind}'.", span=args[0].span or stmt.span)
            if not self._is_torus(recs[1]):
                raise TopoDrawError("E222", "InvalidConstraintOperand", f"\\MeridianCut second argument must be a torus \\mathbb{{T}}^2; got '{recs[1].kind}'.", span=args[1].span or stmt.span)
            return

    def _check_block_stmts(
        self,
        stmts: Tuple[Any, ...],
        scope: Dict[SymbolKey, TypeRecord],
        commit: bool,
        in_construct: bool,
    ) -> Dict[SymbolKey, TypeRecord]:
        for stmt in stmts:
            if isinstance(stmt, BindingStmt):
                rec = self._infer_expr(stmt.value, scope)
                if stmt.type_annot is not None:
                    self._check_type_annot(stmt.type_annot, rec)
                for tgt in stmt.targets:
                    scope[tgt] = rec
                    if commit:
                        self.env[tgt] = rec
            elif isinstance(stmt, ConstraintStmt):
                if not in_construct:
                    raise TopoDrawError(
                        code="E222",
                        name="ConstraintOutsideConstruct",
                        message=f"Spatial constraint {stmt.macro} must be declared inside a \\begin{{construct}}...\\end{{construct}} block.",
                        hint="Wrap primitives and spatial relations inside \\begin{construct}[name=...] ... \\end{construct}.",
                        span=stmt.span,
                    )
            elif isinstance(stmt, DirectiveStmt):
                self._check_directive(stmt, scope)
        return scope

    def _check_type_annot(self, annot: Any, actual: TypeRecord) -> None:
        expected = annot.name.lstrip("\\")
        if not is_subtype(actual.kind, expected):
            raise TopoDrawError(
                code="E200",
                name="TypeAnnotationMismatch",
                message=f"Expression has static type '{actual.kind}', which is not a subtype of '{expected}'.",
                span=annot.span,
            )

    def _check_directive(self, stmt: DirectiveStmt, scope: Dict[SymbolKey, TypeRecord]) -> None:
        if stmt.macro == "\\Render":
            role = stmt.options.get("role", "primary")
            if role not in {"primary", "context", "emphasis", "auxiliary", "shell"}:
                raise TopoDrawError(
                    code="E301",
                    name="InvalidSemanticRole",
                    message=f"Unknown semantic role '{role}' in \\Render.",
                    hint="Valid semantic roles are: primary, context, emphasis, auxiliary, shell.",
                    span=stmt.span,
                )
            for arg in stmt.args:
                self._infer_expr(arg, scope)
        elif stmt.macro == "\\Annotate":
            if len(stmt.args) != 2:
                raise TopoDrawError(
                    code="E200",
                    name="ArityError",
                    message="\\Annotate requires 2 arguments: (target_object, \\text{label}).",
                    span=stmt.span,
                )
            t_rec = self._infer_expr(stmt.args[0], scope)
            lbl = self._infer_expr(stmt.args[1], scope)
            if lbl.kind != "Text":
                raise TopoDrawError(
                    code="E200",
                    name="InvalidAnnotationLabel",
                    message="Second argument of \\Annotate must be a \\text{...} or \\mathrm{...} label.",
                    span=stmt.args[1].span or stmt.span,
                )
            if "component" in stmt.options:
                try:
                    c_idx = int(str(stmt.options["component"]))
                except ValueError:
                    raise TopoDrawError(
                        code="E200",
                        name="InvalidComponentIndex",
                        message=f"\\Annotate[component=...] requires an integer index; got {stmt.options['component']!r}.",
                        span=stmt.span,
                    )
                max_c = int(t_rec.metadata.get("components", 1))
                if c_idx < 1 or c_idx > max_c:
                    raise TopoDrawError(
                        code="E206",
                        name="IndexOutOfRange",
                        message=f"\\Annotate component index {c_idx} out of range 1..{max_c}.",
                        span=stmt.span,
                    )
        elif stmt.macro == "\\Arrow":
            if len(stmt.args) not in (2, 3):
                raise TopoDrawError(
                    code="E200",
                    name="ArityError",
                    message="\\Arrow expects (src, dst) or (src, dst, \\text{label}).",
                    span=stmt.span,
                )
            for endpoint in stmt.args[:2]:
                if self._eval_int(endpoint) is None:
                    self._infer_expr(endpoint, scope)
            if len(stmt.args) == 3:
                lbl = self._infer_expr(stmt.args[2], scope)
                if lbl.kind != "Text":
                    raise TopoDrawError(
                        code="E200",
                        name="InvalidArrowLabel",
                        message="Third argument of \\Arrow must be a \\text{...} or \\mathrm{...} label.",
                        span=stmt.args[2].span or stmt.span,
                    )
        elif stmt.macro in {"\\Focus", "\\Export"}:
            for arg in stmt.args:
                self._infer_expr(arg, scope)

    def _record(self, expr: Expr, rec: TypeRecord) -> TypeRecord:
        self.expr_types[id(expr)] = rec
        return rec

    def _try_extract_symbol_key(self, expr: Expr) -> Optional[SymbolKey]:
        if isinstance(expr, IdentExpr):
            return SymbolKey(base=expr.name)
        if isinstance(expr, PrimeExpr):
            inner = self._try_extract_symbol_key(expr.base)
            if inner is not None:
                return SymbolKey(base=inner.base, sub=inner.sub, primes=inner.primes + expr.count)
        if isinstance(expr, SubscriptExpr):
            inner = self._try_extract_symbol_key(expr.base)
            if inner is not None and inner.sub is None:
                parts: List[str] = []
                for arg in expr.args:
                    if isinstance(arg, TextLitExpr):
                        parts.append(f"text:{arg.content}")
                    elif isinstance(arg, NumberExpr):
                        parts.append(arg.raw)
                    elif isinstance(arg, IdentExpr):
                        parts.append(arg.name)
                    else:
                        return None
                return SymbolKey(base=inner.base, sub=",".join(parts), primes=inner.primes)
        return None

    def _eval_int(self, expr: Expr) -> Optional[int]:
        if isinstance(expr, NumberExpr) and isinstance(expr.value, int):
            return expr.value
        if isinstance(expr, UnaryExpr) and expr.op == "-":
            inner = self._eval_int(expr.operand)
            return -inner if inner is not None else None
        return None

    def _infer_expr(self, expr: Expr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        key = self._try_extract_symbol_key(expr)
        if key is not None and key in scope:
            return self._record(expr, scope[key])

        if isinstance(expr, NumberExpr):
            return self._record(expr, TypeRecord(kind="Scalar", metadata={"value": expr.value}))
        if isinstance(expr, TextLitExpr):
            return self._record(expr, TypeRecord(kind="Text", metadata={"content": expr.content}))
        if isinstance(expr, SetLitExpr):
            for el in expr.elements:
                self._infer_expr(el, scope)
            return self._record(expr, TypeRecord(kind="Set", metadata={"size": len(expr.elements)}))
        if isinstance(expr, TupleLitExpr):
            for el in expr.elements:
                self._infer_expr(el, scope)
            return self._record(expr, TypeRecord(kind="Tuple", metadata={"arity": len(expr.elements)}))
        if isinstance(expr, IntervalLitExpr):
            self._infer_expr(expr.start, scope)
            self._infer_expr(expr.end, scope)
            return self._record(
                expr,
                TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=False, boundary_count=2, euler_char=1, metadata={"components": 1}),
            )
        if isinstance(expr, BBSymbolExpr):
            return self._record(expr, self._infer_bb_atom(expr))
        if isinstance(expr, OpMacroExpr):
            return self._record(expr, self._infer_bare_op(expr))
        if isinstance(expr, SubscriptExpr):
            return self._record(expr, self._infer_subscript(expr, scope))
        if isinstance(expr, SuperscriptExpr):
            return self._record(expr, self._infer_superscript(expr, scope))
        if isinstance(expr, CallExpr):
            return self._record(expr, self._infer_call(expr, scope))
        if isinstance(expr, UnaryExpr):
            return self._record(expr, self._infer_unary(expr, scope))
        if isinstance(expr, BinaryExpr):
            return self._record(expr, self._infer_binary(expr, scope))
        if isinstance(expr, IdentExpr):
            raise TopoDrawError(
                code="E200",
                name="UndefinedIdentifier",
                message=f"Undefined topological identifier '{expr.name}'.",
                span=expr.span,
            )
        raise TopoDrawError(
            code="E200",
            name="UnsupportedExpression",
            message=f"Cannot type-check expression: {expr!r}.",
            span=getattr(expr, "span", None),
        )

    def _infer_bb_atom(self, expr: BBSymbolExpr) -> TypeRecord:
        c = expr.canonical
        if c == "I":
            return TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=False, boundary_count=2, euler_char=1, metadata={"components": 1})
        if c == "K":
            return TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=True, boundary_count=0, genus_or_crosscaps=2, euler_char=0)
        if c == "M":
            return TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=False, boundary_count=1, genus_or_crosscaps=1, euler_char=0)
        raise TopoDrawError(
            code="E200",
            name="MissingDimensionSuperscript",
            message=f"Manifold base '{expr.raw}' requires a dimension superscript (e.g. \\mathbb{{T}}^2, \\mathbb{{R}}^3, \\mathbb{{S}}^1).",
            span=expr.span,
        )

    def _infer_bare_op(self, expr: OpMacroExpr) -> TypeRecord:
        n = expr.name
        if n == "\\Point":
            return TypeRecord(kind="PointSet", dim=0, orientable=True, closed=True, boundary_count=0, euler_char=1)
        if n == "\\Arc":
            return TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=False, boundary_count=2, euler_char=1, metadata={"components": 1})
        if n == "\\Disk":
            return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=1, genus_or_crosscaps=0, euler_char=1)
        if n == "\\Annulus":
            return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=2, genus_or_crosscaps=0, euler_char=0)
        if n == "\\Pants":
            return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=3, genus_or_crosscaps=0, euler_char=-1)
        if n == "\\KleinBottle":
            return TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=True, boundary_count=0, genus_or_crosscaps=2, euler_char=0)
        if n == "\\MobiusBand":
            return TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=False, boundary_count=1, genus_or_crosscaps=1, euler_char=0)
        if n in _CELL_ONLY_MACROS:
            raise TopoDrawError(
                code="E231",
                name="CellOutsideAssemble",
                message=f"Cellular building-block macro '{n}' must be used inside a \\begin{{assemble}}...\\end{{assemble}} block.",
                hint="Wrap 0/1/2/3-skeleton cells inside \\begin{assemble}[name=...] ... \\end{assemble}.",
                span=expr.span,
            )
        raise TopoDrawError(
            code="E200",
            name="OperatorRequiresArguments",
            message=f"Operator '{n}' must be invoked with arguments.",
            span=expr.span,
        )

    def _infer_subscript(self, expr: SubscriptExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        # 1. Orientable surface family \Sigma_{g} or \Sigma_{g,b}
        if isinstance(expr.base, SigmaExpr):
            if len(expr.args) not in (1, 2):
                raise TopoDrawError("E200", "InvalidSigmaParams", "\\Sigma expects 1 or 2 integer subscripts: \\Sigma_g or \\Sigma_{g,b}.", span=expr.span)
            g = self._eval_int(expr.args[0])
            b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
            if g is None or b is None or g < 0 or b < 0:
                raise TopoDrawError("E200", "InvalidSigmaParams", "\\Sigma_{g,b} requires non-negative integers g >= 0, b >= 0.", span=expr.span)
            return TypeRecord(
                kind="OrientableSurface",
                dim=2,
                orientable=True,
                closed=(b == 0),
                boundary_count=b,
                genus_or_crosscaps=g,
                euler_char=2 - 2 * g - b,
            )

        # 2. Non-orientable surface family N_{k} or N_{k,b}
        if isinstance(expr.base, IdentExpr) and expr.base.name == "N":
            if len(expr.args) in (1, 2):
                k = self._eval_int(expr.args[0])
                b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
                if k is not None and b is not None and k >= 1 and b >= 0:
                    return TypeRecord(
                        kind="NonOrientableSurface",
                        dim=2,
                        orientable=False,
                        closed=(b == 0),
                        boundary_count=b,
                        genus_or_crosscaps=k,
                        euler_char=2 - k - b,
                    )

        # 3. Dehn twist operator \Dehn_{\alpha}
        if isinstance(expr.base, OpMacroExpr) and expr.base.name == "\\Dehn":
            if len(expr.args) != 1:
                raise TopoDrawError("E200", "InvalidDehnAxis", "\\Dehn subscript requires exactly one axis curve.", span=expr.span)
            axis_rec = self._infer_expr(expr.args[0], scope)
            if not is_subtype(axis_rec.kind, "TwoSidedCurve") or axis_rec.sidedness != "TwoSided" or not axis_rec.simple:
                raise TopoDrawError(
                    code="E201",
                    name="InvalidDehnTwistAxis",
                    message=f"Dehn twist axis must be a simple, closed, two-sided curve (got kind='{axis_rec.kind}', sidedness={axis_rec.sidedness}, simple={axis_rec.simple}).",
                    hint="A one-sided curve (like the core of a Mobius band) has a non-orientable regular neighborhood and cannot define a Dehn twist.",
                    span=expr.span,
                )
            return TypeRecord(
                kind="MappingClass",
                host_surface=axis_rec.host_surface,
                ambient=axis_rec.ambient,
                metadata={"power": 1, "axis": expr.args[0]},
            )

        # 4. E104: bare T_{\alpha} shorthand when T is not bound
        if isinstance(expr.base, IdentExpr) and expr.base.name == "T" and SymbolKey("T") not in scope:
            raise TopoDrawError(
                code="E104",
                name="UnsupportedDehnShorthand",
                message="Bare 'T_{\\alpha}' shorthand is forbidden to prevent ambiguity with variable 'T'.",
                hint="Use '\\Dehn_{\\alpha}(\\beta)' (which typesets as T_{\\alpha}(\\beta) in LaTeX mode=source).",
                span=expr.span,
            )

        key = self._try_extract_symbol_key(expr)
        raise TopoDrawError(
            code="E200",
            name="UndefinedIdentifier",
            message=f"Undefined subscripted symbol '{key.display() if key else expr}'.",
            span=expr.span,
        )

    def _infer_superscript(self, expr: SuperscriptExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        if len(expr.args) != 1:
            raise TopoDrawError("E200", "InvalidSuperscript", "Expected single integer superscript.", span=expr.span)
        exp = self._eval_int(expr.args[0])
        if exp is None:
            raise TopoDrawError("E200", "InvalidSuperscript", "Superscript must be an integer literal.", span=expr.span)

        if isinstance(expr.base, BBSymbolExpr):
            c = expr.base.canonical
            if c == "R":
                if exp not in (2, 3):
                    raise TopoDrawError("E200", "UnsupportedDimension", f"\\mathbb{{R}}^{exp} unsupported; use \\mathbb{{R}}^2 or \\mathbb{{R}}^3.", span=expr.span)
                return TypeRecord(kind="AmbientSpace", dim=exp, orientable=True, closed=False, ambient=f"R{exp}")
            if c == "S":
                if exp == 0:
                    return TypeRecord(kind="PointSet", dim=0, orientable=True, closed=True, boundary_count=0, euler_char=2)
                if exp == 1:
                    return TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=True, boundary_count=0, euler_char=0, metadata={"components": 1})
                if exp == 2:
                    return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=True, boundary_count=0, genus_or_crosscaps=0, euler_char=2)
                if exp == 3:
                    return TypeRecord(kind="AmbientSpace", dim=3, orientable=True, closed=True, ambient="S3")
                raise TopoDrawError("E200", "UnsupportedDimension", f"Unsupported sphere dimension \\mathbb{{S}}^{exp}.", span=expr.span)
            if c == "T":
                if exp != 2:
                    raise TopoDrawError("E200", "UnsupportedDimension", f"Only 2-torus \\mathbb{{T}}^2 is supported (got \\mathbb{{T}}^{exp}).", span=expr.span)
                return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=True, boundary_count=0, genus_or_crosscaps=1, euler_char=0)
            if c == "D":
                if exp == 2:
                    return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=1, genus_or_crosscaps=0, euler_char=1)
                raise TopoDrawError("E200", "UnsupportedDimension", f"Unsupported disk dimension {expr.base.raw}^{exp}; use \\mathbb{{D}}^2 or \\Disk.", span=expr.span)
            if c == "RP":
                if exp != 2:
                    raise TopoDrawError("E200", "UnsupportedDimension", f"Only \\mathbb{{R}}P^2 is supported (got \\mathbb{{R}}P^{exp}).", span=expr.span)
                return TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=True, boundary_count=0, genus_or_crosscaps=1, euler_char=1)

        base_rec = self._infer_expr(expr.base, scope)
        if base_rec.kind == "MappingClass":
            return TypeRecord(
                kind="MappingClass",
                host_surface=base_rec.host_surface,
                ambient=base_rec.ambient,
                metadata={**base_rec.metadata, "power": base_rec.metadata.get("power", 1) * exp},
            )
        raise TopoDrawError("E200", "InvalidPower", f"Cannot raise '{base_rec.kind}' to power {exp}.", span=expr.span)

    def _infer_call(self, expr: CallExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        if isinstance(expr.callee, OpMacroExpr):
            return self._infer_op_call(expr.callee, expr.args, expr.is_angle, scope, expr.span)

        callee_rec = self._infer_expr(expr.callee, scope)
        if callee_rec.kind == "MappingClass":
            if len(expr.args) != 1:
                raise TopoDrawError("E200", "ArityError", "MappingClass application requires exactly 1 target curve.", span=expr.span)
            target_rec = self._infer_expr(expr.args[0], scope)
            if not is_subtype(target_rec.kind, "CurveOn"):
                raise TopoDrawError("E200", "InvalidMappingTarget", f"MappingClass can only act on a curve on a surface (got '{target_rec.kind}').", span=expr.args[0].span or expr.span)
            if callee_rec.host_surface != target_rec.host_surface:
                raise TopoDrawError(
                    code="E202",
                    name="AmbientMismatch",
                    message=f"MappingClass host surface '{callee_rec.host_surface}' does not match target curve host surface '{target_rec.host_surface}'.",
                    span=expr.span,
                )
            return target_rec

        raise TopoDrawError("E200", "NotCallable", f"Expression of type '{callee_rec.kind}' is not callable.", span=expr.span)

    def _surface_host_id(self, arg_expr: Expr, rec: TypeRecord) -> str:
        key = self._try_extract_symbol_key(arg_expr)
        if key is not None:
            return key.display()
        return f"anon_surf_{id(arg_expr)}"

    def _infer_op_call(
        self,
        op: OpMacroExpr,
        args: Tuple[Expr, ...],
        is_angle: bool,
        scope: Dict[SymbolKey, TypeRecord],
        span: Optional[SourceSpan],
    ) -> TypeRecord:
        name = op.name
        opts = op.options

        # --- Points(n) ---
        if name == "\\Points":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Points expects 1 positive integer argument.", span=span)
            n = self._eval_int(args[0])
            if n is None or n < 1:
                raise TopoDrawError("E200", "InvalidArgument", "\\Points(n) requires integer n >= 1.", span=span)
            return TypeRecord(kind="PointSet", dim=0, orientable=True, closed=True, boundary_count=0, euler_char=n)

        # --- Polygon<w_1, ..., w_m> ---
        if name == "\\Polygon":
            if not is_angle:
                raise TopoDrawError("E208", "InvalidPolygonWord", "\\Polygon requires angle brackets: \\Polygon\\langle a, b, a^{-1}, b^{-1} \\rangle.", span=span)
            analysis = analyze_polygon_word(args, span)
            kind = "OrientableSurface" if analysis.orientable else "NonOrientableSurface"
            return TypeRecord(
                kind=kind,
                dim=2,
                orientable=analysis.orientable,
                closed=(analysis.boundary_count == 0),
                boundary_count=analysis.boundary_count,
                genus_or_crosscaps=analysis.genus_or_crosscaps,
                euler_char=analysis.euler_char,
                metadata={"polygon": analysis},
            )

        # --- General Finite Multigraph: \Graph< (u_1,v_1), ... > ---
        if name == "\\Graph":
            if not is_angle:
                raise TopoDrawError("E214", "InvalidGraphSpec", "\\Graph requires angle brackets: \\Graph\\langle (1,2), (2,3), (3,1) \\rangle.", span=span)
            explicit_v = int(opts["vertices"]) if "vertices" in opts else None
            ga = analyze_graph_edges(args, explicit_v, span)
            return TypeRecord(
                kind="CombinatorialGraph",
                dim=1,
                orientable=True,
                closed=False,
                euler_char=ga.euler_char,
                metadata={"graph": ga, "vertices": ga.num_vertices, "edges": len(ga.edges), "betti_1": ga.betti_1, "components": ga.components},
            )

        # --- General Covering Graph: \CoveringGraph[sheets=n, perm=...](G, cut_edge) ---
        if name == "\\CoveringGraph":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\CoveringGraph expects (base_graph, cut_edge_index).", span=span)
            g_rec = self._infer_expr(args[0], scope)
            if g_rec.kind != "CombinatorialGraph" or "graph" not in g_rec.metadata:
                raise TopoDrawError("E214", "InvalidCoveringSpec", f"\\CoveringGraph first argument must be a \\Graph; got '{g_rec.kind}'.", span=args[0].span or span)
            cut_e = self._eval_int(args[1])
            if cut_e is None:
                raise TopoDrawError("E214", "InvalidCoveringSpec", "\\CoveringGraph second argument must be a 1-indexed integer edge index.", span=args[1].span or span)
            sheets = int(opts.get("sheets", 2))
            perm = parse_covering_permutation(opts.get("perm"), sheets, span)
            cov_ga = build_covering_graph_analysis(g_rec.metadata["graph"], sheets, cut_e, perm, span)
            return TypeRecord(
                kind="CombinatorialGraph",
                dim=1,
                orientable=True,
                closed=False,
                euler_char=cov_ga.euler_char,
                metadata={"graph": cov_ga, "vertices": cov_ga.num_vertices, "edges": len(cov_ga.edges), "betti_1": cov_ga.betti_1, "components": cov_ga.components, "sheets": sheets},
            )

        # --- General Graph Thickening: \Thickening(G) -> OrientableSurface of genus beta_1(G) ---
        if name == "\\Thickening":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Thickening expects 1 CombinatorialGraph argument.", span=span)
            g_rec = self._infer_expr(args[0], scope)
            if g_rec.kind != "CombinatorialGraph" or "graph" not in g_rec.metadata:
                raise TopoDrawError("E214", "InvalidThickening", f"\\Thickening requires a \\Graph or \\CoveringGraph; got '{g_rec.kind}'.", span=args[0].span or span)
            ga: GraphAnalysis = g_rec.metadata["graph"]
            if ga.components != 1:
                raise TopoDrawError(
                    code="E214",
                    name="DisconnectedGraphThickening",
                    message=f"\\Thickening requires a connected graph (got {ga.components} components).",
                    hint="Ensure every vertex is reachable or choose a transitive covering permutation.",
                    span=span,
                )
            genus = ga.betti_1
            return TypeRecord(
                kind="OrientableSurface",
                dim=2,
                orientable=True,
                closed=True,
                boundary_count=0,
                genus_or_crosscaps=genus,
                euler_char=2 - 2 * genus,
                ambient="R3",
                metadata={"handle_graph": ga},
            )

        # --- Edge Meridian Loop on a Thickened Graph Surface: \EdgeLoop[cut](S) or \EdgeLoop(S, i) ---
        if name == "\\EdgeLoop":
            if len(args) not in (1, 2):
                raise TopoDrawError("E200", "ArityError", "\\EdgeLoop expects (surface) or (surface, edge_index).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            ga = s_rec.metadata.get("handle_graph")
            if ga is None:
                raise TopoDrawError("E214", "InvalidEdgeLoopHost", "\\EdgeLoop requires a surface produced by \\Thickening(G).", span=args[0].span or span)
            if len(args) == 2:
                e_idx = self._eval_int(args[1])
                if e_idx is None or not (1 <= e_idx <= len(ga.edges)):
                    raise TopoDrawError("E206", "IndexOutOfRange", f"Edge index {e_idx} out of range 1..{len(ga.edges)}.", span=args[1].span or span)
            host_id = self._surface_host_id(args[0], s_rec)
            return TypeRecord(
                kind="TwoSidedCurve",
                dim=1,
                orientable=True,
                closed=True,
                simple=True,
                sidedness="TwoSided",
                host_surface=host_id,
                ambient=s_rec.ambient,
            )

        # --- Artin Braid: \Braid[strands=n]< \sigma_1, ... > ---
        if name == "\\Braid":
            if not is_angle:
                raise TopoDrawError("E211", "InvalidBraidWord", "\\Braid requires angle brackets: \\Braid[strands=n]\\langle \\sigma_1, \\sigma_2^{-1}, ... \\rangle.", span=span)
            if "strands" not in opts:
                raise TopoDrawError("E211", "InvalidBraidWord", "\\Braid requires explicit [strands=n] option.", span=span)
            try:
                strands = int(opts["strands"])
            except (TypeError, ValueError):
                raise TopoDrawError("E211", "InvalidBraidWord", f"Invalid strands count {opts['strands']!r}.", span=span)
            ba = analyze_braid_word(strands, args, span)
            return TypeRecord(
                kind="Braid",
                dim=1,
                orientable=True,
                closed=False,
                ambient="R3",
                map_kind="Embedding",
                euler_char=ba.strands,
                metadata={"braid": ba, "strands": ba.strands, "components": ba.closure_components, "writhe": ba.writhe},
            )

        # --- General Alexander Braid Closure: \BraidClosure(\beta) ---
        if name == "\\BraidClosure":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\BraidClosure expects 1 Braid argument.", span=span)
            b_rec = self._infer_expr(args[0], scope)
            if b_rec.kind != "Braid":
                raise TopoDrawError("E211", "InvalidBraidClosure", f"\\BraidClosure requires a Braid; got '{b_rec.kind}'.", span=args[0].span or span)
            ba: BraidAnalysis = b_rec.metadata["braid"]
            comps = ba.closure_components
            return TypeRecord(
                kind="Knot" if comps == 1 else "Link",
                dim=1,
                orientable=True,
                closed=True,
                boundary_count=0,
                euler_char=0,
                ambient="R3",
                map_kind="Embedding",
                simple=True,
                metadata={"family": "braid_closure", "components": comps, "crossing_number": len(ba.crossings), "braid": ba, "writhe": ba.writhe},
            )

        # --- General Torus Knots & Torus Links: \TorusKnot(p, q) / \TorusLink(p, q) ---
        if name in {"\\TorusKnot", "\\TorusLink"}:
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", f"{name} expects 2 integer arguments: (p, q).", span=span)
            p = self._eval_int(args[0])
            q = self._eval_int(args[1])
            if p is None or q is None or p == 0 or q == 0:
                raise TopoDrawError("E212", "InvalidTorusParameters", f"{name}(p, q) requires non-zero integers p, q.", span=span)
            d = math.gcd(abs(p), abs(q))
            if name == "\\TorusKnot" and d != 1:
                raise TopoDrawError(
                    code="E212",
                    name="NonCoprimeTorusKnot",
                    message=f"\\TorusKnot({p}, {q}) has gcd(|p|, |q|) = {d} > 1, producing a {d}-component link rather than a single knot.",
                    hint=f"Use \\TorusLink({p}, {q}) for a multi-component torus link, or choose coprime (p, q).",
                    span=span,
                )
            ap, aq = abs(p), abs(q)
            c_min = min(ap * (aq - 1), aq * (ap - 1)) if (ap >= 2 and aq >= 2) else 0
            return TypeRecord(
                kind="Knot" if d == 1 else "Link",
                dim=1,
                orientable=True,
                closed=True,
                boundary_count=0,
                euler_char=0,
                ambient="R3",
                map_kind="Embedding",
                simple=True,
                metadata={"family": "torus_knot" if d == 1 else "torus_link", "torus_pq": (p, q), "components": d, "crossing_number": c_min, "chirality": 1 if p * q > 0 else -1},
            )

        # --- Mirror Reflection: \Mirror(K) ---
        if name == "\\Mirror":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Mirror expects 1 Knot, Link, or Braid argument.", span=span)
            src = self._infer_expr(args[0], scope)
            if src.kind not in {"Knot", "Link", "Braid"}:
                raise TopoDrawError("E200", "InvalidMirrorTarget", f"\\Mirror requires a Knot, Link, or Braid; got '{src.kind}'.", span=args[0].span or span)
            new_meta = dict(src.metadata)
            new_meta["mirror"] = not bool(new_meta.get("mirror", False))
            if "chirality" in new_meta:
                new_meta["chirality"] = -int(new_meta["chirality"])
            return TypeRecord(
                kind=src.kind,
                dim=src.dim,
                orientable=src.orientable,
                closed=src.closed,
                boundary_count=src.boundary_count,
                euler_char=src.euler_char,
                ambient=src.ambient,
                map_kind=src.map_kind,
                simple=src.simple,
                metadata=new_meta,
            )

        # --- Canonical Surface Curves: \Meridian, \Longitude, \Waist, \Cuff, \Bridge, \Core, \Equator ---
        if name in {"\\Meridian", "\\Longitude", "\\Waist", "\\Cuff", "\\Bridge", "\\Core", "\\Equator"}:
            if len(args) < 1:
                raise TopoDrawError("E200", "ArityError", f"{name} requires a host surface argument.", span=span)
            host_raw = self._infer_expr(args[0], scope)
            host = host_raw.as_surface_view()
            if host is None:
                raise TopoDrawError("E200", "InvalidHostSurface", f"{name} expects a 2D Surface host; got '{host_raw.kind}'.", span=args[0].span or span)
            host_id = self._surface_host_id(args[0], host_raw)

            if name in {"\\Meridian", "\\Longitude"}:
                idx = self._eval_int(args[1]) if len(args) >= 2 else 1
                g = host.genus_or_crosscaps or 0
                if not host.orientable or idx is None or not (1 <= idx <= g):
                    raise TopoDrawError("E206", "IndexOutOfRange", f"{name} handle index {idx} out of range 1..{g} on orientable surface.", span=span)
            elif name == "\\Waist":
                idx = self._eval_int(args[1]) if len(args) >= 2 else 1
                g = host.genus_or_crosscaps or 0
                if not host.orientable or idx is None or not (1 <= idx < g):
                    raise TopoDrawError("E206", "IndexOutOfRange", f"\\Waist separating curve index {idx} requires 1 <= i < g (g={g}).", span=span)
            elif name == "\\Cuff":
                idx = self._eval_int(args[1]) if len(args) >= 2 else 1
                b = host.boundary_count or 0
                if idx is None or not (1 <= idx <= b):
                    raise TopoDrawError("E206", "IndexOutOfRange", f"\\Cuff boundary index {idx} out of range 1..{b}.", span=span)
            elif name == "\\Core":
                if not host.orientable and host.genus_or_crosscaps == 1 and host.boundary_count == 1:
                    return TypeRecord(
                        kind="OneSidedCurve",
                        dim=1,
                        orientable=False,
                        closed=True,
                        simple=True,
                        sidedness="OneSided",
                        host_surface=host_id,
                        ambient=host_raw.ambient,
                    )

            return TypeRecord(
                kind="TwoSidedCurve",
                dim=1,
                orientable=True,
                closed=True,
                simple=True,
                sidedness="TwoSided",
                host_surface=host_id,
                ambient=host_raw.ambient,
            )

        # --- \Curve(T^2, p, q) ---
        if name == "\\Curve":
            if len(args) != 3:
                raise TopoDrawError("E200", "ArityError", "\\Curve expects (torus, p, q).", span=span)
            host_raw = self._infer_expr(args[0], scope)
            host = host_raw.as_surface_view()
            if host is None or not host.orientable or host.genus_or_crosscaps != 1 or host.boundary_count != 0:
                raise TopoDrawError("E200", "InvalidCurveHost", "\\Curve(M, p, q) requires a closed torus \\mathbb{T}^2.", span=args[0].span or span)
            p = self._eval_int(args[1])
            q = self._eval_int(args[2])
            if p is None or q is None or (p == 0 and q == 0):
                raise TopoDrawError("E200", "InvalidSlope", "\\Curve slope (p, q) must be non-zero integers.", span=span)
            is_simple = math.gcd(abs(p), abs(q)) == 1
            host_id = self._surface_host_id(args[0], host_raw)
            return TypeRecord(
                kind="TwoSidedCurve" if is_simple else "CurveOn",
                dim=1,
                orientable=True,
                closed=True,
                simple=is_simple,
                sidedness="TwoSided" if is_simple else None,
                host_surface=host_id,
                ambient=host_raw.ambient,
                metadata={"slope": (p, q)},
            )

        # --- Intrinsic Relaxation: \Geodesic, \Relax, \GeodesicMesh ---
        if name in {"\\Geodesic", "\\Relax", "\\GeodesicMesh"}:
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", f"{name} expects 1 curve or triangulation argument.", span=span)
            inner = self._infer_expr(args[0], scope)
            if not (is_subtype(inner.kind, "CurveOn") or inner.kind == "Triangulation"):
                raise TopoDrawError("E200", "InvalidRelaxTarget", f"{name} requires a curve or triangulation; got '{inner.kind}'.", span=args[0].span or span)
            return inner

        # --- R^3 Embedding: \Embed(M, \mathbb{R}^3) ---
        if name == "\\Embed":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Embed expects (manifold, ambient_space).", span=span)
            m_rec = self._infer_expr(args[0], scope)
            a_rec = self._infer_expr(args[1], scope)
            if a_rec.kind != "AmbientSpace" or a_rec.dim != 3:
                raise TopoDrawError("E200", "InvalidAmbientSpace", "\\Embed requires a 3D ambient space (e.g. \\mathbb{R}^3).", span=args[1].span or span)
            if is_subtype(m_rec.kind, "Surface"):
                if (not m_rec.orientable) and m_rec.closed:
                    raise TopoDrawError(
                        code="E203",
                        name="NonEmbeddableClosedSurface",
                        message=f"Closed non-orientable surface (chi={m_rec.euler_char}) cannot be embedded in \\mathbb{{R}}^3 (Alexander duality).",
                        hint="Use \\Immerse[model=figure_8|bottle|boys_surface|cross_cap](M, \\mathbb{R}^3) instead.",
                        span=span,
                    )
                return TypeRecord(
                    kind="EmbeddedManifold",
                    dim=2,
                    orientable=m_rec.orientable,
                    closed=m_rec.closed,
                    boundary_count=m_rec.boundary_count,
                    genus_or_crosscaps=m_rec.genus_or_crosscaps,
                    euler_char=m_rec.euler_char,
                    ambient=a_rec.ambient,
                    map_kind="Embedding",
                    metadata=dict(m_rec.metadata),
                )
            raise TopoDrawError(
                code="E200",
                name="InvalidEmbedTarget",
                message=f"\\Embed expects a 2D Surface; got '{m_rec.kind}'.",
                hint="For 1D knots/links use \\TorusKnot, \\TorusLink, \\BraidClosure, or a \\begin{construct} spatial block.",
                span=args[0].span or span,
            )

        # --- R^3 Immersion: \Immerse[model=...](M, \mathbb{R}^3) ---
        if name == "\\Immerse":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Immerse expects (surface, \\mathbb{R}^3).", span=span)
            m_rec = self._infer_expr(args[0], scope)
            a_rec = self._infer_expr(args[1], scope)
            if not is_subtype(m_rec.kind, "Surface"):
                raise TopoDrawError("E200", "InvalidImmerseTarget", f"\\Immerse expects a 2D Surface; got '{m_rec.kind}'.", span=args[0].span or span)
            if a_rec.kind != "AmbientSpace" or a_rec.dim != 3:
                raise TopoDrawError("E200", "InvalidAmbientSpace", "\\Immerse target must be \\mathbb{R}^3.", span=args[1].span or span)
            model = str(opts.get("model", "bottle"))
            key = (bool(m_rec.orientable), int(m_rec.genus_or_crosscaps or 0), int(m_rec.boundary_count or 0))
            valid_models = _IMMERSION_MODELS.get(key)
            if valid_models is not None and model not in valid_models:
                raise TopoDrawError(
                    code="E200",
                    name="IncompatibleImmersionModel",
                    message=f"Immersion model '{model}' is incompatible with surface invariants {key}.",
                    hint=f"Supported models: {', '.join(sorted(valid_models))}.",
                    span=span,
                )
            return TypeRecord(
                kind="ImmersedManifold",
                dim=2,
                orientable=m_rec.orientable,
                closed=m_rec.closed,
                boundary_count=m_rec.boundary_count,
                genus_or_crosscaps=m_rec.genus_or_crosscaps,
                euler_char=m_rec.euler_char,
                ambient=a_rec.ambient,
                map_kind="Immersion",
                immersion_model=model,
                metadata=dict(m_rec.metadata),
            )

        # --- Mechanical Möller Self-Intersection Locus: \SelfInt(M_imm) ---
        if name == "\\SelfInt":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\SelfInt expects 1 ImmersedManifold argument.", span=span)
            m_rec = self._infer_expr(args[0], scope)
            if m_rec.kind != "ImmersedManifold":
                raise TopoDrawError("E200", "InvalidSelfIntTarget", f"\\SelfInt requires an ImmersedManifold; got '{m_rec.kind}'.", span=args[0].span or span)
            return TypeRecord(kind="SpatialGraph", dim=1, ambient=m_rec.ambient, host_surface=self._surface_host_id(args[0], m_rec))

        # --- General Planar Projection of 3D Knot/Link/Braid: \PlanarDiagram(G) ---
        if name == "\\PlanarDiagram":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\PlanarDiagram expects 1 SpatialGraph / Knot / Link / Braid argument.", span=span)
            g_rec = self._infer_expr(args[0], scope)
            if not is_subtype(g_rec.kind, "SpatialGraph") or g_rec.ambient is None:
                raise TopoDrawError(
                    code="E210",
                    name="AbstractGraphPlanarProjection",
                    message="\\PlanarDiagram requires a 3D-realized Knot, Link, Braid, or SpatialGraph.",
                    span=args[0].span or span,
                )
            return TypeRecord(kind="PlanarDiagram", dim=2, metadata=dict(g_rec.metadata))

        # --- Flat Torus Lattice Triangulation: \LatticeTriangulate[m,n,shear,diag](M) ---
        if name == "\\LatticeTriangulate":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\LatticeTriangulate expects 1 torus argument.", span=span)
            host_raw = self._infer_expr(args[0], scope)
            host = host_raw.as_surface_view()
            if host is None or not host.orientable or host.genus_or_crosscaps != 1 or host.boundary_count != 0:
                raise TopoDrawError("E209", "InvalidTriangulationTopology", "\\LatticeTriangulate requires a closed torus \\mathbb{T}^2.", span=args[0].span or span)
            m = int(opts.get("m", 3))
            n = int(opts.get("n", 3))
            shear = int(opts.get("shear", 0))
            if m < 3 or n < 3:
                raise TopoDrawError(
                    code="E209",
                    name="InvalidTriangulationTopology",
                    message=f"Simplicial torus triangulation requires m >= 3 and n >= 3 (got m={m}, n={n}).",
                    hint="Values m < 3 or n < 3 create degenerate multi-edges or self-loops.",
                    span=span,
                )
            V = m * n
            E = 3 * m * n
            F = 2 * m * n
            return TypeRecord(
                kind="Triangulation",
                dim=2,
                orientable=True,
                closed=True,
                euler_char=V - E + F,
                host_surface=self._surface_host_id(args[0], host_raw),
                ambient=host_raw.ambient,
                metadata={"m": m, "n": n, "shear": shear, "V": V, "E": E, "F": F},
            )

        # --- Skeleton Extraction: \Vertices, \Edges, \Faces ---
        if name in {"\\Vertices", "\\Edges", "\\Faces"}:
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", f"{name} expects 1 Triangulation or Graph argument.", span=span)
            src = self._infer_expr(args[0], scope)
            if src.kind not in {"Triangulation", "Graph", "SpatialGraph"}:
                raise TopoDrawError("E200", "InvalidSkeletonSource", f"{name} requires a Triangulation or Graph; got '{src.kind}'.", span=args[0].span or span)
            if name == "\\Vertices":
                return TypeRecord(kind="VertexSet", dim=0, host_surface=src.host_surface, ambient=src.ambient)
            if name == "\\Edges":
                return TypeRecord(kind="Graph", dim=1, host_surface=src.host_surface, ambient=src.ambient)
            return TypeRecord(kind="Submanifold", dim=2, host_surface=src.host_surface, ambient=src.ambient)

        # --- Surface Topological Surgery: \Puncture, \CapDisk, \Cut ---
        if name in {"\\Puncture", "\\CapDisk", "\\Cut"}:
            if len(args) < 1:
                raise TopoDrawError("E200", "ArityError", f"{name} requires a surface argument.", span=span)
            s_raw = self._infer_expr(args[0], scope)
            s = s_raw.as_surface_view()
            if s is None:
                raise TopoDrawError("E200", "InvalidSurfaceOp", f"{name} requires a 2D Surface; got '{s_raw.kind}'.", span=args[0].span or span)
            g = s.genus_or_crosscaps or 0
            b = s.boundary_count or 0
            ori = bool(s.orientable)
            if name == "\\Puncture":
                n_p = self._eval_int(args[1]) if len(args) >= 2 else 1
                if n_p is None or n_p < 1:
                    raise TopoDrawError("E200", "InvalidArgument", "\\Puncture count must be >= 1.", span=span)
                b += n_p
            elif name == "\\CapDisk":
                if b < 1:
                    raise TopoDrawError("E206", "IncompatibleBoundaryGluing", "Cannot cap boundary on a closed surface (b = 0).", span=span)
                b -= 1
            elif name == "\\Cut":
                if len(args) != 2:
                    raise TopoDrawError("E200", "ArityError", "\\Cut expects (surface, simple_closed_curve).", span=span)
                c_rec = self._infer_expr(args[1], scope)
                if not is_subtype(c_rec.kind, "SimpleClosedCurve") or not c_rec.simple:
                    raise TopoDrawError("E207", "NonSimpleCutOrSurgery", "\\Cut requires a simple closed curve.", span=args[1].span or span)
                if c_rec.sidedness == "OneSided":
                    b += 1
                    g = max(0, g - 1)
                    if g == 0:
                        ori = True
                else:
                    b += 2
                    g = max(0, g - 1)
            chi = (2 - 2 * g - b) if ori else (2 - g - b)
            return TypeRecord(
                kind="OrientableSurface" if ori else "NonOrientableSurface",
                dim=2,
                orientable=ori,
                closed=(b == 0),
                boundary_count=b,
                genus_or_crosscaps=g,
                euler_char=chi,
            )

        # --- CellComplex k-Skeleton Extraction: \Skeleton(X, k) ---
        if name == "\\Skeleton":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Skeleton expects 2 arguments: (cell_complex, max_dim).", span=span)
            cx_rec = self._infer_expr(args[0], scope)
            if cx_rec.kind != "CellComplex":
                raise TopoDrawError(
                    code="E231",
                    name="InvalidSkeletonSource",
                    message=f"\\Skeleton requires a CellComplex from \\begin{{assemble}}; got '{cx_rec.kind}'.",
                    span=args[0].span or span,
                )
            k_dim = self._eval_int(args[1])
            if k_dim is None or k_dim not in (0, 1, 2, 3):
                raise TopoDrawError(
                    code="E206",
                    name="IndexOutOfRange",
                    message=f"\\Skeleton dimension k must be in {{0, 1, 2, 3}}; got {k_dim}.",
                    span=args[1].span or span,
                )
            return TypeRecord(
                kind="CellComplex",
                dim=min(k_dim, cx_rec.dim or 0),
                orientable=True,
                closed=cx_rec.closed if k_dim >= (cx_rec.dim or 0) else False,
                ambient="R3",
                metadata={**cx_rec.metadata, "skeleton_dim": k_dim},
            )

        if name in _CELL_ONLY_MACROS:
            raise TopoDrawError(
                code="E231",
                name="CellOutsideAssemble",
                message=f"Cellular building-block macro '{name}' must be used inside a \\begin{{assemble}}...\\end{{assemble}} block.",
                hint="Wrap 0/1/2/3-skeleton cells inside \\begin{assemble}[name=...] ... \\end{assemble}.",
                span=span,
            )

        raise TopoDrawError("E200", "UnsupportedOperator", f"Operator '{name}' is not supported in TopoDraw v2.0.", span=span)

    def _infer_unary(self, expr: UnaryExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        if expr.op == "-":
            inner = self._infer_expr(expr.operand, scope)
            if inner.kind != "Scalar":
                raise TopoDrawError("E200", "InvalidNegation", f"Unary '-' only applies to Scalar (got '{inner.kind}').", span=expr.span)
            return TypeRecord(kind="Scalar", metadata={"value": -inner.metadata["value"]})
        if expr.op == "\\partial":
            inner = self._infer_expr(expr.operand, scope)
            sv = inner.as_surface_view()
            if sv is None:
                raise TopoDrawError("E200", "InvalidBoundary", f"\\partial requires a manifold with boundary; got '{inner.kind}'.", span=expr.span)
            b = sv.boundary_count or 0
            if b == 0:
                raise TopoDrawError("E206", "EmptyBoundary", "Surface has no boundary components (b = 0).", span=expr.span)
            if expr.index is not None:
                idx = self._eval_int(expr.index[0])
                if idx is None or not (1 <= idx <= b):
                    raise TopoDrawError("E206", "IndexOutOfRange", f"Boundary index {idx} out of range 1..{b}.", span=expr.span)
                return TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=True, boundary_count=0, euler_char=0, metadata={"components": 1})
            return TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=True, boundary_count=0, euler_char=0, metadata={"components": b})
        raise TopoDrawError("E200", "UnsupportedUnary", f"Unsupported unary op '{expr.op}'.", span=expr.span)

    def _infer_binary(self, expr: BinaryExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        l_rec = self._infer_expr(expr.left, scope)
        r_rec = self._infer_expr(expr.right, scope)

        if expr.op == "\\#":
            # 1D Knot Connected Sum: K_1 # K_2
            if l_rec.kind == "Knot" and r_rec.kind == "Knot":
                c1 = int(l_rec.metadata.get("crossing_number", 0))
                c2 = int(r_rec.metadata.get("crossing_number", 0))
                return TypeRecord(
                    kind="Knot",
                    dim=1,
                    orientable=True,
                    closed=True,
                    boundary_count=0,
                    euler_char=0,
                    ambient="R3",
                    map_kind="Embedding",
                    simple=True,
                    metadata={"family": "composite_knot", "components": 1, "crossing_number": c1 + c2},
                )
            # 2D Surface Connected Sum: M_1 # M_2
            ls = l_rec.as_surface_view()
            rs = r_rec.as_surface_view()
            if ls is not None and rs is not None:
                ori = bool(ls.orientable) and bool(rs.orientable)
                b = (ls.boundary_count or 0) + (rs.boundary_count or 0)
                chi = (ls.euler_char or 0) + (rs.euler_char or 0) - 2
                gk = (2 - chi - b) // 2 if ori else (2 - chi - b)
                return TypeRecord(
                    kind="OrientableSurface" if ori else "NonOrientableSurface",
                    dim=2,
                    orientable=ori,
                    closed=(b == 0),
                    boundary_count=b,
                    genus_or_crosscaps=gk,
                    euler_char=chi,
                )
            raise TopoDrawError(
                code="E205",
                name="ConnectedSumDimensionMismatch",
                message=f"Connected sum '#' requires two Surfaces or two 1D Knots (got '{l_rec.kind}' and '{r_rec.kind}').",
                span=expr.span,
            )

        if expr.op == "\\setminus":
            if l_rec.kind != "AmbientSpace" or l_rec.dim != 3:
                raise TopoDrawError("E200", "InvalidComplement", "Left side of \\setminus must be a 3D ambient space (\\mathbb{R}^3 or \\mathbb{S}^3).", span=expr.span)
            if r_rec.ambient is None:
                raise TopoDrawError(
                    code="E204",
                    name="ComplementOfAbstractManifold",
                    message=f"Cannot form complement in {l_rec.ambient} of unrealized abstract object '{r_rec.kind}'.",
                    hint="Realize the manifold in R^3 via \\Embed or \\Immerse first.",
                    span=expr.right.span or expr.span,
                )
            return TypeRecord(kind="Open3Manifold", dim=3, orientable=True, closed=False, ambient=l_rec.ambient)

        if expr.op == "\\sqcup":
            if l_rec.kind == "CurveManifold" and r_rec.kind == "CurveManifold":
                c1 = int(l_rec.metadata.get("components", 1))
                c2 = int(r_rec.metadata.get("components", 1))
                return TypeRecord(
                    kind="CurveManifold",
                    dim=1,
                    orientable=True,
                    closed=bool(l_rec.closed) and bool(r_rec.closed),
                    boundary_count=(l_rec.boundary_count or 0) + (r_rec.boundary_count or 0),
                    euler_char=(l_rec.euler_char or 0) + (r_rec.euler_char or 0),
                    metadata={"components": c1 + c2},
                )
            ls = l_rec.as_surface_view()
            rs = r_rec.as_surface_view()
            if ls is not None and rs is not None:
                c1 = int(ls.metadata.get("components", 1))
                c2 = int(rs.metadata.get("components", 1))
                ori = bool(ls.orientable) and bool(rs.orientable)
                return TypeRecord(
                    kind="OrientableSurface" if ori else "NonOrientableSurface",
                    dim=2,
                    orientable=ori,
                    closed=bool(ls.closed) and bool(rs.closed),
                    boundary_count=(ls.boundary_count or 0) + (rs.boundary_count or 0),
                    genus_or_crosscaps=(ls.genus_or_crosscaps or 0) + (rs.genus_or_crosscaps or 0),
                    euler_char=(ls.euler_char or 0) + (rs.euler_char or 0),
                    metadata={"components": c1 + c2},
                )
            raise TopoDrawError("E200", "IncompatibleDisjointUnion", f"Cannot take disjoint union of '{l_rec.kind}' and '{r_rec.kind}'.", span=expr.span)

        if expr.op == "\\times":
            if l_rec.kind == "CurveManifold" and r_rec.kind == "CurveManifold" and l_rec.closed and r_rec.closed:
                return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=True, boundary_count=0, genus_or_crosscaps=1, euler_char=0)
            if l_rec.kind == "CurveManifold" and r_rec.kind == "CurveManifold" and (l_rec.closed != r_rec.closed):
                return TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=2, genus_or_crosscaps=0, euler_char=0)
            raise TopoDrawError("E200", "UnsupportedProduct", f"Unsupported Cartesian product '{l_rec.kind} \\times {r_rec.kind}'.", span=expr.span)

        if expr.op == "\\circ":
            if l_rec.kind == "MappingClass" and r_rec.kind == "MappingClass":
                if l_rec.host_surface != r_rec.host_surface:
                    raise TopoDrawError("E202", "AmbientMismatch", "Cannot compose MappingClasses on different host surfaces.", span=expr.span)
                return TypeRecord(kind="MappingClass", host_surface=l_rec.host_surface, ambient=l_rec.ambient)
            raise TopoDrawError("E200", "InvalidComposition", "\\circ applies only to MappingClass objects.", span=expr.span)

        raise TopoDrawError("E200", "UnsupportedBinaryOp", f"Unsupported binary operator '{expr.op}'.", span=expr.span)
