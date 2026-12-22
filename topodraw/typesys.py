"""Static topological type system and compile-time invariant checker (TopoDraw v1.1)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .ast_nodes import (
    BBSymbolExpr,
    BinaryExpr,
    BindingStmt,
    CallExpr,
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
from .errors import SourceSpan, TopoDrawError


# ============================================================================
# Static Type Hierarchy & Topological Invariant Descriptors
# ============================================================================


# Nominal subtyping DAG: child -> set of direct parents
_SUBTYPE_PARENTS: Dict[str, Tuple[str, ...]] = {
    "TopoObj": (),
    "AmbientSpace": ("TopoObj",),
    "Manifold": ("TopoObj",),
    "PointSet": ("Manifold",),
    "CurveManifold": ("Manifold",),
    "Surface": ("Manifold",),
    "OrientableSurface": ("Surface",),
    "NonOrientableSurface": ("Surface",),
    "Manifold3D": ("Manifold",),
    "Open3Manifold": ("Manifold",),
    "CWComplex": ("TopoObj",),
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
    ambient: Optional[str] = None  # None | "R2" | "R3" | "S3" | entity/symbol key
    map_kind: Optional[str] = None  # None | "Embedding" | "Immersion"
    simple: Optional[bool] = None
    sidedness: Optional[str] = None  # None | "TwoSided" | "OneSided"
    host_surface: Optional[str] = None
    immersion_model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_surface_view(self) -> Optional["TypeRecord"]:
        """Project a 2D RealizedManifold onto its underlying Surface traits."""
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

    def as_boundary_surface_view(self) -> Optional["TypeRecord"]:
        """Project a 2D surface OR the boundary of a 3D compact manifold (B^3, S^1 x D^2) onto a Surface view."""
        sv = self.as_surface_view()
        if sv is not None:
            return sv
        if (is_subtype(self.kind, "Manifold3D") or (is_subtype(self.kind, "RealizedManifold") and self.dim == 3)):
            topo = self.metadata.get("topology")
            if topo == "ball3":
                return TypeRecord(
                    kind="OrientableSurface",
                    dim=2,
                    orientable=True,
                    closed=True,
                    boundary_count=0,
                    genus_or_crosscaps=0,
                    euler_char=2,
                    ambient=self.ambient,
                    metadata={"topology": "sphere", **self.metadata},
                )
            if topo == "solid_torus":
                return TypeRecord(
                    kind="OrientableSurface",
                    dim=2,
                    orientable=True,
                    closed=True,
                    boundary_count=0,
                    genus_or_crosscaps=1,
                    euler_char=0,
                    ambient=self.ambient,
                    metadata={"topology": "torus", **self.metadata},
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

    # Group occurrences by edge label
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
            # Edge k runs from corner k to corner (k + 1) % m along polygon boundary.
            # If sign == +1, oriented start is k and end is (k+1)%m.
            # If sign == -1, oriented start is (k+1)%m and end is k.
            si, ei = (i, (i + 1) % m) if ti.sign == 1 else ((i + 1) % m, i)
            sj, ej = (j, (j + 1) % m) if tj.sign == 1 else ((j + 1) % m, j)
            union(si, sj)
            union(ei, ej)
            if ti.sign == tj.sign:
                orientable = False

    v_classes = {find(k) for k in range(m)}
    num_vertices = len(v_classes)
    euler_char = num_vertices - num_unique_edges + 1

    # Count topological boundary circles by connected components of unpaired boundary edges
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
# Supported Immersion Models & 1D Knot / Link / Braid Catalogs (v1.1)
# ============================================================================

_KLEIN_MODELS = frozenset({"bottle", "figure_8", "lawson"})
_RP2_MODELS = frozenset({"boys_surface", "cross_cap", "roman_surface"})

KNOT_CATALOG: Dict[str, Dict[str, Any]] = {
    "unknot": {
        "canonical": "unknot",
        "rolfsen": "0_1",
        "components": 1,
        "crossing_number": 0,
        "chirality": 0,
        "mirror": False,
        "seifert_genus": 0,
        "determinant": 1,
        "alexander_poly": "1",
        "alternating": True,
        "hyperbolic": False,
    },
    "trefoil": {
        "canonical": "trefoil",
        "rolfsen": "3_1",
        "components": 1,
        "crossing_number": 3,
        "chirality": 1,
        "mirror": False,
        "torus_pq": (2, 3),
        "seifert_genus": 1,
        "determinant": 3,
        "alexander_poly": "t - 1 + t^{-1}",
        "alternating": True,
        "hyperbolic": False,
    },
    "left_trefoil": {
        "canonical": "trefoil",
        "rolfsen": "3_1",
        "components": 1,
        "crossing_number": 3,
        "chirality": -1,
        "mirror": True,
        "torus_pq": (2, 3),
        "seifert_genus": 1,
        "determinant": 3,
        "alexander_poly": "t - 1 + t^{-1}",
        "alternating": True,
        "hyperbolic": False,
    },
    "figure_eight": {
        "canonical": "figure_eight",
        "rolfsen": "4_1",
        "components": 1,
        "crossing_number": 4,
        "chirality": 0,
        "mirror": False,
        "seifert_genus": 1,
        "determinant": 5,
        "alexander_poly": "-t + 3 - t^{-1}",
        "alternating": True,
        "hyperbolic": True,
    },
    "cinquefoil": {
        "canonical": "cinquefoil",
        "rolfsen": "5_1",
        "components": 1,
        "crossing_number": 5,
        "chirality": 1,
        "mirror": False,
        "torus_pq": (2, 5),
        "seifert_genus": 2,
        "determinant": 5,
        "alexander_poly": "t^2 - t + 1 - t^{-1} + t^{-2}",
        "alternating": True,
        "hyperbolic": False,
    },
    "three_twist": {
        "canonical": "three_twist",
        "rolfsen": "5_2",
        "components": 1,
        "crossing_number": 5,
        "chirality": 1,
        "mirror": False,
        "seifert_genus": 1,
        "determinant": 7,
        "alexander_poly": "2t - 3 + 2t^{-1}",
        "alternating": True,
        "hyperbolic": True,
    },
    "stevedore": {
        "canonical": "stevedore",
        "rolfsen": "6_1",
        "components": 1,
        "crossing_number": 6,
        "chirality": 1,
        "mirror": False,
        "seifert_genus": 1,
        "determinant": 9,
        "alexander_poly": "-2t + 5 - 2t^{-1}",
        "alternating": True,
        "hyperbolic": True,
    },
}

_KNOT_ALIASES: Dict[str, str] = {
    "0_1": "unknot",
    "3_1": "trefoil",
    "right_trefoil": "trefoil",
    "4_1": "figure_eight",
    "figure8": "figure_eight",
    "5_1": "cinquefoil",
    "solomon_seal": "cinquefoil",
    "5_2": "three_twist",
    "6_1": "stevedore",
}

LINK_CATALOG: Dict[str, Dict[str, Any]] = {
    "unlink_2": {
        "canonical": "unlink_2",
        "rolfsen": "0_1^2",
        "components": 2,
        "crossing_number": 0,
        "chirality": 0,
        "linking_matrix": [[0, 0], [0, 0]],
        "determinant": 0,
        "alternating": True,
        "hyperbolic": False,
        "split": True,
    },
    "hopf": {
        "canonical": "hopf",
        "rolfsen": "2_1^2",
        "components": 2,
        "crossing_number": 2,
        "chirality": 1,
        "torus_pq": (2, 2),
        "linking_matrix": [[0, 1], [1, 0]],
        "determinant": 2,
        "alternating": True,
        "hyperbolic": False,
        "split": False,
    },
    "solomon": {
        "canonical": "solomon",
        "rolfsen": "4_1^2",
        "components": 2,
        "crossing_number": 4,
        "chirality": 1,
        "torus_pq": (2, 4),
        "linking_matrix": [[0, 2], [2, 0]],
        "determinant": 4,
        "alternating": True,
        "hyperbolic": False,
        "split": False,
    },
    "whitehead": {
        "canonical": "whitehead",
        "rolfsen": "5_1^2",
        "components": 2,
        "crossing_number": 5,
        "chirality": 1,
        "linking_matrix": [[0, 0], [0, 0]],
        "determinant": 8,
        "alternating": True,
        "hyperbolic": True,
        "split": False,
    },
    "borromean": {
        "canonical": "borromean",
        "rolfsen": "6_2^3",
        "components": 3,
        "crossing_number": 6,
        "chirality": 0,
        "linking_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "determinant": 16,
        "alternating": True,
        "hyperbolic": True,
        "brunnian": True,
        "split": False,
    },
}

_LINK_ALIASES: Dict[str, str] = {
    "unlink": "unlink_2",
    "2_1^2": "hopf",
    "hopf_link": "hopf",
    "4_1^2": "solomon",
    "solomon_link": "solomon",
    "5_1^2": "whitehead",
    "whitehead_link": "whitehead",
    "6_2^3": "borromean",
    "borromean_rings": "borromean",
}


def resolve_knot_spec(raw_name: str, span: Optional[SourceSpan]) -> Dict[str, Any]:
    key = _KNOT_ALIASES.get(raw_name, raw_name)
    if key not in KNOT_CATALOG:
        raise TopoDrawError(
            code="E212",
            name="UnknownKnotOrLinkTemplate",
            message=f"Unknown knot template '{raw_name}'.",
            hint=f"Supported knot templates: {sorted(KNOT_CATALOG.keys())}.",
            span=span,
        )
    return dict(KNOT_CATALOG[key])


def resolve_link_spec(raw_name: str, span: Optional[SourceSpan]) -> Dict[str, Any]:
    key = _LINK_ALIASES.get(raw_name, raw_name)
    if key not in LINK_CATALOG:
        raise TopoDrawError(
            code="E212",
            name="UnknownKnotOrLinkTemplate",
            message=f"Unknown link template '{raw_name}'.",
            hint=f"Supported link templates: {sorted(LINK_CATALOG.keys())}.",
            span=span,
        )
    return dict(LINK_CATALOG[key])


@dataclass(frozen=True)
class BraidAnalysis:
    strands: int
    crossings: Tuple[Tuple[int, int], ...]  # tuple of (generator_index 1..n-1, sign +1|-1)
    permutation: Tuple[int, ...]            # 0-indexed induced permutation in S_n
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

    # Compute exact induced permutation in S_n and disjoint cycle count (= closure components)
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
    expr_types: Dict[int, TypeRecord]  # id(expr) -> TypeRecord


class TypeChecker:
    """Static topological type checker enforcing rules E104, E201-E210, E301."""

    def __init__(self) -> None:
        self.env: Dict[SymbolKey, TypeRecord] = {}
        self.expr_types: Dict[int, TypeRecord] = {}

    def check_program(self, program: Program) -> CheckResult:
        for unit in program.units:
            if isinstance(unit, TopodrawBlock):
                self._check_block_stmts(unit.statements, dict(self.env), commit=True)
            elif isinstance(unit, TopofigureBlock):
                fig_env = dict(self.env)
                for shared in unit.shared_blocks:
                    fig_env = self._check_block_stmts(shared.statements, fig_env, commit=True)
                for panel in unit.panels:
                    self._check_block_stmts(panel.statements, dict(fig_env), commit=False)
        return CheckResult(symbols=dict(self.env), expr_types=dict(self.expr_types))

    def _check_block_stmts(
        self,
        stmts: Tuple[Any, ...],
        scope: Dict[SymbolKey, TypeRecord],
        commit: bool,
    ) -> Dict[SymbolKey, TypeRecord]:
        for stmt in stmts:
            if isinstance(stmt, BindingStmt):
                rec = self._infer_expr(stmt.value, scope)
                if stmt.type_annot is not None:
                    self._check_type_annot(stmt.type_annot, rec)
                scope[stmt.target] = rec
                if commit:
                    self.env[stmt.target] = rec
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
        # 1. Bound symbol lookup (supports G_{\text{flat}}, \alpha_1, S', etc.)
        key = self._try_extract_symbol_key(expr)
        if key is not None and key in scope:
            return self._record(expr, scope[key])

        # 2. Primitives & literals
        if isinstance(expr, NumberExpr):
            return self._record(expr, TypeRecord(kind="Scalar"))
        if isinstance(expr, TextLitExpr):
            return self._record(expr, TypeRecord(kind="Text"))
        if isinstance(expr, SetLitExpr):
            for el in expr.elements:
                self._infer_expr(el, scope)
            return self._record(expr, TypeRecord(kind="Set"))
        if isinstance(expr, TupleLitExpr):
            for el in expr.elements:
                self._infer_expr(el, scope)
            return self._record(expr, TypeRecord(kind="Tuple"))
        if isinstance(expr, IntervalLitExpr):
            return self._record(
                expr,
                TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=False, boundary_count=2, euler_char=1),
            )
        if isinstance(expr, BBSymbolExpr):
            return self._infer_bb_atom(expr)
        if isinstance(expr, OpMacroExpr):
            return self._infer_bare_op(expr)

        # 3. Subscripts: \Sigma_{g,b}, N_{k,b}, \Dehn_{\alpha}
        if isinstance(expr, SubscriptExpr):
            return self._infer_subscript(expr, scope)

        # 4. Superscripts: \mathbb{R}^3, \mathbb{T}^2, \mathbb{R}P^2, \Dehn_{\alpha}^{k}, f^{-1}
        if isinstance(expr, SuperscriptExpr):
            return self._infer_superscript(expr, scope)

        # 5. Calls: \Op(...), \Polygon\langle ... \rangle, \Dehn_{\alpha}(\beta), f(\gamma)
        if isinstance(expr, CallExpr):
            return self._infer_call(expr, scope)

        # 6. Unary & Binary operators
        if isinstance(expr, UnaryExpr):
            return self._infer_unary(expr, scope)
        if isinstance(expr, BinaryExpr):
            return self._infer_binary(expr, scope)

        # 7. Unbound identifier
        if isinstance(expr, IdentExpr):
            raise TopoDrawError(
                code="E105",
                name="UnboundIdentifier",
                message=f"Identifier '{expr.name}' is not bound in the current scope.",
                span=expr.span,
            )
        raise TopoDrawError(
            code="E105",
            name="UnboundExpression",
            message=f"Unable to resolve symbol '{key.display() if key else expr}'.",
            span=expr.span,
        )

    def _infer_bb_atom(self, expr: BBSymbolExpr) -> TypeRecord:
        c = expr.canonical
        if c == "I":
            return self._record(
                expr,
                TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=False, boundary_count=2, euler_char=1),
            )
        if c == "K":
            return self._record(
                expr,
                TypeRecord(
                    kind="NonOrientableSurface",
                    dim=2,
                    orientable=False,
                    closed=True,
                    boundary_count=0,
                    genus_or_crosscaps=2,
                    euler_char=0,
                ),
            )
        if c == "M":
            return self._record(
                expr,
                TypeRecord(
                    kind="NonOrientableSurface",
                    dim=2,
                    orientable=False,
                    closed=False,
                    boundary_count=1,
                    genus_or_crosscaps=1,
                    euler_char=0,
                ),
            )
        raise TopoDrawError(
            code="E200",
            name="MissingDimensionExponent",
            message=f"Symbol '{expr.raw}' requires a dimension superscript (e.g. \\mathbb{{R}}^3, \\mathbb{{T}}^2, \\mathbb{{R}}P^2).",
            span=expr.span,
        )

    def _infer_bare_op(self, expr: OpMacroExpr) -> TypeRecord:
        name = expr.name
        if name == "\\Point":
            return self._record(expr, TypeRecord(kind="PointSet", dim=0, orientable=True, closed=True, euler_char=1))
        if name == "\\Annulus":
            return self._record(
                expr,
                TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=2, genus_or_crosscaps=0, euler_char=0),
            )
        if name == "\\Pants":
            return self._record(
                expr,
                TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=3, genus_or_crosscaps=0, euler_char=-1),
            )
        if name == "\\KleinBottle":
            return self._record(
                expr,
                TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=True, boundary_count=0, genus_or_crosscaps=2, euler_char=0),
            )
        if name == "\\MobiusBand":
            return self._record(
                expr,
                TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=False, boundary_count=1, genus_or_crosscaps=1, euler_char=0),
            )
        if name == "\\Knot":
            raw_t = str(expr.options.get("type", "trefoil"))
            spec = resolve_knot_spec(raw_t, expr.span)
            mirror_flag = bool(spec.get("mirror", False))
            if str(expr.options.get("mirror", "")).lower() in {"true", "1", "yes"}:
                mirror_flag = not mirror_flag
            chi_sign = -spec["chirality"] if (mirror_flag and not spec.get("mirror", False)) else spec["chirality"]
            return self._record(
                expr,
                TypeRecord(
                    kind="Knot",
                    dim=1,
                    orientable=True,
                    closed=True,
                    boundary_count=0,
                    euler_char=0,
                    ambient="R3",
                    map_kind="Embedding",
                    metadata={
                        **spec,
                        "mirror": mirror_flag,
                        "chirality": chi_sign,
                        "kink": str(expr.options.get("kink", "")).lower() in {"true", "1", "yes"},
                    },
                ),
            )
        if name == "\\Link":
            raw_t = str(expr.options.get("type", "hopf"))
            spec = resolve_link_spec(raw_t, expr.span)
            mirror_flag = str(expr.options.get("mirror", "")).lower() in {"true", "1", "yes"}
            return self._record(
                expr,
                TypeRecord(
                    kind="Link",
                    dim=1,
                    orientable=True,
                    closed=True,
                    boundary_count=0,
                    euler_char=0,
                    ambient="R3",
                    map_kind="Embedding",
                    metadata={**spec, "mirror": mirror_flag},
                ),
            )
        raise TopoDrawError(
            code="E200",
            name="OperatorRequiresArguments",
            message=f"Operator '{name}' cannot be used without arguments.",
            span=expr.span,
        )

    def _infer_subscript(self, expr: SubscriptExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        # Case 1: \Sigma_{g} or \Sigma_{g, b}
        if isinstance(expr.base, SigmaExpr):
            if len(expr.args) not in (1, 2):
                raise TopoDrawError(
                    code="E200",
                    name="InvalidSigmaIndices",
                    message="\\Sigma expects 1 or 2 non-negative integer subscripts (g) or (g, b).",
                    span=expr.span,
                )
            g = self._eval_int(expr.args[0])
            b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
            if g is None or b is None or g < 0 or b < 0:
                raise TopoDrawError(
                    code="E200",
                    name="InvalidSigmaIndices",
                    message="Genus g and boundary count b of \\Sigma_{g,b} must be non-negative integers.",
                    span=expr.span,
                )
            return self._record(
                expr,
                TypeRecord(
                    kind="OrientableSurface",
                    dim=2,
                    orientable=True,
                    closed=(b == 0),
                    boundary_count=b,
                    genus_or_crosscaps=g,
                    euler_char=2 - 2 * g - b,
                ),
            )

        # Case 2: N_{k} or N_{k, b} (non-orientable surface family when N not shadowed)
        if isinstance(expr.base, IdentExpr) and expr.base.name == "N" and SymbolKey("N") not in scope:
            if len(expr.args) in (1, 2):
                k = self._eval_int(expr.args[0])
                b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
                if k is not None and b is not None and k >= 1 and b >= 0:
                    return self._record(
                        expr,
                        TypeRecord(
                            kind="NonOrientableSurface",
                            dim=2,
                            orientable=False,
                            closed=(b == 0),
                            boundary_count=b,
                            genus_or_crosscaps=k,
                            euler_char=2 - k - b,
                        ),
                    )

        # Case 3: \Dehn_{\alpha} -> MappingClass<S>
        if isinstance(expr.base, OpMacroExpr) and expr.base.name == "\\Dehn":
            if len(expr.args) != 1:
                raise TopoDrawError(
                    code="E201",
                    name="InvalidDehnTwistAxis",
                    message="\\Dehn expects exactly one axis curve subscript, e.g. \\Dehn_{\\alpha}.",
                    span=expr.span,
                )
            axis = self._infer_expr(expr.args[0], scope)
            if not is_subtype(axis.kind, "TwoSidedCurve") or axis.sidedness != "TwoSided" or axis.simple is False:
                raise TopoDrawError(
                    code="E201",
                    name="InvalidDehnTwistAxis",
                    message=(
                        f"Dehn twist axis must be a simple closed two-sided curve (TwoSidedCurve); "
                        f"got '{axis.kind}' (simple={axis.simple}, sidedness={axis.sidedness})."
                    ),
                    hint="A one-sided curve (e.g. core of a Mobius band) has a Mobius neighborhood, not an annulus.",
                    span=expr.span,
                )
            return self._record(
                expr,
                TypeRecord(
                    kind="MappingClass",
                    ambient=axis.ambient,
                    host_surface=axis.host_surface or axis.ambient,
                    metadata={"power": 1, "convention": expr.base.options.get("convention", "right")},
                ),
            )

        # Case 4: Explicitly reject bare T_{\alpha} shorthand per TopoDraw locked decision (E104)
        if isinstance(expr.base, IdentExpr) and expr.base.name == "T":
            raise TopoDrawError(
                code="E104",
                name="UnsupportedDehnShorthand",
                message="Unbound shorthand 'T_{...}' is disabled in TopoDraw v1.1.",
                hint="Use '\\Dehn_{\\alpha}(\\beta)' (which still typesets as T_\\alpha(\\beta) in LaTeX mode=source).",
                span=expr.span,
            )

        raise TopoDrawError(
            code="E105",
            name="UnboundIdentifier",
            message=f"Unbound subscripted identifier.",
            span=expr.span,
        )

    def _infer_superscript(self, expr: SuperscriptExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        if len(expr.args) != 1:
            raise TopoDrawError(
                code="E200",
                name="InvalidSuperscript",
                message="Superscript expects a single integer exponent.",
                span=expr.span,
            )
        exp = self._eval_int(expr.args[0])
        if exp is None:
            raise TopoDrawError(
                code="E200",
                name="InvalidSuperscript",
                message="Superscript exponent must evaluate to an integer.",
                span=expr.span,
            )

        # Blackboard-bold spaces & manifolds
        if isinstance(expr.base, BBSymbolExpr):
            c = expr.base.canonical
            if c == "R":
                if exp in (2, 3):
                    return self._record(
                        expr,
                        TypeRecord(kind="AmbientSpace", dim=exp, orientable=True, closed=False, ambient=f"R{exp}"),
                    )
            elif c == "S":
                if exp == 0:
                    return self._record(expr, TypeRecord(kind="PointSet", dim=0, orientable=True, closed=True, euler_char=2))
                if exp == 1:
                    return self._record(
                        expr,
                        TypeRecord(
                            kind="CurveManifold",
                            dim=1,
                            orientable=True,
                            closed=True,
                            boundary_count=0,
                            euler_char=0,
                            metadata={"components": 1},
                        ),
                    )
                if exp == 2:
                    return self._record(expr, TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=True, boundary_count=0, genus_or_crosscaps=0, euler_char=2))
                if exp == 3:
                    return self._record(expr, TypeRecord(kind="AmbientSpace", dim=3, orientable=True, closed=True, ambient="S3"))
            elif c == "T" and exp == 2:
                return self._record(expr, TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=True, boundary_count=0, genus_or_crosscaps=1, euler_char=0))
            elif c == "D" and exp == 2:
                return self._record(expr, TypeRecord(kind="OrientableSurface", dim=2, orientable=True, closed=False, boundary_count=1, genus_or_crosscaps=0, euler_char=1))
            elif c == "D" and exp == 3:
                return self._record(
                    expr,
                    TypeRecord(
                        kind="Manifold3D",
                        dim=3,
                        orientable=True,
                        closed=False,
                        boundary_count=1,
                        genus_or_crosscaps=0,
                        euler_char=1,
                        metadata={"topology": "ball3"},
                    ),
                )
            elif c == "RP" and exp == 2:
                return self._record(expr, TypeRecord(kind="NonOrientableSurface", dim=2, orientable=False, closed=True, boundary_count=0, genus_or_crosscaps=1, euler_char=1))
            raise TopoDrawError(
                code="E200",
                name="UnsupportedManifoldDimension",
                message=f"Unsupported manifold/space '{expr.base.raw}^{exp}' in TopoDraw v1.1 (dimensions 0..2 + R^3/S^3 ambient).",
                span=expr.span,
            )

        # MappingClass power: \Dehn_{\alpha}^{k} or f^{-1}
        base_rec = self._infer_expr(expr.base, scope)
        if base_rec.kind == "MappingClass":
            meta = dict(base_rec.metadata)
            meta["power"] = meta.get("power", 1) * exp
            return self._record(
                expr,
                TypeRecord(
                    kind="MappingClass",
                    ambient=base_rec.ambient,
                    host_surface=base_rec.host_surface,
                    metadata=meta,
                ),
            )

        raise TopoDrawError(
            code="E200",
            name="InvalidSuperscriptTarget",
            message=f"Cannot raise type '{base_rec.kind}' to exponent {exp}.",
            span=expr.span,
        )

    def _infer_call(self, expr: CallExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        callee = expr.callee

        # Functional alias: \Sigma(g) or \Sigma(g, b) -> OrientableSurface \Sigma_{g,b}
        if isinstance(callee, SigmaExpr):
            if len(expr.args) not in (1, 2):
                raise TopoDrawError(
                    code="E200",
                    name="InvalidSigmaIndices",
                    message="\\Sigma expects 1 or 2 non-negative integer arguments (g) or (g, b).",
                    span=expr.span,
                )
            g = self._eval_int(expr.args[0])
            b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
            if g is None or b is None or g < 0 or b < 0:
                raise TopoDrawError(
                    code="E200",
                    name="InvalidSigmaIndices",
                    message="Genus g and boundary count b of \\Sigma(g, b) must be non-negative integers.",
                    span=expr.span,
                )
            return self._record(
                expr,
                TypeRecord(
                    kind="OrientableSurface",
                    dim=2,
                    orientable=True,
                    closed=(b == 0),
                    boundary_count=b,
                    genus_or_crosscaps=g,
                    euler_char=2 - 2 * g - b,
                ),
            )

        # Special form: \Polygon\langle ... \rangle or \Polygon(...)
        if isinstance(callee, OpMacroExpr) and callee.name == "\\Polygon":
            analysis = analyze_polygon_word(expr.args, expr.span)
            s_kind = "OrientableSurface" if analysis.orientable else "NonOrientableSurface"
            return self._record(
                expr,
                TypeRecord(
                    kind=s_kind,
                    dim=2,
                    orientable=analysis.orientable,
                    closed=(analysis.boundary_count == 0),
                    boundary_count=analysis.boundary_count,
                    genus_or_crosscaps=analysis.genus_or_crosscaps,
                    euler_char=analysis.euler_char,
                    metadata={"polygon": analysis},
                ),
            )

        # Special form: \Braid[strands=n]\langle \sigma_1, \sigma_2^{-1}, ... \rangle
        if isinstance(callee, OpMacroExpr) and callee.name == "\\Braid":
            strands = int(callee.options.get("strands", 3))
            b_an = analyze_braid_word(strands, expr.args, expr.span)
            return self._record(
                expr,
                TypeRecord(
                    kind="Braid",
                    dim=1,
                    orientable=True,
                    closed=False,
                    boundary_count=2 * b_an.strands,
                    euler_char=b_an.strands,
                    ambient="R3",
                    map_kind="Embedding",
                    metadata={
                        "braid": b_an,
                        "strands": b_an.strands,
                        "closure_components": b_an.closure_components,
                        "writhe": b_an.writhe,
                    },
                ),
            )

        # Standard operator calls
        if isinstance(callee, OpMacroExpr):
            return self._record(expr, self._infer_op_call(callee, expr.args, expr.span, scope))

        # MappingClass application: \Dehn_{\alpha}^{k}(\beta) or f(\beta)
        callee_rec = self._infer_expr(callee, scope)
        if callee_rec.kind == "MappingClass":
            if len(expr.args) != 1:
                raise TopoDrawError(
                    code="E200",
                    name="ArityError",
                    message="MappingClass application expects exactly 1 target curve/submanifold argument.",
                    span=expr.span,
                )
            target = self._infer_expr(expr.args[0], scope)
            if not is_subtype(target.kind, "Submanifold"):
                raise TopoDrawError(
                    code="E201",
                    name="InvalidMappingClassTarget",
                    message=f"MappingClass can only act on a 1D Submanifold on the same surface; got '{target.kind}'.",
                    span=expr.span,
                )
            t_host = target.host_surface or target.ambient
            if callee_rec.host_surface != t_host:
                raise TopoDrawError(
                    code="E202",
                    name="AmbientMismatch",
                    message=(
                        f"Dehn twist axis surface '{callee_rec.host_surface}' does not match "
                        f"target curve surface '{t_host}'."
                    ),
                    span=expr.span,
                )
            return self._record(expr, target)

        raise TopoDrawError(
            code="E200",
            name="NotCallable",
            message=f"Expression of type '{callee_rec.kind}' is not callable.",
            span=expr.span,
        )

    def _surface_host_id(self, arg_expr: Expr, rec: TypeRecord) -> str:
        k = self._try_extract_symbol_key(arg_expr)
        if k is not None:
            return k.display()
        return f"anon_surface_{id(arg_expr)}"

    @staticmethod
    def _wedge_summand_counts(rec: TypeRecord) -> Tuple[int, int, int]:
        """Extract (spheres, circles, tori) summand counts for wedge sums & CW retracts."""
        if rec.kind == "CWComplex" and (
            "spheres" in rec.metadata or "circles" in rec.metadata or "tori" in rec.metadata
        ):
            return (
                int(rec.metadata.get("spheres", 0)),
                int(rec.metadata.get("circles", 0)),
                int(rec.metadata.get("tori", 0)),
            )
        sv = rec.as_surface_view()
        if sv is not None and sv.orientable and (sv.boundary_count or 0) == 0:
            if sv.genus_or_crosscaps == 0:
                return (1, 0, 0)
            if sv.genus_or_crosscaps == 1:
                return (0, 0, 1)
        if is_subtype(rec.kind, "CurveManifold") and rec.closed:
            return (0, int(rec.metadata.get("components", 1)), 0)
        return (0, 0, 0)

    def _infer_op_call(
        self,
        op: OpMacroExpr,
        args: Tuple[Expr, ...],
        span: Optional[SourceSpan],
        scope: Dict[SymbolKey, TypeRecord],
    ) -> TypeRecord:
        name = op.name
        opts = op.options

        if name == "\\Points":
            n = self._eval_int(args[0]) if len(args) == 1 else None
            if n is None or n < 1:
                raise TopoDrawError("E200", "InvalidArgument", "\\Points(n) expects a positive integer n.", span=span)
            return self._record(
                op,
                TypeRecord(kind="PointSet", dim=0, orientable=True, closed=True, euler_char=n),
            )

        # Canonical curves on surfaces (and boundaries of 3D compact manifolds)
        if name in {"\\Meridian", "\\Longitude", "\\Waist", "\\Cuff"}:
            if name == "\\Meridian" and len(args) == 1:
                s_rec = self._infer_expr(args[0], scope)
                surf = s_rec.as_boundary_surface_view()
                idx: Optional[int] = 1
            elif len(args) == 2:
                s_rec = self._infer_expr(args[0], scope)
                surf = s_rec.as_boundary_surface_view() if name in {"\\Meridian", "\\Longitude"} else s_rec.as_surface_view()
                idx = self._eval_int(args[1])
            else:
                raise TopoDrawError("E200", "ArityError", f"{name} expects (surface, index).", span=span)
            if surf is None or not surf.orientable or idx is None or idx < 1:
                raise TopoDrawError(
                    "E200",
                    "InvalidCurveHost",
                    f"{name} requires an orientable surface and a 1-based integer index.",
                    span=span,
                )
            g = surf.genus_or_crosscaps or 0
            b = surf.boundary_count or 0
            if name in {"\\Meridian", "\\Longitude"} and idx > g:
                raise TopoDrawError("E206", "IndexOutOfRange", f"{name} index {idx} exceeds genus {g}.", span=span)
            if name == "\\Waist" and idx >= g:
                raise TopoDrawError("E206", "IndexOutOfRange", f"\\Waist index {idx} must satisfy 1 <= i < {g}.", span=span)
            if name == "\\Cuff" and idx > b:
                raise TopoDrawError("E206", "IndexOutOfRange", f"\\Cuff index {idx} exceeds boundary count {b}.", span=span)
            count = int(opts.get("count", 1))
            if count < 1:
                raise TopoDrawError("E200", "InvalidArgument", f"{name}[count=k] requires integer k >= 1.", span=span)
            host_id = self._surface_host_id(args[0], s_rec)
            return TypeRecord(
                kind="TwoSidedCurve",
                dim=1,
                orientable=True,
                closed=True,
                simple=True,
                sidedness="TwoSided",
                ambient=host_id,
                host_surface=host_id,
                metadata={"placement": opts.get("at"), "count": count},
            )

        if name == "\\Equator":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Equator expects (sphere_or_torus_or_ball).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            surf = s_rec.as_boundary_surface_view()
            if surf is None or not surf.orientable or (surf.genus_or_crosscaps not in {0, 1}) or (surf.boundary_count or 0) != 0:
                raise TopoDrawError(
                    "E200",
                    "InvalidEquatorHost",
                    "\\Equator requires a closed sphere (S^2 / B^3) or torus (T^2 / S^1 x D^2).",
                    span=span,
                )
            host_id = self._surface_host_id(args[0], s_rec)
            return TypeRecord(
                kind="TwoSidedCurve",
                dim=1,
                orientable=True,
                closed=True,
                simple=True,
                sidedness="TwoSided",
                ambient=host_id,
                host_surface=host_id,
                metadata={"curve_kind": "equator", "placement": str(opts.get("plane", opts.get("position", "horizontal")))},
            )

        if name == "\\MeridianDisk":
            if len(args) == 1:
                s_rec = self._infer_expr(args[0], scope)
                idx = 1
            elif len(args) == 2:
                s_rec = self._infer_expr(args[0], scope)
                idx = self._eval_int(args[1])
            else:
                raise TopoDrawError("E200", "ArityError", "\\MeridianDisk expects (surface) or (surface, handle_index).", span=span)
            surf = s_rec.as_boundary_surface_view()
            if surf is None or not surf.orientable or idx is None or idx < 1:
                raise TopoDrawError(
                    "E200",
                    "InvalidDiskHost",
                    "\\MeridianDisk requires an orientable surface with genus >= 1 (or a solid torus).",
                    span=span,
                )
            g = surf.genus_or_crosscaps or 0
            if idx > g:
                raise TopoDrawError("E206", "IndexOutOfRange", f"\\MeridianDisk index {idx} exceeds genus {g}.", span=span)
            count = int(opts.get("count", 1))
            if count < 1:
                raise TopoDrawError("E200", "InvalidArgument", "\\MeridianDisk[count=k] requires k >= 1.", span=span)
            host_id = self._surface_host_id(args[0], s_rec)
            return TypeRecord(
                kind="Submanifold",
                dim=2,
                orientable=True,
                closed=False,
                boundary_count=1,
                euler_char=count,
                ambient=host_id,
                host_surface=host_id,
                metadata={"submanifold_disk": True, "handle_index": idx, "placement": opts.get("at"), "count": count},
            )

        if name == "\\Bridge":
            if len(args) != 3:
                raise TopoDrawError("E200", "ArityError", "\\Bridge expects (surface, i, j).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            surf = s_rec.as_surface_view()
            i, j = self._eval_int(args[1]), self._eval_int(args[2])
            if surf is None or not surf.orientable or i is None or j is None or i == j:
                raise TopoDrawError("E200", "InvalidBridge", "\\Bridge requires an orientable surface and two distinct handle indices.", span=span)
            g = surf.genus_or_crosscaps or 0
            if not (1 <= i <= g and 1 <= j <= g):
                raise TopoDrawError("E206", "IndexOutOfRange", f"Handle indices ({i}, {j}) out of range 1..{g}.", span=span)
            host_id = self._surface_host_id(args[0], s_rec)
            return TypeRecord(
                kind="TwoSidedCurve",
                dim=1,
                orientable=True,
                closed=True,
                simple=True,
                sidedness="TwoSided",
                ambient=host_id,
                host_surface=host_id,
            )

        if name == "\\Core":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Core expects (surface_or_solid_torus).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            host_id = self._surface_host_id(args[0], s_rec)
            if (is_subtype(s_rec.kind, "Manifold3D") or (is_subtype(s_rec.kind, "RealizedManifold") and s_rec.dim == 3)) and s_rec.metadata.get("topology") == "solid_torus":
                return TypeRecord(
                    kind="SpatialGraph",
                    dim=1,
                    orientable=True,
                    closed=True,
                    simple=True,
                    ambient=s_rec.ambient or "R3",
                    host_surface=host_id,
                    metadata={"core_of_solid_torus": True},
                )
            surf = s_rec.as_surface_view()
            if surf is None:
                raise TopoDrawError("E200", "InvalidArgument", "\\Core expects a Möbius band, Annulus, or solid torus S^1 x D^2.", span=span)
            if not surf.orientable and surf.genus_or_crosscaps == 1 and surf.boundary_count == 1:
                return TypeRecord(
                    kind="OneSidedCurve",
                    dim=1,
                    orientable=True,
                    closed=True,
                    simple=True,
                    sidedness="OneSided",
                    ambient=host_id,
                    host_surface=host_id,
                )
            if surf.orientable and surf.genus_or_crosscaps == 0 and surf.boundary_count == 2:
                return TypeRecord(
                    kind="TwoSidedCurve",
                    dim=1,
                    orientable=True,
                    closed=True,
                    simple=True,
                    sidedness="TwoSided",
                    ambient=host_id,
                    host_surface=host_id,
                )
            raise TopoDrawError("E200", "InvalidCoreTarget", "\\Core is only defined for \\MobiusBand, \\Annulus, or solid torus S^1 x D^2.", span=span)

        if name == "\\Curve":
            if len(args) != 3:
                raise TopoDrawError("E200", "ArityError", "\\Curve expects (torus, p, q).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            surf = s_rec.as_surface_view()
            p, q = self._eval_int(args[1]), self._eval_int(args[2])
            if surf is None or not surf.orientable or surf.genus_or_crosscaps != 1 or surf.boundary_count != 0:
                raise TopoDrawError("E200", "InvalidCurveHost", "\\Curve(T^2, p, q) requires a closed torus.", span=span)
            if p is None or q is None or (p == 0 and q == 0):
                raise TopoDrawError("E200", "InvalidCurveSlope", "(p, q) must be a non-zero integer pair.", span=span)
            is_simple = math.gcd(abs(p), abs(q)) == 1
            host_id = self._surface_host_id(args[0], s_rec)
            return TypeRecord(
                kind="TwoSidedCurve" if is_simple else "CurveOn",
                dim=1,
                orientable=True,
                closed=True,
                simple=is_simple,
                sidedness="TwoSided" if is_simple else None,
                ambient=host_id,
                host_surface=host_id,
                metadata={"slope": (p, q)},
            )

        if name in {"\\Geodesic", "\\Relax", "\\GeodesicMesh"}:
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", f"{name} expects exactly 1 curve or triangulation argument.", span=span)
            target = self._infer_expr(args[0], scope)
            if not (is_subtype(target.kind, "CurveOn") or is_subtype(target.kind, "Triangulation")):
                raise TopoDrawError(
                    "E200",
                    "InvalidRelaxTarget",
                    f"{name} requires a CurveOn or Triangulation; got '{target.kind}'.",
                    span=span,
                )
            return target

        # Triangulation & surface graph operators
        if name == "\\LatticeTriangulate":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\LatticeTriangulate expects (torus).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            surf = s_rec.as_surface_view()
            if surf is None or not surf.orientable or surf.genus_or_crosscaps != 1 or surf.boundary_count != 0:
                raise TopoDrawError(
                    "E209",
                    "InvalidTriangulationTopology",
                    "\\LatticeTriangulate requires a closed torus (T^2 or Embed(T^2, R^3)).",
                    span=span,
                )
            m = int(opts.get("m", 3))
            n = int(opts.get("n", 3))
            if m < 3 or n < 3:
                raise TopoDrawError(
                    "E209",
                    "InvalidTriangulationTopology",
                    f"Simplicial lattice triangulation on T^2 requires m >= 3 and n >= 3 (got m={m}, n={n}).",
                    span=span,
                )
            host_id = self._surface_host_id(args[0], s_rec)
            v_cnt = m * n
            return TypeRecord(
                kind="Triangulation",
                dim=2,
                orientable=True,
                closed=True,
                euler_char=0,
                ambient=host_id,
                host_surface=host_id,
                metadata={"V": v_cnt, "E": 3 * v_cnt, "F": 2 * v_cnt, "m": m, "n": n, "shear": int(opts.get("shear", 0))},
            )

        if name == "\\Triangulate":
            if len(args) == 1:
                s_rec = self._infer_expr(args[0], scope)
                surf = s_rec.as_surface_view()
                if surf is None:
                    raise TopoDrawError("E209", "InvalidTriangulationTopology", "\\Triangulate requires a 2D surface.", span=span)
                host_id = self._surface_host_id(args[0], s_rec)
                return TypeRecord(kind="Triangulation", dim=2, orientable=surf.orientable, closed=surf.closed, euler_char=surf.euler_char, ambient=host_id, host_surface=host_id)
            raise TopoDrawError("E200", "ArityError", "\\Triangulate expects (surface) or (surface, V, F).", span=span)

        if name == "\\Vertices":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Vertices expects 1 argument.", span=span)
            t = self._infer_expr(args[0], scope)
            if not (is_subtype(t.kind, "Triangulation") or is_subtype(t.kind, "Graph")):
                raise TopoDrawError("E200", "InvalidArgument", "\\Vertices requires a Triangulation or Graph.", span=span)
            return TypeRecord(kind="VertexSet", dim=0, ambient=t.ambient, host_surface=t.host_surface)

        if name == "\\Edges":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Edges expects 1 argument.", span=span)
            t = self._infer_expr(args[0], scope)
            if not (is_subtype(t.kind, "Triangulation") or is_subtype(t.kind, "Graph")):
                raise TopoDrawError("E200", "InvalidArgument", "\\Edges requires a Triangulation or Graph.", span=span)
            return TypeRecord(kind="Submanifold", dim=1, ambient=t.ambient, host_surface=t.host_surface)

        if name == "\\Faces":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Faces expects 1 argument.", span=span)
            t = self._infer_expr(args[0], scope)
            if not is_subtype(t.kind, "Triangulation"):
                raise TopoDrawError("E200", "InvalidArgument", "\\Faces requires a Triangulation.", span=span)
            return TypeRecord(kind="Submanifold", dim=2, ambient=t.ambient, host_surface=t.host_surface)

        if name == "\\DualGraph":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\DualGraph expects 1 argument.", span=span)
            t = self._infer_expr(args[0], scope)
            if not is_subtype(t.kind, "Triangulation"):
                raise TopoDrawError("E200", "InvalidArgument", "\\DualGraph requires a Triangulation.", span=span)
            return TypeRecord(kind="Graph", dim=1, ambient=t.ambient, host_surface=t.host_surface)

        # Cutting, capping, puncturing, surgery
        if name == "\\Cut":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Cut expects (surface, curve).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            c_rec = self._infer_expr(args[1], scope)
            surf = s_rec.as_surface_view()
            if surf is None:
                raise TopoDrawError("E207", "NonSimpleCutOrSurgery", "\\Cut requires a 2D surface.", span=span)
            if not (is_subtype(c_rec.kind, "SimpleClosedCurve") or is_subtype(c_rec.kind, "EssentialArc")) or c_rec.simple is False:
                raise TopoDrawError("E207", "NonSimpleCutOrSurgery", "\\Cut requires a SimpleClosedCurve or EssentialArc.", span=span)
            delta_b = 2 if c_rec.sidedness == "TwoSided" else 1
            new_b = (surf.boundary_count or 0) + delta_b
            return TypeRecord(
                kind=surf.kind,
                dim=2,
                orientable=surf.orientable,
                closed=False,
                boundary_count=new_b,
                euler_char=surf.euler_char,
            )

        if name == "\\Surgery":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Surgery expects (surface, two_sided_curve).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            c_rec = self._infer_expr(args[1], scope)
            surf = s_rec.as_surface_view()
            if surf is None or not is_subtype(c_rec.kind, "TwoSidedCurve"):
                raise TopoDrawError("E207", "NonSimpleCutOrSurgery", "\\Surgery requires a surface and a TwoSidedCurve.", span=span)
            return TypeRecord(
                kind=surf.kind,
                dim=2,
                orientable=surf.orientable,
                closed=surf.closed,
                boundary_count=surf.boundary_count,
                euler_char=(surf.euler_char or 0) + 2,
            )

        if name == "\\Puncture":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Puncture expects (surface, count).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            surf = s_rec.as_surface_view()
            n = self._eval_int(args[1])
            if surf is None or n is None or n < 1:
                raise TopoDrawError("E200", "InvalidArgument", "\\Puncture requires a surface and positive integer count.", span=span)
            return TypeRecord(
                kind=surf.kind,
                dim=2,
                orientable=surf.orientable,
                closed=False,
                boundary_count=(surf.boundary_count or 0) + n,
                genus_or_crosscaps=surf.genus_or_crosscaps,
                euler_char=(surf.euler_char or 0) - n,
            )

        # R^3 / Container Embeddings (1D Knots/Links, 2D Surfaces, and 3D Compact Manifolds)
        if name == "\\Embed":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Embed expects (manifold, ambient_space_or_container).", span=span)
            m_rec = self._infer_expr(args[0], scope)
            amb = self._infer_expr(args[1], scope)
            container_id: Optional[str] = None
            if amb.kind == "AmbientSpace" and amb.ambient in {"R3", "S3"}:
                amb_label = amb.ambient
            elif is_subtype(amb.kind, "Manifold3D") or (is_subtype(amb.kind, "RealizedManifold") and amb.dim == 3):
                container_id = self._surface_host_id(args[1], amb)
                amb_label = amb.ambient or "R3"
            elif (amb.as_surface_view() is not None and amb.as_surface_view().orientable
                  and amb.as_surface_view().genus_or_crosscaps == 0 and (amb.as_surface_view().boundary_count or 0) == 0):
                container_id = self._surface_host_id(args[1], amb)
                amb_label = amb.ambient or "R3"
            else:
                raise TopoDrawError(
                    "E200",
                    "InvalidAmbient",
                    "\\Embed target ambient must be \\mathbb{R}^3, \\mathbb{S}^3, a 3D container (e.g. \\mathbb{B}^3), or a bounding sphere \\mathbb{S}^2.",
                    span=span,
                )
            if is_subtype(m_rec.kind, "CurveManifold"):
                comps = int(m_rec.metadata.get("components", 1))
                if not m_rec.closed:
                    raise TopoDrawError(
                        "E212",
                        "OpenCurveEmbeddingUnsupported",
                        "Knot/link embedding requires closed 1-manifold components (\\mathbb{S}^1).",
                        span=span,
                    )
                if "link" in opts:
                    raw_link = str(opts["link"]).strip().lower()
                    if raw_link == "unlink" and comps >= 2:
                        spec = {
                            "canonical": f"unlink_{comps}",
                            "rolfsen": f"0_1^{comps}",
                            "components": comps,
                            "crossing_number": 0,
                            "chirality": 0,
                            "linking_matrix": [[0] * comps for _ in range(comps)],
                            "determinant": 0,
                            "alternating": True,
                            "hyperbolic": False,
                            "split": True,
                        }
                    else:
                        spec = resolve_link_spec(str(opts["link"]), span)
                    if comps != spec["components"]:
                        raise TopoDrawError(
                            code="E212",
                            name="LinkComponentCountMismatch",
                            message=(
                                f"Link template '{spec['canonical']}' requires {spec['components']} S^1 components, "
                                f"but source 1-manifold has {comps}."
                            ),
                            hint=f"Pass a {spec['components']}-component disjoint union of \\mathbb{{S}}^1.",
                            span=span,
                        )
                    return TypeRecord(
                        kind="Link",
                        dim=1,
                        orientable=True,
                        closed=True,
                        boundary_count=0,
                        euler_char=0,
                        ambient=amb_label,
                        map_kind="Embedding",
                        metadata={**spec, "mirror": str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}, "container": container_id},
                    )
                if "knot" in opts:
                    if comps != 1:
                        raise TopoDrawError(
                            code="E212",
                            name="LinkComponentCountMismatch",
                            message=f"Single knot embedding requires 1 S^1 component, but source 1-manifold has {comps}.",
                            hint="Use \\Embed[link=...] for multi-component links.",
                            span=span,
                        )
                    spec = resolve_knot_spec(str(opts["knot"]), span)
                    mirror_flag = bool(spec.get("mirror", False))
                    if str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}:
                        mirror_flag = not mirror_flag
                    return TypeRecord(
                        kind="Knot",
                        dim=1,
                        orientable=True,
                        closed=True,
                        boundary_count=0,
                        euler_char=0,
                        ambient=amb_label,
                        map_kind="Embedding",
                        metadata={**spec, "mirror": mirror_flag, "container": container_id},
                    )
                if comps == 1:
                    spec = dict(KNOT_CATALOG["unknot"])
                    return TypeRecord(
                        kind="Knot",
                        dim=1,
                        orientable=True,
                        closed=True,
                        boundary_count=0,
                        euler_char=0,
                        ambient=amb_label,
                        map_kind="Embedding",
                        metadata={**spec, "container": container_id},
                    )
                return TypeRecord(
                    kind="Link",
                    dim=1,
                    orientable=True,
                    closed=True,
                    boundary_count=0,
                    euler_char=0,
                    ambient=amb_label,
                    map_kind="Embedding",
                    metadata={
                        "canonical": f"unlink_{comps}",
                        "rolfsen": f"0_1^{comps}",
                        "components": comps,
                        "crossing_number": 0,
                        "linking_matrix": [[0] * comps for _ in range(comps)],
                        "container": container_id,
                    },
                )
            if is_subtype(m_rec.kind, "Manifold3D"):
                topo3 = str(m_rec.metadata.get("topology", "ball3"))
                default_layout = "heegaard" if (container_id is not None and topo3 == "solid_torus") else "standard"
                return TypeRecord(
                    kind="EmbeddedManifold",
                    dim=3,
                    orientable=bool(m_rec.orientable),
                    closed=bool(m_rec.closed),
                    boundary_count=m_rec.boundary_count,
                    genus_or_crosscaps=m_rec.genus_or_crosscaps,
                    euler_char=m_rec.euler_char,
                    ambient=amb_label,
                    map_kind="Embedding",
                    metadata={
                        **m_rec.metadata,
                        "container": container_id,
                        "layout": str(opts.get("layout", default_layout)),
                    },
                )
            if not is_subtype(m_rec.kind, "Surface"):
                raise TopoDrawError("E200", "InvalidArgument", "\\Embed expects a 1D curve manifold, 2D surface, or 3D compact manifold.", span=span)
            if not m_rec.orientable and m_rec.closed:
                raise TopoDrawError(
                    code="E203",
                    name="NonEmbeddableClosedSurface",
                    message="Closed non-orientable surfaces cannot embed in R^3 (Alexander duality).",
                    hint="Use \\Immerse[model=bottle|figure_8](K, \\mathbb{R}^3) or \\Immerse[model=boys_surface|cross_cap](\\mathbb{R}P^2, \\mathbb{R}^3).",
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
                ambient=amb_label,
                map_kind="Embedding",
                metadata={
                    **m_rec.metadata,
                    "container": container_id,
                    "layout": str(opts.get("layout", "standard")),
                },
            )

        # 1D Knots, Torus Knots/Links, Mirrors & Braid Closures
        if name == "\\Knot":
            if len(args) > 1:
                raise TopoDrawError("E200", "ArityError", "\\Knot expects 0 or 1 argument.", span=span)
            if len(args) == 1:
                c_rec = self._infer_expr(args[0], scope)
                if not is_subtype(c_rec.kind, "CurveManifold") or int(c_rec.metadata.get("components", 1)) != 1:
                    raise TopoDrawError("E212", "InvalidKnotSource", "\\Knot(...) expects a single \\mathbb{S}^1 component.", span=span)
            spec = resolve_knot_spec(str(opts.get("type", "trefoil")), span)
            mirror_flag = bool(spec.get("mirror", False))
            if str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}:
                mirror_flag = not mirror_flag
            return TypeRecord(
                kind="Knot",
                dim=1,
                orientable=True,
                closed=True,
                boundary_count=0,
                euler_char=0,
                ambient="R3",
                map_kind="Embedding",
                metadata={
                    **spec,
                    "mirror": mirror_flag,
                    "kink": str(opts.get("kink", "")).lower() in {"true", "1", "yes"},
                },
            )

        if name == "\\Link":
            if len(args) > 1:
                raise TopoDrawError("E200", "ArityError", "\\Link expects 0 or 1 argument.", span=span)
            spec = resolve_link_spec(str(opts.get("type", "hopf")), span)
            if len(args) == 1:
                c_rec = self._infer_expr(args[0], scope)
                comps = int(c_rec.metadata.get("components", 1))
                if not is_subtype(c_rec.kind, "CurveManifold") or comps != spec["components"]:
                    raise TopoDrawError(
                        "E212",
                        "LinkComponentCountMismatch",
                        f"\\Link[type={spec['canonical']}] requires {spec['components']} S^1 components.",
                        span=span,
                    )
            return TypeRecord(
                kind="Link",
                dim=1,
                orientable=True,
                closed=True,
                boundary_count=0,
                euler_char=0,
                ambient="R3",
                map_kind="Embedding",
                metadata={**spec, "mirror": str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}},
            )

        if name in {"\\TorusKnot", "\\TorusLink"}:
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", f"{name} expects (p, q) integer arguments.", span=span)
            p, q = self._eval_int(args[0]), self._eval_int(args[1])
            if p is None or q is None or p == 0 or q == 0:
                raise TopoDrawError("E212", "InvalidTorusKnotParams", f"{name}(p, q) requires non-zero integers p, q.", span=span)
            d = math.gcd(abs(p), abs(q))
            if name == "\\TorusKnot" and d != 1:
                raise TopoDrawError(
                    code="E212",
                    name="NonCoprimeTorusKnot",
                    message=f"\\TorusKnot({p}, {q}) has gcd(|p|, |q|) = {d} > 1, producing a {d}-component link rather than a single knot.",
                    hint=f"Use \\TorusLink({p}, {q}) for multi-component torus links, or choose coprime (p, q).",
                    span=span,
                )
            ap, aq = abs(p), abs(q)
            c_min = min(ap * (aq - 1), aq * (ap - 1)) if (ap >= 2 and aq >= 2) else 0
            kind_out = "Knot" if d == 1 else "Link"
            seifert_g = ((ap - 1) * (aq - 1)) // 2 if d == 1 else None
            return TypeRecord(
                kind=kind_out,
                dim=1,
                orientable=True,
                closed=True,
                boundary_count=0,
                euler_char=0,
                ambient="R3",
                map_kind="Embedding",
                metadata={
                    "torus_pq": (p, q),
                    "components": d,
                    "crossing_number": c_min,
                    "seifert_genus": seifert_g,
                    "mirror": (p * q < 0),
                },
            )

        if name == "\\Mirror":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Mirror expects 1 knot, link, or braid argument.", span=span)
            inner = self._infer_expr(args[0], scope)
            if inner.kind not in {"Knot", "Link", "Braid"}:
                raise TopoDrawError(
                    "E200",
                    "InvalidMirrorTarget",
                    f"\\Mirror requires a Knot, Link, or Braid; got '{inner.kind}'.",
                    span=span,
                )
            meta = dict(inner.metadata)
            meta["mirror"] = not bool(meta.get("mirror", False))
            if "chirality" in meta and isinstance(meta["chirality"], int):
                meta["chirality"] = -meta["chirality"]
            if "writhe" in meta and isinstance(meta["writhe"], int):
                meta["writhe"] = -meta["writhe"]
            return TypeRecord(
                kind=inner.kind,
                dim=inner.dim,
                orientable=inner.orientable,
                closed=inner.closed,
                boundary_count=inner.boundary_count,
                euler_char=inner.euler_char,
                ambient=inner.ambient,
                map_kind=inner.map_kind,
                metadata=meta,
            )

        if name == "\\BraidClosure":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\BraidClosure expects 1 Braid argument.", span=span)
            b_rec = self._infer_expr(args[0], scope)
            if b_rec.kind != "Braid":
                raise TopoDrawError(
                    "E211",
                    "InvalidBraidClosureTarget",
                    f"\\BraidClosure requires a Braid; got '{b_rec.kind}'.",
                    span=span,
                )
            comps = int(b_rec.metadata.get("closure_components", 1))
            b_an = b_rec.metadata.get("braid")
            return TypeRecord(
                kind="Knot" if comps == 1 else "Link",
                dim=1,
                orientable=True,
                closed=True,
                boundary_count=0,
                euler_char=0,
                ambient="R3",
                map_kind="Embedding",
                metadata={
                    "from_braid": True,
                    "braid": b_an,
                    "components": comps,
                    "crossing_number": len(b_an.crossings) if b_an else 0,
                    "writhe": b_rec.metadata.get("writhe", 0),
                    "mirror": bool(b_rec.metadata.get("mirror", False)),
                },
            )

        if name == "\\Immerse":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Immerse expects (surface, \\mathbb{R}^3).", span=span)
            m_rec = self._infer_expr(args[0], scope)
            amb = self._infer_expr(args[1], scope)
            if amb.kind != "AmbientSpace" or amb.ambient != "R3":
                raise TopoDrawError("E200", "InvalidAmbient", "\\Immerse target ambient space must be \\mathbb{R}^3.", span=span)
            if not is_subtype(m_rec.kind, "Surface"):
                raise TopoDrawError("E200", "InvalidArgument", "\\Immerse expects a 2D surface.", span=span)
            model = str(opts.get("model", ""))
            # Validate template compatibility in v1.1
            if not m_rec.orientable and m_rec.closed:
                if m_rec.genus_or_crosscaps == 2:
                    if not model:
                        model = "bottle"
                    if model not in _KLEIN_MODELS:
                        raise TopoDrawError(
                            "E203",
                            "IncompatibleImmersionModel",
                            f"Unknown Klein bottle immersion model '{model}'.",
                            hint=f"Supported Klein bottle models: {sorted(_KLEIN_MODELS)}.",
                            span=span,
                        )
                elif m_rec.genus_or_crosscaps == 1:
                    if not model:
                        model = "boys_surface"
                    if model not in _RP2_MODELS:
                        raise TopoDrawError(
                            "E203",
                            "IncompatibleImmersionModel",
                            f"Unknown RP^2 immersion model '{model}'.",
                            hint=f"Supported RP^2 models: {sorted(_RP2_MODELS)}.",
                            span=span,
                        )
                else:
                    raise TopoDrawError(
                        "E203",
                        "UnsupportedImmersionInV1",
                        f"General closed non-orientable surface N_{{{m_rec.genus_or_crosscaps},0}} immersion is deferred to v1.1+.",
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
                ambient="R3",
                map_kind="Immersion",
                immersion_model=model or "generic",
            )

        if name == "\\SelfInt":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\SelfInt expects (immersed_manifold).", span=span)
            m_rec = self._infer_expr(args[0], scope)
            if not is_subtype(m_rec.kind, "ImmersedManifold"):
                raise TopoDrawError(
                    "E200",
                    "InvalidSelfIntTarget",
                    f"\\SelfInt requires an ImmersedManifold; got '{m_rec.kind}'.",
                    span=span,
                )
            return TypeRecord(kind="SpatialGraph", dim=1, ambient="R3", host_surface=self._surface_host_id(args[0], m_rec))

        if name == "\\Spine":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\Spine expects (open_3_manifold).", span=span)
            u_rec = self._infer_expr(args[0], scope)
            if u_rec.kind != "Open3Manifold":
                raise TopoDrawError(
                    "E200",
                    "InvalidSpineTarget",
                    f"\\Spine expects an Open3Manifold (e.g. \\mathbb{{R}}^3 \\setminus K_{{imm}}); got '{u_rec.kind}'.",
                    span=span,
                )
            return TypeRecord(kind="SpatialGraph", dim=1, ambient="R3", metadata=dict(u_rec.metadata))

        if name == "\\DeformationRetract":
            if len(args) not in (1, 2):
                raise TopoDrawError(
                    "E200",
                    "ArityError",
                    "\\DeformationRetract expects (open_3_manifold) or (open_3_manifold, target_retract).",
                    span=span,
                )
            u_rec = self._infer_expr(args[0], scope)
            if u_rec.kind != "Open3Manifold":
                raise TopoDrawError(
                    "E200",
                    "InvalidDeformationRetractTarget",
                    f"\\DeformationRetract expects an Open3Manifold (e.g. \\mathbb{{R}}^3 \\setminus L); got '{u_rec.kind}'.",
                    span=span,
                )
            obs_kind = str(u_rec.metadata.get("obstacle_kind") or "")
            obs_canon = str(u_rec.metadata.get("obstacle_canonical") or "")
            obs_comps = int(u_rec.metadata.get("obstacle_components") or 1)
            obs_split = bool(u_rec.metadata.get("obstacle_split", False))

            is_unlink = obs_kind in {"Knot", "Link"} and (
                obs_canon == "unknot" or obs_canon.startswith("unlink") or obs_split
            )
            is_hopf = obs_kind == "Link" and obs_canon == "hopf"

            if is_unlink or is_hopf:
                if is_unlink:
                    exp_s, exp_c, exp_t = obs_comps, obs_comps, 0
                    retract_kind = "unlink_complement"
                    pi1 = "Z" if obs_comps == 1 else " * ".join(["Z"] * obs_comps)
                    exp_desc = (
                        "S^1 v S^2"
                        if obs_comps == 1
                        else f"(V_{obs_comps} S^1) v (V_{obs_comps} S^2)"
                    )
                else:
                    exp_s, exp_c, exp_t = 1, 0, 1
                    retract_kind = "hopf_complement"
                    pi1 = "Z x Z"
                    exp_desc = "S^2 v (S^1 x S^1)"

                if len(args) == 2:
                    t_rec = self._infer_expr(args[1], scope)
                    ts, tc, tt = self._wedge_summand_counts(t_rec)
                    if (ts, tc, tt) != (exp_s, exp_c, exp_t):
                        raise TopoDrawError(
                            code="E213",
                            name="IncompatibleDeformationRetract",
                            message=(
                                f"Complement of '{obs_canon}' deformation retracts onto {exp_desc} "
                                f"(spheres={exp_s}, circles={exp_c}, tori={exp_t}, pi_1 = {pi1}), "
                                f"not target (spheres={ts}, circles={tc}, tori={tt})."
                            ),
                            hint=(
                                "Unlinked circles retract onto S^1 \\vee S^1 \\vee S^2 \\vee S^2 (\\pi_1 \\cong \\mathbb{Z}*\\mathbb{Z}); "
                                "Hopf-linked circles retract onto S^2 \\vee (S^1 \\times S^1) (\\pi_1 \\cong \\mathbb{Z}\\times\\mathbb{Z})."
                            ),
                            span=args[1].span or span,
                        )
                return TypeRecord(
                    kind="CWComplex",
                    dim=2,
                    orientable=True,
                    closed=False,
                    euler_char=1,
                    ambient=u_rec.ambient or "R3",
                    metadata={
                        "retract_kind": retract_kind,
                        "obstacle_canonical": obs_canon,
                        "spheres": exp_s,
                        "circles": exp_c,
                        "tori": exp_t,
                        "components": obs_comps,
                        "fundamental_group": pi1,
                    },
                )
            # Non-link 3D complements (e.g. Klein bottle immersion or B^3 \setminus V) retract onto 1D SpatialGraph
            return TypeRecord(kind="SpatialGraph", dim=1, ambient="R3", metadata=dict(u_rec.metadata))

        if name == "\\PlanarDiagram":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\PlanarDiagram expects (spatial_graph).", span=span)
            g_rec = self._infer_expr(args[0], scope)
            if not is_subtype(g_rec.kind, "SpatialGraph"):
                raise TopoDrawError(
                    code="E210",
                    name="AbstractGraphPlanarProjection",
                    message=f"\\PlanarDiagram requires a SpatialGraph embedded in R^3; got '{g_rec.kind}'.",
                    span=span,
                )
            return TypeRecord(kind="PlanarDiagram", dim=1, ambient="R2", metadata=dict(g_rec.metadata))

        if name == "\\CapDisk":
            if len(args) not in (1, 2):
                raise TopoDrawError("E200", "ArityError", "\\CapDisk expects (surface) or (surface, boundary_index).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            if not is_subtype(s_rec.kind, "Surface"):
                raise TopoDrawError("E200", "InvalidArgument", f"\\CapDisk requires a Surface; got '{s_rec.kind}'.", span=span)
            b_cur = s_rec.boundary_count or 0
            if b_cur < 1:
                raise TopoDrawError(
                    code="E206",
                    name="BoundaryIndexOutOfRange",
                    message="\\CapDisk requires a surface with at least 1 boundary component.",
                    span=span,
                )
            if len(args) == 2:
                idx = self._eval_int(args[1])
                if idx is None or idx < 1 or idx > b_cur:
                    raise TopoDrawError(
                        code="E206",
                        name="BoundaryIndexOutOfRange",
                        message=f"Boundary index {idx} out of range 1..{b_cur} for \\CapDisk.",
                        span=span,
                    )
            new_b = b_cur - 1
            new_chi = (s_rec.euler_char or 0) + 1
            return TypeRecord(
                kind=s_rec.kind,
                dim=2,
                orientable=s_rec.orientable,
                closed=(new_b == 0),
                boundary_count=new_b,
                genus_or_crosscaps=s_rec.genus_or_crosscaps,
                euler_char=new_chi,
            )

        if name == "\\MinimalCrossing":
            if len(args) != 1:
                raise TopoDrawError("E200", "ArityError", "\\MinimalCrossing expects (planar_diagram).", span=span)
            d_rec = self._infer_expr(args[0], scope)
            if d_rec.kind != "PlanarDiagram":
                raise TopoDrawError("E200", "InvalidArgument", "\\MinimalCrossing requires a PlanarDiagram.", span=span)
            return TypeRecord(kind="PlanarDiagram", dim=1, ambient="R2", metadata={**d_rec.metadata, "minimized": True})

        # Cyclic covering spaces & lifted preimage curves (Capability 3)
        if name == "\\Cover":
            if len(args) not in (1, 2):
                raise TopoDrawError("E200", "ArityError", "\\Cover expects (base_surface) or (base_surface, cut_curve).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            surf = s_rec.as_surface_view()
            if surf is None or not surf.orientable or not surf.closed or (surf.genus_or_crosscaps or 0) < 2:
                raise TopoDrawError(
                    "E200",
                    "InvalidCoveringBase",
                    "\\Cover[sheets=n] requires a closed orientable surface of genus g >= 2.",
                    span=span,
                )
            if len(args) == 2:
                c_rec = self._infer_expr(args[1], scope)
                if not is_subtype(c_rec.kind, "TwoSidedCurve"):
                    raise TopoDrawError(
                        "E200",
                        "InvalidCoveringCutCurve",
                        "\\Cover cut curve must be a simple closed two-sided curve (TwoSidedCurve).",
                        span=span,
                    )
            sheets = int(opts.get("sheets", 2))
            if sheets < 2:
                raise TopoDrawError("E200", "InvalidArgument", "\\Cover[sheets=n] requires integer n >= 2.", span=span)
            base_g = surf.genus_or_crosscaps or 2
            cov_g = 1 + sheets * (base_g - 1)
            cov_chi = sheets * (2 - 2 * base_g)
            base_id = self._surface_host_id(args[0], s_rec)
            return TypeRecord(
                kind="OrientableSurface",
                dim=2,
                orientable=True,
                closed=True,
                boundary_count=0,
                genus_or_crosscaps=cov_g,
                euler_char=cov_chi,
                metadata={
                    "covering_of": base_id,
                    "sheets": sheets,
                    "base_genus": base_g,
                    "arm_handles": base_g - 1,
                },
            )

        if name == "\\Lift":
            if len(args) not in (2, 3):
                raise TopoDrawError("E200", "ArityError", "\\Lift expects (cover_surface, base_curve) or (cover_surface, base_curve, sheet_index).", span=span)
            cov_rec = self._infer_expr(args[0], scope)
            c_rec = self._infer_expr(args[1], scope)
            sheets = cov_rec.metadata.get("sheets")
            if sheets is None or not is_subtype(cov_rec.kind, "Surface"):
                raise TopoDrawError("E200", "InvalidLiftTarget", "\\Lift requires a covering surface produced by \\Cover.", span=span)
            if not is_subtype(c_rec.kind, "TwoSidedCurve"):
                raise TopoDrawError("E200", "InvalidLiftCurve", "\\Lift requires a TwoSidedCurve on the base surface.", span=span)
            sheet_idx: Optional[int] = None
            if len(args) == 3:
                sheet_idx = self._eval_int(args[2])
                if sheet_idx is None or sheet_idx < 1 or sheet_idx > int(sheets):
                    raise TopoDrawError(
                        "E206",
                        "IndexOutOfRange",
                        f"\\Lift sheet index {sheet_idx} out of range 1..{sheets}.",
                        span=span,
                    )
            cov_id = self._surface_host_id(args[0], cov_rec)
            return TypeRecord(
                kind="TwoSidedCurve",
                dim=1,
                orientable=True,
                closed=True,
                simple=True,
                sidedness="TwoSided",
                ambient=cov_id,
                host_surface=cov_id,
                metadata={"cover_lift": True, "sheet_index": sheet_idx, "sheets": int(sheets)},
            )

        # CW Complex Cell Attachment & Quotient Spaces (Capability 1)
        if name == "\\Attach":
            if len(args) != 2:
                raise TopoDrawError("E200", "ArityError", "\\Attach expects (base_space, cell_or_submanifold).", span=span)
            b_rec = self._infer_expr(args[0], scope)
            c_rec = self._infer_expr(args[1], scope)
            # Case A: Attaching k meridian 2-disks inside a torus T^2 (chi = chi(T^2) + k)
            if c_rec.metadata.get("submanifold_disk"):
                b_surf = b_rec.as_surface_view()
                if b_surf is None or not b_surf.orientable or b_surf.genus_or_crosscaps != 1:
                    raise TopoDrawError("E200", "InvalidAttachBase", "\\Attach with \\MeridianDisk requires a torus host.", span=span)
                k = int(c_rec.metadata.get("count", 1))
                return TypeRecord(
                    kind="CWComplex",
                    dim=2,
                    orientable=True,
                    closed=False,
                    euler_char=(b_surf.euler_char or 0) + k,
                    ambient=b_rec.ambient or "R3",
                    metadata={"attachment_type": "torus_meridian_disks", "disk_count": k},
                )
            # Case B: Attaching a 1-cell interval I = [0,1] to a tangent chain of k spheres (chi = (k+1) + 1 - 2 = k)
            if is_subtype(c_rec.kind, "CurveManifold") and not c_rec.closed:
                k = int(b_rec.metadata.get("components", 1))
                base_chi = (k + 1) if b_rec.metadata.get("layout") == "tangent_chain" else (b_rec.euler_char or 2)
                return TypeRecord(
                    kind="CWComplex",
                    dim=2,
                    orientable=True,
                    closed=False,
                    euler_char=base_chi + 1 - 2,
                    ambient=b_rec.ambient or "R3",
                    metadata={"attachment_type": "sphere_chain_arc", "sphere_count": k},
                )
            # General CW cell attachment: chi(X cup_f e^n) = chi(X) + (-1)^n (or sum if disk/manifold)
            return TypeRecord(
                kind="CWComplex",
                dim=max(b_rec.dim or 0, c_rec.dim or 0),
                euler_char=(b_rec.euler_char or 0) + (c_rec.euler_char or 0),
                ambient=b_rec.ambient or "R3",
                metadata={"attachment_type": "generic"},
            )

        if name == "\\Quotient":
            if len(args) not in (1, 2):
                raise TopoDrawError("E200", "ArityError", "\\Quotient expects (space) or (space, collapsed_subspace).", span=span)
            s_rec = self._infer_expr(args[0], scope)
            sub_rec = self._infer_expr(args[1], scope) if len(args) == 2 else None
            # Case A: Collapsing k disjoint meridian disks of X = T^2 cup k D^2 -> tangent ring of k spheres (chi = k)
            if s_rec.metadata.get("attachment_type") == "torus_meridian_disks":
                k = int(s_rec.metadata.get("disk_count", 4))
                return TypeRecord(
                    kind="CWComplex",
                    dim=2,
                    orientable=True,
                    closed=False,
                    euler_char=k,
                    ambient=s_rec.ambient or "R3",
                    metadata={"quotient_result": "tangent_sphere_ring", "sphere_count": k},
                )
            # Case B: Collapsing the connecting spine/base arcs of Z (k spheres + arc) -> wedge sum (V_k S^2) v S^1
            if s_rec.metadata.get("attachment_type") == "sphere_chain_arc":
                k = int(s_rec.metadata.get("sphere_count", 4))
                return TypeRecord(
                    kind="CWComplex",
                    dim=2,
                    orientable=True,
                    closed=False,
                    euler_char=k,
                    ambient=s_rec.ambient or "R3",
                    metadata={"quotient_result": "wedge_spheres_circle", "spheres": k, "circles": 1},
                )
            # General quotient chi(X / A) = chi(X) - chi(A) + 1
            sub_chi = (sub_rec.euler_char or 0) if sub_rec is not None else 1
            return TypeRecord(
                kind="CWComplex",
                dim=s_rec.dim or 2,
                euler_char=(s_rec.euler_char or 0) - sub_chi + 1,
                ambient=s_rec.ambient or "R3",
                metadata={"quotient_result": "generic"},
            )

        raise TopoDrawError("E200", "UnsupportedOperator", f"Operator '{name}' is not implemented in v1.1 type checker.", span=span)

    def _infer_unary(self, expr: UnaryExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        if expr.op == "-":
            inner = self._infer_expr(expr.operand, scope)
            if inner.kind != "Scalar":
                raise TopoDrawError("E200", "InvalidUnaryMinus", "Unary '-' applies only to numeric scalars.", span=expr.span)
            return self._record(expr, inner)

        if expr.op == "\\partial":
            m_rec = self._infer_expr(expr.operand, scope)
            if is_subtype(m_rec.kind, "Manifold3D") or (is_subtype(m_rec.kind, "RealizedManifold") and m_rec.dim == 3):
                b_surf = m_rec.as_boundary_surface_view()
                if b_surf is None:
                    raise TopoDrawError("E200", "InvalidBoundaryTarget", f"Cannot determine boundary surface of '{m_rec.kind}'.", span=expr.span)
                host_id = self._surface_host_id(expr.operand, m_rec)
                if is_subtype(m_rec.kind, "RealizedManifold"):
                    return self._record(
                        expr,
                        TypeRecord(
                            kind="EmbeddedManifold",
                            dim=2,
                            orientable=b_surf.orientable,
                            closed=True,
                            boundary_count=0,
                            genus_or_crosscaps=b_surf.genus_or_crosscaps,
                            euler_char=b_surf.euler_char,
                            ambient=m_rec.ambient or "R3",
                            map_kind="Embedding",
                            metadata={
                                "boundary_of": host_id,
                                "topology": b_surf.metadata.get("topology"),
                                "container": m_rec.metadata.get("container"),
                                "layout": m_rec.metadata.get("layout", "standard"),
                            },
                        ),
                    )
                return self._record(expr, b_surf)
            surf = m_rec.as_surface_view()
            if surf is not None:
                b = surf.boundary_count or 0
                if expr.index is not None:
                    if len(expr.index) != 1:
                        raise TopoDrawError("E206", "IncompatibleBoundaryGluing", "\\partial_i expects a single 1-based boundary index.", span=expr.span)
                    idx = self._eval_int(expr.index[0])
                    if idx is None or idx < 1 or idx > b:
                        raise TopoDrawError(
                            "E206",
                            "IncompatibleBoundaryGluing",
                            f"Boundary component index {idx} out of range 1..{b}.",
                            span=expr.span,
                        )
                return self._record(
                    expr,
                    TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=True, boundary_count=0, euler_char=0),
                )
            if m_rec.dim == 1:
                return self._record(expr, TypeRecord(kind="PointSet", dim=0, orientable=True, closed=True))
            raise TopoDrawError("E200", "InvalidBoundaryTarget", f"Cannot take boundary of '{m_rec.kind}'.", span=expr.span)

        raise TopoDrawError("E200", "UnknownUnaryOp", f"Unknown unary operator '{expr.op}'.", span=expr.span)

    def _infer_binary(self, expr: BinaryExpr, scope: Dict[SymbolKey, TypeRecord]) -> TypeRecord:
        l_rec = self._infer_expr(expr.left, scope)
        r_rec = self._infer_expr(expr.right, scope)

        if expr.op == "\\#":
            # Knot connected sum: K_1 # K_2 -> composite Knot
            if l_rec.kind == "Knot" and r_rec.kind == "Knot":
                c1 = int(l_rec.metadata.get("crossing_number", 0))
                c2 = int(r_rec.metadata.get("crossing_number", 0))
                g1 = l_rec.metadata.get("seifert_genus")
                g2 = r_rec.metadata.get("seifert_genus")
                return self._record(
                    expr,
                    TypeRecord(
                        kind="Knot",
                        dim=1,
                        orientable=True,
                        closed=True,
                        boundary_count=0,
                        euler_char=0,
                        ambient="R3",
                        map_kind="Embedding",
                        metadata={
                            "composite": True,
                            "components": 1,
                            "crossing_number": c1 + c2,
                            "seifert_genus": (g1 + g2) if (g1 is not None and g2 is not None) else None,
                        },
                    ),
                )
            if l_rec.kind == "Link" or r_rec.kind == "Link":
                raise TopoDrawError(
                    code="E205",
                    name="LinkConnectedSumAmbiguous",
                    message="Connected sum K_1 # K_2 is only well-defined without basepoints on single-component Knots, not multi-component Links.",
                    hint="Apply connected sum '#' to Knot operands, or use disjoint union '\\sqcup' for split links.",
                    span=expr.span,
                )
            if not (is_subtype(l_rec.kind, "Manifold") and is_subtype(r_rec.kind, "Manifold")):
                raise TopoDrawError("E205", "ConnectedSumDimensionMismatch", "Connected sum requires two manifolds (or two Knots).", span=expr.span)
            if l_rec.dim != r_rec.dim or l_rec.dim not in (1, 2):
                raise TopoDrawError(
                    code="E205",
                    name="ConnectedSumDimensionMismatch",
                    message=f"Connected sum requires equal manifold dimensions in {{1, 2}}; got dim {l_rec.dim} and dim {r_rec.dim}.",
                    span=expr.span,
                )
            if l_rec.dim == 1:
                return self._record(expr, TypeRecord(kind="CurveManifold", dim=1, orientable=True, closed=(l_rec.closed and r_rec.closed), metadata={"components": 1}))
            orientable = bool(l_rec.orientable and r_rec.orientable)
            b = (l_rec.boundary_count or 0) + (r_rec.boundary_count or 0)
            chi = (l_rec.euler_char or 0) + (r_rec.euler_char or 0) - 2
            gk = (2 - chi - b) // 2 if orientable else (2 - chi - b)
            return self._record(
                expr,
                TypeRecord(
                    kind="OrientableSurface" if orientable else "NonOrientableSurface",
                    dim=2,
                    orientable=orientable,
                    closed=(b == 0),
                    boundary_count=b,
                    genus_or_crosscaps=gk,
                    euler_char=chi,
                ),
            )

        if expr.op == "\\sqcup":
            if l_rec.dim != r_rec.dim:
                raise TopoDrawError("E205", "DisjointUnionDimensionMismatch", "Disjoint union operands must share dimension.", span=expr.span)
            if l_rec.kind in {"Knot", "Link"} and r_rec.kind in {"Knot", "Link"}:
                c1 = int(l_rec.metadata.get("components", 1))
                c2 = int(r_rec.metadata.get("components", 1))
                cr1 = int(l_rec.metadata.get("crossing_number", 0))
                cr2 = int(r_rec.metadata.get("crossing_number", 0))
                return self._record(
                    expr,
                    TypeRecord(
                        kind="Link",
                        dim=1,
                        orientable=True,
                        closed=True,
                        boundary_count=0,
                        euler_char=0,
                        ambient="R3",
                        map_kind="Embedding",
                        metadata={"components": c1 + c2, "crossing_number": cr1 + cr2, "split": True},
                    ),
                )
            comps = int(l_rec.metadata.get("components", 1)) + int(r_rec.metadata.get("components", 1))
            same_g = l_rec.genus_or_crosscaps if l_rec.genus_or_crosscaps == r_rec.genus_or_crosscaps else None
            return self._record(
                expr,
                TypeRecord(
                    kind=l_rec.kind,
                    dim=l_rec.dim,
                    orientable=bool(l_rec.orientable and r_rec.orientable),
                    closed=bool(l_rec.closed and r_rec.closed),
                    boundary_count=(l_rec.boundary_count or 0) + (r_rec.boundary_count or 0),
                    genus_or_crosscaps=same_g,
                    euler_char=(l_rec.euler_char or 0) + (r_rec.euler_char or 0),
                    metadata={"components": comps},
                ),
            )

        if expr.op == "\\vee":
            if not (
                is_subtype(l_rec.kind, "Manifold") or l_rec.kind == "CWComplex"
                or is_subtype(l_rec.kind, "RealizedManifold")
            ) or not (
                is_subtype(r_rec.kind, "Manifold") or r_rec.kind == "CWComplex"
                or is_subtype(r_rec.kind, "RealizedManifold")
            ):
                raise TopoDrawError(
                    "E205",
                    "InvalidWedgeOperand",
                    "Wedge sum '\\vee' requires pointed manifolds or CW complexes.",
                    span=expr.span,
                )

            ls, lc, lt = self._wedge_summand_counts(l_rec)
            rs, rc, rt = self._wedge_summand_counts(r_rec)
            chi = (l_rec.euler_char or 0) + (r_rec.euler_char or 0) - 1
            return self._record(
                expr,
                TypeRecord(
                    kind="CWComplex",
                    dim=max(l_rec.dim or 0, r_rec.dim or 0),
                    orientable=True,
                    closed=False,
                    euler_char=chi,
                    ambient="R3",
                    metadata={"wedge": True, "spheres": ls + rs, "circles": lc + rc, "tori": lt + rt},
                ),
            )

        if expr.op == "\\times":
            if l_rec.dim is None or r_rec.dim is None or l_rec.dim + r_rec.dim > 3:
                raise TopoDrawError("E200", "InvalidProductManifold", "Product manifold dimension must be <= 3.", span=expr.span)
            d = l_rec.dim + r_rec.dim
            if d == 2:
                orientable = bool(l_rec.orientable and r_rec.orientable)
                closed = bool(l_rec.closed and r_rec.closed)
                b = 0 if closed else (2 if (l_rec.closed or r_rec.closed) else 1)
                chi = (l_rec.euler_char or 0) * (r_rec.euler_char or 0)
                g = (2 - chi - b) // 2
                return self._record(
                    expr,
                    TypeRecord(
                        kind="OrientableSurface" if orientable else "NonOrientableSurface",
                        dim=2,
                        orientable=orientable,
                        closed=closed,
                        boundary_count=b,
                        genus_or_crosscaps=g,
                        euler_char=chi,
                    ),
                )
            if d == 3:
                is_s1_l = is_subtype(l_rec.kind, "CurveManifold") and l_rec.closed and int(l_rec.metadata.get("components", 1)) == 1
                is_d2_r = is_subtype(r_rec.kind, "Surface") and r_rec.orientable and r_rec.genus_or_crosscaps == 0 and r_rec.boundary_count == 1
                is_d2_l = is_subtype(l_rec.kind, "Surface") and l_rec.orientable and l_rec.genus_or_crosscaps == 0 and l_rec.boundary_count == 1
                is_s1_r = is_subtype(r_rec.kind, "CurveManifold") and r_rec.closed and int(r_rec.metadata.get("components", 1)) == 1
                if (is_s1_l and is_d2_r) or (is_d2_l and is_s1_r):
                    return self._record(
                        expr,
                        TypeRecord(
                            kind="Manifold3D",
                            dim=3,
                            orientable=True,
                            closed=False,
                            boundary_count=1,
                            genus_or_crosscaps=1,
                            euler_char=0,
                            metadata={"topology": "solid_torus"},
                        ),
                    )
                return self._record(
                    expr,
                    TypeRecord(
                        kind="Manifold3D",
                        dim=3,
                        orientable=bool(l_rec.orientable and r_rec.orientable),
                        closed=bool(l_rec.closed and r_rec.closed),
                        euler_char=(l_rec.euler_char or 0) * (r_rec.euler_char or 0),
                        metadata={"topology": "product3"},
                    ),
                )
            return self._record(expr, TypeRecord(kind="Manifold", dim=d, orientable=bool(l_rec.orientable and r_rec.orientable)))

        if expr.op == "\\setminus":
            lhs_is_ambient = (l_rec.kind == "AmbientSpace" and l_rec.dim == 3)
            lhs_is_container = (
                is_subtype(l_rec.kind, "Manifold3D")
                or (is_subtype(l_rec.kind, "RealizedManifold") and l_rec.dim == 3)
            )
            if not (lhs_is_ambient or lhs_is_container):
                raise TopoDrawError(
                    "E204",
                    "InvalidComplementAmbient",
                    "Complement LHS must be a 3D AmbientSpace (\\mathbb{R}^3 / \\mathbb{S}^3) or 3D container manifold (e.g. \\mathbb{B}^3).",
                    span=expr.span,
                )
            if not (is_subtype(r_rec.kind, "RealizedManifold") or is_subtype(r_rec.kind, "SpatialGraph")):
                raise TopoDrawError(
                    code="E204",
                    name="ComplementOfAbstractManifold",
                    message=(
                        f"Cannot take complement '{l_rec.ambient or l_rec.kind} \\setminus X' for '{r_rec.kind}' "
                        f"with ambient={r_rec.ambient!r}."
                    ),
                    hint="Specify an explicit \\Embed or \\Immerse before taking the complement.",
                    span=expr.span,
                )
            if lhs_is_ambient and r_rec.ambient != l_rec.ambient:
                raise TopoDrawError(
                    code="E204",
                    name="ComplementOfAbstractManifold",
                    message=(
                        f"Cannot take complement '{l_rec.ambient} \\setminus X' for '{r_rec.kind}' "
                        f"with ambient={r_rec.ambient!r}."
                    ),
                    hint="Specify an explicit \\Embed or \\Immerse into the matching ambient space before taking the complement.",
                    span=expr.span,
                )
            container_key = None if lhs_is_ambient else self._surface_host_id(expr.left, l_rec)
            return self._record(
                expr,
                TypeRecord(
                    kind="Open3Manifold",
                    dim=3,
                    orientable=True,
                    closed=False,
                    ambient=l_rec.ambient or "R3",
                    metadata={
                        "obstacle_model": r_rec.immersion_model or r_rec.metadata.get("topology") or "embedded",
                        "obstacle_kind": r_rec.kind,
                        "obstacle_canonical": r_rec.metadata.get("canonical") or r_rec.immersion_model or r_rec.metadata.get("topology") or "embedded",
                        "obstacle_components": int(r_rec.metadata.get("components", 1)),
                        "obstacle_split": bool(r_rec.metadata.get("split", False)),
                        "container": container_key,
                    },
                ),
            )

        if expr.op == "\\circ":
            if l_rec.kind != "MappingClass" or r_rec.kind != "MappingClass":
                raise TopoDrawError("E200", "InvalidComposition", "\\circ requires two MappingClass operands.", span=expr.span)
            if l_rec.host_surface != r_rec.host_surface:
                raise TopoDrawError("E202", "AmbientMismatch", "Cannot compose mapping classes on different surfaces.", span=expr.span)
            return self._record(expr, l_rec)

        raise TopoDrawError("E200", "UnsupportedBinaryOp", f"Binary operator '{expr.op}' is not valid here.", span=expr.span)
