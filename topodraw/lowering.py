"""AST -> Zero-3D Topological IR (TIR v1.1) lowering engine."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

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
    SigmaExpr,
    SubscriptExpr,
    SuperscriptExpr,
    SymbolKey,
    TextLitExpr,
    TopodrawBlock,
    TopofigureBlock,
    UnaryExpr,
)
from .ir import (
    BraidCrossing,
    DehnThurstonCoord,
    HalfEdge,
    IRBraid,
    IRCWComplex,
    IRComplement3D,
    IRCurveManifold,
    IRCurveOnSurface,
    IRFigure,
    IRKnotLink,
    IRManifold3D,
    IRPanel,
    IRPanelArrow,
    IRPanelItem,
    IRPlanarDiagram,
    IRProgram,
    IRRealization,
    IRSpatialGraph,
    IRSubSkeleton,
    IRSubmanifoldDisk,
    IRSurface,
    IRTriangulation,
    LatticeQuotient,
    OpenBoundaryRef,
    PDCrossing,
    PantNode,
    PantsDecompositionGraph,
    SeamEdge,
    SelfIntersectionLocus,
    SignHalfEdgeMesh,
    SurfaceInvariants,
)
from .parser import parse_topodraw
from .style_engine import DEFAULT_STYLE_PRESET
from .typesys import (
    BraidAnalysis,
    CheckResult,
    KNOT_CATALOG,
    LINK_CATALOG,
    PolygonAnalysis,
    TypeChecker,
    TypeRecord,
    resolve_knot_spec,
    resolve_link_spec,
)


def _build_sigma_pants(g: int, b: int) -> PantsDecompositionGraph:
    """Build canonical connected PantsDecompositionGraph for orientable Sigma_{g,b}."""
    chi = 2 - 2 * g - b
    if chi >= 0:
        if g == 0 and b == 0:
            return PantsDecompositionGraph(base_topology="sphere")
        if g == 1 and b == 0:
            return PantsDecompositionGraph(base_topology="torus")
        if g == 0 and b == 1:
            return PantsDecompositionGraph(base_topology="disk")
        if g == 0 and b == 2:
            return PantsDecompositionGraph(base_topology="annulus")

    num_pants = 2 * g - 2 + b
    pants: List[PantNode] = []
    seams: List[SeamEdge] = []
    open_b: List[OpenBoundaryRef] = []

    cuff_counter = 1
    for p_idx in range(num_pants):
        pants.append(PantNode(pant_id=p_idx, cuffs=(cuff_counter, cuff_counter + 1, cuff_counter + 2)))
        cuff_counter += 3

    # Build spanning tree FIRST (num_pants - 1 seams) so every pant stays connected
    # and the remaining 3*num_pants - 2*(num_pants - 1) = num_pants + 2 = 2*g + b slots
    # ALWAYS accommodate all b open boundary cuffs plus 2*g handle-closing slots!
    seam_id = 1
    used: set[Tuple[int, int]] = set()

    def take_slot(pant_id: int) -> Tuple[int, int]:
        for s in (0, 1, 2):
            if (pant_id, s) not in used:
                used.add((pant_id, s))
                return (pant_id, s)
        raise RuntimeError(f"No free cuff slot on pant {pant_id}")

    for p in range(num_pants - 1):
        a = take_slot(p)
        c = take_slot(p + 1)
        seams.append(SeamEdge(seam_id=seam_id, cuff_a=a, cuff_b=c, orientation_reversing=True))
        seam_id += 1

    # Remaining free slots: exactly 2*g + b (for num_pants == 1, all 3 slots are free)
    remaining = [(p, s) for p in range(num_pants) for s in (0, 1, 2) if (p, s) not in used]

    # Reserve b open boundary cuffs from the end of the pant chain
    for bi in range(1, b + 1):
        p_id, slot = remaining.pop()
        open_b.append(OpenBoundaryRef(boundary_index=bi, pant_id=p_id, cuff_slot=slot))

    # Pair the remaining 2*g free slots into g handle-closing meridian seams
    for idx in range(0, len(remaining), 2):
        seams.append(
            SeamEdge(
                seam_id=seam_id,
                cuff_a=remaining[idx],
                cuff_b=remaining[idx + 1],
                orientation_reversing=True,
            )
        )
        seam_id += 1

    return PantsDecompositionGraph(
        base_topology="pants_assembly",
        pants=pants,
        seams=seams,
        open_boundaries=open_b,
    )


def _build_polygon_half_edge(analysis: PolygonAnalysis) -> SignHalfEdgeMesh:
    """Lower a fundamental polygon gluing word into a SignHalfEdgeMesh."""
    m = len(analysis.edges)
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

    by_label: Dict[str, List[int]] = {}
    for i, tok in enumerate(analysis.edges):
        by_label.setdefault(tok.label, []).append(i)

    twins: Dict[int, Tuple[int, bool]] = {}
    for occs in by_label.values():
        if len(occs) == 2:
            i, j = occs
            ti, tj = analysis.edges[i], analysis.edges[j]
            flip = ti.sign == tj.sign
            twins[i] = (j, flip)
            twins[j] = (i, flip)
            si, ei = (i, (i + 1) % m) if ti.sign == 1 else ((i + 1) % m, i)
            sj, ej = (j, (j + 1) % m) if tj.sign == 1 else ((j + 1) % m, j)
            union(si, sj)
            union(ei, ej)

    roots = sorted({find(k) for k in range(m)})
    root_to_vid = {r: idx for idx, r in enumerate(roots)}
    vertices = [{"v_id": idx} for idx in range(len(roots))]
    faces = [
        {
            "f_id": 0,
            "edge_start": 0,
            "edge_word": [[tok.label, tok.sign] for tok in analysis.edges],
        }
    ]
    half_edges: List[HalfEdge] = []
    for i in range(m):
        twin_info = twins.get(i)
        half_edges.append(
            HalfEdge(
                he_id=i,
                origin=root_to_vid[find(i)],
                twin=twin_info[0] if twin_info else None,
                next=(i + 1) % m,
                prev=(i - 1) % m,
                face=0,
                orientation_flip=twin_info[1] if twin_info else False,
            )
        )
    return SignHalfEdgeMesh(vertices=vertices, faces=faces, half_edges=half_edges)


def _build_torus_lattice(m: int, n: int, shear: int, diag: str) -> LatticeQuotient:
    """Build exact combinatorial m x n 6-regular triangulation on flat torus R^2 / Lambda."""
    vertices: List[Dict[str, Any]] = []
    for i in range(m):
        for j in range(n):
            vid = i * n + j
            vertices.append({"v_id": vid, "intrinsic_uv": [f"{i}/{m}", f"{j}/{n}"]})

    def vid_of(i: int, j: int) -> int:
        # Apply Dehn shear across meridian wrap-around
        wraps, i_mod = divmod(i, m)
        j_mod = (j + wraps * shear) % n
        return i_mod * n + j_mod

    faces: List[Dict[str, Any]] = []
    half_edges: List[HalfEdge] = []
    edge_lookup: Dict[Tuple[int, int], int] = {}

    f_id = 0
    he_id = 0
    for i in range(m):
        for j in range(n):
            v00 = vid_of(i, j)
            v10 = vid_of(i + 1, j)
            v01 = vid_of(i, j + 1)
            v11 = vid_of(i + 1, j + 1)
            tris = [(v00, v10, v11), (v00, v11, v01)] if diag == "pos" else [(v00, v10, v01), (v10, v11, v01)]
            for a, b, c in tris:
                base = he_id
                faces.append({"f_id": f_id, "edge_start": base})
                verts = (a, b, c)
                for k in range(3):
                    u, v = verts[k], verts[(k + 1) % 3]
                    he = HalfEdge(
                        he_id=base + k,
                        origin=u,
                        twin=None,
                        next=base + ((k + 1) % 3),
                        prev=base + ((k + 2) % 3),
                        face=f_id,
                        orientation_flip=False,
                    )
                    half_edges.append(he)
                    edge_lookup[(u, v)] = base + k
                f_id += 1
                he_id += 3

    for (u, v), hid in edge_lookup.items():
        twin_id = edge_lookup.get((v, u))
        half_edges[hid].twin = twin_id

    mesh = SignHalfEdgeMesh(vertices=vertices, faces=faces, half_edges=half_edges)
    return LatticeQuotient(
        m=m,
        n=n,
        period_matrix=((1, shear), (0, 1)),
        mesh=mesh,
    )


def _reduce_pd_reidemeister(crossings: List[PDCrossing]) -> List[PDCrossing]:
    """Perform Reidemeister I kink elimination on a PD crossing list."""
    # Reidemeister I: a crossing where two adjacent arcs in the cyclic 4-tuple are identical
    reduced: List[PDCrossing] = []
    for c in crossings:
        a = c.arcs
        is_r1_kink = (a[0] == a[1]) or (a[1] == a[2]) or (a[2] == a[3]) or (a[3] == a[0])
        if not is_r1_kink:
            reduced.append(c)
    return reduced


_CANONICAL_PD_CODES: Dict[str, List[Tuple[Tuple[int, int, int, int], int]]] = {
    "unknot": [],
    "trefoil": [
        ((1, 5, 2, 4), 1),
        ((3, 1, 4, 6), 1),
        ((5, 3, 6, 2), 1),
    ],
    "figure_eight": [
        ((4, 2, 5, 1), 1),
        ((8, 6, 1, 5), 1),
        ((6, 3, 7, 4), -1),
        ((2, 7, 3, 8), -1),
    ],
    "cinquefoil": [
        ((2, 8, 3, 7), 1),
        ((4, 10, 5, 9), 1),
        ((6, 2, 7, 1), 1),
        ((8, 4, 9, 3), 1),
        ((10, 6, 1, 5), 1),
    ],
    "three_twist": [
        ((1, 5, 2, 4), 1),
        ((3, 9, 4, 8), 1),
        ((5, 1, 6, 10), 1),
        ((7, 3, 8, 2), 1),
        ((9, 7, 10, 6), 1),
    ],
    "stevedore": [
        ((1, 7, 2, 6), 1),
        ((3, 10, 4, 11), -1),
        ((5, 3, 6, 2), 1),
        ((7, 1, 8, 12), 1),
        ((9, 4, 10, 5), -1),
        ((11, 8, 12, 9), 1),
    ],
    "unlink_2": [],
    "hopf": [
        ((1, 4, 2, 3), 1),
        ((3, 2, 4, 1), 1),
    ],
    "solomon": [
        ((1, 5, 2, 6), 1),
        ((2, 7, 3, 8), 1),
        ((3, 6, 4, 7), 1),
        ((4, 8, 1, 5), 1),
    ],
    "whitehead": [
        ((1, 5, 2, 4), 1),
        ((3, 9, 4, 8), -1),
        ((5, 1, 6, 10), 1),
        ((7, 2, 8, 3), -1),
        ((9, 6, 10, 7), 1),
    ],
    "borromean": [
        ((1, 8, 2, 9), 1),
        ((3, 10, 4, 11), 1),
        ((5, 12, 6, 7), 1),
        ((7, 2, 8, 3), -1),
        ((9, 4, 10, 5), -1),
        ((11, 6, 12, 1), -1),
    ],
}


def _pd_for_template(canonical: str, mirror: bool = False, kink: bool = False) -> List[PDCrossing]:
    entries = _CANONICAL_PD_CODES.get(canonical, [])
    sgn_mul = -1 if mirror else 1
    out = [
        PDCrossing(crossing_id=i, arcs=arcs, sign=sgn * sgn_mul)
        for i, (arcs, sgn) in enumerate(entries)
    ]
    if kink:
        max_arc = max((max(c.arcs) for c in out), default=0)
        out.append(PDCrossing(crossing_id=len(out), arcs=(max_arc + 1, max_arc + 1, max_arc + 2, max_arc + 3), sign=1))
    return out


def _pd_for_torus(p: int, q: int) -> List[PDCrossing]:
    ap, aq = abs(p), abs(q)
    if (ap, aq) in {(2, 3), (3, 2)}:
        return _pd_for_template("trefoil", mirror=(p * q < 0))
    if (ap, aq) in {(2, 5), (5, 2)}:
        return _pd_for_template("cinquefoil", mirror=(p * q < 0))
    if (ap, aq) == (2, 2):
        return _pd_for_template("hopf", mirror=(p * q < 0))
    if (ap, aq) in {(2, 4), (4, 2)}:
        return _pd_for_template("solomon", mirror=(p * q < 0))
    # General (p, q) torus knot/link braid-closure PD crossings: min(|p|*(|q|-1), |q|*(|p|-1))
    c_num = min(ap * (aq - 1), aq * (ap - 1)) if (ap >= 2 and aq >= 2) else 0
    sgn = 1 if p * q > 0 else -1
    out: List[PDCrossing] = []
    for k in range(c_num):
        a = 2 * k + 1
        b = (2 * k + 2) % max(2, 2 * c_num) + 1
        c = (2 * k + 3) % max(2, 2 * c_num) + 1
        d = (2 * k + 4) % max(2, 2 * c_num) + 1
        out.append(PDCrossing(crossing_id=k, arcs=(a, b, c, d), sign=sgn))
    return out


def _pd_for_braid(strands: int, word: List[BraidCrossing]) -> List[PDCrossing]:
    """Generate combinatorial PD-Code crossings from an Artin braid word closure."""
    # Track current arc label on each column 0..strands-1
    col_arc = list(range(1, strands + 1))
    next_arc = strands + 1
    out: List[PDCrossing] = []
    for idx, bc in enumerate(word):
        c0 = bc.generator - 1
        c1 = bc.generator
        in_l, in_r = col_arc[c0], col_arc[c1]
        out_l, out_r = next_arc, next_arc + 1
        next_arc += 2
        if bc.sign > 0:
            # Left-to-right strand goes OVER
            arcs = (in_r, out_r, out_l, in_l)
        else:
            # Right-to-left strand goes OVER
            arcs = (in_l, in_r, out_r, out_l)
        out.append(PDCrossing(crossing_id=idx, arcs=arcs, sign=bc.sign))
        col_arc[c0], col_arc[c1] = out_l, out_r
    return out


def _build_knot_ir_from_spec(
    ent_id: str,
    spec: Dict[str, Any],
    *,
    family: str,
    mirror: bool = False,
    kink: bool = False,
) -> IRKnotLink:
    canonical = str(spec["canonical"])
    pd = _pd_for_template(canonical, mirror=mirror, kink=kink)
    ch = int(spec.get("chirality", 0))
    if mirror and not spec.get("mirror", False):
        ch = -ch
    inv: Dict[str, Any] = {
        k: v
        for k, v in spec.items()
        if k in {"seifert_genus", "determinant", "alexander_poly", "alternating", "hyperbolic", "brunnian", "split"}
    }
    if kink:
        inv["has_r1_kink"] = True
    return IRKnotLink(
        id=ent_id,
        family=family,
        name=canonical,
        rolfsen=spec.get("rolfsen"),
        components=int(spec.get("components", 1)),
        crossing_number=int(spec.get("crossing_number", len(pd))),
        chirality=ch,
        mirror=mirror,
        torus_pq=spec.get("torus_pq"),
        linking_matrix=[list(r) for r in spec.get("linking_matrix", [])],
        pd_crossings=pd,
        invariants=inv,
    )


class IRLowering:
    """Lowers a type-checked TopoDraw AST Program into a Zero-3D TIR v1.1 IRProgram."""

    def __init__(self, check_result: CheckResult) -> None:
        self.check = check_result
        self.entities: Dict[str, Any] = {}
        self.sym_to_ent: Dict[SymbolKey, str] = {}
        self._counter = 0

    def _next_id(self, prefix: str = "ent") -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:03d}"

    def _register(self, entity: Any) -> str:
        self.entities[entity.id] = entity
        return entity.id

    def lower(self, program: Program) -> IRProgram:
        figures: List[IRFigure] = []
        for unit in program.units:
            if isinstance(unit, TopodrawBlock):
                panel = self._lower_stmts_as_panel(unit.statements, dict(self.sym_to_ent), commit=True)
                figures.append(
                    IRFigure(
                        layout="1x1",
                        style_preset=str(unit.options.get("style", DEFAULT_STYLE_PRESET)),
                        style_override_path=unit.options.get("stylesheet"),
                        panels=[panel],
                    )
                )
            elif isinstance(unit, TopofigureBlock):
                fig_map = dict(self.sym_to_ent)
                raw_arrows: List[Tuple[Expr, Expr, Optional[str]]] = []
                for shared in unit.shared_blocks:
                    self._lower_stmts_as_panel(shared.statements, fig_map, commit=True, arrow_sink=raw_arrows)
                    fig_map.update(self.sym_to_ent)
                panels: List[IRPanel] = []
                ent_to_panel: Dict[str, int] = {}
                for p_idx, p_blk in enumerate(unit.panels):
                    panel = self._lower_stmts_as_panel(p_blk.statements, dict(fig_map), commit=False, arrow_sink=raw_arrows)
                    panel.title_latex = p_blk.options.get("title")
                    panel.caption_latex = p_blk.options.get("caption")
                    panel.style_preset = p_blk.options.get("style")
                    for it in panel.items:
                        ent_to_panel.setdefault(it.entity, p_idx)
                    panels.append(panel)

                def _resolve_panel_endpoint(ep: Expr) -> Optional[int]:
                    if isinstance(ep, NumberExpr) and isinstance(ep.value, int):
                        idx0 = ep.value - 1
                        return idx0 if 0 <= idx0 < len(panels) else None
                    k = self._try_key(ep)
                    if k is not None and k in fig_map:
                        eid = fig_map[k]
                        if eid in ent_to_panel:
                            return ent_to_panel[eid]
                    return None

                arrows: List[IRPanelArrow] = []
                for src_e, dst_e, lbl_a in raw_arrows:
                    si = _resolve_panel_endpoint(src_e)
                    di = _resolve_panel_endpoint(dst_e)
                    if si is not None and di is not None and si != di:
                        arrows.append(IRPanelArrow(src_panel=si, dst_panel=di, label_latex=lbl_a))

                frame_opt = str(unit.options.get("frame", "")).strip().lower()
                if frame_opt in {"none", "false", "0", "off"}:
                    show_frames = False
                elif frame_opt in {"box", "true", "1", "on"}:
                    show_frames = True
                else:
                    show_frames = (len(arrows) == 0)

                figures.append(
                    IRFigure(
                        layout=str(unit.options.get("layout", f"1x{len(panels)}")),
                        style_preset=str(unit.options.get("style", DEFAULT_STYLE_PRESET)),
                        style_override_path=unit.options.get("stylesheet"),
                        panels=panels,
                        arrows=arrows,
                        show_frames=show_frames,
                    )
                )
        return IRProgram(ir_version="1.1", entities=self.entities, figures=figures)

    def _lower_stmts_as_panel(
        self,
        stmts: Tuple[Any, ...],
        scope: Dict[SymbolKey, str],
        commit: bool,
        arrow_sink: Optional[List[Tuple[Expr, Expr, Optional[str]]]] = None,
    ) -> IRPanel:
        panel = IRPanel()
        item_by_ent: Dict[str, IRPanelItem] = {}
        for stmt in stmts:
            if isinstance(stmt, BindingStmt):
                ent_id = self._lower_expr(stmt.value, scope)
                scope[stmt.target] = ent_id
                if commit:
                    self.sym_to_ent[stmt.target] = ent_id
            elif isinstance(stmt, DirectiveStmt):
                if stmt.macro == "\\Render":
                    role = str(stmt.options.get("role", "primary"))
                    tag = stmt.options.get("tag")
                    tags = [str(tag)] if tag else []
                    for arg in stmt.args:
                        eid = self._lower_expr(arg, scope)
                        item = IRPanelItem(entity=eid, role=role, tags=tags)
                        panel.items.append(item)
                        item_by_ent[eid] = item
                elif stmt.macro == "\\Annotate":
                    eid = self._lower_expr(stmt.args[0], scope)
                    lbl = stmt.args[1].content if isinstance(stmt.args[1], TextLitExpr) else ""
                    if eid in item_by_ent:
                        item = item_by_ent[eid]
                    else:
                        item = IRPanelItem(entity=eid, role="primary")
                        panel.items.append(item)
                        item_by_ent[eid] = item
                    if "component" in stmt.options:
                        item.component_labels[int(str(stmt.options["component"]))] = lbl
                    else:
                        item.label_latex = lbl
                elif stmt.macro == "\\Focus":
                    for arg in stmt.args:
                        panel.focus_entities.append(self._lower_expr(arg, scope))
                elif stmt.macro == "\\Arrow" and arrow_sink is not None and len(stmt.args) >= 2:
                    lbl_a = stmt.args[2].content if (len(stmt.args) == 3 and isinstance(stmt.args[2], TextLitExpr)) else None
                    arrow_sink.append((stmt.args[0], stmt.args[1], lbl_a))
        return panel

    def _try_key(self, expr: Expr) -> Optional[SymbolKey]:
        if isinstance(expr, IdentExpr):
            return SymbolKey(base=expr.name)
        if isinstance(expr, PrimeExpr):
            inner = self._try_key(expr.base)
            return SymbolKey(inner.base, inner.sub, inner.primes + expr.count) if inner else None
        if isinstance(expr, SubscriptExpr):
            inner = self._try_key(expr.base)
            if inner and inner.sub is None:
                parts = []
                for a in expr.args:
                    if isinstance(a, TextLitExpr):
                        parts.append(f"text:{a.content}")
                    elif isinstance(a, NumberExpr):
                        parts.append(a.raw)
                    elif isinstance(a, IdentExpr):
                        parts.append(a.name)
                    else:
                        return None
                return SymbolKey(inner.base, ",".join(parts), inner.primes)
        return None

    def _eval_int(self, expr: Expr) -> int:
        if isinstance(expr, NumberExpr) and isinstance(expr.value, int):
            return expr.value
        if isinstance(expr, UnaryExpr) and expr.op == "-":
            return -self._eval_int(expr.operand)
        raise ValueError(f"Expected integer literal, got {expr}")

    def _lower_expr(self, expr: Expr, scope: Dict[SymbolKey, str]) -> str:
        key = self._try_key(expr)
        if key is not None and key in scope:
            return scope[key]

        trec: Optional[TypeRecord] = self.check.expr_types.get(id(expr))

        # Bare operators: \Knot[type=...], \Link[type=...], \KleinBottle, \MobiusBand, \Annulus, \Pants
        if isinstance(expr, OpMacroExpr):
            if expr.name == "\\Knot":
                spec = resolve_knot_spec(str(expr.options.get("type", "trefoil")), expr.span)
                mirror_flag = bool(spec.get("mirror", False))
                if str(expr.options.get("mirror", "")).lower() in {"true", "1", "yes"}:
                    mirror_flag = not mirror_flag
                kink_flag = str(expr.options.get("kink", "")).lower() in {"true", "1", "yes"}
                return self._register(
                    _build_knot_ir_from_spec(
                        self._next_id("knot"), spec, family="prime_knot", mirror=mirror_flag, kink=kink_flag
                    )
                )
            if expr.name == "\\Link":
                spec = resolve_link_spec(str(expr.options.get("type", "hopf")), expr.span)
                mirror_flag = str(expr.options.get("mirror", "")).lower() in {"true", "1", "yes"}
                return self._register(
                    _build_knot_ir_from_spec(
                        self._next_id("link"), spec, family="classic_link", mirror=mirror_flag
                    )
                )

        # Interval [0,1] or \mathbb{I}
        if isinstance(expr, IntervalLitExpr) or (isinstance(expr, BBSymbolExpr) and expr.canonical == "I"):
            return self._register(
                IRCurveManifold(
                    id=self._next_id("cman"),
                    components=1,
                    closed=False,
                    boundary_count=2,
                    euler_char=1,
                )
            )

        # Bare 2D primitives: \KleinBottle, \MobiusBand, \Annulus, \Pants, \mathbb{K}, \mathbb{M}
        if isinstance(expr, BBSymbolExpr):
            if expr.canonical == "K":
                from .typesys import PolygonEdgeToken

                an = PolygonAnalysis(
                    edges=(
                        PolygonEdgeToken("a", 1),
                        PolygonEdgeToken("b", 1),
                        PolygonEdgeToken("a", 1),
                        PolygonEdgeToken("b", -1),
                    ),
                    num_vertices=1,
                    num_edges=2,
                    boundary_count=0,
                    euler_char=0,
                    orientable=False,
                    genus_or_crosscaps=2,
                )
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, False, 2, 0, 0),
                        repr_format="SignHalfEdgeMesh",
                        repr_data=_build_polygon_half_edge(an),
                    )
                )
            if expr.canonical == "M":
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, False, 1, 1, 0),
                        repr_format="PantsDecompositionGraph",
                        repr_data=PantsDecompositionGraph(base_topology="mobius"),
                    )
                )

        if isinstance(expr, OpMacroExpr):
            if expr.name == "\\KleinBottle":
                return self._lower_expr(BBSymbolExpr(canonical="K", raw="\\mathbb{K}", span=expr.span), scope)
            if expr.name == "\\MobiusBand":
                return self._lower_expr(BBSymbolExpr(canonical="M", raw="\\mathbb{M}", span=expr.span), scope)
            if expr.name == "\\Annulus":
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, True, 0, 2, 0),
                        repr_format="PantsDecompositionGraph",
                        repr_data=PantsDecompositionGraph(base_topology="annulus"),
                    )
                )
            if expr.name == "\\Pants":
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, True, 0, 3, -1),
                        repr_format="PantsDecompositionGraph",
                        repr_data=_build_sigma_pants(0, 3),
                    )
                )

        # N_{k} or N_{k, b} non-orientable surface
        if isinstance(expr, SubscriptExpr) and isinstance(expr.base, IdentExpr) and expr.base.name == "N":
            k = self._eval_int(expr.args[0])
            b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
            return self._register(
                IRSurface(
                    id=self._next_id("surf"),
                    invariants=SurfaceInvariants(2, False, k, b, 2 - k - b),
                    repr_format="PantsDecompositionGraph",
                    repr_data=PantsDecompositionGraph(base_topology="mobius" if (k == 1 and b == 1) else "nonorientable"),
                )
            )

        # \Sigma_{g,b}
        if isinstance(expr, SubscriptExpr) and isinstance(expr.base, SigmaExpr):
            g = self._eval_int(expr.args[0])
            b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
            pdg = _build_sigma_pants(g, b)
            return self._register(
                IRSurface(
                    id=self._next_id("surf"),
                    invariants=SurfaceInvariants(2, True, g, b, 2 - 2 * g - b),
                    repr_format="PantsDecompositionGraph",
                    repr_data=pdg,
                )
            )

        # \mathbb{T}^2, \mathbb{S}^2, \mathbb{D}^2, \mathbb{R}P^2
        if isinstance(expr, SuperscriptExpr) and isinstance(expr.base, BBSymbolExpr):
            c = expr.base.canonical
            if c == "T":
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, True, 1, 0, 0),
                        repr_format="PantsDecompositionGraph",
                        repr_data=PantsDecompositionGraph(base_topology="torus"),
                    )
                )
            if c == "S":
                exp = self._eval_int(expr.args[0])
                if exp == 1:
                    return self._register(
                        IRCurveManifold(
                            id=self._next_id("cman"),
                            components=1,
                            closed=True,
                            boundary_count=0,
                            euler_char=0,
                        )
                    )
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, True, 0, 0, 2),
                        repr_format="PantsDecompositionGraph",
                        repr_data=PantsDecompositionGraph(base_topology="sphere"),
                    )
                )
            if c == "D":
                exp = self._eval_int(expr.args[0])
                if exp == 3:
                    return self._register(
                        IRManifold3D(
                            id=self._next_id("man3"),
                            topology="ball3",
                            orientable=True,
                            closed=False,
                            boundary_count=1,
                            genus=0,
                            euler_char=1,
                        )
                    )
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, True, 0, 1, 1),
                        repr_format="PantsDecompositionGraph",
                        repr_data=PantsDecompositionGraph(base_topology="disk"),
                    )
                )
            if c == "RP":
                # RP^2 via fundamental 2-gon <a, a>
                from .typesys import PolygonEdgeToken

                an = PolygonAnalysis(
                    edges=(PolygonEdgeToken("a", 1), PolygonEdgeToken("a", 1)),
                    num_vertices=1,
                    num_edges=1,
                    boundary_count=0,
                    euler_char=1,
                    orientable=False,
                    genus_or_crosscaps=1,
                )
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, False, 1, 0, 1),
                        repr_format="SignHalfEdgeMesh",
                        repr_data=_build_polygon_half_edge(an),
                    )
                )

        # Calls
        if isinstance(expr, CallExpr):
            callee = expr.callee

            # Functional alias: \Sigma(g) or \Sigma(g, b)
            if isinstance(callee, SigmaExpr):
                g = self._eval_int(expr.args[0])
                b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
                pdg = _build_sigma_pants(g, b)
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, True, g, b, 2 - 2 * g - b),
                        repr_format="PantsDecompositionGraph",
                        repr_data=pdg,
                    )
                )

            # \Polygon\langle ... \rangle
            if isinstance(callee, OpMacroExpr) and callee.name == "\\Polygon":
                assert trec is not None and "polygon" in trec.metadata
                an: PolygonAnalysis = trec.metadata["polygon"]
                mesh = _build_polygon_half_edge(an)
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(
                            2, an.orientable, an.genus_or_crosscaps, an.boundary_count, an.euler_char
                        ),
                        repr_format="SignHalfEdgeMesh",
                        repr_data=mesh,
                    )
                )

            # \Braid[strands=n]\langle \sigma_1, \sigma_2^{-1}, ... \rangle
            if isinstance(callee, OpMacroExpr) and callee.name == "\\Braid":
                assert trec is not None and "braid" in trec.metadata
                b_an: BraidAnalysis = trec.metadata["braid"]
                return self._register(
                    IRBraid(
                        id=self._next_id("braid"),
                        strands=b_an.strands,
                        word=[BraidCrossing(generator=g, sign=s) for g, s in b_an.crossings],
                        permutation=list(b_an.permutation),
                        closure_components=b_an.closure_components,
                        writhe=b_an.writhe,
                    )
                )

            # Dehn twist application: \Dehn_{\alpha}^{k}(\beta)
            if self._is_dehn_callee(callee):
                axis_expr, power = self._extract_dehn_params(callee)
                axis_id = self._lower_expr(axis_expr, scope)
                target_id = self._lower_expr(expr.args[0], scope)
                target_ent: IRCurveOnSurface = self.entities[target_id]
                axis_ent: IRCurveOnSurface = self.entities[axis_id]

                # Exact O(1) Dehn-Thurston coordinate update on matching cuff/seam
                axis_cuffs = {dt.seam_or_cuff_id for dt in axis_ent.dehn_thurston if dt.intersection_m == 0}
                new_dt: List[DehnThurstonCoord] = []
                for dt in target_ent.dehn_thurston:
                    if dt.seam_or_cuff_id in axis_cuffs:
                        new_dt.append(
                            DehnThurstonCoord(
                                seam_or_cuff_id=dt.seam_or_cuff_id,
                                intersection_m=dt.intersection_m,
                                twist_t=dt.twist_t + power * dt.intersection_m,
                            )
                        )
                    else:
                        new_dt.append(dt)
                return self._register(
                    IRCurveOnSurface(
                        id=self._next_id("curve"),
                        host_surface=target_ent.host_surface,
                        simple=target_ent.simple,
                        closed=target_ent.closed,
                        sidedness=target_ent.sidedness,
                        dehn_thurston=new_dt,
                        relax_flow=target_ent.relax_flow,
                    )
                )

            if isinstance(callee, OpMacroExpr):
                return self._lower_op_call(callee, expr.args, scope)

        # Unary boundary operator \partial M (for 3-manifolds & realized 3D embeddings)
        if isinstance(expr, UnaryExpr) and expr.op == "\\partial":
            op_id = self._lower_expr(expr.operand, scope)
            op_ent = self.entities[op_id]
            if isinstance(op_ent, IRManifold3D):
                if op_ent.topology == "ball3":
                    return self._register(
                        IRSurface(
                            id=self._next_id("surf"),
                            invariants=SurfaceInvariants(2, True, 0, 0, 2),
                            repr_format="PantsDecompositionGraph",
                            repr_data=PantsDecompositionGraph(base_topology="sphere"),
                        )
                    )
                if op_ent.topology == "solid_torus":
                    return self._register(
                        IRSurface(
                            id=self._next_id("surf"),
                            invariants=SurfaceInvariants(2, True, 1, 0, 0),
                            repr_format="PantsDecompositionGraph",
                            repr_data=PantsDecompositionGraph(base_topology="torus"),
                        )
                    )
            if isinstance(op_ent, IRRealization):
                src_m = self.entities.get(op_ent.source_manifold)
                if isinstance(src_m, IRManifold3D):
                    if src_m.topology == "ball3":
                        surf_id = self._register(
                            IRSurface(
                                id=self._next_id("surf"),
                                invariants=SurfaceInvariants(2, True, 0, 0, 2),
                                repr_format="PantsDecompositionGraph",
                                repr_data=PantsDecompositionGraph(base_topology="sphere"),
                            )
                        )
                        return self._register(
                            IRRealization(
                                id=self._next_id("real"),
                                source_manifold=surf_id,
                                ambient=op_ent.ambient,
                                map_kind="Embedding",
                                template_id="ball3_boundary",
                                template_params=dict(op_ent.template_params),
                                container=op_id,
                                spatial_relation="boundary_of",
                            )
                        )
                    if src_m.topology == "solid_torus":
                        surf_id = self._register(
                            IRSurface(
                                id=self._next_id("surf"),
                                invariants=SurfaceInvariants(2, True, 1, 0, 0),
                                repr_format="PantsDecompositionGraph",
                                repr_data=PantsDecompositionGraph(base_topology="torus"),
                            )
                        )
                        return self._register(
                            IRRealization(
                                id=self._next_id("real"),
                                source_manifold=surf_id,
                                ambient=op_ent.ambient,
                                map_kind="Embedding",
                                template_id="solid_torus_boundary",
                                template_params=dict(op_ent.template_params),
                                container=op_id,
                                spatial_relation="boundary_of",
                            )
                        )

        # Binary Cartesian product M_1 \times M_2 (S^1 x S^1 = T^2, S^1 x I = Annulus, S^1 x D^2 = SolidTorus)
        if isinstance(expr, BinaryExpr) and expr.op == "\\times":
            l_id = self._lower_expr(expr.left, scope)
            r_id = self._lower_expr(expr.right, scope)
            l_ent = self.entities[l_id]
            r_ent = self.entities[r_id]
            if isinstance(l_ent, IRCurveManifold) and isinstance(r_ent, IRCurveManifold):
                if l_ent.closed and r_ent.closed:
                    return self._register(
                        IRSurface(
                            id=self._next_id("surf"),
                            invariants=SurfaceInvariants(2, True, 1, 0, 0),
                            repr_format="PantsDecompositionGraph",
                            repr_data=PantsDecompositionGraph(base_topology="torus"),
                        )
                    )
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, True, 0, 2, 0),
                        repr_format="PantsDecompositionGraph",
                        repr_data=PantsDecompositionGraph(base_topology="annulus"),
                    )
                )
            is_s1_d2 = (
                isinstance(l_ent, IRCurveManifold) and l_ent.closed
                and isinstance(r_ent, IRSurface) and r_ent.invariants.genus_or_crosscaps == 0 and r_ent.invariants.boundary_count == 1
            )
            is_d2_s1 = (
                isinstance(r_ent, IRCurveManifold) and r_ent.closed
                and isinstance(l_ent, IRSurface) and l_ent.invariants.genus_or_crosscaps == 0 and l_ent.invariants.boundary_count == 1
            )
            if is_s1_d2 or is_d2_s1:
                return self._register(
                    IRManifold3D(
                        id=self._next_id("man3"),
                        topology="solid_torus",
                        orientable=True,
                        closed=False,
                        boundary_count=1,
                        genus=1,
                        euler_char=0,
                    )
                )
            return self._register(
                IRManifold3D(
                    id=self._next_id("man3"),
                    topology="product3",
                    orientable=True,
                    closed=False,
                    boundary_count=1,
                    genus=0,
                    euler_char=0,
                )
            )

        # Binary complement: R^3 \setminus K_imm, R^3 \setminus K, or B^3 \setminus V
        if isinstance(expr, BinaryExpr) and expr.op == "\\setminus":
            l_trec = self.check.expr_types.get(id(expr.left))
            container_id: Optional[str] = None
            amb_str = "R3"
            if l_trec is not None and l_trec.kind == "AmbientSpace":
                amb_str = l_trec.ambient or "R3"
            else:
                container_id = self._lower_expr(expr.left, scope)
                c_ent = self.entities.get(container_id)
                amb_str = getattr(c_ent, "ambient", None) or "R3"
            obs_id = self._lower_expr(expr.right, scope)
            obs = self.entities[obs_id]
            if isinstance(obs, IRKnotLink):
                comps = [
                    {
                        "region_id": "U_knot",
                        "bounded": container_id is not None,
                        "homotopy_spine_type": "knot_complement_wirtinger_2complex",
                        "obstacle_rolfsen": obs.rolfsen or obs.name,
                    }
                ]
            else:
                tpl = obs.template_id if isinstance(obs, IRRealization) else "generic"
                if tpl == "klein_figure8":
                    comps = [
                        {"region_id": "U_in", "bounded": True, "homotopy_spine_type": "solid_torus_2_1_cable"},
                        {"region_id": "U_ext", "bounded": False, "homotopy_spine_type": "exterior_axis_loop"},
                    ]
                elif tpl == "klein_bottle_classic":
                    comps = [
                        {"region_id": "U_in", "bounded": True, "homotopy_spine_type": "solid_torus_neck_loop"},
                        {"region_id": "U_ext", "bounded": False, "homotopy_spine_type": "exterior_handle_loop"},
                    ]
                elif tpl.startswith("solid_torus") or tpl.startswith("torus"):
                    comps = [
                        {"region_id": "U_dual", "bounded": container_id is not None, "homotopy_spine_type": "solid_torus_dual_loop"},
                    ]
                else:
                    comps = [{"region_id": "U_0", "bounded": container_id is not None, "homotopy_spine_type": "dual_1_skeleton"}]
            return self._register(
                IRComplement3D(
                    id=self._next_id("comp"),
                    ambient=amb_str,
                    obstacle=obs_id,
                    components=comps,
                    container=container_id,
                )
            )

        # Disjoint union M_1 \sqcup M_2 (1D curve manifolds or split links)
        if isinstance(expr, BinaryExpr) and expr.op == "\\sqcup":
            l_id = self._lower_expr(expr.left, scope)
            r_id = self._lower_expr(expr.right, scope)
            l_ent = self.entities[l_id]
            r_ent = self.entities[r_id]
            if isinstance(l_ent, IRCurveManifold) and isinstance(r_ent, IRCurveManifold):
                return self._register(
                    IRCurveManifold(
                        id=self._next_id("cman"),
                        components=l_ent.components + r_ent.components,
                        closed=l_ent.closed and r_ent.closed,
                        boundary_count=l_ent.boundary_count + r_ent.boundary_count,
                        euler_char=l_ent.euler_char + r_ent.euler_char,
                    )
                )
            if isinstance(l_ent, IRKnotLink) and isinstance(r_ent, IRKnotLink):
                l_sum = l_ent.summands if l_ent.summands else [{"name": l_ent.name, "mirror": l_ent.mirror, "torus_pq": l_ent.torus_pq}]
                r_sum = r_ent.summands if r_ent.summands else [{"name": r_ent.name, "mirror": r_ent.mirror, "torus_pq": r_ent.torus_pq}]
                shift = max((max(c.arcs) for c in l_ent.pd_crossings), default=0)
                combined_pd = list(l_ent.pd_crossings) + [
                    PDCrossing(
                        crossing_id=len(l_ent.pd_crossings) + idx,
                        arcs=tuple(a + shift for a in c.arcs),
                        sign=c.sign,
                    )
                    for idx, c in enumerate(r_ent.pd_crossings)
                ]
                tot_c = l_ent.components + r_ent.components
                return self._register(
                    IRKnotLink(
                        id=self._next_id("link"),
                        family="split_link",
                        name=f"{l_ent.name} ⊔ {r_ent.name}",
                        rolfsen=None,
                        components=tot_c,
                        crossing_number=l_ent.crossing_number + r_ent.crossing_number,
                        chirality=0,
                        summands=l_sum + r_sum,
                        linking_matrix=[[0] * tot_c for _ in range(tot_c)],
                        pd_crossings=combined_pd,
                        invariants={"split": True, "determinant": 0},
                    )
                )
            if isinstance(l_ent, IRSurface) and isinstance(r_ent, IRSurface):
                base_topo = (
                    l_ent.repr_data.base_topology
                    if isinstance(l_ent.repr_data, PantsDecompositionGraph)
                    else "pants_assembly"
                )
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(
                            dim=2,
                            orientable=l_ent.invariants.orientable and r_ent.invariants.orientable,
                            genus_or_crosscaps=l_ent.invariants.genus_or_crosscaps,
                            boundary_count=l_ent.invariants.boundary_count + r_ent.invariants.boundary_count,
                            euler_char=l_ent.invariants.euler_char + r_ent.invariants.euler_char,
                        ),
                        repr_format="PantsDecompositionGraph",
                        repr_data=PantsDecompositionGraph(base_topology=base_topo),
                        components=l_ent.components + r_ent.components,
                    )
                )

        # Wedge sum A \vee B (CW complex bouquet of spheres / circles / tori)
        if isinstance(expr, BinaryExpr) and expr.op == "\\vee":
            l_id = self._lower_expr(expr.left, scope)
            r_id = self._lower_expr(expr.right, scope)
            l_ent = self.entities[l_id]
            r_ent = self.entities[r_id]

            def _ent_wedge_counts(e: Any) -> Tuple[int, int, int, int]:
                if isinstance(e, IRCWComplex) and e.cw_kind in {"wedge", "deformation_retract"}:
                    return (
                        int(e.params.get("spheres", 0)),
                        int(e.params.get("circles", 0)),
                        int(e.params.get("tori", 0)),
                        e.euler_char,
                    )
                if isinstance(e, IRSurface) and e.invariants.orientable and e.invariants.boundary_count == 0:
                    if e.invariants.genus_or_crosscaps == 0:
                        return (e.components, 0, 0, e.invariants.euler_char)
                    if e.invariants.genus_or_crosscaps == 1:
                        return (0, 0, e.components, e.invariants.euler_char)
                if isinstance(e, IRCurveManifold) and e.closed:
                    return (0, e.components, 0, e.euler_char)
                return (0, 0, 0, 1)

            ls, lc, lt, lchi = _ent_wedge_counts(l_ent)
            rs, rc, rt, rchi = _ent_wedge_counts(r_ent)
            tot_s, tot_c, tot_t = ls + rs, lc + rc, lt + rt
            comps_list: List[Dict[str, Any]] = []
            if tot_s:
                comps_list.append({"type": "sphere", "count": tot_s})
            if tot_c:
                comps_list.append({"type": "circle", "count": tot_c})
            if tot_t:
                comps_list.append({"type": "torus", "count": tot_t})
            return self._register(
                IRCWComplex(
                    id=self._next_id("cw"),
                    cw_kind="wedge",
                    euler_char=lchi + rchi - 1,
                    components=comps_list,
                    params={"spheres": tot_s, "circles": tot_c, "tori": tot_t},
                )
            )

        # Connected sum M_1 # M_2 (Surfaces OR 1D Knots!)
        if isinstance(expr, BinaryExpr) and expr.op == "\\#":
            l_id = self._lower_expr(expr.left, scope)
            r_id = self._lower_expr(expr.right, scope)
            l_ent = self.entities[l_id]
            r_ent = self.entities[r_id]
            if isinstance(l_ent, IRKnotLink) and isinstance(r_ent, IRKnotLink):
                def _as_summands(k: IRKnotLink) -> List[Dict[str, Any]]:
                    if k.family == "composite_knot" and k.summands:
                        return list(k.summands)
                    return [{"name": k.name, "rolfsen": k.rolfsen, "mirror": k.mirror, "torus_pq": k.torus_pq}]

                summands = _as_summands(l_ent) + _as_summands(r_ent)
                shift = max((max(c.arcs) for c in l_ent.pd_crossings), default=0)
                combined_pd = list(l_ent.pd_crossings) + [
                    PDCrossing(
                        crossing_id=len(l_ent.pd_crossings) + idx,
                        arcs=tuple(a + shift for a in c.arcs),
                        sign=c.sign,
                    )
                    for idx, c in enumerate(r_ent.pd_crossings)
                ]
                det1 = int(l_ent.invariants.get("determinant", 1))
                det2 = int(r_ent.invariants.get("determinant", 1))
                g1 = l_ent.invariants.get("seifert_genus")
                g2 = r_ent.invariants.get("seifert_genus")
                w_sum = sum(c.sign for c in combined_pd)
                is_square = (
                    len(summands) == 2
                    and summands[0]["name"] == "trefoil"
                    and summands[1]["name"] == "trefoil"
                    and summands[0]["mirror"] != summands[1]["mirror"]
                )
                is_granny = (
                    len(summands) == 2
                    and summands[0]["name"] == "trefoil"
                    and summands[1]["name"] == "trefoil"
                    and summands[0]["mirror"] == summands[1]["mirror"]
                )
                comp_name = "square_knot" if is_square else ("granny_knot" if is_granny else f"{l_ent.name}#{r_ent.name}")
                comp_rolfsen = (
                    "3_1 # \\overline{3_1}" if is_square
                    else ("3_1 # 3_1" if is_granny else None)
                )
                return self._register(
                    IRKnotLink(
                        id=self._next_id("knot"),
                        family="composite_knot",
                        name=comp_name,
                        rolfsen=comp_rolfsen,
                        components=1,
                        crossing_number=l_ent.crossing_number + r_ent.crossing_number,
                        chirality=0 if is_square else (1 if w_sum > 0 else (-1 if w_sum < 0 else 0)),
                        summands=summands,
                        pd_crossings=combined_pd,
                        invariants={
                            "composite": True,
                            "seifert_genus": (g1 + g2) if (g1 is not None and g2 is not None) else None,
                            "determinant": det1 * det2,
                            "writhe": w_sum,
                            "ribbon_slice": is_square,
                            "amphichiral": is_square,
                        },
                    )
                )
            assert isinstance(l_ent, IRSurface) and isinstance(r_ent, IRSurface)
            orientable = l_ent.invariants.orientable and r_ent.invariants.orientable
            b = l_ent.invariants.boundary_count + r_ent.invariants.boundary_count
            chi = l_ent.invariants.euler_char + r_ent.invariants.euler_char - 2
            gk = (2 - chi - b) // 2 if orientable else (2 - chi - b)
            pdg = _build_sigma_pants(gk, b) if orientable else PantsDecompositionGraph(base_topology="pants_assembly")
            return self._register(
                IRSurface(
                    id=self._next_id("surf"),
                    invariants=SurfaceInvariants(2, orientable, gk, b, chi),
                    repr_format="PantsDecompositionGraph",
                    repr_data=pdg,
                )
            )

        raise RuntimeError(f"Lowering not implemented for AST node: {expr}")

    def _is_dehn_callee(self, callee: Expr) -> bool:
        if isinstance(callee, SubscriptExpr) and isinstance(callee.base, OpMacroExpr) and callee.base.name == "\\Dehn":
            return True
        if isinstance(callee, SuperscriptExpr):
            return self._is_dehn_callee(callee.base)
        return False

    def _extract_dehn_params(self, callee: Expr) -> Tuple[Expr, int]:
        if isinstance(callee, SubscriptExpr) and isinstance(callee.base, OpMacroExpr) and callee.base.name == "\\Dehn":
            return (callee.args[0], 1)
        if isinstance(callee, SuperscriptExpr):
            axis, p = self._extract_dehn_params(callee.base)
            return (axis, p * self._eval_int(callee.args[0]))
        raise RuntimeError("Invalid Dehn callee")

    def _lower_op_call(self, op: OpMacroExpr, args: Tuple[Expr, ...], scope: Dict[SymbolKey, str]) -> str:
        name = op.name
        opts = op.options

        if name in {"\\Meridian", "\\Longitude", "\\Waist", "\\Cuff"}:
            host_id = self._lower_expr(args[0], scope)
            idx = self._eval_int(args[1]) if len(args) >= 2 else 1
            if name == "\\Meridian":
                dt = [DehnThurstonCoord(seam_or_cuff_id=idx, intersection_m=0, twist_t=1)]
                ckind = "meridian"
            elif name == "\\Longitude":
                dt = [DehnThurstonCoord(seam_or_cuff_id=idx, intersection_m=1, twist_t=0)]
                ckind = "longitude"
            elif name == "\\Cuff":
                dt = [DehnThurstonCoord(seam_or_cuff_id=100 + idx, intersection_m=0, twist_t=1)]
                ckind = "cuff"
            else:
                dt = [DehnThurstonCoord(seam_or_cuff_id=50 + idx, intersection_m=0, twist_t=1)]
                ckind = "waist"
            placement = str(opts["at"]) if "at" in opts else None
            mult = max(1, int(opts.get("count", 1)))
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=host_id,
                    simple=True,
                    closed=True,
                    sidedness="TwoSided",
                    dehn_thurston=dt,
                    curve_kind=ckind,
                    placement=placement,
                    multiplicity=mult,
                )
            )

        if name == "\\Equator":
            host_id = self._lower_expr(args[0], scope)
            placement = str(opts.get("plane", opts.get("position", "horizontal")))
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=host_id,
                    simple=True,
                    closed=True,
                    sidedness="TwoSided",
                    dehn_thurston=[],
                    curve_kind="equator",
                    placement=placement,
                    multiplicity=1,
                )
            )

        if name == "\\MeridianDisk":
            host_id = self._lower_expr(args[0], scope)
            idx = self._eval_int(args[1]) if len(args) >= 2 else 1
            placement = str(opts["at"]) if "at" in opts else None
            mult = max(1, int(opts.get("count", 1)))
            return self._register(
                IRSubmanifoldDisk(
                    id=self._next_id("disk"),
                    host_surface=host_id,
                    handle_index=idx,
                    placement=placement,
                    multiplicity=mult,
                )
            )

        if name == "\\Curve":
            host_id = self._lower_expr(args[0], scope)
            p = self._eval_int(args[1])
            q = self._eval_int(args[2])
            is_simple = math.gcd(abs(p), abs(q)) == 1
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=host_id,
                    simple=is_simple,
                    closed=True,
                    sidedness="TwoSided" if is_simple else "NonSimple",
                    dehn_thurston=[DehnThurstonCoord(seam_or_cuff_id=1, intersection_m=abs(p), twist_t=q)],
                    slope=(p, q),
                )
            )

        if name in {"\\Geodesic", "\\Relax", "\\GeodesicMesh"}:
            target_id = self._lower_expr(args[0], scope)
            ent = self.entities[target_id]
            flow = str(opts.get("flow", "geodesic"))
            if isinstance(ent, IRCurveOnSurface):
                return self._register(
                    IRCurveOnSurface(
                        id=self._next_id("curve"),
                        host_surface=ent.host_surface,
                        simple=ent.simple,
                        closed=ent.closed,
                        sidedness=ent.sidedness,
                        dehn_thurston=list(ent.dehn_thurston),
                        relax_flow=flow,
                        slope=ent.slope,
                    )
                )
            if isinstance(ent, IRTriangulation):
                return self._register(
                    IRTriangulation(
                        id=self._next_id("tri"),
                        host_surface=ent.host_surface,
                        mesh=ent.mesh,
                        lattice=ent.lattice,
                        chart_binding=ent.chart_binding,
                        relax_mode=flow,
                    )
                )

        if name == "\\Embed":
            src_id = self._lower_expr(args[0], scope)
            src = self.entities[src_id]
            amb_trec = self.check.expr_types.get(id(args[1]))
            container_id: Optional[str] = None
            amb_str = "R3"
            if amb_trec is not None and amb_trec.kind == "AmbientSpace":
                amb_str = amb_trec.ambient or "R3"
            else:
                container_id = self._lower_expr(args[1], scope)
                c_ent = self.entities.get(container_id)
                amb_str = getattr(c_ent, "ambient", None) or "R3"
            if isinstance(src, IRCurveManifold):
                if "link" in opts:
                    raw_link = str(opts["link"]).strip().lower()
                    if raw_link == "unlink" and src.components >= 2:
                        return self._register(
                            IRKnotLink(
                                id=self._next_id("link"),
                                family="classic_link",
                                name=f"unlink_{src.components}",
                                rolfsen=f"0_1^{src.components}",
                                components=src.components,
                                crossing_number=0,
                                chirality=0,
                                linking_matrix=[[0] * src.components for _ in range(src.components)],
                                invariants={"split": True, "determinant": 0},
                                ambient=container_id or amb_str,
                            )
                        )
                    spec = resolve_link_spec(str(opts["link"]), op.span)
                    mirror_flag = str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}
                    kl = _build_knot_ir_from_spec(
                        self._next_id("link"), spec, family="classic_link", mirror=mirror_flag
                    )
                    kl.ambient = container_id or amb_str
                    return self._register(kl)
                if "knot" in opts:
                    spec = resolve_knot_spec(str(opts["knot"]), op.span)
                    mirror_flag = bool(spec.get("mirror", False))
                    if str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}:
                        mirror_flag = not mirror_flag
                    kink_flag = str(opts.get("kink", "")).lower() in {"true", "1", "yes"}
                    kl = _build_knot_ir_from_spec(
                        self._next_id("knot"), spec, family="prime_knot", mirror=mirror_flag, kink=kink_flag
                    )
                    kl.ambient = container_id or amb_str
                    return self._register(kl)
                if src.components == 1:
                    kl = _build_knot_ir_from_spec(self._next_id("knot"), KNOT_CATALOG["unknot"], family="prime_knot")
                    kl.ambient = container_id or amb_str
                    return self._register(kl)
                return self._register(
                    IRKnotLink(
                        id=self._next_id("link"),
                        family="classic_link",
                        name=f"unlink_{src.components}",
                        rolfsen=f"0_1^{src.components}",
                        components=src.components,
                        crossing_number=0,
                        chirality=0,
                        linking_matrix=[[0] * src.components for _ in range(src.components)],
                        invariants={"split": True, "determinant": 0},
                        ambient=container_id or amb_str,
                    )
                )
            if isinstance(src, IRManifold3D):
                default_layout = "heegaard" if (container_id is not None and src.topology == "solid_torus") else "standard"
                layout = str(opts.get("layout", default_layout))
                tpl = f"{src.topology}_{layout}"
                return self._register(
                    IRRealization(
                        id=self._next_id("real"),
                        source_manifold=src_id,
                        ambient=amb_str,
                        map_kind="Embedding",
                        template_id=tpl,
                        template_params={"layout": layout, "topology": src.topology},
                        container=container_id,
                        spatial_relation="nested" if container_id is not None else "standard",
                    )
                )
            layout = str(opts.get("layout", "standard"))
            if isinstance(src, IRSurface) and src.components > 1:
                base_t = (
                    src.repr_data.base_topology
                    if isinstance(src.repr_data, PantsDecompositionGraph)
                    else "surface"
                )
                rel = layout if layout in {"tangent_ring", "tangent_chain"} else "tangent_chain"
                tpl = f"multi_{base_t}_{rel}"
                return self._register(
                    IRRealization(
                        id=self._next_id("real"),
                        source_manifold=src_id,
                        ambient=amb_str,
                        map_kind="Embedding",
                        template_id=tpl,
                        template_params={"layout": rel, "components": src.components, "base_topology": base_t},
                        container=container_id,
                        spatial_relation=rel,
                    )
                )
            if isinstance(src, IRSurface) and src.invariants.genus_or_crosscaps == 1 and src.invariants.boundary_count == 0:
                tpl = "torus_standard" if layout == "standard" else f"torus_{layout}"
            elif isinstance(src, IRSurface) and src.invariants.genus_or_crosscaps == 0 and src.invariants.boundary_count == 0:
                tpl = "sphere_standard" if layout == "standard" else f"sphere_{layout}"
            else:
                tpl = f"handlebody_{layout}"
            return self._register(
                IRRealization(
                    id=self._next_id("real"),
                    source_manifold=src_id,
                    ambient=amb_str,
                    map_kind="Embedding",
                    template_id=tpl,
                    template_params={"layout": layout},
                    container=container_id,
                    spatial_relation="nested" if container_id is not None else "standard",
                )
            )

        if name == "\\Knot":
            spec = resolve_knot_spec(str(opts.get("type", "trefoil")), op.span)
            mirror_flag = bool(spec.get("mirror", False))
            if str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}:
                mirror_flag = not mirror_flag
            kink_flag = str(opts.get("kink", "")).lower() in {"true", "1", "yes"}
            return self._register(
                _build_knot_ir_from_spec(
                    self._next_id("knot"), spec, family="prime_knot", mirror=mirror_flag, kink=kink_flag
                )
            )

        if name == "\\Link":
            spec = resolve_link_spec(str(opts.get("type", "hopf")), op.span)
            mirror_flag = str(opts.get("mirror", "")).lower() in {"true", "1", "yes"}
            return self._register(
                _build_knot_ir_from_spec(
                    self._next_id("link"), spec, family="classic_link", mirror=mirror_flag
                )
            )

        if name in {"\\TorusKnot", "\\TorusLink"}:
            p = self._eval_int(args[0])
            q = self._eval_int(args[1])
            d = math.gcd(abs(p), abs(q))
            ap, aq = abs(p), abs(q)
            c_min = min(ap * (aq - 1), aq * (ap - 1)) if (ap >= 2 and aq >= 2) else 0
            rolfsen_map = {
                (2, 3): "3_1", (3, 2): "3_1",
                (2, 5): "5_1", (5, 2): "5_1",
                (3, 4): "8_19", (4, 3): "8_19",
                (3, 5): "10_124", (5, 3): "10_124",
                (2, 2): "2_1^2",
                (2, 4): "4_1^2", (4, 2): "4_1^2",
            }
            rolf = rolfsen_map.get((ap, aq))
            pd = _pd_for_torus(p, q)
            lk_mat: List[List[int]] = []
            if d > 1:
                # Linking number between any two distinct components of T(p, q) is (p/d)*(q/d)
                lk_val = (p // d) * (q // d)
                lk_mat = [[0 if i == j else lk_val for j in range(d)] for i in range(d)]
            inv: Dict[str, Any] = {
                "torus_pq": [p, q],
                "alternating": (min(ap, aq) <= 2),
                "hyperbolic": False,
            }
            if d == 1:
                inv["seifert_genus"] = ((ap - 1) * (aq - 1)) // 2
                inv["determinant"] = ap if aq % 2 == 0 else (aq if ap % 2 == 0 else 1)
                if (ap, aq) in {(3, 4), (4, 3)}:
                    inv["determinant"] = 3
            return self._register(
                IRKnotLink(
                    id=self._next_id("knot" if d == 1 else "link"),
                    family="torus_knot" if d == 1 else "torus_link",
                    name=f"T({p},{q})",
                    rolfsen=rolf,
                    components=d,
                    crossing_number=c_min,
                    chirality=1 if p * q > 0 else -1,
                    mirror=(p * q < 0),
                    torus_pq=(p, q),
                    linking_matrix=lk_mat,
                    pd_crossings=pd,
                    invariants=inv,
                )
            )

        if name == "\\Mirror":
            src_id = self._lower_expr(args[0], scope)
            src = self.entities[src_id]
            if isinstance(src, IRBraid):
                return self._register(
                    IRBraid(
                        id=self._next_id("braid"),
                        strands=src.strands,
                        word=[BraidCrossing(bc.generator, -bc.sign) for bc in src.word],
                        permutation=list(src.permutation),
                        closure_components=src.closure_components,
                        writhe=-src.writhe,
                        mirror=not src.mirror,
                    )
                )
            if isinstance(src, IRKnotLink):
                new_pd = [PDCrossing(c.crossing_id, c.arcs, -c.sign) for c in src.pd_crossings]
                new_pq = (src.torus_pq[0], -src.torus_pq[1]) if src.torus_pq else None
                new_summands = [{**s, "mirror": not bool(s.get("mirror", False))} for s in src.summands]
                new_lk = [[-v for v in row] for row in src.linking_matrix]
                return self._register(
                    IRKnotLink(
                        id=self._next_id("knot" if src.components == 1 else "link"),
                        family=src.family,
                        name=src.name,
                        rolfsen=src.rolfsen,
                        components=src.components,
                        crossing_number=src.crossing_number,
                        chirality=-src.chirality,
                        mirror=not src.mirror,
                        torus_pq=new_pq,
                        summands=new_summands,
                        braid_strands=src.braid_strands,
                        braid_word=[BraidCrossing(bc.generator, -bc.sign) for bc in src.braid_word],
                        linking_matrix=new_lk,
                        pd_crossings=new_pd,
                        invariants=dict(src.invariants),
                    )
                )

        if name == "\\BraidClosure":
            b_id = self._lower_expr(args[0], scope)
            b_ent: IRBraid = self.entities[b_id]
            pd = _pd_for_braid(b_ent.strands, b_ent.word)
            # Recognize famous braid closures for rich invariant metadata
            sig = [(bc.generator, bc.sign) for bc in b_ent.word]
            rolf = None
            inv: Dict[str, Any] = {
                "braid_strands": b_ent.strands,
                "braid_length": len(b_ent.word),
                "writhe": b_ent.writhe,
                "permutation": list(b_ent.permutation),
            }
            if b_ent.strands == 3 and sig == [(1, 1), (2, -1), (1, 1), (2, -1)]:
                rolf = "4_1"
                inv.update({"recognized_knot": "figure_eight", "determinant": 5, "seifert_genus": 1})
            elif b_ent.strands == 3 and sig == [(1, 1), (2, -1), (1, 1), (2, -1), (1, 1), (2, -1)]:
                rolf = "6_2^3"
                inv.update({"recognized_link": "borromean", "determinant": 16, "brunnian": True})
            elif b_ent.strands == 2 and sig == [(1, 1), (1, 1), (1, 1)]:
                rolf = "3_1"
                inv.update({"recognized_knot": "trefoil", "determinant": 3, "seifert_genus": 1})
            return self._register(
                IRKnotLink(
                    id=self._next_id("knot" if b_ent.closure_components == 1 else "link"),
                    family="braid_closure",
                    name=f"closure(B_{b_ent.strands})",
                    rolfsen=rolf,
                    components=b_ent.closure_components,
                    crossing_number=len(b_ent.word),
                    chirality=1 if b_ent.writhe > 0 else (-1 if b_ent.writhe < 0 else 0),
                    mirror=b_ent.mirror,
                    braid_strands=b_ent.strands,
                    braid_word=list(b_ent.word),
                    pd_crossings=pd,
                    invariants=inv,
                )
            )

        if name in {"\\Core", "\\Bridge"}:
            host_id = self._lower_expr(args[0], scope)
            host = self.entities[host_id]
            is_solid_torus = (
                (isinstance(host, IRManifold3D) and host.topology == "solid_torus")
                or (isinstance(host, IRRealization) and (
                    host.template_id.startswith("solid_torus")
                    or (isinstance(self.entities.get(host.source_manifold), IRManifold3D)
                        and self.entities[host.source_manifold].topology == "solid_torus")
                ))
            )
            if name == "\\Core" and is_solid_torus:
                return self._register(
                    IRSpatialGraph(
                        id=self._next_id("sgraph"),
                        ambient=host_id,
                        vertices=[],
                        edges=[{"e_id": 0, "u": 0, "v": 0, "component": "core"}],
                        spatial_encoding={
                            "format": "SolidTorusCore",
                            "source_solid_torus": host_id,
                        },
                    )
                )
            is_mobius = isinstance(host, IRSurface) and (not host.invariants.orientable) and host.invariants.genus_or_crosscaps == 1
            sided = "OneSided" if (name == "\\Core" and is_mobius) else "TwoSided"
            idx = self._eval_int(args[1]) if len(args) >= 2 else 1
            cid = 200 if name == "\\Core" else (150 + idx)
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=host_id,
                    simple=True,
                    closed=True,
                    sidedness=sided,
                    dehn_thurston=[DehnThurstonCoord(seam_or_cuff_id=cid, intersection_m=0, twist_t=1)],
                    curve_kind="core" if name == "\\Core" else "bridge",
                )
            )

        if name in {"\\Puncture", "\\CapDisk", "\\Cut"}:
            host_id = self._lower_expr(args[0], scope)
            host = self.entities[host_id]
            if isinstance(host, IRSurface):
                inv = host.invariants
                if name == "\\Puncture":
                    n_p = self._eval_int(args[1]) if len(args) >= 2 else 1
                    new_b = inv.boundary_count + n_p
                    new_g = inv.genus_or_crosscaps
                    new_ori = inv.orientable
                elif name == "\\CapDisk":
                    new_b = max(0, inv.boundary_count - 1)
                    new_g = inv.genus_or_crosscaps
                    new_ori = inv.orientable
                else:  # \Cut(S, curve)
                    c_id = self._lower_expr(args[1], scope)
                    c_ent = self.entities.get(c_id)
                    if isinstance(c_ent, IRCurveOnSurface) and c_ent.sidedness == "OneSided":
                        # Cutting Mobius band along its core yields an orientable annulus!
                        new_ori = True if inv.genus_or_crosscaps == 1 else False
                        new_g = max(0, inv.genus_or_crosscaps - 1)
                        new_b = inv.boundary_count + 1
                    else:
                        new_ori = inv.orientable
                        new_g = max(0, inv.genus_or_crosscaps - 1)
                        new_b = inv.boundary_count + 2
                new_chi = (2 - 2 * new_g - new_b) if new_ori else (2 - new_g - new_b)
                pdg = _build_sigma_pants(new_g, new_b) if new_ori else PantsDecompositionGraph(base_topology="nonorientable")
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, new_ori, new_g, new_b, new_chi),
                        repr_format="PantsDecompositionGraph",
                        repr_data=pdg,
                    )
                )

        if name == "\\Immerse":
            src_id = self._lower_expr(args[0], scope)
            model = str(opts.get("model", "bottle"))
            tpl_map = {
                "bottle": "klein_bottle_classic",
                "figure_8": "klein_figure8",
                "lawson": "klein_lawson",
                "boys_surface": "rp2_boys",
                "cross_cap": "rp2_crosscap",
                "roman_surface": "rp2_roman",
            }
            tpl_id = tpl_map.get(model, model)
            self_ints: List[SelfIntersectionLocus] = []
            if tpl_id in {"klein_figure8", "klein_lawson"}:
                self_ints.append(
                    SelfIntersectionLocus("double_circle_0", "DoubleCurve", ("phi=0", "phi=pi"))
                )
            elif tpl_id == "klein_bottle_classic":
                self_ints.append(
                    SelfIntersectionLocus("double_circle_0", "DoubleCurve", ("neck_meridian", "side_wall_circle"))
                )
            elif tpl_id in {"rp2_boys", "rp2_roman"}:
                self_ints.append(
                    SelfIntersectionLocus("triple_loop_0", "DoubleCurve", ("sheet_a", "sheet_b"))
                )
                self_ints.append(
                    SelfIntersectionLocus("triple_pt_0", "TriplePoint", ("center", "center"))
                )
            elif tpl_id == "rp2_crosscap":
                self_ints.append(
                    SelfIntersectionLocus("double_seg_0", "DoubleCurve", ("sheet_a", "sheet_b"))
                )
                self_ints.append(
                    SelfIntersectionLocus("pinch_pt_0", "PinchPoint", ("u=0", "u=pi"))
                )
            return self._register(
                IRRealization(
                    id=self._next_id("real"),
                    source_manifold=src_id,
                    ambient="R3",
                    map_kind="Immersion",
                    template_id=tpl_id,
                    template_params={"model": model},
                    self_intersections=self_ints,
                )
            )

        if name == "\\SelfInt":
            real_id = self._lower_expr(args[0], scope)
            real_ent: IRRealization = self.entities[real_id]
            return self._register(
                IRSpatialGraph(
                    id=self._next_id("sgraph"),
                    ambient=real_id,
                    vertices=[],
                    edges=[{"e_id": idx, "u": 0, "v": 0, "locus_id": loc.locus_id} for idx, loc in enumerate(real_ent.self_intersections)],
                    spatial_encoding={"format": "TemplateDualSpine", "self_intersection_of": real_id},
                )
            )

        if name in {"\\Spine", "\\DeformationRetract"}:
            comp_id = self._lower_expr(args[0], scope)
            comp_ent: IRComplement3D = self.entities[comp_id]
            obs = self.entities[comp_ent.obstacle]
            if name == "\\DeformationRetract" and isinstance(obs, IRKnotLink):
                is_unlink = obs.name == "unknot" or obs.name.startswith("unlink") or obs.family == "split_link"
                if is_unlink:
                    k = max(1, obs.components)
                    pi1 = "Z" if k == 1 else " * ".join(["Z"] * k)
                    return self._register(
                        IRCWComplex(
                            id=self._next_id("cw"),
                            cw_kind="deformation_retract",
                            euler_char=1,
                            base_entity=comp_id,
                            components=[
                                {"type": "sphere", "count": k},
                                {"type": "circle", "count": k},
                            ],
                            params={
                                "retract_kind": "unlink_complement",
                                "obstacle_id": obs.id,
                                "spheres": k,
                                "circles": k,
                                "tori": 0,
                                "components": k,
                                "fundamental_group": pi1,
                            },
                        )
                    )
                if obs.name == "hopf":
                    return self._register(
                        IRCWComplex(
                            id=self._next_id("cw"),
                            cw_kind="deformation_retract",
                            euler_char=1,
                            base_entity=comp_id,
                            components=[
                                {"type": "sphere", "count": 1},
                                {"type": "torus", "count": 1},
                            ],
                            params={
                                "retract_kind": "hopf_complement",
                                "obstacle_id": obs.id,
                                "spheres": 1,
                                "circles": 0,
                                "tori": 1,
                                "components": 2,
                                "fundamental_group": "Z x Z",
                            },
                        )
                    )
            if isinstance(obs, IRRealization) and obs.template_id == "klein_figure8":
                # (2,1)-cable C_in + exterior axis C_ext: initial oblique projection has 4 linking crossings + 1 R1 kink
                pd = [
                    PDCrossing(0, (1, 5, 2, 6), 1),
                    PDCrossing(1, (2, 7, 3, 8), 1),
                    PDCrossing(2, (3, 6, 4, 7), 1),
                    PDCrossing(3, (4, 8, 1, 5), 1),
                    PDCrossing(4, (9, 9, 10, 11), 1),  # R1 removable framing kink
                ]
                return self._register(
                    IRSpatialGraph(
                        id=self._next_id("sgraph"),
                        ambient=comp_id,
                        vertices=[],
                        edges=[{"e_id": 0, "u": 0, "v": 0, "component": "C_in"}, {"e_id": 1, "u": 1, "v": 1, "component": "C_ext"}],
                        spatial_encoding={
                            "format": "PDCode",
                            "pd_crossings": pd,
                            "source_complement": comp_id,
                        },
                    )
                )
            if isinstance(obs, IRRealization) and (obs.template_id.startswith("solid_torus") or obs.template_id.startswith("torus")):
                return self._register(
                    IRSpatialGraph(
                        id=self._next_id("sgraph"),
                        ambient=comp_id,
                        vertices=[],
                        edges=[{"e_id": 0, "u": 0, "v": 0, "component": "dual_link"}],
                        spatial_encoding={
                            "format": "SolidTorusComplementDual",
                            "source_complement": comp_id,
                            "source_obstacle": obs.id,
                            "container": comp_ent.container,
                        },
                    )
                )
            return self._register(
                IRSpatialGraph(
                    id=self._next_id("sgraph"),
                    ambient=comp_id,
                    vertices=[],
                    edges=[{"e_id": 0, "u": 0, "v": 0}, {"e_id": 1, "u": 1, "v": 1}],
                    spatial_encoding={"format": "PDCode", "pd_crossings": [], "source_complement": comp_id},
                )
            )

        if name == "\\PlanarDiagram":
            g_id = self._lower_expr(args[0], scope)
            g_ent = self.entities[g_id]
            if isinstance(g_ent, IRKnotLink):
                pd = list(g_ent.pd_crossings)
                spec: Dict[str, Any] = {
                    "family": g_ent.family,
                    "name": g_ent.name,
                    "rolfsen": g_ent.rolfsen,
                    "mirror": g_ent.mirror,
                    "components": g_ent.components,
                    "torus_pq": list(g_ent.torus_pq) if g_ent.torus_pq else None,
                    "summands": list(g_ent.summands),
                    "braid_strands": g_ent.braid_strands,
                    "braid_word": [(bc.generator, bc.sign) for bc in g_ent.braid_word],
                    "has_kink": bool(g_ent.invariants.get("has_r1_kink", False)),
                }
                return self._register(
                    IRPlanarDiagram(
                        id=self._next_id("pdiag"),
                        source_graph=g_id,
                        minimized=False,
                        crossing_number=len(pd),
                        vertices=[],
                        crossings=pd,
                        faces=[[c.arcs[0], c.arcs[1]] for c in pd],
                        diagram_spec=spec,
                    )
                )
            if isinstance(g_ent, IRBraid):
                pd = _pd_for_braid(g_ent.strands, g_ent.word)
                spec = {
                    "family": "open_braid",
                    "braid_strands": g_ent.strands,
                    "braid_word": [(bc.generator, bc.sign) for bc in g_ent.word],
                }
                return self._register(
                    IRPlanarDiagram(
                        id=self._next_id("pdiag"),
                        source_graph=g_id,
                        minimized=False,
                        crossing_number=len(pd),
                        vertices=[],
                        crossings=pd,
                        faces=[[c.arcs[0], c.arcs[1]] for c in pd],
                        diagram_spec=spec,
                    )
                )
            pd = list(g_ent.spatial_encoding.get("pd_crossings", []))
            return self._register(
                IRPlanarDiagram(
                    id=self._next_id("pdiag"),
                    source_graph=g_id,
                    minimized=False,
                    crossing_number=len(pd),
                    vertices=[],
                    crossings=pd,
                    faces=[[c.arcs[0], c.arcs[1]] for c in pd],
                )
            )

        if name == "\\MinimalCrossing":
            d_id = self._lower_expr(args[0], scope)
            d_ent: IRPlanarDiagram = self.entities[d_id]
            reduced = _reduce_pd_reidemeister(d_ent.crossings)
            spec = dict(d_ent.diagram_spec)
            if spec:
                spec["has_kink"] = False
            return self._register(
                IRPlanarDiagram(
                    id=self._next_id("pdiag"),
                    source_graph=d_ent.source_graph,
                    minimized=True,
                    crossing_number=len(reduced),
                    vertices=list(d_ent.vertices),
                    crossings=reduced,
                    faces=[[c.arcs[0], c.arcs[1]] for c in reduced],
                    diagram_spec=spec,
                )
            )

        if name == "\\LatticeTriangulate":
            host_id = self._lower_expr(args[0], scope)
            m = int(opts.get("m", 3))
            n = int(opts.get("n", 3))
            shear = int(opts.get("shear", 0))
            diag = str(opts.get("diag", "pos"))
            lattice = _build_torus_lattice(m, n, shear, diag)
            return self._register(
                IRTriangulation(
                    id=self._next_id("tri"),
                    host_surface=host_id,
                    mesh=lattice.mesh,
                    lattice=lattice,
                    chart_binding="lattice_uv",
                    relax_mode="none",
                )
            )

        if name in {"\\Vertices", "\\Edges", "\\Faces"}:
            src_id = self._lower_expr(args[0], scope)
            dim_map = {"\\Vertices": 0, "\\Edges": 1, "\\Faces": 2}
            return self._register(
                IRSubSkeleton(
                    id=self._next_id("skel"),
                    source_entity=src_id,
                    skeleton_dim=dim_map[name],
                )
            )

        if name == "\\Cover":
            base_id = self._lower_expr(args[0], scope)
            cut_id = self._lower_expr(args[1], scope) if len(args) == 2 else None
            base_ent = self.entities[base_id]
            base_g = base_ent.invariants.genus_or_crosscaps if isinstance(base_ent, IRSurface) else 2
            if isinstance(base_ent, IRRealization):
                src_m = self.entities.get(base_ent.source_manifold)
                if isinstance(src_m, IRSurface):
                    base_g = src_m.invariants.genus_or_crosscaps
            sheets = max(2, int(opts.get("sheets", 2)))
            cov_g = 1 + sheets * (base_g - 1)
            cov_chi = sheets * (2 - 2 * base_g)
            return self._register(
                IRSurface(
                    id=self._next_id("surf"),
                    invariants=SurfaceInvariants(2, True, cov_g, 0, cov_chi),
                    repr_format="SymmetricCoveringSurface",
                    repr_data={
                        "sheets": sheets,
                        "base_genus": base_g,
                        "arm_handles": base_g - 1,
                        "base_surface": base_id,
                        "cut_curve": cut_id,
                    },
                )
            )

        if name == "\\Lift":
            cov_id = self._lower_expr(args[0], scope)
            _ = self._lower_expr(args[1], scope)
            cov_ent = self.entities[cov_id]
            sheets = int(cov_ent.repr_data.get("sheets", 2)) if (isinstance(cov_ent, IRSurface) and isinstance(cov_ent.repr_data, dict)) else 2
            if len(args) == 3:
                sheet_idx = self._eval_int(args[2])
                return self._register(
                    IRCurveOnSurface(
                        id=self._next_id("curve"),
                        host_surface=cov_id,
                        simple=True,
                        closed=True,
                        sidedness="TwoSided",
                        dehn_thurston=[],
                        curve_kind="cover_lift",
                        placement=str(sheet_idx),
                        multiplicity=1,
                    )
                )
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=cov_id,
                    simple=True,
                    closed=True,
                    sidedness="TwoSided",
                    dehn_thurston=[],
                    curve_kind="cover_lift",
                    placement="all",
                    multiplicity=sheets,
                )
            )

        if name == "\\Attach":
            base_id = self._lower_expr(args[0], scope)
            cell_id = self._lower_expr(args[1], scope)
            base_ent = self.entities[base_id]
            cell_ent = self.entities[cell_id]
            if isinstance(cell_ent, IRSubmanifoldDisk):
                k = cell_ent.multiplicity
                return self._register(
                    IRCWComplex(
                        id=self._next_id("cw"),
                        cw_kind="cell_attachment",
                        euler_char=k,
                        base_entity=base_id,
                        attached_entities=[cell_id],
                        params={"attachment_type": "torus_meridian_disks", "disk_count": k},
                    )
                )
            if isinstance(cell_ent, IRCurveManifold) and not cell_ent.closed:
                k = 4
                if isinstance(base_ent, IRRealization):
                    k = int(base_ent.template_params.get("components", 4))
                elif isinstance(base_ent, IRSurface):
                    k = base_ent.components
                return self._register(
                    IRCWComplex(
                        id=self._next_id("cw"),
                        cw_kind="cell_attachment",
                        euler_char=k,
                        base_entity=base_id,
                        attached_entities=[cell_id],
                        params={"attachment_type": "sphere_chain_arc", "sphere_count": k},
                    )
                )
            return self._register(
                IRCWComplex(
                    id=self._next_id("cw"),
                    cw_kind="cell_attachment",
                    euler_char=0,
                    base_entity=base_id,
                    attached_entities=[cell_id],
                    params={"attachment_type": "generic"},
                )
            )

        if name == "\\Quotient":
            space_id = self._lower_expr(args[0], scope)
            sub_id = self._lower_expr(args[1], scope) if len(args) == 2 else None
            space_ent = self.entities[space_id]
            if isinstance(space_ent, IRCWComplex):
                att = space_ent.params.get("attachment_type")
                if att == "torus_meridian_disks":
                    k = int(space_ent.params.get("disk_count", 4))
                    return self._register(
                        IRCWComplex(
                            id=self._next_id("cw"),
                            cw_kind="quotient",
                            euler_char=k,
                            base_entity=space_id,
                            collapsed_entity=sub_id,
                            params={"quotient_result": "tangent_sphere_ring", "sphere_count": k},
                        )
                    )
                if att == "sphere_chain_arc":
                    k = int(space_ent.params.get("sphere_count", 4))
                    return self._register(
                        IRCWComplex(
                            id=self._next_id("cw"),
                            cw_kind="quotient",
                            euler_char=k,
                            base_entity=space_id,
                            collapsed_entity=sub_id,
                            params={"quotient_result": "wedge_spheres_circle", "spheres": k, "circles": 1},
                        )
                    )
            return self._register(
                IRCWComplex(
                    id=self._next_id("cw"),
                    cw_kind="quotient",
                    euler_char=1,
                    base_entity=space_id,
                    collapsed_entity=sub_id,
                    params={"quotient_result": "generic"},
                )
            )

        raise RuntimeError(f"Lowering not implemented for operator {name}")


def lower_to_ir(program: Program, check_result: CheckResult) -> IRProgram:
    return IRLowering(check_result).lower(program)


def compile_source(source: str) -> Tuple[Program, CheckResult, IRProgram]:
    """Full Stage-1 pipeline: parse -> static topological type check -> zero-3D TIR lowering."""
    ast = parse_topodraw(source)
    checker = TypeChecker()
    check_res = checker.check_program(ast)
    ir = lower_to_ir(ast, check_res)
    return ast, check_res, ir
