"""AST -> Zero-3D Topological IR (TIR v2.0) lowering engine.

Route A: Purely compositional lowering with ZERO case-specific template lookups.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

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
    CellComplexInvariants,
    DehnThurstonCoord,
    HalfEdge,
    HandleGraphSpec,
    IRAssemblyMember,
    IRBraid,
    IRCellComplex,
    IRCellEdge,
    IRCellFace,
    IRCellSolid,
    IRCellVertex,
    IRCombinatorialGraph,
    IRComplement3D,
    IRConstraintAssembly,
    IRCurveManifold,
    IRCurveOnSurface,
    IRFigure,
    IRKnotLink,
    IRPanel,
    IRPanelArrow,
    IRPanelItem,
    IRPlanarDiagram,
    IRProgram,
    IRRealization,
    IRSkeletonView,
    IRSpatialConstraint,
    IRSpatialGraph,
    IRSubSkeleton,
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
    GraphAnalysis,
    PolygonAnalysis,
    PolygonEdgeToken,
    TypeChecker,
    TypeRecord,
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

    remaining = [(p, s) for p in range(num_pants) for s in (0, 1, 2) if (p, s) not in used]
    for bi in range(1, b + 1):
        p_id, slot = remaining.pop()
        open_b.append(OpenBoundaryRef(boundary_index=bi, pant_id=p_id, cuff_slot=slot))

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
        half_edges[hid].twin = edge_lookup.get((v, u))

    mesh = SignHalfEdgeMesh(vertices=vertices, faces=faces, half_edges=half_edges)
    return LatticeQuotient(m=m, n=n, period_matrix=((1, shear), (0, 1)), mesh=mesh)


def _pd_for_torus(p: int, q: int) -> List[PDCrossing]:
    ap, aq = abs(p), abs(q)
    c_num = min(ap * (aq - 1), aq * (ap - 1)) if (ap >= 2 and aq >= 2) else 0
    sgn = 1 if p * q > 0 else -1
    out: List[PDCrossing] = []
    for k in range(c_num):
        mod = max(2, 2 * c_num)
        out.append(PDCrossing(crossing_id=k, arcs=((2 * k) % mod + 1, (2 * k + 1) % mod + 1, (2 * k + 2) % mod + 1, (2 * k + 3) % mod + 1), sign=sgn))
    return out


def _pd_for_braid(strands: int, word: List[BraidCrossing]) -> List[PDCrossing]:
    col_arc = list(range(1, strands + 1))
    next_arc = strands + 1
    out: List[PDCrossing] = []
    for idx, bc in enumerate(word):
        c0 = bc.generator - 1
        c1 = bc.generator
        in_l, in_r = col_arc[c0], col_arc[c1]
        out_l, out_r = next_arc, next_arc + 1
        next_arc += 2
        arcs = (in_r, out_r, out_l, in_l) if bc.sign > 0 else (in_l, in_r, out_r, out_l)
        out.append(PDCrossing(crossing_id=idx, arcs=arcs, sign=bc.sign))
        col_arc[c0], col_arc[c1] = out_l, out_r
    return out


def _graph_analysis_to_spec(ga: GraphAnalysis) -> HandleGraphSpec:
    return HandleGraphSpec(
        num_vertices=ga.num_vertices,
        edges=list(ga.edges),
        cut_edges=list(ga.cut_edges),
        components=ga.components,
        betti_1=ga.betti_1,
        euler_char=ga.euler_char,
        covering_sheets=ga.covering_sheets,
        sheet_of_vertex=list(ga.sheet_of_vertex) if ga.sheet_of_vertex is not None else None,
    )


_CONSTRAINT_KIND_MAP: Dict[str, str] = {
    "\\Inside": "inside",
    "\\Outside": "outside",
    "\\Disjoint": "disjoint",
    "\\Tangent": "tangent",
    "\\On": "on",
    "\\Pin": "pin",
    "\\Connect": "connect",
    "\\CoreIn": "core_in",
    "\\Thread": "thread",
    "\\Link": "link",
    "\\MeridianCut": "meridian_cut",
}


class IRLowering:
    """Lowers a type-checked TopoDraw v2.0 AST Program into a Zero-3D TIR v2.0 IRProgram."""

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
            elif isinstance(unit, ConstructBlock):
                asm_id = self._lower_construct_block(unit, dict(self.sym_to_ent), commit=True)
                panel = IRPanel(items=[IRPanelItem(entity=asm_id, role="primary")])
                figures.append(
                    IRFigure(
                        layout="1x1",
                        style_preset=str(unit.options.get("style", DEFAULT_STYLE_PRESET)),
                        style_override_path=unit.options.get("stylesheet"),
                        panels=[panel],
                    )
                )
            elif isinstance(unit, AssembleBlock):
                cx_id = self._lower_assemble_block(unit, commit=True)
                panel = IRPanel(items=[IRPanelItem(entity=cx_id, role="primary")])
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
                    if isinstance(shared, ConstructBlock):
                        asm_id = self._lower_construct_block(shared, fig_map, commit=True)
                        if shared.name_symbol is not None:
                            fig_map[shared.name_symbol] = asm_id
                            self.sym_to_ent[shared.name_symbol] = asm_id
                    elif isinstance(shared, AssembleBlock):
                        cx_id = self._lower_assemble_block(shared, commit=True)
                        if shared.name_symbol is not None:
                            fig_map[shared.name_symbol] = cx_id
                            self.sym_to_ent[shared.name_symbol] = cx_id
                    else:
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
        return IRProgram(ir_version="2.0", entities=self.entities, figures=figures)

    def _classify_member_prim(self, expr: Expr, trec: Optional[TypeRecord]) -> Tuple[str, Dict[str, Any]]:
        if trec is None:
            return ("point", {})
        if trec.kind == "PointSet":
            return ("point", {})
        if trec.kind == "CurveManifold":
            return ("circle", {}) if trec.closed else ("arc", {})
        sv = trec.as_surface_view()
        if sv is not None:
            g = sv.genus_or_crosscaps or 0
            b = sv.boundary_count or 0
            if sv.orientable and g == 0 and b == 0:
                return ("sphere", {})
            if sv.orientable and g == 1 and b == 0:
                return ("torus", {})
            if sv.orientable and g == 0 and b == 1:
                return ("disk", {})
            return ("surface", {"g": g, "b": b, "orientable": bool(sv.orientable)})
        return ("point", {})

    def _lower_construct_block(
        self,
        blk: ConstructBlock,
        outer_scope: Dict[SymbolKey, str],
        commit: bool,
    ) -> str:
        asm_id = self._next_id("asm")
        members: List[IRAssemblyMember] = []
        sym_to_mid: Dict[SymbolKey, str] = {}
        mid_to_member: Dict[str, IRAssemblyMember] = {}
        constraints: List[IRSpatialConstraint] = []

        for stmt in blk.statements:
            if isinstance(stmt, BindingStmt):
                trec = self.check.expr_types.get(id(stmt.value))
                pkind, pparams = self._classify_member_prim(stmt.value, trec)
                for tgt in stmt.targets:
                    mid = f"{asm_id}_m{len(members)}"
                    mem = IRAssemblyMember(
                        member_id=mid,
                        symbol=tgt.display(),
                        prim_kind=pkind,
                        params=dict(pparams),
                    )
                    members.append(mem)
                    sym_to_mid[tgt] = mid
                    mid_to_member[mid] = mem
            elif isinstance(stmt, ConstraintStmt):
                ckind = _CONSTRAINT_KIND_MAP[stmt.macro]
                arg_mids: List[str] = []
                for a in stmt.args:
                    k = self._try_key(a)
                    if k is not None and k in sym_to_mid:
                        arg_mids.append(sym_to_mid[k])
                constraints.append(IRSpatialConstraint(kind=ckind, args=arg_mids, options=dict(stmt.options)))
            elif isinstance(stmt, DirectiveStmt):
                if stmt.macro == "\\Render":
                    role = str(stmt.options.get("role", "primary"))
                    tag = stmt.options.get("tag")
                    for a in stmt.args:
                        k = self._try_key(a)
                        if k is not None and k in sym_to_mid:
                            mem = mid_to_member[sym_to_mid[k]]
                            mem.role = role
                            if tag and str(tag) not in mem.tags:
                                mem.tags.append(str(tag))
                elif stmt.macro == "\\Annotate" and len(stmt.args) >= 2:
                    k = self._try_key(stmt.args[0])
                    lbl = stmt.args[1].content if isinstance(stmt.args[1], TextLitExpr) else ""
                    if k is not None and k in sym_to_mid:
                        mid_to_member[sym_to_mid[k]].label_latex = lbl

        asm = IRConstraintAssembly(
            id=asm_id,
            name=blk.name_symbol.display() if blk.name_symbol is not None else None,
            members=members,
            constraints=constraints,
        )
        self._register(asm)
        if blk.name_symbol is not None and commit:
            self.sym_to_ent[blk.name_symbol] = asm_id
        return asm_id

    def _lower_assemble_block(self, blk: AssembleBlock, commit: bool) -> str:
        cx_id = self._next_id("cell")
        analysis = self.check.assemble_analyses[id(blk)]

        ir_verts = [IRCellVertex(cell_id=v.cell_id, symbol=v.symbol, implicit=v.implicit) for v in analysis.vertices]
        ir_edges = [
            IRCellEdge(cell_id=e.cell_id, symbol=e.symbol, edge_kind=e.kind, src=e.src, dst=e.dst)
            for e in analysis.edges
        ]
        interior_set = set(analysis.interior_faces)
        self_glued_set = set(analysis.self_glued_faces)
        ir_faces = [
            IRCellFace(
                cell_id=f.cell_id,
                symbol=f.symbol,
                tile_kind=f.tile_kind,
                is_curved=f.is_curved,
                topology=f.topology,
                boundaries=[[pair for pair in cyc] for cyc in f.boundaries],
                apex=f.apex,
                genus=f.genus,
                orientation_sign=analysis.face_orientations.get(f.cell_id, 1),
                is_interior=(f.cell_id in interior_set),
                is_self_glued=(f.cell_id in self_glued_set),
            )
            for f in analysis.faces
        ]
        ir_solids = [
            IRCellSolid(
                cell_id=s.cell_id,
                symbol=s.symbol,
                solid_kind=s.solid_kind,
                boundary_faces=list(s.boundary_faces),
                boundary_chi=analysis.solid_boundary_chi.get(s.cell_id, 2),
                boundary_genus=analysis.solid_boundary_genus.get(s.cell_id, 0),
            )
            for s in analysis.solids
        ]

        # Build symbol -> IR cell object lookup for \Render / \Annotate overrides inside the block
        by_sym: Dict[str, Any] = {}
        for obj in ir_verts:
            by_sym[obj.symbol] = obj
        for obj in ir_edges:
            by_sym[obj.symbol] = obj
        for obj in ir_faces:
            by_sym[obj.symbol] = obj
        for obj in ir_solids:
            by_sym[obj.symbol] = obj

        for stmt in blk.statements:
            if not isinstance(stmt, DirectiveStmt):
                continue
            if stmt.macro == "\\Render":
                role = str(stmt.options.get("role", "primary"))
                tag = stmt.options.get("tag")
                for a in stmt.args:
                    k = self._try_key(a)
                    if k is not None and k.display() in by_sym:
                        cell_obj = by_sym[k.display()]
                        cell_obj.role = role
                        if tag and str(tag) not in cell_obj.tags:
                            cell_obj.tags.append(str(tag))
            elif stmt.macro == "\\Annotate" and len(stmt.args) >= 2:
                k = self._try_key(stmt.args[0])
                lbl = stmt.args[1].content if isinstance(stmt.args[1], TextLitExpr) else ""
                if k is not None and k.display() in by_sym:
                    by_sym[k.display()].label_latex = lbl

        cx = IRCellComplex(
            id=cx_id,
            name=blk.name_symbol.display() if blk.name_symbol is not None else None,
            vertices=ir_verts,
            edges=ir_edges,
            faces=ir_faces,
            solids=ir_solids,
            invariants=CellComplexInvariants(
                dim=analysis.dim,
                orientable=analysis.orientable,
                closed=analysis.closed,
                f_vector=analysis.f_vector,
                euler_char=analysis.euler_char,
                components=analysis.components,
                boundary_components=analysis.boundary_components,
            ),
        )
        self._register(cx)
        if blk.name_symbol is not None and commit:
            self.sym_to_ent[blk.name_symbol] = cx_id
        return cx_id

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
                for tgt in stmt.targets:
                    ent_id = self._lower_expr(stmt.value, scope)
                    scope[tgt] = ent_id
                    if commit:
                        self.sym_to_ent[tgt] = ent_id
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

        if isinstance(expr, IntervalLitExpr) or (isinstance(expr, BBSymbolExpr) and expr.canonical == "I"):
            return self._register(IRCurveManifold(id=self._next_id("cman"), components=1, closed=False, boundary_count=2, euler_char=1))

        if isinstance(expr, BBSymbolExpr):
            if expr.canonical == "K":
                an = PolygonAnalysis(
                    edges=(PolygonEdgeToken("a", 1), PolygonEdgeToken("b", 1), PolygonEdgeToken("a", 1), PolygonEdgeToken("b", -1)),
                    num_vertices=1, num_edges=2, boundary_count=0, euler_char=0, orientable=False, genus_or_crosscaps=2,
                )
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, False, 2, 0, 0), repr_format="SignHalfEdgeMesh", repr_data=_build_polygon_half_edge(an)))
            if expr.canonical == "M":
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, False, 1, 1, 0), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="mobius")))

        if isinstance(expr, OpMacroExpr):
            if expr.name == "\\KleinBottle":
                return self._lower_expr(BBSymbolExpr(canonical="K", raw="\\mathbb{K}", span=expr.span), scope)
            if expr.name == "\\MobiusBand":
                return self._lower_expr(BBSymbolExpr(canonical="M", raw="\\mathbb{M}", span=expr.span), scope)
            if expr.name == "\\Arc":
                return self._register(IRCurveManifold(id=self._next_id("cman"), components=1, closed=False, boundary_count=2, euler_char=1))
            if expr.name == "\\Disk":
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 0, 1, 1), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="disk")))
            if expr.name == "\\Annulus":
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 0, 2, 0), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="annulus")))
            if expr.name == "\\Pants":
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 0, 3, -1), repr_format="PantsDecompositionGraph", repr_data=_build_sigma_pants(0, 3)))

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

        if isinstance(expr, SubscriptExpr) and isinstance(expr.base, SigmaExpr):
            g = self._eval_int(expr.args[0])
            b = self._eval_int(expr.args[1]) if len(expr.args) == 2 else 0
            return self._register(
                IRSurface(
                    id=self._next_id("surf"),
                    invariants=SurfaceInvariants(2, True, g, b, 2 - 2 * g - b),
                    repr_format="PantsDecompositionGraph",
                    repr_data=_build_sigma_pants(g, b),
                )
            )

        if isinstance(expr, SuperscriptExpr) and isinstance(expr.base, BBSymbolExpr):
            c = expr.base.canonical
            exp = self._eval_int(expr.args[0])
            if c == "T":
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 1, 0, 0), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="torus")))
            if c == "S":
                if exp == 1:
                    return self._register(IRCurveManifold(id=self._next_id("cman"), components=1, closed=True, boundary_count=0, euler_char=0))
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 0, 0, 2), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="sphere")))
            if c == "D":
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 0, 1, 1), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="disk")))
            if c == "RP":
                an = PolygonAnalysis(edges=(PolygonEdgeToken("a", 1), PolygonEdgeToken("a", 1)), num_vertices=1, num_edges=1, boundary_count=0, euler_char=1, orientable=False, genus_or_crosscaps=1)
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, False, 1, 0, 1), repr_format="SignHalfEdgeMesh", repr_data=_build_polygon_half_edge(an)))

        if isinstance(expr, CallExpr):
            # Dehn twist application: \Dehn_{\alpha}^{k}(\beta)
            if self._is_dehn_callee(expr.callee):
                axis_expr, power = self._extract_dehn_params(expr.callee)
                axis_id = self._lower_expr(axis_expr, scope)
                target_id = self._lower_expr(expr.args[0], scope)
                axis_ent: IRCurveOnSurface = self.entities[axis_id]
                target_ent: IRCurveOnSurface = self.entities[target_id]
                new_dt: List[DehnThurstonCoord] = []
                axis_seam = axis_ent.dehn_thurston[0].seam_or_cuff_id if axis_ent.dehn_thurston else 1
                updated = False
                for coord in target_ent.dehn_thurston:
                    if coord.seam_or_cuff_id == axis_seam:
                        new_dt.append(DehnThurstonCoord(seam_or_cuff_id=coord.seam_or_cuff_id, intersection_m=coord.intersection_m, twist_t=coord.twist_t + power * max(1, coord.intersection_m)))
                        updated = True
                    else:
                        new_dt.append(coord)
                if not updated:
                    new_dt.append(DehnThurstonCoord(seam_or_cuff_id=axis_seam, intersection_m=1, twist_t=power))
                return self._register(
                    IRCurveOnSurface(
                        id=self._next_id("curve"),
                        host_surface=target_ent.host_surface,
                        simple=target_ent.simple,
                        closed=target_ent.closed,
                        sidedness=target_ent.sidedness,
                        dehn_thurston=new_dt,
                        relax_flow=target_ent.relax_flow,
                        slope=target_ent.slope,
                        curve_kind=target_ent.curve_kind,
                    )
                )

            if isinstance(expr.callee, OpMacroExpr):
                if expr.callee.name == "\\Polygon":
                    assert trec is not None and "polygon" in trec.metadata
                    an: PolygonAnalysis = trec.metadata["polygon"]
                    return self._register(
                        IRSurface(
                            id=self._next_id("surf"),
                            invariants=SurfaceInvariants(2, an.orientable, an.genus_or_crosscaps, an.boundary_count, an.euler_char),
                            repr_format="SignHalfEdgeMesh",
                            repr_data=_build_polygon_half_edge(an),
                        )
                    )
                if expr.callee.name in {"\\Graph", "\\CoveringGraph"}:
                    assert trec is not None and "graph" in trec.metadata
                    ga: GraphAnalysis = trec.metadata["graph"]
                    return self._register(IRCombinatorialGraph(id=self._next_id("graph"), graph=_graph_analysis_to_spec(ga)))
                if expr.callee.name == "\\Braid":
                    assert trec is not None and "braid" in trec.metadata
                    ba: BraidAnalysis = trec.metadata["braid"]
                    return self._register(
                        IRBraid(
                            id=self._next_id("braid"),
                            strands=ba.strands,
                            word=[BraidCrossing(g, s) for g, s in ba.crossings],
                            permutation=list(ba.permutation),
                            closure_components=ba.closure_components,
                            writhe=ba.writhe,
                        )
                    )
                return self._lower_op_call(expr.callee, expr.args, scope, trec)

        if isinstance(expr, BinaryExpr):
            if expr.op == "\\setminus":
                obs_id = self._lower_expr(expr.right, scope)
                return self._register(IRComplement3D(id=self._next_id("comp"), ambient="R3", obstacle=obs_id, components=[{"region_id": 0, "bounded": False}]))

            l_id = self._lower_expr(expr.left, scope)
            r_id = self._lower_expr(expr.right, scope)
            l_ent = self.entities[l_id]
            r_ent = self.entities[r_id]

            if expr.op == "\\#":
                if isinstance(l_ent, IRKnotLink) and isinstance(r_ent, IRKnotLink):
                    def _as_summands(k: IRKnotLink) -> List[Dict[str, Any]]:
                        if k.family == "composite_knot" and k.summands:
                            return list(k.summands)
                        return [
                            {
                                "family": k.family,
                                "name": k.name,
                                "mirror": k.mirror,
                                "torus_pq": list(k.torus_pq) if k.torus_pq else None,
                                "braid_strands": k.braid_strands,
                                "braid_word": [(bc.generator, bc.sign) for bc in k.braid_word],
                            }
                        ]

                    summands = _as_summands(l_ent) + _as_summands(r_ent)
                    combined_pd = list(l_ent.pd_crossings)
                    off_id = len(combined_pd)
                    off_arc = max((max(c.arcs) for c in combined_pd), default=0)
                    for c in r_ent.pd_crossings:
                        combined_pd.append(PDCrossing(crossing_id=off_id + c.crossing_id, arcs=tuple(a + off_arc for a in c.arcs), sign=c.sign))
                    w_sum = sum(c.sign for c in combined_pd)
                    return self._register(
                        IRKnotLink(
                            id=self._next_id("knot"),
                            family="composite_knot",
                            name=f"{l_ent.name}#{r_ent.name}",
                            components=1,
                            crossing_number=l_ent.crossing_number + r_ent.crossing_number,
                            chirality=1 if w_sum > 0 else (-1 if w_sum < 0 else 0),
                            summands=summands,
                            pd_crossings=combined_pd,
                            invariants={"composite": True, "writhe": w_sum},
                        )
                    )
                assert isinstance(l_ent, IRSurface) and isinstance(r_ent, IRSurface)
                orientable = l_ent.invariants.orientable and r_ent.invariants.orientable
                b = l_ent.invariants.boundary_count + r_ent.invariants.boundary_count
                chi = l_ent.invariants.euler_char + r_ent.invariants.euler_char - 2
                gk = (2 - chi - b) // 2 if orientable else (2 - chi - b)
                pdg = _build_sigma_pants(gk, b) if orientable else PantsDecompositionGraph(base_topology="nonorientable")
                return self._register(
                    IRSurface(
                        id=self._next_id("surf"),
                        invariants=SurfaceInvariants(2, orientable, gk, b, chi),
                        repr_format="PantsDecompositionGraph",
                        repr_data=pdg,
                    )
                )

            if expr.op == "\\sqcup":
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
                if isinstance(l_ent, IRSurface) and isinstance(r_ent, IRSurface):
                    ori = l_ent.invariants.orientable and r_ent.invariants.orientable
                    return self._register(
                        IRSurface(
                            id=self._next_id("surf"),
                            invariants=SurfaceInvariants(
                                2,
                                ori,
                                l_ent.invariants.genus_or_crosscaps + r_ent.invariants.genus_or_crosscaps,
                                l_ent.invariants.boundary_count + r_ent.invariants.boundary_count,
                                l_ent.invariants.euler_char + r_ent.invariants.euler_char,
                            ),
                            repr_format=l_ent.repr_format,
                            repr_data=l_ent.repr_data,
                            components=l_ent.components + r_ent.components,
                        )
                    )

            if expr.op == "\\times":
                if isinstance(l_ent, IRCurveManifold) and isinstance(r_ent, IRCurveManifold) and l_ent.closed and r_ent.closed:
                    return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 1, 0, 0), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="torus")))
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, True, 0, 2, 0), repr_format="PantsDecompositionGraph", repr_data=PantsDecompositionGraph(base_topology="annulus")))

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

    def _lower_op_call(
        self,
        op: OpMacroExpr,
        args: Tuple[Expr, ...],
        scope: Dict[SymbolKey, str],
        trec: Optional[TypeRecord],
    ) -> str:
        name = op.name
        opts = op.options

        if name == "\\Thickening":
            g_id = self._lower_expr(args[0], scope)
            g_ent: IRCombinatorialGraph = self.entities[g_id]
            gspec = g_ent.graph
            genus = gspec.betti_1
            return self._register(
                IRSurface(
                    id=self._next_id("surf"),
                    invariants=SurfaceInvariants(2, True, genus, 0, 2 - 2 * genus),
                    repr_format="HandleGraph",
                    repr_data=gspec,
                )
            )

        if name == "\\EdgeLoop":
            host_id = self._lower_expr(args[0], scope)
            host_ent: IRSurface = self.entities[host_id]
            gspec: HandleGraphSpec = host_ent.repr_data
            if len(args) == 2:
                e_indices = [self._eval_int(args[1]) - 1]
            elif opts.get("cut"):
                e_indices = list(gspec.cut_edges) if gspec.cut_edges else list(range(len(gspec.edges)))
            else:
                e_indices = list(range(len(gspec.edges)))
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=host_id,
                    simple=True,
                    closed=True,
                    sidedness="TwoSided",
                    curve_kind="edge_loop",
                    edge_indices=e_indices,
                )
            )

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
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=host_id,
                    simple=True,
                    closed=True,
                    sidedness="TwoSided",
                    dehn_thurston=dt,
                    curve_kind=ckind,
                    placement=str(opts["at"]) if "at" in opts else None,
                )
            )

        if name == "\\Equator":
            host_id = self._lower_expr(args[0], scope)
            return self._register(
                IRCurveOnSurface(
                    id=self._next_id("curve"),
                    host_surface=host_id,
                    simple=True,
                    closed=True,
                    sidedness="TwoSided",
                    curve_kind="equator",
                    placement=str(opts.get("plane", "horizontal")),
                )
            )

        if name in {"\\Core", "\\Bridge"}:
            host_id = self._lower_expr(args[0], scope)
            host = self.entities[host_id]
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
                        curve_kind=ent.curve_kind,
                        edge_indices=list(ent.edge_indices),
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
            layout = str(opts.get("layout", "standard"))
            if isinstance(src, IRSurface) and src.invariants.genus_or_crosscaps == 1 and src.invariants.boundary_count == 0:
                tpl = "torus_standard"
            elif isinstance(src, IRSurface) and src.invariants.genus_or_crosscaps == 0 and src.invariants.boundary_count == 0:
                tpl = "sphere_standard"
            else:
                tpl = f"handlebody_{layout}"
            return self._register(
                IRRealization(
                    id=self._next_id("real"),
                    source_manifold=src_id,
                    ambient="R3",
                    map_kind="Embedding",
                    template_id=tpl,
                    template_params={"layout": layout},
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
            if tpl_id in {"klein_figure8", "klein_lawson", "klein_bottle_classic"}:
                self_ints.append(SelfIntersectionLocus("double_circle_0", "DoubleCurve", ("sheet_a", "sheet_b")))
            elif tpl_id in {"rp2_boys", "rp2_roman"}:
                self_ints.append(SelfIntersectionLocus("triple_loop_0", "DoubleCurve", ("sheet_a", "sheet_b")))
                self_ints.append(SelfIntersectionLocus("triple_pt_0", "TriplePoint", ("center", "center")))
            elif tpl_id == "rp2_crosscap":
                self_ints.append(SelfIntersectionLocus("double_seg_0", "DoubleCurve", ("sheet_a", "sheet_b")))
                self_ints.append(SelfIntersectionLocus("pinch_pt_0", "PinchPoint", ("u=0", "u=pi")))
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
                    spatial_encoding={"format": "MeshSelfIntersection", "self_intersection_of": real_id},
                )
            )

        if name in {"\\TorusKnot", "\\TorusLink"}:
            p = self._eval_int(args[0])
            q = self._eval_int(args[1])
            d = math.gcd(abs(p), abs(q))
            ap, aq = abs(p), abs(q)
            c_min = min(ap * (aq - 1), aq * (ap - 1)) if (ap >= 2 and aq >= 2) else 0
            pd = _pd_for_torus(p, q)
            lk_mat: List[List[int]] = []
            if d > 1:
                lk_val = (p // d) * (q // d)
                lk_mat = [[0 if i == j else lk_val for j in range(d)] for i in range(d)]
            inv: Dict[str, Any] = {"torus_pq": [p, q]}
            if d == 1:
                inv["seifert_genus"] = ((ap - 1) * (aq - 1)) // 2
            return self._register(
                IRKnotLink(
                    id=self._next_id("knot" if d == 1 else "link"),
                    family="torus_knot" if d == 1 else "torus_link",
                    name=f"T({p},{q})",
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

        if name == "\\BraidClosure":
            b_id = self._lower_expr(args[0], scope)
            b_ent: IRBraid = self.entities[b_id]
            pd = _pd_for_braid(b_ent.strands, b_ent.word)
            return self._register(
                IRKnotLink(
                    id=self._next_id("knot" if b_ent.closure_components == 1 else "link"),
                    family="braid_closure",
                    name=f"closure(B_{b_ent.strands})",
                    components=b_ent.closure_components,
                    crossing_number=len(b_ent.word),
                    chirality=1 if b_ent.writhe > 0 else (-1 if b_ent.writhe < 0 else 0),
                    mirror=b_ent.mirror,
                    braid_strands=b_ent.strands,
                    braid_word=list(b_ent.word),
                    pd_crossings=pd,
                    invariants={"braid_strands": b_ent.strands, "braid_length": len(b_ent.word), "writhe": b_ent.writhe, "permutation": list(b_ent.permutation)},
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

        if name == "\\PlanarDiagram":
            g_id = self._lower_expr(args[0], scope)
            g_ent = self.entities[g_id]
            if isinstance(g_ent, IRKnotLink):
                pd = list(g_ent.pd_crossings)
                spec: Dict[str, Any] = {
                    "family": g_ent.family,
                    "name": g_ent.name,
                    "mirror": g_ent.mirror,
                    "components": g_ent.components,
                    "torus_pq": list(g_ent.torus_pq) if g_ent.torus_pq else None,
                    "summands": list(g_ent.summands),
                    "braid_strands": g_ent.braid_strands,
                    "braid_word": [(bc.generator, bc.sign) for bc in g_ent.braid_word],
                }
                return self._register(IRPlanarDiagram(id=self._next_id("pdiag"), source_graph=g_id, crossing_number=len(pd), vertices=[], crossings=pd, faces=[], diagram_spec=spec))
            if isinstance(g_ent, IRBraid):
                pd = _pd_for_braid(g_ent.strands, g_ent.word)
                spec = {"family": "open_braid", "braid_strands": g_ent.strands, "braid_word": [(bc.generator, bc.sign) for bc in g_ent.word]}
                return self._register(IRPlanarDiagram(id=self._next_id("pdiag"), source_graph=g_id, crossing_number=len(pd), vertices=[], crossings=pd, faces=[], diagram_spec=spec))
            raise RuntimeError(f"Unsupported PlanarDiagram source: {g_ent.kind}")

        if name == "\\LatticeTriangulate":
            host_id = self._lower_expr(args[0], scope)
            m = int(opts.get("m", 3))
            n = int(opts.get("n", 3))
            shear = int(opts.get("shear", 0))
            diag = str(opts.get("diag", "pos"))
            lattice = _build_torus_lattice(m, n, shear, diag)
            return self._register(IRTriangulation(id=self._next_id("tri"), host_surface=host_id, mesh=lattice.mesh, lattice=lattice, chart_binding="lattice_uv", relax_mode="none"))

        if name == "\\Skeleton":
            src_id = self._lower_expr(args[0], scope)
            k_dim = self._eval_int(args[1])
            return self._register(IRSkeletonView(id=self._next_id("skelview"), source_complex=src_id, max_dim=k_dim))

        if name in {"\\Vertices", "\\Edges", "\\Faces"}:
            src_id = self._lower_expr(args[0], scope)
            dim_map = {"\\Vertices": 0, "\\Edges": 1, "\\Faces": 2}
            return self._register(IRSubSkeleton(id=self._next_id("skel"), source_entity=src_id, skeleton_dim=dim_map[name]))

        if name in {"\\Puncture", "\\CapDisk", "\\Cut"}:
            host_id = self._lower_expr(args[0], scope)
            host = self.entities[host_id]
            if isinstance(host, IRSurface):
                inv = host.invariants
                if name == "\\Puncture":
                    n_p = self._eval_int(args[1]) if len(args) >= 2 else 1
                    new_b, new_g, new_ori = inv.boundary_count + n_p, inv.genus_or_crosscaps, inv.orientable
                elif name == "\\CapDisk":
                    new_b, new_g, new_ori = max(0, inv.boundary_count - 1), inv.genus_or_crosscaps, inv.orientable
                else:
                    c_id = self._lower_expr(args[1], scope)
                    c_ent = self.entities.get(c_id)
                    if isinstance(c_ent, IRCurveOnSurface) and c_ent.sidedness == "OneSided":
                        new_ori = True if inv.genus_or_crosscaps == 1 else False
                        new_g = max(0, inv.genus_or_crosscaps - 1)
                        new_b = inv.boundary_count + 1
                    else:
                        new_ori = inv.orientable
                        new_g = max(0, inv.genus_or_crosscaps - 1)
                        new_b = inv.boundary_count + 2
                new_chi = (2 - 2 * new_g - new_b) if new_ori else (2 - new_g - new_b)
                pdg = _build_sigma_pants(new_g, new_b) if new_ori else PantsDecompositionGraph(base_topology="nonorientable")
                return self._register(IRSurface(id=self._next_id("surf"), invariants=SurfaceInvariants(2, new_ori, new_g, new_b, new_chi), repr_format="PantsDecompositionGraph", repr_data=pdg))

        raise RuntimeError(f"Lowering not implemented for operator {name}")


def lower_to_ir(program: Program, check_result: CheckResult) -> IRProgram:
    return IRLowering(check_result).lower(program)


def compile_source(source: str) -> Tuple[Program, CheckResult, IRProgram]:
    """Full Stage-1 pipeline: parse -> static topological type check -> zero-3D TIR v2.0 lowering."""
    ast = parse_topodraw(source)
    checker = TypeChecker()
    check_res = checker.check_program(ast)
    ir = lower_to_ir(ast, check_res)
    return ast, check_res, ir
