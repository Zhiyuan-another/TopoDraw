"""Combinatorial 0/1/2/3-skeleton cell-complex analyzer and orientability validator.

Validates CW-like cellular building-block assemblies (\\begin{assemble} ... \\end{assemble})
purely combinatorially (Zero-3D) before geometric realization:
  - 0-skeleton: \\Vertex (or \\Point)
  - 1-skeleton: \\Edge(u,v), \\Arc(u,v), \\Loop(v), \\mathbb{S}^1
  - 2-skeleton:
      Planar tiles : \\Tri, \\Quad, \\Face, \\Disk / \\FlatDisk, \\Annulus, \\Plate
      Curved tiles : \\Dome, \\Cone, \\Strip, \\Saddle, \\Tube / \\Cylinder, \\Arch, \\Pants,
                     \\WedgeCap / \\WedgeDome, \\Homotopy / \\PinchTube, \\Hub / \\Patch
  - 3-skeleton: \\Ball (requires \\partial B \\cong S^2, \\chi=2), \\Solid (any closed orientable 2-shell)

Strict static diagnostics:
  - E230 NonOrientableAssembly    : self-glued cross-cap/Klein/Mobius or w_1 != 0 orientation cycle
  - E231 InvalidCellBoundary      : unclosed walk, backtracking, wrong arity, open 3-cell shell, scope error
  - E232 UnhandleableCellTopology : non-manifold 3-cell sharing (>2 solids on a face), non-sphere \\Ball,
                                    pinched figure-8 disk boundary, or impossible singular branching
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .errors import SourceSpan, TopoDrawError


# Tile specifications: tile_kind -> (topology, is_curved, num_boundaries_or_None, min_edges, max_edges)
# topology in {"disk", "wedge_disk", "cone", "annulus", "homotopy", "pants", "surface_nb"}
TILE_SPECS: Dict[str, Tuple[str, bool, Optional[int], int, Optional[int]]] = {
    "tri": ("disk", False, 1, 3, 3),
    "quad": ("disk", False, 1, 4, 4),
    "face": ("disk", False, 1, 1, None),
    "flat_disk": ("disk", False, 1, 1, None),
    "annulus": ("annulus", False, 2, 1, None),
    "dome": ("disk", True, 1, 1, None),
    "cone": ("cone", True, 1, 1, None),
    "strip": ("disk", True, 1, 4, 4),
    "saddle": ("disk", True, 1, 4, None),
    "tube": ("annulus", True, 2, 1, None),
    "arch": ("annulus", True, 2, 1, None),
    "pants": ("pants", True, 3, 1, None),
    "wedge_cap": ("wedge_disk", True, 1, 2, None),
    "homotopy": ("homotopy", True, 2, 1, None),
    "hub": ("surface_nb", True, None, 1, None),
    "plate": ("surface_nb", False, None, 1, None),
}


@dataclass(frozen=True)
class CellVertexSpec:
    cell_id: str
    symbol: str
    implicit: bool = False
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class CellEdgeSpec:
    cell_id: str
    symbol: str
    kind: str  # "edge" | "arc" | "loop" | "circle"
    src: Optional[str]  # cell_id of 0-cell (None for free S^1 circle)
    dst: Optional[str]  # cell_id of 0-cell (None for free S^1 circle)
    span: Optional[SourceSpan] = None

    @property
    def is_closed(self) -> bool:
        return self.kind in {"loop", "circle"}


@dataclass(frozen=True)
class CellFaceSpec:
    cell_id: str
    symbol: str
    tile_kind: str  # key in TILE_SPECS
    is_curved: bool
    topology: str  # "disk" | "wedge_disk" | "cone" | "annulus" | "homotopy" | "pants" | "surface_nb"
    boundaries: Tuple[Tuple[Tuple[str, int], ...], ...]  # tuple of cycles; each cycle is tuple of (edge_id, sign)
    apex: Optional[str] = None  # 0-cell id for "cone"
    genus: int = 0  # genus >= 0 for "hub" (\Sigma_{g,n})
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class CellSolidSpec:
    cell_id: str
    symbol: str
    solid_kind: str  # "ball" | "solid"
    boundary_faces: Tuple[str, ...]  # 2-cell ids
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class CellComplexAnalysis:
    vertices: Tuple[CellVertexSpec, ...]
    edges: Tuple[CellEdgeSpec, ...]
    faces: Tuple[CellFaceSpec, ...]
    solids: Tuple[CellSolidSpec, ...]
    face_orientations: Dict[str, int]  # face_id -> +1 or -1 coherent orientation
    solid_boundary_chi: Dict[str, int]
    solid_boundary_genus: Dict[str, int]
    dim: int
    orientable: bool
    closed: bool
    f_vector: Tuple[int, int, int, int]
    euler_char: int
    components: int
    boundary_components: int
    self_glued_faces: Tuple[str, ...] = ()
    interior_faces: Tuple[str, ...] = ()  # 2-faces shared by 2 3-cells or septum walls


def _edge_endpoints(edge: CellEdgeSpec, sign: int) -> Tuple[Optional[str], Optional[str]]:
    if sign >= 0:
        return edge.src, edge.dst
    return edge.dst, edge.src


def _tile_interior_chi(face: CellFaceSpec) -> int:
    # Interior contribution beyond boundary 1-cells and vertices (and cone apex):
    #   disk / wedge_disk (open D^2)            : +1
    #   cone / annulus / homotopy (S^1 x (0,1)) :  0
    #   pants (Sigma_{0,3} open)                : -1
    #   surface_nb (Sigma_{g,n} open)           : 2 - 2g - n
    topo = face.topology
    if topo in {"disk", "wedge_disk"}:
        return 1
    if topo in {"cone", "annulus", "homotopy"}:
        return 0
    if topo == "pants":
        return -1
    if topo == "surface_nb":
        return 2 - 2 * face.genus - len(face.boundaries)
    return 0


def _is_loop_bouquet_cycle(cyc: Sequence[Tuple[str, int]], edges_by_id: Dict[str, CellEdgeSpec]) -> Optional[str]:
    """If `cyc` is a wedge of >= 2 \\Loop(v)s sharing the same base vertex `v`, return `v`; else None."""
    if len(cyc) < 2:
        return None
    base_v: Optional[str] = None
    for eid, _ in cyc:
        ed = edges_by_id[eid]
        if ed.kind != "loop" or ed.src is None:
            return None
        if base_v is None:
            base_v = ed.src
        elif ed.src != base_v:
            return None
    return base_v


def _validate_boundary_cycle(
    cycle: Sequence[Tuple[str, int]],
    edges_by_id: Dict[str, CellEdgeSpec],
    tile_kind: str,
    face_sym: str,
    span: Optional[SourceSpan],
) -> None:
    if not cycle:
        raise TopoDrawError(
            code="E231",
            name="InvalidCellBoundary",
            message=f"2-cell '{face_sym}' ({tile_kind}) has an empty boundary cycle.",
            span=span,
        )

    k = len(cycle)
    if k == 1:
        eid, _ = cycle[0]
        edge = edges_by_id[eid]
        if not edge.is_closed:
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=f"Single-edge boundary of '{face_sym}' must be a closed \\Loop or \\mathbb{{S}}^1; '{edge.symbol}' is an open 1-cell.",
                hint="Provide a closed cycle of oriented edges, or use \\Loop(v) / \\mathbb{S}^1.",
                span=span,
            )
        return

    # Multi-edge cycle: cannot mix free vertex-less circles with edges
    for eid, _ in cycle:
        edge = edges_by_id[eid]
        if edge.kind == "circle":
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=f"Free seam circle '{edge.symbol}' (\\mathbb{{S}}^1) cannot be concatenated with other edges in '{face_sym}'.",
                hint="Use \\Loop(v) anchored at a vertex if you want to compose cycles at a vertex, or pass \\mathbb{S}^1 as a standalone boundary cycle.",
                span=span,
            )

    # Check directed walk closure: dst(e_i) == src(e_{i+1}) and forbid immediate backtracking (e, e^{-1})
    for i in range(k):
        eid_a, s_a = cycle[i]
        eid_b, s_b = cycle[(i + 1) % k]
        ea, eb = edges_by_id[eid_a], edges_by_id[eid_b]
        _, dst_a = _edge_endpoints(ea, s_a)
        src_b, _ = _edge_endpoints(eb, s_b)
        if dst_a != src_b:
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=(
                    f"Boundary cycle of 2-cell '{face_sym}' is discontinuous between "
                    f"'{ea.symbol}'{'^{-1}' if s_a < 0 else ''} and '{eb.symbol}'{'^{-1}' if s_b < 0 else ''}."
                ),
                hint="Ensure consecutive oriented edges meet head-to-tail (use e^{-1} to reverse an edge).",
                span=span,
            )
        if eid_a == eid_b and s_a == -s_b:
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=f"Degenerate backtracking spur ({ea.symbol}, {ea.symbol}^{{-1}}) in boundary of '{face_sym}'.",
                hint="Remove cancelling adjacent inverse edges from the boundary cycle.",
                span=span,
            )


def _solve_2color_orientability(
    face_ids: Sequence[str],
    pair_constraints: Sequence[Tuple[str, str, int, str]],
    faces_by_id: Dict[str, CellFaceSpec],
    edges_by_id: Dict[str, CellEdgeSpec],
    context_label: str,
) -> Dict[str, int]:
    """Exact BFS 2-coloring for Stiefel-Whitney orientability w_1 = 0.

    Each constraint (f1, f2, rel, edge_id) enforces o(f1) * o(f2) == rel (rel in {+1, -1}).
    Raises E230 NonOrientableAssembly if any odd orientation-reversing cycle exists.
    """
    adj: Dict[str, List[Tuple[str, int, str]]] = {fid: [] for fid in face_ids}
    for f1, f2, rel, eid in pair_constraints:
        if f1 == f2:
            if rel < 0:
                f_spec = faces_by_id[f1]
                e_spec = edges_by_id[eid]
                raise TopoDrawError(
                    code="E230",
                    name="NonOrientableAssembly",
                    message=(
                        f"Non-orientable self-gluing in {context_label}: 2-cell '{f_spec.symbol}' "
                        f"glues edge '{e_spec.symbol}' to itself with orientation reversal."
                    ),
                    hint="Reverse one occurrence (e^{-1}) to make an orientable gluing; non-orientable complexes (Mobius, RP^2, Klein bottle) are rejected in \\begin{assemble}.",
                    span=f_spec.span,
                )
            continue
        adj[f1].append((f2, rel, eid))
        adj[f2].append((f1, rel, eid))

    orient: Dict[str, int] = {}
    for start in face_ids:
        if start in orient:
            continue
        orient[start] = 1
        q = deque([start])
        while q:
            u = q.popleft()
            ou = orient[u]
            for v, rel, eid in adj[u]:
                expected = ou * rel
                if v not in orient:
                    orient[v] = expected
                    q.append(v)
                elif orient[v] != expected:
                    fu = faces_by_id[u]
                    fv = faces_by_id[v]
                    es = edges_by_id[eid]
                    raise TopoDrawError(
                        code="E230",
                        name="NonOrientableAssembly",
                        message=(
                            f"Non-orientable gluing cycle detected in {context_label} (w_1 != 0): "
                            f"2-cells '{fu.symbol}' and '{fv.symbol}' induce incompatible orientations across '{es.symbol}'."
                        ),
                        hint="Every glued cycle of 2-cells must be globally orientable (no Mobius twist, cross-cap, or Klein bottle gluing).",
                        span=fv.span or fu.span,
                    )
    return orient


def _compute_subcomplex_chi(
    subset_faces: Sequence[CellFaceSpec],
    edges_by_id: Dict[str, CellEdgeSpec],
) -> Tuple[int, int, int]:
    """Compute (V_sub, E_sub, chi_sub) for a collection of 2-cells."""
    used_edges: Set[str] = set()
    used_verts: Set[str] = set()
    tile_chi_sum = 0
    for f in subset_faces:
        tile_chi_sum += _tile_interior_chi(f)
        if f.apex is not None:
            used_verts.add(f.apex)
        for cyc in f.boundaries:
            for eid, _ in cyc:
                used_edges.add(eid)
                ed = edges_by_id[eid]
                if ed.src is not None:
                    used_verts.add(ed.src)
                if ed.dst is not None:
                    used_verts.add(ed.dst)
    # Only non-circle 1-cells contribute -1 to Euler characteristic (free S^1 contributes 0)
    e_open_count = sum(1 for eid in used_edges if edges_by_id[eid].kind != "circle")
    chi = len(used_verts) - e_open_count + tile_chi_sum
    return len(used_verts), len(used_edges), chi


def _count_connected_components(
    vertices: Sequence[CellVertexSpec],
    edges: Sequence[CellEdgeSpec],
    faces: Sequence[CellFaceSpec],
) -> int:
    """Count topological connected components of the cell complex."""
    nodes: List[str] = (
        [v.cell_id for v in vertices]
        + [e.cell_id for e in edges]
        + [f.cell_id for f in faces]
    )
    if not nodes:
        return 0
    parent: Dict[str, str] = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for e in edges:
        if e.src is not None:
            union(e.cell_id, e.src)
        if e.dst is not None:
            union(e.cell_id, e.dst)
    for f in faces:
        if f.apex is not None:
            union(f.cell_id, f.apex)
        for cyc in f.boundaries:
            for eid, _ in cyc:
                union(f.cell_id, eid)

    return len({find(n) for n in nodes})


def _count_boundary_components(
    open_edge_ids: Set[str],
    edges_by_id: Dict[str, CellEdgeSpec],
) -> int:
    """Count connected components of the open 1D boundary of the 2-skeleton."""
    if not open_edge_ids:
        return 0
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for eid in open_edge_ids:
        ed = edges_by_id[eid]
        parent.setdefault(eid, eid)
        if ed.src is not None:
            union(eid, ed.src)
        if ed.dst is not None:
            union(eid, ed.dst)
    return len({find(eid) for eid in open_edge_ids})


def analyze_cell_complex(
    vertices: Sequence[CellVertexSpec],
    edges: Sequence[CellEdgeSpec],
    faces: Sequence[CellFaceSpec],
    solids: Sequence[CellSolidSpec],
    block_span: Optional[SourceSpan] = None,
) -> CellComplexAnalysis:
    """Comprehensively validate and analyze a 0/1/2/3-skeleton cellular building-block complex."""
    if not (vertices or edges or faces or solids):
        raise TopoDrawError(
            code="E231",
            name="InvalidCellBoundary",
            message="Empty \\begin{assemble} block: declare at least one 0-, 1-, 2-, or 3-cell.",
            span=block_span,
        )

    verts_by_id: Dict[str, CellVertexSpec] = {v.cell_id: v for v in vertices}
    edges_by_id: Dict[str, CellEdgeSpec] = {e.cell_id: e for e in edges}
    faces_by_id: Dict[str, CellFaceSpec] = {f.cell_id: f for f in faces}

    # 1. Validate 1-cells
    for e in edges:
        if e.kind in {"edge", "arc"}:
            if e.src not in verts_by_id or e.dst not in verts_by_id:
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"1-cell '{e.symbol}' endpoints must be declared 0-cells (\\Vertex).",
                    span=e.span,
                )
            if e.src == e.dst:
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"Open 1-cell '{e.symbol}' cannot connect vertex '{verts_by_id[e.src].symbol}' to itself.",
                    hint="Use \\Loop(v) for a closed 1-cell loop anchored at a single vertex.",
                    span=e.span,
                )
        elif e.kind == "loop":
            if e.src not in verts_by_id or e.src != e.dst:
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"Loop '{e.symbol}' must be anchored at a single declared \\Vertex.",
                    span=e.span,
                )

    # 2. Validate 2-cells individually (boundary closure, arity, self-gluing, pinched disk checks)
    edge_inc: Dict[str, List[Tuple[str, int]]] = {e.cell_id: [] for e in edges}
    self_glued_faces: List[str] = []

    for f in faces:
        if f.tile_kind not in TILE_SPECS:
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=f"Unknown 2-cell tile kind '{f.tile_kind}' on '{f.symbol}'.",
                span=f.span,
            )
        topo, _, expected_b, min_e, max_e = TILE_SPECS[f.tile_kind]
        if expected_b is not None and len(f.boundaries) != expected_b:
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=f"2-cell '{f.symbol}' ({f.tile_kind}) expects {expected_b} boundary cycle(s), got {len(f.boundaries)}.",
                span=f.span,
            )
        if f.tile_kind == "hub":
            if len(f.boundaries) < 1:
                raise TopoDrawError("E231", "InvalidCellBoundary", f"\\Hub '{f.symbol}' requires at least 1 boundary cycle.", span=f.span)
            if f.genus < 0:
                raise TopoDrawError("E231", "InvalidCellBoundary", f"\\Hub '{f.symbol}' genus must be >= 0 (got {f.genus}).", span=f.span)
        elif f.tile_kind == "plate":
            if len(f.boundaries) < 2:
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"\\Plate '{f.symbol}' requires an outer rim plus at least 1 inner hole (>= 2 boundary cycles).",
                    hint="For a disk with no holes, use \\FlatDisk(c).",
                    span=f.span,
                )

        local_edge_signs: Dict[str, List[int]] = {}
        rim_verts: Set[str] = set()
        wedge_bases: List[Optional[str]] = []

        for cyc in f.boundaries:
            if len(cyc) < min_e or (max_e is not None and len(cyc) > max_e):
                req = f"{min_e}" if min_e == max_e else (f"{min_e}..{max_e}" if max_e else f">= {min_e}")
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"2-cell '{f.symbol}' ({f.tile_kind}) requires {req} boundary edge(s), got {len(cyc)}.",
                    span=f.span,
                )
            if f.tile_kind == "wedge_cap":
                wb = _is_loop_bouquet_cycle(cyc, edges_by_id)
                if wb is None:
                    raise TopoDrawError(
                        code="E231",
                        name="InvalidCellBoundary",
                        message=f"\\WedgeCap '{f.symbol}' boundary must be a wedge of >= 2 \\Loop(v) cycles sharing the same base vertex.",
                        hint="Declare v := \\Vertex; a, b := \\Loop(v) and write \\WedgeCap(a \\vee b).",
                        span=f.span,
                    )
                wedge_bases.append(wb)
            elif f.tile_kind == "homotopy":
                wb = _is_loop_bouquet_cycle(cyc, edges_by_id)
                wedge_bases.append(wb)
                if len(cyc) >= 2 and wb is None:
                    # Allow simple closed polygon cycle too, checked below
                    pass
            if f.tile_kind in {"tri", "quad", "strip", "saddle"}:
                for eid, _ in cyc:
                    if edges_by_id[eid].kind == "circle":
                        raise TopoDrawError(
                            code="E231",
                            name="InvalidCellBoundary",
                            message=f"Polygonal tile '{f.symbol}' ({f.tile_kind}) cannot use vertex-free \\mathbb{{S}}^1.",
                            hint="Use \\Dome, \\FlatDisk, \\Cone, \\Tube, \\Arch, \\Annulus, \\Pants, \\Hub, or \\Plate with \\mathbb{S}^1.",
                            span=f.span,
                        )
            _validate_boundary_cycle(cyc, edges_by_id, f.tile_kind, f.symbol, f.span)
            for eid, sgn in cyc:
                local_edge_signs.setdefault(eid, []).append(sgn)
                edge_inc[eid].append((f.cell_id, sgn))
                ed = edges_by_id[eid]
                if ed.src is not None:
                    rim_verts.add(ed.src)
                if ed.dst is not None:
                    rim_verts.add(ed.dst)

        if f.tile_kind == "homotopy" and len(wedge_bases) == 2 and wedge_bases[0] is not None and wedge_bases[0] == wedge_bases[1]:
            raise TopoDrawError(
                code="E232",
                name="UnhandleableCellTopology",
                message=f"\\Homotopy '{f.symbol}' cannot share the exact same pinch vertex on both ends.",
                hint="Use two distinct base vertices v_1, v_2 for a wedge-to-wedge homotopy cobordism.",
                span=f.span,
            )

        if topo == "cone":
            if f.apex is None or f.apex not in verts_by_id:
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"\\Cone '{f.symbol}' requires a declared 0-cell apex vertex.",
                    span=f.span,
                )
            if f.apex in rim_verts:
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=f"\\Cone '{f.symbol}' apex '{verts_by_id[f.apex].symbol}' cannot also lie on its own base rim.",
                    hint="Use a distinct apex vertex outside the rim cycle.",
                    span=f.span,
                )

        # Check self-gluing within this single 2-cell
        has_self_glue = False
        for eid, sgns in local_edge_signs.items():
            if len(sgns) > 2:
                raise TopoDrawError(
                    code="E232",
                    name="UnhandleableCellTopology",
                    message=f"2-cell '{f.symbol}' traverses edge '{edges_by_id[eid].symbol}' {len(sgns)} times (> 2).",
                    span=f.span,
                )
            if len(sgns) == 2:
                has_self_glue = True
                if sgns[0] == sgns[1]:
                    raise TopoDrawError(
                        code="E230",
                        name="NonOrientableAssembly",
                        message=(
                            f"Non-orientable self-gluing in 2-cell '{f.symbol}': edge '{edges_by_id[eid].symbol}' "
                            "is glued to itself with the same orientation (cross-cap / Mobius / Klein bottle / RP^2)."
                        ),
                        hint="Reverse one copy of the edge (e^{-1}) to form an orientable gluing.",
                        span=f.span,
                    )

        if has_self_glue:
            self_glued_faces.append(f.cell_id)
            if topo == "cone":
                raise TopoDrawError(
                    code="E232",
                    name="UnhandleableCellTopology",
                    message=f"Self-glued rim on \\Cone '{f.symbol}' produces a pinched non-manifold singularity.",
                    span=f.span,
                )
        else:
            # No self-glued edges -> each non-bouquet multi-edge boundary cycle must be a simple closed curve!
            for cyc in f.boundaries:
                if f.tile_kind in {"wedge_cap", "homotopy"} and _is_loop_bouquet_cycle(cyc, edges_by_id) is not None:
                    continue
                if len(cyc) >= 2:
                    visited_v: Set[str] = set()
                    for eid, sgn in cyc:
                        src_v, _ = _edge_endpoints(edges_by_id[eid], sgn)
                        if src_v is not None:
                            if src_v in visited_v:
                                raise TopoDrawError(
                                    code="E232",
                                    name="UnhandleableCellTopology",
                                    message=(
                                        f"Pinched non-simple boundary cycle in 2-cell '{f.symbol}': "
                                        f"vertex '{verts_by_id[src_v].symbol}' is visited more than once."
                                    ),
                                    hint="Use \\WedgeCap(a \\vee b) or \\Homotopy(a \\vee b, c) for a wedge-of-circles boundary, or form a closed orientable quotient.",
                                    span=f.span,
                                )
                            visited_v.add(src_v)

    # 3. Validate 3-cells (\Ball / \Solid)
    face_to_solids: Dict[str, List[str]] = {f.cell_id: [] for f in faces}
    solid_boundary_chi: Dict[str, int] = {}
    solid_boundary_genus: Dict[str, int] = {}
    seen_shell_sets: Set[frozenset[str]] = set()
    solid_orient_maps: List[Dict[str, int]] = []

    for sol in solids:
        if len(sol.boundary_faces) < 2:
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=f"3-cell '{sol.symbol}' requires at least 2 boundary 2-cells to enclose a 3D volume.",
                span=sol.span,
            )
        if len(set(sol.boundary_faces)) != len(sol.boundary_faces):
            raise TopoDrawError(
                code="E231",
                name="InvalidCellBoundary",
                message=f"3-cell '{sol.symbol}' lists a duplicate boundary 2-cell.",
                span=sol.span,
            )
        shell_set = frozenset(sol.boundary_faces)
        if shell_set in seen_shell_sets:
            raise TopoDrawError(
                code="E232",
                name="UnhandleableCellTopology",
                message=f"Duplicate 3-cell '{sol.symbol}': another 3-cell already occupies the exact same boundary shell.",
                span=sol.span,
            )
        seen_shell_sets.add(shell_set)

        sub_faces = [faces_by_id[fid] for fid in sol.boundary_faces]
        for fid in sol.boundary_faces:
            face_to_solids[fid].append(sol.cell_id)
            if len(face_to_solids[fid]) > 2:
                raise TopoDrawError(
                    code="E232",
                    name="UnhandleableCellTopology",
                    message=(
                        f"2-cell '{faces_by_id[fid].symbol}' is claimed by {len(face_to_solids[fid])} 3-cells; "
                        "in R^3 a 2-cell can separate at most 2 3-cells."
                    ),
                    span=sol.span,
                )

        # Build edge incidences strictly inside partial(sol)
        sub_edge_inc: Dict[str, List[Tuple[str, int]]] = {}
        for f in sub_faces:
            for cyc in f.boundaries:
                for eid, sgn in cyc:
                    sub_edge_inc.setdefault(eid, []).append((f.cell_id, sgn))

        sub_constraints: List[Tuple[str, str, int, str]] = []
        sub_adj_faces: Dict[str, Set[str]] = {f.cell_id: set() for f in sub_faces}
        for eid, incs in sub_edge_inc.items():
            if len(incs) == 1:
                raise TopoDrawError(
                    code="E231",
                    name="InvalidCellBoundary",
                    message=(
                        f"Unclosed boundary on 3-cell '{sol.symbol}': edge '{edges_by_id[eid].symbol}' "
                        f"belongs to only 1 face ('{faces_by_id[incs[0][0]].symbol}') of \\partial({sol.symbol})."
                    ),
                    hint="Every 1-cell on a 3-cell boundary must be shared by exactly 2 boundary 2-cells.",
                    span=sol.span,
                )
            if len(incs) > 2:
                raise TopoDrawError(
                    code="E232",
                    name="UnhandleableCellTopology",
                    message=(
                        f"Non-manifold boundary on 3-cell '{sol.symbol}': edge '{edges_by_id[eid].symbol}' "
                        f"is shared by {len(incs)} faces inside \\partial({sol.symbol}) (expected 2)."
                    ),
                    span=sol.span,
                )
            (f1, s1), (f2, s2) = incs
            sub_constraints.append((f1, f2, -s1 * s2, eid))
            sub_adj_faces[f1].add(f2)
            sub_adj_faces[f2].add(f1)

        # Connectedness of partial(sol)
        seen_f: Set[str] = set()
        q_f = deque([sub_faces[0].cell_id])
        seen_f.add(sub_faces[0].cell_id)
        while q_f:
            cur = q_f.popleft()
            for nb in sub_adj_faces[cur]:
                if nb not in seen_f:
                    seen_f.add(nb)
                    q_f.append(nb)
        if len(seen_f) != len(sub_faces):
            raise TopoDrawError(
                code="E232",
                name="UnhandleableCellTopology",
                message=f"Boundary of 3-cell '{sol.symbol}' is disconnected; a 3-cell boundary must be a single connected closed orientable surface.",
                span=sol.span,
            )

        # Orientability of partial(sol)
        sol_orient = _solve_2color_orientability(
            [f.cell_id for f in sub_faces],
            sub_constraints,
            faces_by_id,
            edges_by_id,
            context_label=f"3-cell '{sol.symbol}'",
        )
        solid_orient_maps.append(sol_orient)

        _, _, chi_b = _compute_subcomplex_chi(sub_faces, edges_by_id)
        if chi_b > 2 or (chi_b % 2 != 0):
            raise TopoDrawError(
                code="E232",
                name="UnhandleableCellTopology",
                message=f"Boundary of 3-cell '{sol.symbol}' has invalid closed orientable surface Euler characteristic chi={chi_b}.",
                span=sol.span,
            )
        genus_b = (2 - chi_b) // 2
        if sol.solid_kind == "ball" and chi_b != 2:
            raise TopoDrawError(
                code="E232",
                name="UnhandleableCellTopology",
                message=(
                    f"\\Ball '{sol.symbol}' requires a 2-sphere boundary (chi=2, g=0), "
                    f"but its boundary surface has chi={chi_b} (genus g={genus_b})."
                ),
                hint="Use \\Solid(...) for a solid torus or higher-genus solid handlebody.",
                span=sol.span,
            )
        solid_boundary_chi[sol.cell_id] = chi_b
        solid_boundary_genus[sol.cell_id] = genus_b

    # 4. Global orientability & branching check across the entire 2-skeleton
    interior_faces_set: Set[str] = {fid for fid, sids in face_to_solids.items() if len(sids) == 2}

    # Also detect clean flat septum disks when 3 faces meet on a single closed seam cycle (e.g. 2 domes/tubes + 1 flat disk)
    for eid, incs in edge_inc.items():
        if len(incs) == 3:
            f_list = [faces_by_id[fid] for fid, _ in incs]
            flat_disks = [f for f in f_list if f.tile_kind == "flat_disk"]
            curved_others = [f for f in f_list if f.tile_kind != "flat_disk"]
            if len(flat_disks) == 1 and len(curved_others) == 2:
                interior_faces_set.add(flat_disks[0].cell_id)

    # Check manifold-edge orientability across all edges of degree 2
    global_constraints: List[Tuple[str, str, int, str]] = []
    for eid, incs in edge_inc.items():
        if len(incs) == 2:
            (f1, s1), (f2, s2) = incs
            global_constraints.append((f1, f2, -s1 * s2, eid))
        elif len(incs) >= 3:
            # Check whether this branching edge is accounted for by either:
            #   (a) exterior + interior septum faces (leaving exactly 2 exterior faces), OR
            #   (b) a clean book/fan of faces around an edge (<= 4 faces)
            ext_incs = [(fid, sgn) for fid, sgn in incs if fid not in interior_faces_set]
            if len(ext_incs) == 2:
                (f1, s1), (f2, s2) = ext_incs
                global_constraints.append((f1, f2, -s1 * s2, eid))
            elif len(incs) > 4 and not solids:
                raise TopoDrawError(
                    code="E232",
                    name="UnhandleableCellTopology",
                    message=(
                        f"High-order singular branching on edge '{edges_by_id[eid].symbol}': "
                        f"{len(incs)} 2-cells meet along a single edge without a valid 3-cell decomposition."
                    ),
                    span=edges_by_id[eid].span,
                )

    face_orientations = _solve_2color_orientability(
        [f.cell_id for f in faces],
        global_constraints,
        faces_by_id,
        edges_by_id,
        context_label="cell complex",
    )

    # If there is a single 3-cell (or multiple 3-cells), make sure exterior faces inherit coherent orientation
    if solid_orient_maps and not interior_faces_set:
        for som in solid_orient_maps:
            for fid, sgn in som.items():
                face_orientations[fid] = sgn

    # Check every pure closed 2-manifold component has valid even chi <= 2
    if faces and not solids and not interior_faces_set:
        all_deg_2 = all(len(incs) in (0, 2) for incs in edge_inc.values())
        if all_deg_2:
            # Partition faces into connected components
            f_adj: Dict[str, Set[str]] = {f.cell_id: set() for f in faces}
            for eid, incs in edge_inc.items():
                if len(incs) == 2:
                    f1, f2 = incs[0][0], incs[1][0]
                    f_adj[f1].add(f2)
                    f_adj[f2].add(f1)
            seen_fc: Set[str] = set()
            for f in faces:
                if f.cell_id in seen_fc:
                    continue
                comp: List[CellFaceSpec] = []
                q = deque([f.cell_id])
                seen_fc.add(f.cell_id)
                while q:
                    cur = q.popleft()
                    comp.append(faces_by_id[cur])
                    for nb in f_adj[cur]:
                        if nb not in seen_fc:
                            seen_fc.add(nb)
                            q.append(nb)
                # Pinched wedge-boundary complexes (e.g. S^2 / (p~q)) are valid CW complexes with possibly odd chi
                if any(cf.tile_kind in {"wedge_cap", "homotopy"} for cf in comp):
                    continue
                _, _, comp_chi = _compute_subcomplex_chi(comp, edges_by_id)
                if comp_chi > 2 or (comp_chi % 2 != 0):
                    raise TopoDrawError(
                        code="E232",
                        name="UnhandleableCellTopology",
                        message=(
                            f"Closed 2-cell component containing '{f.symbol}' has invalid orientable "
                            f"surface Euler characteristic chi={comp_chi} (must be even and <= 2)."
                        ),
                        span=f.span,
                    )

    # 5. Compute exact global invariants
    if solids:
        dim = 3
    elif faces:
        dim = 2
    elif edges:
        dim = 1
    else:
        dim = 0

    open_edge_ids = {eid for eid, incs in edge_inc.items() if len(incs) == 1}
    # If there are unused 1-cells in a 2-complex, note boundary_components only counts boundary of 2-skeleton
    b_comps = _count_boundary_components(open_edge_ids, edges_by_id)
    closed = (dim >= 2 and b_comps == 0) or (dim == 1 and all(e.is_closed for e in edges)) or (dim == 0)

    e_open_total = sum(1 for e in edges if e.kind != "circle")
    tile_chi_total = sum(_tile_interior_chi(f) for f in faces)
    # 3-cell contribution: genus g solid handlebody contributes (g - 1) (-1 for standard 3-ball)
    solid_chi_total = sum(solid_boundary_genus[s.cell_id] - 1 for s in solids)
    euler_char = len(vertices) - e_open_total + tile_chi_total + solid_chi_total

    comps = _count_connected_components(vertices, edges, faces)
    f_vector = (len(vertices), len(edges), len(faces), len(solids))

    return CellComplexAnalysis(
        vertices=tuple(vertices),
        edges=tuple(edges),
        faces=tuple(faces),
        solids=tuple(solids),
        face_orientations=face_orientations,
        solid_boundary_chi=solid_boundary_chi,
        solid_boundary_genus=solid_boundary_genus,
        dim=dim,
        orientable=True,
        closed=closed,
        f_vector=f_vector,
        euler_char=euler_char,
        components=comps,
        boundary_components=b_comps,
        self_glued_faces=tuple(self_glued_faces),
        interior_faces=tuple(sorted(interior_faces_set)),
    )
