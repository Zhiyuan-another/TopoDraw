"""Zero-3D Topological Intermediate Representation (TIR v2.0) dataclasses."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SurfaceInvariants:
    dim: int
    orientable: bool
    genus_or_crosscaps: int
    boundary_count: int
    euler_char: int


@dataclass
class PantNode:
    pant_id: int
    cuffs: Tuple[int, int, int]
    orientation: int = 1


@dataclass
class SeamEdge:
    seam_id: int
    cuff_a: Tuple[int, int]
    cuff_b: Tuple[int, int]
    orientation_reversing: bool = True
    twist_param: int = 0


@dataclass
class OpenBoundaryRef:
    boundary_index: int
    pant_id: int
    cuff_slot: int


@dataclass
class PantsDecompositionGraph:
    base_topology: str  # "pants_assembly" | "sphere" | "torus" | "disk" | "annulus" | "mobius" | "nonorientable"
    pants: List[PantNode] = field(default_factory=list)
    seams: List[SeamEdge] = field(default_factory=list)
    open_boundaries: List[OpenBoundaryRef] = field(default_factory=list)


@dataclass
class HalfEdge:
    he_id: int
    origin: int
    twin: Optional[int]
    next: int
    prev: int
    face: Optional[int]
    orientation_flip: bool = False


@dataclass
class SignHalfEdgeMesh:
    vertices: List[Dict[str, Any]]
    faces: List[Dict[str, Any]]
    half_edges: List[HalfEdge]


@dataclass
class LatticeQuotient:
    m: int
    n: int
    period_matrix: Tuple[Tuple[int, int], Tuple[int, int]]
    mesh: SignHalfEdgeMesh


@dataclass
class HandleGraphSpec:
    """Pure combinatorial multigraph G = (V, E) whose thickening produces a genus-g surface."""

    num_vertices: int
    edges: List[Tuple[int, int]]  # 0-indexed vertex pairs (u, v); u == v is a self-loop
    cut_edges: List[int] = field(default_factory=list)  # 0-indexed edge indices highlighted/lifted
    components: int = 1
    betti_1: int = 0
    euler_char: int = 1
    covering_sheets: Optional[int] = None
    sheet_of_vertex: Optional[List[int]] = None


@dataclass
class IRCombinatorialGraph:
    id: str
    graph: HandleGraphSpec
    kind: str = "CombinatorialGraph"


@dataclass
class IRSurface:
    id: str
    invariants: SurfaceInvariants
    repr_format: str  # "PantsDecompositionGraph" | "SignHalfEdgeMesh" | "LatticeQuotient" | "HandleGraph"
    repr_data: Any
    components: int = 1
    kind: str = "Surface"


@dataclass
class DehnThurstonCoord:
    seam_or_cuff_id: int
    intersection_m: int
    twist_t: int


@dataclass
class IRCurveOnSurface:
    id: str
    host_surface: str
    simple: bool
    closed: bool
    sidedness: str
    dehn_thurston: List[DehnThurstonCoord] = field(default_factory=list)
    relax_flow: str = "none"
    slope: Optional[Tuple[int, int]] = None
    curve_kind: str = "canonical"  # "canonical" | "meridian" | "longitude" | "waist" | "cuff" | "core" | "bridge" | "equator" | "edge_loop"
    edge_indices: List[int] = field(default_factory=list)  # For curve_kind == "edge_loop" on HandleGraph surfaces
    placement: Optional[str] = None
    kind: str = "CurveOnSurface"


@dataclass
class IRTriangulation:
    id: str
    host_surface: str
    mesh: SignHalfEdgeMesh
    lattice: Optional[LatticeQuotient] = None
    chart_binding: str = "intrinsic_metric"
    relax_mode: str = "none"
    kind: str = "Triangulation"


@dataclass
class IRSubSkeleton:
    id: str
    source_entity: str
    skeleton_dim: int  # 0=Vertices, 1=Edges, 2=Faces
    kind: str = "SubSkeleton"


@dataclass
class SelfIntersectionLocus:
    locus_id: str
    locus_type: str  # "DoubleCurve" | "PinchPoint" | "TriplePoint"
    preimage_refs: Tuple[str, str]


@dataclass
class IRRealization:
    id: str
    source_manifold: str
    ambient: str
    map_kind: str  # "Embedding" | "Immersion"
    template_id: str
    template_params: Dict[str, Any] = field(default_factory=dict)
    self_intersections: List[SelfIntersectionLocus] = field(default_factory=list)
    kind: str = "Realization"


@dataclass
class IRComplement3D:
    id: str
    ambient: str
    obstacle: str
    components: List[Dict[str, Any]]
    kind: str = "Complement3D"


@dataclass
class PDCrossing:
    crossing_id: int
    arcs: Tuple[int, int, int, int]
    sign: int


@dataclass
class IRSpatialGraph:
    id: str
    ambient: str
    vertices: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    spatial_encoding: Dict[str, Any]
    kind: str = "SpatialGraph"


@dataclass
class IRCurveManifold:
    id: str
    components: int
    closed: bool
    boundary_count: int
    euler_char: int
    kind: str = "CurveManifold"


@dataclass
class BraidCrossing:
    generator: int  # 1-indexed Artin generator sigma_i (1 <= i <= strands - 1)
    sign: int       # +1 (sigma_i) or -1 (sigma_i^{-1})


@dataclass
class IRBraid:
    id: str
    strands: int
    word: List[BraidCrossing]
    permutation: List[int]
    closure_components: int
    writhe: int
    mirror: bool = False
    kind: str = "Braid"


@dataclass
class IRKnotLink:
    id: str
    family: str  # "torus_knot" | "torus_link" | "braid_closure" | "composite_knot"
    name: str
    components: int
    crossing_number: int
    chirality: int = 1
    mirror: bool = False
    torus_pq: Optional[Tuple[int, int]] = None
    summands: List[Dict[str, Any]] = field(default_factory=list)
    braid_strands: Optional[int] = None
    braid_word: List[BraidCrossing] = field(default_factory=list)
    linking_matrix: List[List[int]] = field(default_factory=list)
    pd_crossings: List[PDCrossing] = field(default_factory=list)
    invariants: Dict[str, Any] = field(default_factory=dict)
    ambient: str = "R3"
    kind: str = "KnotLink"


@dataclass
class IRPlanarDiagram:
    id: str
    source_graph: str
    crossing_number: int
    vertices: List[Dict[str, Any]]
    crossings: List[PDCrossing]
    faces: List[List[int]]
    diagram_spec: Dict[str, Any] = field(default_factory=dict)
    kind: str = "PlanarDiagram"


# ============================================================================
# Route A: Zero-3D Declarative Spatial-Topological Constraint Assembly
# ============================================================================


@dataclass
class IRAssemblyMember:
    member_id: str
    symbol: str
    prim_kind: str  # "sphere" | "torus" | "surface" | "disk" | "circle" | "arc" | "point"
    params: Dict[str, Any] = field(default_factory=dict)
    role: Optional[str] = None  # Explicit override from \Render[role=...]; None -> automatic semantic default
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None


@dataclass
class IRSpatialConstraint:
    kind: str  # "inside" | "outside" | "disjoint" | "tangent" | "on" | "pin" | "connect" | "core_in" | "thread" | "link" | "meridian_cut"
    args: List[str]  # member_ids
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IRConstraintAssembly:
    """Zero-3D declarative assembly of topological primitives + spatial/topological constraints."""

    id: str
    name: Optional[str] = None
    members: List[IRAssemblyMember] = field(default_factory=list)
    constraints: List[IRSpatialConstraint] = field(default_factory=list)
    kind: str = "ConstraintAssembly"


# ============================================================================
# CW-Like Cellular Building-Block Complex (Zero-3D 0/1/2/3-Skeleton IR)
# ============================================================================


@dataclass
class IRCellVertex:
    cell_id: str
    symbol: str
    implicit: bool = False
    role: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None


@dataclass
class IRCellEdge:
    cell_id: str
    symbol: str
    edge_kind: str  # "edge" | "arc" | "loop" | "circle"
    src: Optional[str] = None
    dst: Optional[str] = None
    role: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None


@dataclass
class IRCellFace:
    cell_id: str
    symbol: str
    tile_kind: str  # "tri" | "quad" | "face" | "flat_disk" | "annulus" | "dome" | "cone" | "strip" | "saddle" | "tube" | "arch" | "pants" | "wedge_cap" | "homotopy" | "hub" | "plate"
    is_curved: bool
    topology: str  # "disk" | "wedge_disk" | "cone" | "annulus" | "homotopy" | "pants" | "surface_nb"
    boundaries: List[List[Tuple[str, int]]]  # list of oriented edge cycles
    apex: Optional[str] = None
    genus: int = 0
    orientation_sign: int = 1
    is_interior: bool = False
    is_self_glued: bool = False
    role: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None


@dataclass
class IRCellSolid:
    cell_id: str
    symbol: str
    solid_kind: str  # "ball" | "solid"
    boundary_faces: List[str]
    boundary_chi: int = 2
    boundary_genus: int = 0
    role: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None


@dataclass
class CellComplexInvariants:
    dim: int
    orientable: bool
    closed: bool
    f_vector: Tuple[int, int, int, int]
    euler_char: int
    components: int
    boundary_components: int


@dataclass
class IRCellComplex:
    """Zero-3D cellular building-block complex (\\begin{assemble} ... \\end{assemble})."""

    id: str
    name: Optional[str] = None
    vertices: List[IRCellVertex] = field(default_factory=list)
    edges: List[IRCellEdge] = field(default_factory=list)
    faces: List[IRCellFace] = field(default_factory=list)
    solids: List[IRCellSolid] = field(default_factory=list)
    invariants: Optional[CellComplexInvariants] = None
    kind: str = "CellComplex"


@dataclass
class IRSkeletonView:
    """View of the k-skeleton (0 <= k <= 3) of an IRCellComplex."""

    id: str
    source_complex: str
    max_dim: int
    kind: str = "SkeletonView"


@dataclass
class IRPanelItem:
    entity: str
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None
    component_labels: Dict[int, str] = field(default_factory=dict)


@dataclass
class IRPanelArrow:
    src_panel: int  # 0-based panel index
    dst_panel: int  # 0-based panel index
    label_latex: Optional[str] = None


@dataclass
class IRPanel:
    title_latex: Optional[str] = None
    caption_latex: Optional[str] = None
    style_preset: Optional[str] = None
    focus_entities: List[str] = field(default_factory=list)
    items: List[IRPanelItem] = field(default_factory=list)


@dataclass
class IRFigure:
    layout: str
    style_preset: str
    style_override_path: Optional[str] = None
    panels: List[IRPanel] = field(default_factory=list)
    arrows: List[IRPanelArrow] = field(default_factory=list)
    show_frames: bool = True


@dataclass
class IRProgram:
    ir_version: str = "2.0"
    entities: Dict[str, Any] = field(default_factory=dict)
    figures: List[IRFigure] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
