"""Zero-3D Topological Intermediate Representation (TIR v1.1) dataclasses."""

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
    base_topology: str  # "pants_assembly" | "sphere" | "torus" | "disk" | "annulus"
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
class IRSurface:
    id: str
    invariants: SurfaceInvariants
    repr_format: str  # "PantsDecompositionGraph" | "SignHalfEdgeMesh" | "LatticeQuotient"
    repr_data: Any
    components: int = 1
    kind: str = "Surface"


@dataclass
class IRManifold3D:
    id: str
    topology: str  # "ball3" | "solid_torus" | "product3"
    orientable: bool = True
    closed: bool = False
    boundary_count: int = 1
    genus: int = 0
    euler_char: int = 1
    kind: str = "Manifold3D"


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
    curve_kind: str = "canonical"  # "canonical" | "equator" | "meridian" | "longitude" | "waist" | "cuff" | "core" | "slope"
    placement: Optional[str] = None  # e.g. "left" | "right" | "top" | "bottom" | "horizontal" | "vertical"
    multiplicity: int = 1
    kind: str = "CurveOnSurface"


@dataclass
class IRSubmanifoldDisk:
    id: str
    host_surface: str
    handle_index: int = 1
    placement: Optional[str] = None
    multiplicity: int = 1
    kind: str = "SubmanifoldDisk"


@dataclass
class IRCWComplex:
    id: str
    cw_kind: str  # "wedge" | "cell_attachment" | "quotient"
    euler_char: int
    components: List[Dict[str, Any]] = field(default_factory=list)
    base_entity: Optional[str] = None
    attached_entities: List[str] = field(default_factory=list)
    collapsed_entity: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    kind: str = "CWComplex"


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
    container: Optional[str] = None
    spatial_relation: str = "standard"  # "standard" | "nested" | "boundary_of" | "tangent_ring" | "tangent_chain"
    kind: str = "Realization"


@dataclass
class IRComplement3D:
    id: str
    ambient: str
    obstacle: str
    components: List[Dict[str, Any]]
    container: Optional[str] = None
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
    family: str  # "prime_knot" | "torus_knot" | "torus_link" | "classic_link" | "composite_knot" | "braid_closure" | "split_link"
    name: str
    rolfsen: Optional[str]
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
    minimized: bool
    crossing_number: int
    vertices: List[Dict[str, Any]]
    crossings: List[PDCrossing]
    faces: List[List[int]]
    diagram_spec: Dict[str, Any] = field(default_factory=dict)
    kind: str = "PlanarDiagram"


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
    ir_version: str = "1.1"
    entities: Dict[str, Any] = field(default_factory=dict)
    figures: List[IRFigure] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
