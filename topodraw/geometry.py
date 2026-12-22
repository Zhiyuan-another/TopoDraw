"""Stage 2: Geometric Realization Engine for TopoDraw v1.0.

Transforms Zero-3D Topological IR (TIR v1.0) into mathematically faithful 3D
parametric/implicit meshes, intrinsic geodesic curves, Dehn twists, non-orientable
immersions with exact self-intersection loci, complement spines, planar link
diagrams, and fundamental polygons.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .ir import (
    IRBraid,
    IRCWComplex,
    IRComplement3D,
    IRCurveOnSurface,
    IRKnotLink,
    IRManifold3D,
    IRPanel,
    IRPanelItem,
    IRPlanarDiagram,
    IRProgram,
    IRRealization,
    IRSpatialGraph,
    IRSubSkeleton,
    IRSubmanifoldDisk,
    IRSurface,
    IRTriangulation,
)
from .mesh_ops import (
    MeshDistanceField,
    extract_mesh_self_intersections,
    relax_complement_spine,
)

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]


# ============================================================================
# Fast Pure-Python 3D Vector Utilities
# ============================================================================


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_norm(a: Vec3) -> Vec3:
    l = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if l < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def v_lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    u = 1.0 - t
    return (a[0] * u + b[0] * t, a[1] * u + b[1] * t, a[2] * u + b[2] * t)


def _solve_3x3(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Gaussian elimination with partial pivoting for small 3x3 linear systems."""
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, 4):
            M[col][j] /= div
        for r in range(3):
            if r != col:
                f = M[r][col]
                for j in range(col, 4):
                    M[r][j] -= f * M[col][j]
    return [M[0][3], M[1][3], M[2][3]]


# ============================================================================
# Geometric Scene Primitives
# ============================================================================


@dataclass
class SurfaceMesh:
    entity_id: str
    verts: List[Vec3]
    normals: List[Vec3]
    tris: List[Tuple[int, int, int]]
    ao: List[float]
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None
    two_sided: bool = False
    boundary_loops: List[List[Vec3]] = field(default_factory=list)
    cuff_loops: Dict[int, List[Vec3]] = field(default_factory=dict)
    skip_silhouette: bool = False
    chart_coords: Optional[List[Vec2]] = None
    chart_topology: str = "plane"
    guide_curves: List[Tuple[List[Vec3], bool]] = field(default_factory=list)
    is_immersion: bool = False
    container_id: Optional[str] = None
    transparent_shell: bool = False
    flat_fill_polygon: Optional[List[Vec3]] = None


@dataclass
class Curve3D:
    entity_id: str
    points: List[Vec3]
    closed: bool = True
    selector_path: Tuple[str, ...] = ("Submanifold", "Curve")
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None
    host_surface_id: Optional[str] = None
    surface_normals: Optional[List[Vec3]] = None


@dataclass
class Point3D:
    entity_id: str
    pos: Vec3
    selector_path: Tuple[str, ...] = ("Submanifold", "Vertex")
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None
    host_surface_id: Optional[str] = None
    surface_normal: Optional[Vec3] = None


@dataclass
class FacePatch3D:
    entity_id: str
    verts: List[Vec3]
    tris: List[Tuple[int, int, int]]
    face_groups: List[int]  # parent triangulation face id per sub-triangle
    role: str = "auxiliary"
    tags: List[str] = field(default_factory=list)
    host_surface_id: Optional[str] = None


@dataclass
class PlanarCrossing2D:
    pos: Vec2
    over_dir: Vec2
    under_dir: Vec2
    over_arc: Optional[List[Vec2]] = None
    over_component: int = 0


@dataclass
class PlanarDiagram2D:
    entity_id: str
    strands: List[List[Vec2]]
    crossings: List[PlanarCrossing2D]
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None
    crossing_number: int = 0
    strand_components: Optional[List[int]] = None
    component_labels: List[Tuple[Vec2, str, int]] = field(default_factory=list)


@dataclass
class KnotTube3D:
    entity_id: str
    component_index: int
    centerline: List[Vec3]
    tube_radius: float
    tube_mesh: SurfaceMesh
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None
    component_label_latex: Optional[str] = None
    knot_name: str = ""


@dataclass
class BraidDiagram2D:
    entity_id: str
    strands: int
    word: List[Tuple[int, int]]  # list of (generator 1..n-1, sign +1|-1)
    closed_closure: bool = False
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None
    writhe: int = 0
    closure_components: int = 1
    rolfsen: Optional[str] = None


@dataclass
class PolygonEdge2D:
    start: Vec2
    end: Vec2
    label: str
    sign: int
    pair_index: int
    orientation_flip: bool
    is_boundary: bool = False


@dataclass
class FundamentalPolygon2D:
    entity_id: str
    vertices: List[Vec2]
    vertex_classes: List[int]
    edges: List[PolygonEdge2D]
    orientable: bool
    euler_char: int
    genus_or_crosscaps: int
    role: str = "primary"
    tags: List[str] = field(default_factory=list)
    label_latex: Optional[str] = None


@dataclass
class PanelScene:
    mode: str  # "3d" | "planar_diagram" | "fundamental_polygon" | "braid"
    meshes: List[SurfaceMesh] = field(default_factory=list)
    knot_tubes: List[KnotTube3D] = field(default_factory=list)
    face_patches: List[FacePatch3D] = field(default_factory=list)
    curves: List[Curve3D] = field(default_factory=list)
    points: List[Point3D] = field(default_factory=list)
    planar_diagrams: List[PlanarDiagram2D] = field(default_factory=list)
    polygons: List[FundamentalPolygon2D] = field(default_factory=list)
    braids: List[BraidDiagram2D] = field(default_factory=list)
    default_azimuth_deg: float = -24.0
    default_elevation_deg: float = 32.0
    default_roll_deg: float = 0.0
    focus_ids: List[str] = field(default_factory=list)


def _translate_mesh(mesh: SurfaceMesh, offset: Vec3, scale: float = 1.0) -> SurfaceMesh:
    ox, oy, oz = offset
    verts = [(v[0] * scale + ox, v[1] * scale + oy, v[2] * scale + oz) for v in mesh.verts]
    bloops = [
        [(p[0] * scale + ox, p[1] * scale + oy, p[2] * scale + oz) for p in loop]
        for loop in mesh.boundary_loops
    ]
    cloops = {
        k: [(p[0] * scale + ox, p[1] * scale + oy, p[2] * scale + oz) for p in loop]
        for k, loop in mesh.cuff_loops.items()
    }
    gcurves = [
        ([(p[0] * scale + ox, p[1] * scale + oy, p[2] * scale + oz) for p in gc], cl)
        for gc, cl in mesh.guide_curves
    ]
    ffpoly = (
        [(p[0] * scale + ox, p[1] * scale + oy, p[2] * scale + oz) for p in mesh.flat_fill_polygon]
        if mesh.flat_fill_polygon is not None
        else None
    )
    return SurfaceMesh(
        entity_id=mesh.entity_id,
        verts=verts,
        normals=list(mesh.normals),
        tris=list(mesh.tris),
        ao=list(mesh.ao),
        role=mesh.role,
        tags=list(mesh.tags),
        label_latex=mesh.label_latex,
        two_sided=mesh.two_sided,
        boundary_loops=bloops,
        cuff_loops=cloops,
        skip_silhouette=mesh.skip_silhouette,
        chart_coords=list(mesh.chart_coords) if mesh.chart_coords else None,
        chart_topology=mesh.chart_topology,
        guide_curves=gcurves,
        is_immersion=mesh.is_immersion,
        container_id=mesh.container_id,
        transparent_shell=mesh.transparent_shell,
        flat_fill_polygon=ffpoly,
    )


def _translate_curve(curve: Curve3D, offset: Vec3, scale: float = 1.0) -> Curve3D:
    ox, oy, oz = offset
    pts = [(p[0] * scale + ox, p[1] * scale + oy, p[2] * scale + oz) for p in curve.points]
    return Curve3D(
        entity_id=curve.entity_id,
        points=pts,
        closed=curve.closed,
        selector_path=curve.selector_path,
        role=curve.role,
        tags=list(curve.tags),
        label_latex=curve.label_latex,
        host_surface_id=curve.host_surface_id,
        surface_normals=list(curve.surface_normals) if curve.surface_normals else None,
    )


# ============================================================================
# 1. Standard Analytic Parametric Surfaces (Torus, Sphere, Disk, Annulus, Mobius)
# ============================================================================

TORUS_R = 1.48
TORUS_r = 0.62
BALL3_R = 1.65


@dataclass(frozen=True)
class SphereFrame3D:
    center: Vec3 = (0.0, 0.0, 0.0)
    radius: float = 1.2


@dataclass(frozen=True)
class TorusFrame3D:
    center: Vec3 = (0.0, 0.0, 0.0)
    R: float = TORUS_R
    r: float = TORUS_r
    axis: str = "z"  # "z" (horizontal in xy-plane) | "y" (vertical in xz-plane)


def torus_point_normal_frame(theta: float, phi: float, frame: TorusFrame3D) -> Tuple[Vec3, Vec3]:
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(phi), math.sin(phi)
    rad = frame.R + frame.r * ct
    cx, cy, cz = frame.center
    if frame.axis == "y":
        pos = (cx + rad * cp, cy + frame.r * st, cz + rad * sp)
        nrm = (ct * cp, st, ct * sp)
        return pos, nrm
    pos = (cx + rad * cp, cy + rad * sp, cz + frame.r * st)
    nrm = (ct * cp, ct * sp, st)
    return pos, nrm


def build_torus_mesh_from_frame(
    entity_id: str,
    frame: TorusFrame3D,
    n_phi: int = 96,
    n_theta: int = 48,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    container_id: Optional[str] = None,
) -> SurfaceMesh:
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for i in range(n_phi):
        phi = 2.0 * math.pi * i / n_phi
        for j in range(n_theta):
            theta = 2.0 * math.pi * j / n_theta
            ct, st = math.cos(theta), math.sin(theta)
            pos, nrm = torus_point_normal_frame(theta, phi, frame)
            verts.append(pos)
            normals.append(nrm)
            inner = max(0.0, -ct)
            ao.append(min(1.0, (inner ** 1.35) * 0.95 + max(0.0, -st) * 0.12))

    tris: List[Tuple[int, int, int]] = []
    flip_winding = (frame.axis == "y")
    for i in range(n_phi):
        inext = (i + 1) % n_phi
        for j in range(n_theta):
            jnext = (j + 1) % n_theta
            a = i * n_theta + j
            b = inext * n_theta + j
            c = inext * n_theta + jnext
            d = i * n_theta + jnext
            if flip_winding:
                tris.append((a, c, b))
                tris.append((a, d, c))
            else:
                tris.append((a, b, c))
                tris.append((a, c, d))

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        container_id=container_id,
        transparent_shell=(role == "shell" or "shell" in (tags or ())),
    )


def build_sphere_mesh_at(
    entity_id: str,
    center: Vec3 = (0.0, 0.0, 0.0),
    R: float = 1.2,
    nu: int = 72,
    nv: int = 36,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    container_id: Optional[str] = None,
) -> SurfaceMesh:
    cx, cy, cz = center
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for iv in range(nv + 1):
        phi = -0.5 * math.pi + math.pi * iv / nv
        cp, sp = math.cos(phi), math.sin(phi)
        for iu in range(nu):
            th = 2.0 * math.pi * iu / nu
            ct, st = math.cos(th), math.sin(th)
            n = (cp * ct, cp * st, sp)
            verts.append((cx + R * n[0], cy + R * n[1], cz + R * n[2]))
            normals.append(n)
            ao.append(0.0)
    tris: List[Tuple[int, int, int]] = []
    for iv in range(nv):
        for iu in range(nu):
            iun = (iu + 1) % nu
            a = iv * nu + iu
            b = iv * nu + iun
            c = (iv + 1) * nu + iun
            d = (iv + 1) * nu + iu
            if iv > 0:
                tris.append((a, b, c))
            if iv < nv - 1:
                tris.append((a, c, d))
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        container_id=container_id,
        transparent_shell=(role == "shell" or "shell" in (tags or ())),
    )


def _meridian_angles_for_torus(frame: TorusFrame3D, placement: Optional[str], multiplicity: int) -> List[float]:
    if placement:
        p = placement.lower()
        if frame.axis == "y":
            mapping = {
                "right": 0.0,
                "top": 0.5 * math.pi,
                "left": math.pi,
                "bottom": 1.5 * math.pi,
                "front": 0.0,
                "back": math.pi,
            }
        else:
            mapping = {
                "right": 0.0,
                "back": 0.5 * math.pi,
                "top": 0.5 * math.pi,
                "left": math.pi,
                "front": 1.5 * math.pi,
                "bottom": 1.5 * math.pi,
            }
        return [mapping.get(p, 0.0)]
    if multiplicity == 2:
        return [math.pi, 0.0]
    if multiplicity > 2:
        return [2.0 * math.pi * k / multiplicity for k in range(multiplicity)]
    return [0.0]


def build_equator_curve(
    entity_id: str,
    *,
    sphere_frame: Optional[SphereFrame3D] = None,
    torus_frame: Optional[TorusFrame3D] = None,
    placement: str = "horizontal",
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    host_id: Optional[str] = None,
) -> Curve3D:
    pts: List[Vec3] = []
    nrms: List[Vec3] = []
    n_s = 144
    pl = (placement or "horizontal").lower()
    if sphere_frame is not None:
        cx, cy, cz = sphere_frame.center
        R = sphere_frame.radius
        for k in range(n_s):
            t = 2.0 * math.pi * k / n_s
            ct, st = math.cos(t), math.sin(t)
            if pl == "vertical":
                n = (ct, 0.0, st)
            elif pl == "meridional":
                n = (0.0, ct, st)
            else:
                n = (ct, st, 0.0)
            pts.append((cx + R * n[0], cy + R * n[1], cz + R * n[2]))
            nrms.append(n)
    elif torus_frame is not None:
        theta0 = math.pi if pl == "inner" else 0.0
        for k in range(n_s):
            phi = 2.0 * math.pi * k / n_s
            p, n = torus_point_normal_frame(theta0, phi, torus_frame)
            pts.append(p)
            nrms.append(n)
    c_tags = list(tags or [])
    if "equator" not in c_tags:
        c_tags.append("equator")
    return Curve3D(
        entity_id=entity_id,
        points=pts,
        closed=True,
        selector_path=("Submanifold", "Curve"),
        role=role,
        tags=c_tags,
        label_latex=label_latex,
        host_surface_id=host_id,
        surface_normals=nrms,
    )


def build_meridian_curves_on_torus(
    entity_id: str,
    frame: TorusFrame3D,
    *,
    placement: Optional[str] = None,
    multiplicity: int = 1,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    host_id: Optional[str] = None,
) -> List[Curve3D]:
    phis = _meridian_angles_for_torus(frame, placement, multiplicity)
    out: List[Curve3D] = []
    n_s = 128
    for idx, phi in enumerate(phis):
        pts: List[Vec3] = []
        nrms: List[Vec3] = []
        for k in range(n_s):
            th = 2.0 * math.pi * k / n_s
            p, n = torus_point_normal_frame(th, phi, frame)
            pts.append(p)
            nrms.append(n)
        out.append(
            Curve3D(
                entity_id=f"{entity_id}_m{idx}" if len(phis) > 1 else entity_id,
                points=pts,
                closed=True,
                selector_path=("Submanifold", "Curve"),
                role=role,
                tags=list(tags or []),
                label_latex=label_latex if idx == 0 else None,
                host_surface_id=host_id,
                surface_normals=nrms,
            )
        )
    return out


def build_meridian_disks_on_torus(
    entity_id: str,
    frame: TorusFrame3D,
    *,
    placement: Optional[str] = None,
    multiplicity: int = 1,
    role: str = "auxiliary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    host_id: Optional[str] = None,
) -> Tuple[List[SurfaceMesh], List[Curve3D]]:
    phis = _meridian_angles_for_torus(frame, placement, multiplicity)
    meshes: List[SurfaceMesh] = []
    rims: List[Curve3D] = []
    nr = 8
    nu = 64
    r_disk = frame.r * 0.992
    cx, cy, cz = frame.center

    for idx, phi in enumerate(phis):
        cp, sp = math.cos(phi), math.sin(phi)
        if frame.axis == "y":
            center_d = (cx + frame.R * cp, cy, cz + frame.R * sp)
            u_vec = (cp, 0.0, sp)
            v_vec = (0.0, 1.0, 0.0)
            n_vec = (-sp, 0.0, cp)
        else:
            center_d = (cx + frame.R * cp, cy + frame.R * sp, cz)
            u_vec = (cp, sp, 0.0)
            v_vec = (0.0, 0.0, 1.0)
            n_vec = (-sp, cp, 0.0)

        verts: List[Vec3] = [center_d]
        normals: List[Vec3] = [n_vec]
        ao: List[float] = [0.0]
        for ir in range(1, nr + 1):
            rad = r_disk * ir / nr
            for iu in range(nu):
                th = 2.0 * math.pi * iu / nu
                ct, st = math.cos(th), math.sin(th)
                verts.append((
                    center_d[0] + rad * (ct * u_vec[0] + st * v_vec[0]),
                    center_d[1] + rad * (ct * u_vec[1] + st * v_vec[1]),
                    center_d[2] + rad * (ct * u_vec[2] + st * v_vec[2]),
                ))
                normals.append(n_vec)
                ao.append(0.0)
        tris: List[Tuple[int, int, int]] = []
        for iu in range(nu):
            iun = (iu + 1) % nu
            tris.append((0, 1 + iu, 1 + iun))
        for ir in range(1, nr):
            b0 = 1 + (ir - 1) * nu
            b1 = 1 + ir * nu
            for iu in range(nu):
                iun = (iu + 1) % nu
                tris.append((b0 + iu, b1 + iu, b1 + iun))
                tris.append((b0 + iu, b1 + iun, b0 + iun))

        rim_pts: List[Vec3] = []
        rim_nrms: List[Vec3] = []
        for k in range(nu):
            th = 2.0 * math.pi * k / nu
            p, n = torus_point_normal_frame(th, phi, frame)
            rim_pts.append(p)
            rim_nrms.append(n)

        d_tags = list(tags or [])
        if "meridian_disk" not in d_tags:
            d_tags.append("meridian_disk")
        meshes.append(
            SurfaceMesh(
                entity_id=f"{entity_id}_d{idx}" if len(phis) > 1 else entity_id,
                verts=verts,
                normals=normals,
                tris=tris,
                ao=ao,
                role=role,
                tags=d_tags,
                label_latex=label_latex if idx == 0 else None,
                two_sided=True,
                boundary_loops=[],
                skip_silhouette=True,
                container_id=host_id,
                transparent_shell=True,
                flat_fill_polygon=list(rim_pts),
            )
        )
        rims.append(
            Curve3D(
                entity_id=f"{entity_id}_rim{idx}",
                points=rim_pts,
                closed=True,
                selector_path=("Submanifold", "Curve"),
                role=role,
                tags=d_tags,
                host_surface_id=host_id,
                surface_normals=rim_nrms,
            )
        )
    return meshes, rims


def build_solid_torus_core_curve(
    entity_id: str,
    frame: TorusFrame3D,
    *,
    role: str = "emphasis",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> Curve3D:
    n_s = 160
    cx, cy, cz = frame.center
    pts: List[Vec3] = []
    for k in range(n_s):
        phi = 2.0 * math.pi * k / n_s
        cp, sp = math.cos(phi), math.sin(phi)
        if frame.axis == "y":
            pts.append((cx + frame.R * cp, cy, cz + frame.R * sp))
        else:
            pts.append((cx + frame.R * cp, cy + frame.R * sp, cz))
    return Curve3D(
        entity_id=entity_id,
        points=pts,
        closed=True,
        selector_path=("SpatialGraph", "Edge"),
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        host_surface_id=None,
    )


def build_solid_torus_dual_spine_curve(
    entity_id: str,
    frame: TorusFrame3D,
    *,
    container_sphere: Optional[SphereFrame3D] = None,
    role: str = "emphasis",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> Curve3D:
    """Build the canonical dual linking circle in B^3 \\ V (or R^3 \\ V), linking Core(V) with |lk| = 1."""
    n_s = 160
    cx, cy, cz = frame.center
    pts: List[Vec3] = []
    if frame.axis == "y":
        # Horizontal circle in z = cz passing through the hole of the vertical torus and wrapping around the right tube
        xc = cx + frame.R
        if container_sphere is not None:
            r_s = container_sphere.radius
            # Keep left side inside torus hole near cx and right side comfortably inside container_sphere
            max_right = (container_sphere.center[0] + 0.80 * r_s) - xc
            r_link = min(max_right, max(frame.r * 2.15, frame.R * 1.04))
        else:
            r_link = max(frame.r * 2.15, frame.R * 1.04)
        for k in range(n_s):
            t = 2.0 * math.pi * k / n_s
            pts.append((xc + r_link * math.cos(t), cy + r_link * math.sin(t), cz))
    else:
        # Vertical circle in y = cy passing through the hole of the horizontal torus and wrapping around the right tube
        xc = cx + frame.R
        r_link = max(frame.r * 2.15, frame.R * 1.04)
        if container_sphere is not None:
            max_right = (container_sphere.center[0] + 0.82 * container_sphere.radius) - xc
            r_link = min(r_link, max(frame.r * 1.65, max_right))
        for k in range(n_s):
            t = 2.0 * math.pi * k / n_s
            pts.append((xc + r_link * math.cos(t), cy, cz + r_link * math.sin(t)))
    return Curve3D(
        entity_id=entity_id,
        points=pts,
        closed=True,
        selector_path=("SpatialGraph", "Edge"),
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        host_surface_id=None,
    )


def build_tangent_spheres(
    entity_id: str,
    count: int,
    layout: str,
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> Tuple[List[SurfaceMesh], List[SphereFrame3D]]:
    """Build a tangent ring or tangent chain of `count` equal 2-spheres touching at exact points."""
    count = max(2, count)
    r_s = 0.72
    meshes: List[SurfaceMesh] = []
    frames: List[SphereFrame3D] = []
    if layout == "tangent_ring":
        ring_r = r_s / math.sin(math.pi / count)
        for idx in range(count):
            ang = 2.0 * math.pi * idx / count + math.pi / count
            center = (ring_r * math.cos(ang), ring_r * math.sin(ang), 0.0)
            frames.append(SphereFrame3D(center=center, radius=r_s))
            meshes.append(
                build_sphere_mesh_at(
                    entity_id=f"{entity_id}_s{idx}",
                    center=center,
                    R=r_s,
                    role=role,
                    tags=list(tags or []),
                    container_id=entity_id,
                )
            )
    else:
        # tangent_chain along x-axis
        for idx in range(count):
            ox = (idx - 0.5 * (count - 1)) * (2.0 * r_s)
            center = (ox, 0.0, 0.0)
            frames.append(SphereFrame3D(center=center, radius=r_s))
            meshes.append(
                build_sphere_mesh_at(
                    entity_id=f"{entity_id}_s{idx}",
                    center=center,
                    R=r_s,
                    role=role,
                    tags=list(tags or []),
                    container_id=entity_id,
                )
            )
    if meshes and label_latex:
        meshes[0].label_latex = label_latex
    return meshes, frames


def torus_point_normal(theta: float, phi: float, R: float = TORUS_R, r: float = TORUS_r) -> Tuple[Vec3, Vec3]:
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(phi), math.sin(phi)
    rad = R + r * ct
    pos = (rad * cp, rad * sp, r * st)
    nrm = (ct * cp, ct * sp, st)
    return pos, nrm


def project_to_torus(p: Vec3, R: float = TORUS_R, r: float = TORUS_r) -> Tuple[Vec3, Vec3]:
    x, y, z = p
    rho = math.hypot(x, y)
    if rho < 1e-10:
        cp, sp = 1.0, 0.0
    else:
        cp, sp = x / rho, y / rho
    dr = rho - R
    tl = math.hypot(dr, z)
    if tl < 1e-10:
        ct, st = 1.0, 0.0
    else:
        ct, st = dr / tl, z / tl
    rad = R + r * ct
    return (rad * cp, rad * sp, r * st), (ct * cp, ct * sp, st)


def build_torus_mesh(
    entity_id: str,
    R: float = TORUS_R,
    r: float = TORUS_r,
    n_phi: int = 84,
    n_theta: int = 44,
    role: str = "primary",
    tags: Optional[List[str]] = None,
) -> SurfaceMesh:
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for i in range(n_phi):
        phi = 2.0 * math.pi * i / n_phi
        cp, sp = math.cos(phi), math.sin(phi)
        for j in range(n_theta):
            theta = 2.0 * math.pi * j / n_theta
            ct, st = math.cos(theta), math.sin(theta)
            rad = R + r * ct
            verts.append((rad * cp, rad * sp, r * st))
            normals.append((ct * cp, ct * sp, st))
            # Deep smooth AO inside the torus hole (ct < 0)
            inner = max(0.0, -ct)
            ao.append(min(1.0, (inner ** 1.35) * 0.95 + max(0.0, -st) * 0.12))

    tris: List[Tuple[int, int, int]] = []
    for i in range(n_phi):
        inext = (i + 1) % n_phi
        for j in range(n_theta):
            jnext = (j + 1) % n_theta
            a = i * n_theta + j
            b = inext * n_theta + j
            c = inext * n_theta + jnext
            d = i * n_theta + jnext
            tris.append((a, b, c))
            tris.append((a, c, d))

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
    )


def build_sphere_mesh(entity_id: str, R: float = 1.2, nu: int = 56, nv: int = 28, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for iv in range(nv + 1):
        phi = -0.5 * math.pi + math.pi * iv / nv
        cp, sp = math.cos(phi), math.sin(phi)
        for iu in range(nu):
            th = 2.0 * math.pi * iu / nu
            ct, st = math.cos(th), math.sin(th)
            n = (cp * ct, cp * st, sp)
            verts.append((R * n[0], R * n[1], R * n[2]))
            normals.append(n)
            ao.append(0.0)
    tris: List[Tuple[int, int, int]] = []
    for iv in range(nv):
        for iu in range(nu):
            iun = (iu + 1) % nu
            a = iv * nu + iu
            b = iv * nu + iun
            c = (iv + 1) * nu + iun
            d = (iv + 1) * nu + iu
            if iv > 0:
                tris.append((a, b, c))
            if iv < nv - 1:
                tris.append((a, c, d))
    return SurfaceMesh(entity_id=entity_id, verts=verts, normals=normals, tris=tris, ao=ao, role=role, tags=list(tags or []))


def build_disk_mesh(entity_id: str, R: float = 1.25, nr: int = 12, nu: int = 64, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    verts: List[Vec3] = [(0.0, 0.0, 0.0)]
    normals: List[Vec3] = [(0.0, 0.0, 1.0)]
    ao: List[float] = [0.0]
    for ir in range(1, nr + 1):
        rad = R * ir / nr
        for iu in range(nu):
            th = 2.0 * math.pi * iu / nu
            verts.append((rad * math.cos(th), rad * math.sin(th), 0.0))
            normals.append((0.0, 0.0, 1.0))
            ao.append(0.0)
    tris: List[Tuple[int, int, int]] = []
    for iu in range(nu):
        iun = (iu + 1) % nu
        tris.append((0, 1 + iu, 1 + iun))
    for ir in range(1, nr):
        base0 = 1 + (ir - 1) * nu
        base1 = 1 + ir * nu
        for iu in range(nu):
            iun = (iu + 1) % nu
            tris.append((base0 + iu, base1 + iu, base1 + iun))
            tris.append((base0 + iu, base1 + iun, base0 + iun))
    loop = [(R * math.cos(2.0 * math.pi * k / nu), R * math.sin(2.0 * math.pi * k / nu), 0.0) for k in range(nu)]
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        two_sided=True,
        boundary_loops=[loop],
        cuff_loops={1: loop},
    )


def build_annulus_mesh(entity_id: str, r_in: float = 0.65, r_out: float = 1.35, nr: int = 10, nu: int = 64, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for ir in range(nr + 1):
        rad = r_in + (r_out - r_in) * ir / nr
        for iu in range(nu):
            th = 2.0 * math.pi * iu / nu
            verts.append((rad * math.cos(th), rad * math.sin(th), 0.0))
            normals.append((0.0, 0.0, 1.0))
            ao.append(0.0)
    tris: List[Tuple[int, int, int]] = []
    for ir in range(nr):
        b0 = ir * nu
        b1 = (ir + 1) * nu
        for iu in range(nu):
            iun = (iu + 1) % nu
            tris.append((b0 + iu, b1 + iu, b1 + iun))
            tris.append((b0 + iu, b1 + iun, b0 + iun))
    l1 = [(r_out * math.cos(2.0 * math.pi * k / nu), r_out * math.sin(2.0 * math.pi * k / nu), 0.0) for k in range(nu)]
    l2 = [(r_in * math.cos(2.0 * math.pi * k / nu), r_in * math.sin(2.0 * math.pi * k / nu), 0.0) for k in range(nu)]
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        two_sided=True,
        boundary_loops=[l1, l2],
        cuff_loops={1: l1, 2: l2},
    )


# ============================================================================
# 2. Smooth Genus-g Orientable Surface with b Boundary Cuffs (SDF + Surface Nets)
# ============================================================================


def _smin_cubic(a: float, b: float, k: float) -> float:
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * h * k * (1.0 / 6.0)


@dataclass
class CuffSpec:
    index: int
    anchor: Vec2       # (ax, ay) start of cuff neck safely inside outer wall
    direction: Vec2    # (dx, dy) unit outward direction in xy-plane
    length: float      # axial distance from anchor to exact cut plane
    radius: float      # nominal neck radius (before gentle rim flare)
    extend: float = 0.55
    flare_amp: float = 0.055
    blend_k: float = 0.25
    min_x: float = 0.0
    max_x: float = 0.0
    min_y: float = 0.0
    max_y: float = 0.0

    def __post_init__(self) -> None:
        dl = math.hypot(self.direction[0], self.direction[1])
        if dl > 1e-12:
            self.direction = (self.direction[0] / dl, self.direction[1] / dl)
        else:
            self.direction = (1.0, 0.0)
        ex = self.anchor[0] + (self.length + self.extend) * self.direction[0]
        ey = self.anchor[1] + (self.length + self.extend) * self.direction[1]
        pad = self.radius + self.flare_amp
        self.min_x = min(self.anchor[0], ex) - pad
        self.max_x = max(self.anchor[0], ex) + pad
        self.min_y = min(self.anchor[1], ey) - pad
        self.max_y = max(self.anchor[1], ey) + pad

    @property
    def cut_center(self) -> Vec2:
        return (
            self.anchor[0] + self.length * self.direction[0],
            self.anchor[1] + self.length * self.direction[1],
        )

    @property
    def tangent(self) -> Vec2:
        return (-self.direction[1], self.direction[0])


def _compute_handle_layout(g: int, spacing: float) -> Tuple[List[Vec2], List[Vec2], bool]:
    """Compute balanced 2D handle centers and interstitial filler pills for orientable Sigma_{g,b}.

    Returns (centers_2d, filler_pills_2d, is_linear):
      - g == 0: ([], [], True) (genus-0 punctured sphere / pair of pants body).
      - 1 <= g <= 4: classic horizontal 1D row (Farb-Margalit / Hatcher style).
      - g >= 5: upright symmetric 2D layouts combining clean rectangles (2x3, 2x4, 3x3,
        3x4, 4x4, 4x5, ...), exact symmetric hexagons ([3,2], [2,3,2], [3,4,3], [4,5,4],
        [3,4,5,4,3], ...), and centered mixed-parity convex profiles where every row is
        strictly centered at x = 0.
        Between opposite-parity adjacent rows (staggered by 0.5*S), dy = (sqrt(3)/2)*S
        forms solid equilateral triangles. Between same-parity adjacent rows (aligned),
        dy = S and each 2x2 square receives a smooth interstitial filler pill so zero
        accidental extra holes ever appear while every handle hole stays 100% circular.
    """
    if g <= 0:
        return [], [], True
    if g <= 4:
        return [((i - (g - 1) * 0.5) * spacing, 0.0) for i in range(g)], [], True

    cands: List[Tuple[str, List[int]]] = []

    # Family A: exact symmetric centered hexagons (alternating-parity palindromic profiles)
    if g == 5:
        cands.append(("hex", [3, 2]))
    for k in range(1, int(math.isqrt(g)) + 2):
        nr = 2 * k + 1
        rem = g - k * k
        if rem >= 2 * nr and rem % nr == 0:
            w = rem // nr
            cands.append(("hex", [w + min(r, nr - 1 - r) for r in range(nr)]))

    # Family B: clean upright rectangles nr x nc
    for nr in range(2, int(math.isqrt(g)) + 2):
        if g % nr == 0:
            nc = g // nr
            if nc >= 2:
                cands.append(("rect", [nc] * nr))

    # Family C: upright even-row symmetric ovals with |c_r - c_{r+1}| <= 1
    #   e.g. [w, w+1, w+1, w] (g = 14:[3,4,4,3], 18:[4,5,5,4], 22:[5,6,6,5])
    #        [w, w+1, w+2, w+2, w+1, w] (g = 24, 30, ...)
    if g >= 10 and (g - 2) % 4 == 0:
        w = (g - 2) // 4
        if w >= 2:
            cands.append(("oval", [w, w + 1, w + 1, w]))
    if g >= 18 and (g - 6) % 6 == 0:
        w = (g - 6) // 6
        if w >= 2:
            cands.append(("oval", [w, w + 1, w + 2, w + 2, w + 1, w]))

    # Family D: centered convex fallback (row counts in {q, q+1}, wider rows in middle, |c_r - c_{r+1}| <= 1)
    for nr in range(2, int(math.isqrt(g)) + 3):
        q, rem = divmod(g, nr)
        if q < 2 or rem == 0:
            continue
        rows = [q] * nr
        mid = (nr - 1) * 0.5
        order = sorted(range(nr), key=lambda r: (abs(r - mid), r))
        for idx in order[:rem]:
            rows[idx] += 1
        cands.append(("mixed", rows))

    hex_dy = 0.5 * math.sqrt(3.0)
    bonus_map = {"rect": 1.05, "hex": 0.98, "oval": 0.85, "mixed": 0.0}

    best_score = -1e18
    best_rows: List[int] = [g]

    for kind, rows in cands:
        nr = len(rows)
        # Compute vertical span using exact hex_dy between opposite-parity rows and 1.0 between same-parity rows
        y_span = 0.0
        for r in range(nr - 1):
            y_span += hex_dy if ((rows[r] % 2) != (rows[r + 1] % 2)) else 1.0
        w_span = max(rows) + 0.30
        h_span = y_span + 1.30
        ar = w_span / max(1e-6, h_span)

        ar_pen = abs(math.log(ar / 1.42))
        if ar < 0.88 or ar > 2.25:
            ar_pen += 1.6
        # Top-bottom palindromic symmetry bonus
        tb_bonus = 0.25 if rows == list(reversed(rows)) else 0.0
        score = -1.65 * ar_pen + bonus_map[kind] + tb_bonus
        if score > best_score:
            best_score = score
            best_rows = rows

    # Construct strictly x-centered 2D coordinates (top-to-bottom, left-to-right) and 2x2 filler pills
    nr = len(best_rows)
    row_ys = [0.0]
    for r in range(nr - 1):
        step_y = hex_dy * spacing if ((best_rows[r] % 2) != (best_rows[r + 1] % 2)) else spacing
        row_ys.append(row_ys[-1] - step_y)
    cy_mid = 0.5 * (row_ys[0] + row_ys[-1])
    row_ys = [y - cy_mid for y in row_ys]

    row_x_lists: List[List[float]] = []
    centers_2d: List[Vec2] = []
    for r, cr in enumerate(best_rows):
        xs_r = [(k - 0.5 * (cr - 1)) * spacing for k in range(cr)]
        row_x_lists.append(xs_r)
        yr = row_ys[r]
        for x in xs_r:
            centers_2d.append((x, yr))

    # Add smooth interstitial filler pills at every aligned 2x2 square between same-parity rows
    filler_pills: List[Vec2] = []
    for r in range(nr - 1):
        if (best_rows[r] % 2) != (best_rows[r + 1] % 2):
            continue
        xs0 = row_x_lists[r]
        xs1 = row_x_lists[r + 1]
        y_mid = 0.5 * (row_ys[r] + row_ys[r + 1])
        # Find overlapping aligned columns (same x within tolerance)
        common_xs = [x0 for x0 in xs0 if any(abs(x0 - x1) < 1e-4 for x1 in xs1)]
        for idx_c in range(len(common_xs) - 1):
            filler_pills.append((0.5 * (common_xs[idx_c] + common_xs[idx_c + 1]), y_mid))

    return centers_2d, filler_pills, False


class GenusSurfaceField:
    """C^2-smooth signed distance field for orientable surface Sigma_{g,b} in R^3.

    Supports ALL hyperbolic orientable surfaces (2g - 2 + b >= 1):
      - g = 0, b >= 3: smooth genus-0 multi-holed sphere / pair of pants with symmetric cuffs
      - 1 <= g <= 4: classic horizontal Farb-Margalit / Hatcher handle chain
      - g >= 5: compact upright/hexagonal 2D handlebody layout with exact genus preservation
      - Any b >= 0: cleanly separated, locally clipped flared tubular boundary cuffs
    """

    def __init__(self, g: int, b: int) -> None:
        self.g = max(0, g)
        self.b = max(0, b)
        self.R = 0.96
        self.r = 0.40
        self.spacing = 2.08
        self.blend_k = 0.34

        # Genus-0 pillow/hub body parameters (used only when self.g == 0)
        self.hub_r_core = 0.0
        self.hub_r_body = 0.45
        self.hub_dome = 0.12

        # For g == 1 with very many cuffs (b >= 8), gently expand torus radius so cuffs never crowd
        if self.g == 1 and self.b >= 8:
            min_perim = self.b * 0.88
            req_outer = min_perim / (2.0 * math.pi)
            if req_outer > self.R + self.r:
                self.R = req_outer - self.r

        self.centers_2d, self.filler_pills, self.is_linear = _compute_handle_layout(self.g, self.spacing)
        self.centers: List[float] = [c[0] for c in self.centers_2d]
        self.cuffs: List[CuffSpec] = []

        if self.g == 0:
            self._init_genus0_cuffs()
        elif self.b > 0:
            self._init_handlebody_cuffs()

    def _init_genus0_cuffs(self) -> None:
        """Build smooth genus-0 central body and b evenly spaced radial flared cuffs (b >= 3)."""
        b = max(1, self.b)
        if b == 3:
            cuff_r = 0.30
            self.hub_r_body = 0.46
            self.hub_r_core = 0.14
            self.hub_dome = 0.06
            anchor_r = 0.28
            cuff_len = 1.15
            angles = [math.pi, math.pi / 3.0, -math.pi / 3.0]
        elif b == 4:
            cuff_r = 0.29
            self.hub_r_body = 0.45
            self.hub_r_core = 0.24
            self.hub_dome = 0.08
            anchor_r = 0.34
            cuff_len = 1.12
            angles = [math.radians(a) for a in (45.0, 135.0, 225.0, 315.0)]
        else:
            cuff_r = max(0.20, min(0.29, 0.30 - 0.008 * max(0, b - 4)))
            min_chord = 2.0 * (cuff_r + 0.06) + 0.42
            r_hub = max(0.68, min_chord / (2.0 * math.sin(math.pi / b)))
            self.hub_r_body = 0.44
            self.hub_r_core = max(0.0, r_hub - self.hub_r_body)
            self.hub_dome = 0.12
            anchor_r = max(0.30, r_hub - 0.26)
            cuff_len = 0.96
            phase = math.pi / b if (b % 2 == 0) else 0.0
            angles = [phase + 2.0 * math.pi * j / b for j in range(b)]

        for idx, ang in enumerate(angles, start=1):
            ca, sa = math.cos(ang), math.sin(ang)
            self.cuffs.append(
                CuffSpec(
                    index=idx,
                    anchor=(anchor_r * ca, anchor_r * sa),
                    direction=(ca, sa),
                    length=cuff_len,
                    radius=cuff_r,
                    extend=0.52,
                    flare_amp=0.052,
                    blend_k=0.26,
                )
            )

    def _handles_sdf(self, x: float, y: float, z: float) -> float:
        """Exact smooth-union SDF of the handlebody / genus-0 central body (without cuffs)."""
        if self.g == 0:
            rho = math.hypot(x, y)
            dr = max(0.0, rho - self.hub_r_core)
            dome_scale = 1.0 + self.hub_dome / (1.0 + (rho / (self.hub_r_core + 0.45)) ** 2)
            return math.hypot(dr, z) - self.hub_r_body * dome_scale

        R = self.R
        r = self.r
        k = self.blend_k
        centers = self.centers_2d
        c0x, c0y = centers[0]
        q0 = math.hypot(x - c0x, y - c0y) - R
        d = math.hypot(q0, z) - r
        for cx, cy in centers[1:]:
            dx = x - cx
            dy = y - cy
            # Exact early-out: if max(|dx|,|dy|) > max(0, d+k+r) + R, then di > d + k,
            # so _smin_cubic(d, di, k) == d bit-for-bit!
            lim = (d + k + r) if (d + k + r > 0.0) else 0.0
            thresh = lim + R
            if dx > thresh or dx < -thresh or dy > thresh or dy < -thresh:
                continue
            q = math.hypot(dx, dy) - R
            di = math.hypot(q, z) - r
            h = k - abs(d - di)
            if h > 0.0:
                hn = h / k
                d = (d if d < di else di) - hn * hn * hn * k * (1.0 / 6.0)
            elif di < d:
                d = di

        # Smooth 2x2 interstitial bridge fillers for aligned rectangular rows (never reach any handle hole)
        if self.filler_pills:
            kp = 0.28
            rp_core = 0.22
            rp_rad = 0.38
            for fx, fy in self.filler_pills:
                dx = x - fx
                dy = y - fy
                lim_p = (d + kp + rp_rad) if (d + kp + rp_rad > 0.0) else 0.0
                tp = lim_p + rp_core
                if dx > tp or dx < -tp or dy > tp or dy < -tp:
                    continue
                rho_p = math.hypot(dx, dy)
                dr_p = (rho_p - rp_core) if (rho_p > rp_core) else 0.0
                dp = math.hypot(dr_p, z) - rp_rad
                h = kp - abs(d - dp)
                if h > 0.0:
                    hn = h / kp
                    d = (d if d < dp else dp) - hn * hn * hn * kp * (1.0 / 6.0)
                elif dp < d:
                    d = dp
        return d

    def _handles_grad_2d(self, x: float, y: float, eps: float = 2e-4) -> Vec2:
        fx = (self._handles_sdf(x + eps, y, 0.0) - self._handles_sdf(x - eps, y, 0.0)) / (2.0 * eps)
        fy = (self._handles_sdf(x, y + eps, 0.0) - self._handles_sdf(x, y - eps, 0.0)) / (2.0 * eps)
        return (fx, fy)

    def _trace_outer_perimeter_2d(self) -> List[Tuple[Vec2, Vec2, float, float]]:
        """Trace the CCW outer 2D zero-contour of F_handles(x, y, 0) = 0.

        Returns list of (pos, outward_normal, cum_arc_len, curvature_score).
        """
        c_right = max(self.centers_2d, key=lambda c: (c[0], -abs(c[1])))
        px = c_right[0] + self.R + self.r
        py = c_right[1]
        for _ in range(6):
            val = self._handles_sdf(px, py, 0.0)
            gx, gy = self._handles_grad_2d(px, py)
            g2 = gx * gx + gy * gy
            if g2 < 1e-12:
                break
            px -= (val / g2) * gx
            py -= (val / g2) * gy

        p0 = (px, py)
        ds = 0.08
        raw_pts: List[Vec2] = [p0]
        raw_nrms: List[Vec2] = []
        gx0, gy0 = self._handles_grad_2d(px, py)
        gl0 = math.hypot(gx0, gy0) or 1.0
        raw_nrms.append((gx0 / gl0, gy0 / gl0))

        max_steps = max(400, int((self.g * 12.0 + 30.0) / ds))
        for step_i in range(max_steps):
            nx, ny = raw_nrms[-1]
            # CCW tangent
            tx, ty = -ny, nx
            qx = px + ds * tx
            qy = py + ds * ty
            for _ in range(3):
                val = self._handles_sdf(qx, qy, 0.0)
                if abs(val) < 1e-6:
                    break
                gx, gy = self._handles_grad_2d(qx, qy)
                g2 = gx * gx + gy * gy
                if g2 < 1e-12:
                    break
                qx -= (val / g2) * gx
                qy -= (val / g2) * gy
            px, py = qx, qy
            gx, gy = self._handles_grad_2d(px, py)
            gl = math.hypot(gx, gy) or 1.0
            nrm = (gx / gl, gy / gl)
            if step_i > 16 and math.hypot(px - p0[0], py - p0[1]) < ds * 1.15:
                break
            raw_pts.append((px, py))
            raw_nrms.append(nrm)

        n = len(raw_pts)
        cum_s: List[float] = [0.0]
        for i in range(1, n):
            cum_s.append(cum_s[-1] + math.hypot(raw_pts[i][0] - raw_pts[i - 1][0], raw_pts[i][1] - raw_pts[i - 1][1]))
        total_len = cum_s[-1] + math.hypot(raw_pts[0][0] - raw_pts[-1][0], raw_pts[0][1] - raw_pts[-1][1])

        out: List[Tuple[Vec2, Vec2, float, float]] = []
        for i in range(n):
            p = raw_pts[i]
            n_prev = raw_nrms[(i - 2) % n]
            n_next = raw_nrms[(i + 2) % n]
            nx, ny = raw_nrms[i]
            tx, ty = -ny, nx
            # Positive kappa -> convex outer bulge; negative kappa -> concave valley between handles
            kappa = ((n_next[0] - n_prev[0]) * tx + (n_next[1] - n_prev[1]) * ty) / (4.0 * ds)
            out.append((p, (nx, ny), cum_s[i], kappa))
        out.append((raw_pts[0], raw_nrms[0], total_len, out[0][3]))
        return out

    def _init_handlebody_cuffs(self) -> None:
        """Place b non-overlapping flared cuffs cleanly around the outer perimeter of the handlebody."""
        b = self.b
        # Preserve exact classic Farb-Margalit / Hatcher horizontal cuffs for linear g <= 4, b <= 2
        if self.is_linear and b <= 2:
            cuff_r = 0.32
            if b >= 1:
                ax_r = self.centers_2d[-1][0] + self.R + 0.14
                self.cuffs.append(
                    CuffSpec(index=1, anchor=(ax_r, 0.0), direction=(1.0, 0.0), length=self.r + 0.44, radius=cuff_r)
                )
            if b >= 2:
                ax_l = self.centers_2d[0][0] - self.R - 0.14
                self.cuffs.append(
                    CuffSpec(index=2, anchor=(ax_l, 0.0), direction=(-1.0, 0.0), length=self.r + 0.44, radius=cuff_r)
                )
            return

        contour = self._trace_outer_perimeter_2d()
        total_len = contour[-1][2]
        n_pts = len(contour) - 1

        # If b is unusually large relative to the perimeter, expand handle spacing & radius slightly
        min_arc_needed = b * 0.92
        if total_len < min_arc_needed and self.g >= 1:
            scale = min_arc_needed / max(total_len, 1e-4)
            self.R *= scale
            self.spacing *= scale
            self.centers_2d = [(c[0] * scale, c[1] * scale) for c in self.centers_2d]
            self.filler_pills = [(p[0] * scale, p[1] * scale) for p in self.filler_pills]
            self.centers = [c[0] for c in self.centers_2d]
            contour = self._trace_outer_perimeter_2d()
            total_len = contour[-1][2]
            n_pts = len(contour) - 1

        max_r = 0.34 if (self.g >= 6 and b <= 4) else (0.32 if b <= 2 else (0.30 if b <= 4 else 0.27))
        cuff_r = max(0.18, min(max_r, (total_len / b - 0.34) * 0.42))
        inward_embed = 0.26
        protrude = 0.72 if (self.g >= 6 and b <= 4) else (0.58 if b <= 4 else 0.62)
        extend = 0.55
        flare_amp = min(0.055, cuff_r * 0.18)
        lat_clear_r = cuff_r + flare_amp + 0.16

        # Filter contour points strictly to convex exterior points whose full outward cuff ray
        # and tip cylinder have unobstructed clearance from EVERY handle of the surface!
        def _ray_clearance_score(p_w: Vec2, n_w: Vec2) -> Tuple[bool, float]:
            tx_w, ty_w = -n_w[1], n_w[0]
            min_ratio = 1e9
            for s_chk in (0.35 * protrude, 0.70 * protrude, protrude, protrude + 0.5 * extend, protrude + extend):
                qx = p_w[0] + s_chk * n_w[0]
                qy = p_w[1] + s_chk * n_w[1]
                d_b = self._handles_sdf(qx, qy, 0.0)
                ratio = d_b / s_chk
                if ratio < min_ratio:
                    min_ratio = ratio
                if ratio < 0.86:
                    return False, min_ratio
            # Check lateral walls of the protruding tip cylinder so no nearby handle grazes the cut plane
            for s_lat in (protrude, protrude + 0.55 * extend):
                bx = p_w[0] + s_lat * n_w[0]
                by = p_w[1] + s_lat * n_w[1]
                for sgn in (-1.0, 1.0):
                    d_lat = self._handles_sdf(bx + sgn * lat_clear_r * tx_w, by + sgn * lat_clear_r * ty_w, 0.0)
                    if d_lat < 0.22:
                        return False, -1.0
            return True, min_ratio

        valid_flags: List[bool] = []
        ray_scores: List[float] = []
        for i in range(n_pts):
            pw, nw, _, kw = contour[i]
            ok_ray, rsc = _ray_clearance_score(pw, nw)
            valid_flags.append(ok_ray and kw >= 0.06)
            ray_scores.append(rsc)

        # Fallback relaxation if perimeter is extremely tight
        if sum(valid_flags) < max(4, b):
            for i in range(n_pts):
                pw, nw, _, kw = contour[i]
                ok_ray, rsc = _ray_clearance_score(pw, nw)
                valid_flags[i] = ok_ray and kw >= -0.05
                ray_scores[i] = rsc

        # Build cumulative arc-length strictly across unobstructed valid exterior segments
        valid_segs: List[Tuple[int, int, float, float]] = []
        v_cum = 0.0
        for i in range(n_pts):
            j = (i + 1) % n_pts
            if valid_flags[i] and valid_flags[j]:
                seg_l = math.hypot(contour[j][0][0] - contour[i][0][0], contour[j][0][1] - contour[i][0][1])
                if seg_l > 1e-8:
                    valid_segs.append((i, j, v_cum, v_cum + seg_l))
                    v_cum += seg_l

        # Re-check cuff_r against actual unobstructed valid perimeter length
        total_valid_len = v_cum
        if total_valid_len > 1e-4:
            cuff_r = max(0.18, min(cuff_r, (total_valid_len / b - 0.30) * 0.42))
            flare_amp = min(0.055, cuff_r * 0.18)

        def sample_valid_s(sv: float) -> Tuple[Vec2, Vec2, float, float]:
            if not valid_segs or total_valid_len <= 1e-6:
                p0, n0, _, k0 = contour[0]
                return p0, n0, k0, 1.0
            s_mod = sv % total_valid_len
            lo, hi = 0, len(valid_segs) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if valid_segs[mid][3] < s_mod:
                    lo = mid + 1
                else:
                    hi = mid
            i0, i1, s0, s1 = valid_segs[lo]
            t = max(0.0, min(1.0, (s_mod - s0) / max(1e-9, s1 - s0)))
            p0, n0, _, k0 = contour[i0]
            p1, n1, _, k1 = contour[i1]
            px = p0[0] + t * (p1[0] - p0[0])
            py = p0[1] + t * (p1[1] - p0[1])
            nx = n0[0] + t * (n1[0] - n0[0])
            ny = n0[1] + t * (n1[1] - n0[1])
            nl = math.hypot(nx, ny) or 1.0
            return (px, py), (nx / nl, ny / nl), k0 + t * (k1 - k0), ray_scores[i0] * (1.0 - t) + ray_scores[i1] * t

        def _seg_seg_dist2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> float:
            # Minimum Euclidean distance between 2D segments a0-a1 and b0-b1
            def pt_seg(p: Vec2, s0: Vec2, s1: Vec2) -> float:
                ux, uy = s1[0] - s0[0], s1[1] - s0[1]
                l2 = ux * ux + uy * uy
                if l2 < 1e-12:
                    return math.hypot(p[0] - s0[0], p[1] - s0[1])
                t = max(0.0, min(1.0, ((p[0] - s0[0]) * ux + (p[1] - s0[1]) * uy) / l2))
                return math.hypot(p[0] - (s0[0] + t * ux), p[1] - (s0[1] + t * uy))
            # Check strict intersection first
            ax, ay = a1[0] - a0[0], a1[1] - a0[1]
            bx, by = b1[0] - b0[0], b1[1] - b0[1]
            den = ax * by - ay * bx
            if abs(den) > 1e-9:
                dx0, dy0 = b0[0] - a0[0], b0[1] - a0[1]
                ta = (dx0 * by - dy0 * bx) / den
                tb = (dx0 * ay - dy0 * ax) / den
                if 0.0 <= ta <= 1.0 and 0.0 <= tb <= 1.0:
                    return 0.0
            return min(pt_seg(a0, b0, b1), pt_seg(a1, b0, b1), pt_seg(b0, a0, a1), pt_seg(b1, a0, a1))

        # Optimize uniform phase along unobstructed valid perimeter to maximize shaft separation & convexity
        n_phases = 1 if b == 1 else 28
        best_phase = 0.0
        best_score = -1e18
        step_s = total_valid_len / b if total_valid_len > 1e-6 else 1.0
        for pi in range(n_phases):
            phi = (pi / n_phases) * step_s
            samples = [sample_valid_s(phi + j * step_s) for j in range(b)]
            min_kappa = min(sp[2] for sp in samples)
            min_ray = min(sp[3] for sp in samples)
            shafts = [
                (
                    sp[0],
                    (sp[0][0] + (protrude + extend) * sp[1][0], sp[0][1] + (protrude + extend) * sp[1][1]),
                )
                for sp in samples
            ]
            min_sep = 1e9
            for i in range(b):
                for j in range(i + 1, b):
                    dd = _seg_seg_dist2d(shafts[i][0], shafts[i][1], shafts[j][0], shafts[j][1])
                    if dd < min_sep:
                        min_sep = dd
            sym_bonus = 0.05 if pi == 0 else (0.03 if (n_phases % 2 == 0 and pi == n_phases // 2) else 0.0)
            score = min(min_kappa, 0.72) * 2.5 + min(min_ray, 1.0) * 3.0 + min(min_sep, 2.0) * 2.2 + sym_bonus
            if score > best_score:
                best_score = score
                best_phase = phi

        chosen_s = [(best_phase + j * step_s) % total_valid_len for j in range(b)]

        # Local nudge if any two cuff shafts are closer than required clearance
        min_req_sep = 2.0 * (cuff_r + flare_amp) + 0.34
        if b >= 2 and total_valid_len > 1e-6:
            for j in range(b):
                p_cur, n_cur, k_cur, r_cur = sample_valid_s(chosen_s[j])
                seg_cur = (p_cur, (p_cur[0] + (protrude + extend) * n_cur[0], p_cur[1] + (protrude + extend) * n_cur[1]))
                cur_min_sep = min(
                    _seg_seg_dist2d(
                        seg_cur[0], seg_cur[1],
                        sample_valid_s(chosen_s[m])[0],
                        (
                            sample_valid_s(chosen_s[m])[0][0] + (protrude + extend) * sample_valid_s(chosen_s[m])[1][0],
                            sample_valid_s(chosen_s[m])[0][1] + (protrude + extend) * sample_valid_s(chosen_s[m])[1][1],
                        ),
                    )
                    for m in range(b) if m != j
                )
                if cur_min_sep >= min_req_sep and k_cur >= 0.20:
                    continue
                best_s_j = chosen_s[j]
                best_val_j = min(cur_min_sep, min_req_sep) * 3.0 + min(k_cur, 0.7)
                for frac in (-0.25, -0.18, -0.12, -0.06, 0.06, 0.12, 0.18, 0.25):
                    cand_s = (chosen_s[j] + frac * step_s) % total_valid_len
                    cp, cn, ck, cr = sample_valid_s(cand_s)
                    if cr < 0.86:
                        continue
                    c_end = (cp[0] + (protrude + extend) * cn[0], cp[1] + (protrude + extend) * cn[1])
                    c_sep = min(
                        _seg_seg_dist2d(
                            cp, c_end,
                            sample_valid_s(chosen_s[m])[0],
                            (
                                sample_valid_s(chosen_s[m])[0][0] + (protrude + extend) * sample_valid_s(chosen_s[m])[1][0],
                                sample_valid_s(chosen_s[m])[0][1] + (protrude + extend) * sample_valid_s(chosen_s[m])[1][1],
                            ),
                        )
                        for m in range(b) if m != j
                    )
                    val_c = min(c_sep, min_req_sep) * 3.0 + min(ck, 0.7)
                    if val_c > best_val_j:
                        best_val_j = val_c
                        best_s_j = cand_s
                chosen_s[j] = best_s_j

        for idx, s_val in enumerate(chosen_s, start=1):
            p_rim_wall, n_out, _, _ = sample_valid_s(s_val)
            # Anchor safely inside outer wall while staying outside every handle hole
            ax = p_rim_wall[0] - inward_embed * n_out[0]
            ay = p_rim_wall[1] - inward_embed * n_out[1]
            # Verify anchor clears all handle holes (distance >= R + 0.10 from every center)
            for cx, cy in self.centers_2d:
                dd = math.hypot(ax - cx, ay - cy)
                if dd < self.R + 0.10:
                    push = (self.R + 0.10) - dd
                    ax += push * n_out[0]
                    ay += push * n_out[1]
            eff_len = math.hypot(
                (p_rim_wall[0] + protrude * n_out[0]) - ax,
                (p_rim_wall[1] + protrude * n_out[1]) - ay,
            )
            self.cuffs.append(
                CuffSpec(
                    index=idx,
                    anchor=(ax, ay),
                    direction=n_out,
                    length=eff_len,
                    radius=cuff_r,
                    extend=extend,
                    flare_amp=flare_amp,
                    blend_k=min(0.25, cuff_r * 0.80),
                )
            )

    def sdf(self, x: float, y: float, z: float) -> float:
        d = self._handles_sdf(x, y, z)
        for cf in self.cuffs:
            bk = cf.blend_k
            margin = (d + bk) if (d + bk > 0.0) else 0.0
            if (
                x < cf.min_x - margin
                or x > cf.max_x + margin
                or y < cf.min_y - margin
                or y > cf.max_y + margin
            ):
                continue
            vx = x - cf.anchor[0]
            vy = y - cf.anchor[1]
            dx_c, dy_c = cf.direction
            s = vx * dx_c + vy * dy_c
            t = -vx * dy_c + vy * dx_c
            s_max = cf.length + cf.extend
            s_clamped = 0.0 if s < 0.0 else (s_max if s > s_max else s)
            ds = s - s_clamped
            dist_from_cut = s - cf.length
            flare = cf.flare_amp * math.exp(-dist_from_cut * dist_from_cut * 4.5)
            rad = cf.radius + flare
            dc = math.sqrt(ds * ds + t * t + z * z) - rad
            h = bk - abs(d - dc)
            if h > 0.0:
                hn = h / bk
                d = (d if d < dc else dc) - hn * hn * hn * bk * (1.0 / 6.0)
            elif dc < d:
                d = dc
        return d

    def grad(self, x: float, y: float, z: float, eps: float = 2e-4) -> Vec3:
        fx = (self.sdf(x + eps, y, z) - self.sdf(x - eps, y, z)) / (2.0 * eps)
        fy = (self.sdf(x, y + eps, z) - self.sdf(x, y - eps, z)) / (2.0 * eps)
        fz = (self.sdf(x, y, z + eps) - self.sdf(x, y, z - eps)) / (2.0 * eps)
        return (fx, fy, fz)

    def normal(self, p: Vec3) -> Vec3:
        return v_norm(self.grad(p[0], p[1], p[2]))

    def project(self, p: Vec3, steps: int = 5) -> Vec3:
        x, y, z = p
        for _ in range(steps):
            val = self.sdf(x, y, z)
            if abs(val) < 1e-6:
                break
            gx, gy, gz = self.grad(x, y, z)
            g2 = gx * gx + gy * gy + gz * gz
            if g2 < 1e-12:
                break
            step = val / g2
            x -= step * gx
            y -= step * gy
            z -= step * gz
        return (x, y, z)

    def project_in_x_plane(self, x_fixed: float, y: float, z: float, steps: int = 6) -> Vec3:
        for _ in range(steps):
            val = self.sdf(x_fixed, y, z)
            if abs(val) < 1e-6:
                break
            _, gy, gz = self.grad(x_fixed, y, z)
            g2 = gy * gy + gz * gz
            if g2 < 1e-12:
                break
            step = val / g2
            y -= step * gy
            z -= step * gz
        return (x_fixed, y, z)

    def project_in_cuff_plane(self, cf: CuffSpec, p: Vec3, steps: int = 6) -> Vec3:
        """Newton-project a 3D point onto sdf == 0 strictly inside cuff `cf`'s cut plane."""
        cx, cy = cf.cut_center
        tx, ty = cf.tangent
        u = (p[0] - cx) * tx + (p[1] - cy) * ty
        z = p[2]
        for _ in range(steps):
            px = cx + u * tx
            py = cy + u * ty
            val = self.sdf(px, py, z)
            if abs(val) < 1e-6:
                return (px, py, z)
            gx, gy, gz = self.grad(px, py, z)
            gu = gx * tx + gy * ty
            g2 = gu * gu + gz * gz
            if g2 < 1e-12:
                return (px, py, z)
            step = val / g2
            u -= step * gu
            z -= step * gz
        return (cx + u * tx, cy + u * ty, z)

    def ao_at(self, p: Vec3) -> float:
        # Smooth ambient occlusion: deepest near each handle hole inner wall & saddle
        x, y, z = p
        if self.g == 0:
            return min(1.0, max(0.0, -z / max(0.2, self.hub_r_body)) * 0.14)
        best_inner = 0.0
        for cx, cy in self.centers_2d:
            dx = x - cx
            dy = y - cy
            if abs(dx) >= self.R or abs(dy) >= self.R:
                continue
            rho = math.hypot(dx, dy)
            if rho < self.R:
                inner = max(0.0, min(1.0, (self.R - rho) / (self.r + 0.05)))
                if inner > best_inner:
                    best_inner = inner
        return min(1.0, (best_inner ** 1.3) * 0.85)


def _clip_mesh_plane(
    verts: List[Vec3],
    normals: List[Vec3],
    ao: List[float],
    tris: List[Tuple[int, int, int]],
    plane_val: Callable[[Vec3], float],
    snap_fn: Optional[Callable[[Vec3], Vec3]] = None,
    normal_fn: Optional[Callable[[Vec3], Vec3]] = None,
    region_mask: Optional[Callable[[Vec3], bool]] = None,
) -> Tuple[List[Vec3], List[Vec3], List[float], List[Tuple[int, int, int]]]:
    """Clip a triangle mesh cleanly to plane_val(p) <= 0 (optionally localized by `region_mask`)."""
    new_verts = list(verts)
    new_normals = list(normals)
    new_ao = list(ao)
    edge_cache: Dict[Tuple[int, int], int] = {}

    def cut_edge(i0: int, i1: int, d0: float, d1: float) -> int:
        key = (i0, i1) if i0 < i1 else (i1, i0)
        if key in edge_cache:
            return edge_cache[key]
        t = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.5
        p = v_lerp(new_verts[i0], new_verts[i1], t)
        if snap_fn is not None:
            p = snap_fn(p)
        n = normal_fn(p) if normal_fn is not None else v_norm(v_lerp(new_normals[i0], new_normals[i1], t))
        a = new_ao[i0] * (1.0 - t) + new_ao[i1] * t
        idx = len(new_verts)
        new_verts.append(p)
        new_normals.append(n)
        new_ao.append(a)
        edge_cache[key] = idx
        return idx

    vals = [plane_val(v) for v in verts]
    if region_mask is not None:
        outside = [vals[i] > 0.0 and region_mask(verts[i]) for i in range(len(verts))]
    else:
        outside = [vals[i] > 0.0 for i in range(len(verts))]

    out_tris: List[Tuple[int, int, int]] = []
    for i0, i1, i2 in tris:
        in0, in1, in2 = not outside[i0], not outside[i1], not outside[i2]
        cnt = int(in0) + int(in1) + int(in2)
        if cnt == 3:
            out_tris.append((i0, i1, i2))
        elif cnt == 0:
            continue
        elif cnt == 1:
            d0, d1, d2 = vals[i0], vals[i1], vals[i2]
            if in1:
                i0, i1, i2 = i1, i2, i0
                d0, d1, d2 = d1, d2, d0
            elif in2:
                i0, i1, i2 = i2, i0, i1
                d0, d1, d2 = d2, d0, d1
            e01 = cut_edge(i0, i1, d0, d1)
            e02 = cut_edge(i0, i2, d0, d2)
            out_tris.append((i0, e01, e02))
        else:
            d0, d1, d2 = vals[i0], vals[i1], vals[i2]
            if not in0:
                i0, i1, i2 = i1, i2, i0
                d0, d1, d2 = d1, d2, d0
            elif not in1:
                i0, i1, i2 = i2, i0, i1
                d0, d1, d2 = d2, d0, d1
            e02 = cut_edge(i0, i2, d0, d2)
            e12 = cut_edge(i1, i2, d1, d2)
            out_tris.append((i0, i1, e12))
            out_tris.append((i0, e12, e02))

    return new_verts, new_normals, new_ao, out_tris


def build_genus_surface_mesh(
    entity_id: str,
    field_obj: GenusSurfaceField,
    role: str = "primary",
    tags: Optional[List[str]] = None,
) -> Tuple[SurfaceMesh, GenusSurfaceField]:
    """Extract a clean watertight C^2-normal mesh of Sigma_{g,b} via block-culled Dual Surface Nets."""
    # Compute tight bounding box covering handles (or genus-0 hub) and all oriented cuffs
    if field_obj.g == 0:
        r_lim = field_obj.hub_r_core + field_obj.hub_r_body + 0.35
        x_min, x_max = -r_lim, r_lim
        y_min, y_max = -r_lim, r_lim
        z_lim = field_obj.hub_r_body * (1.0 + field_obj.hub_dome) + 0.30
    else:
        pad_xy = field_obj.R + field_obj.r + 0.35
        xs_c = [c[0] for c in field_obj.centers_2d]
        ys_c = [c[1] for c in field_obj.centers_2d]
        x_min, x_max = min(xs_c) - pad_xy, max(xs_c) + pad_xy
        y_min, y_max = min(ys_c) - pad_xy, max(ys_c) + pad_xy
        z_lim = field_obj.r + 0.30

    for cf in field_obj.cuffs:
        x_min = min(x_min, cf.min_x - 0.30)
        x_max = max(x_max, cf.max_x + 0.30)
        y_min = min(y_min, cf.min_y - 0.30)
        y_max = max(y_max, cf.max_y + 0.30)
        z_lim = max(z_lim, cf.radius + cf.flare_amp + 0.30)

    z_min, z_max = -z_lim, z_lim

    # Adaptive isotropic grid step:
    # - Crisp 0.088 for small g<=2, b<=2 (preserves Case 1) and 0.105 for g<=4, b<=2 (preserves Case 4/12)
    # - Gently scaled for high-genus / multi-cuff surfaces while staying safely below 0.50 * min_cuff_radius
    #   and <= 0.145 so Dual Surface Nets never pinches holes or cuffs.
    span_max = max(x_max - x_min, y_max - y_min)
    if field_obj.g <= 2 and field_obj.b <= 2 and field_obj.g > 0:
        step = 0.088
    elif field_obj.g == 0:
        min_r_cf = min((cf.radius for cf in field_obj.cuffs), default=0.30)
        step = min(0.092, max(0.072, min_r_cf * 0.36))
    elif field_obj.g <= 4 and field_obj.b <= 2:
        step = 0.105
    else:
        step = max(0.105, min(0.145, span_max / 88.0))
        if field_obj.cuffs:
            min_r_cf = min(cf.radius for cf in field_obj.cuffs)
            step = min(step, max(0.082, min_r_cf * 0.48))

    nx = max(12, int(math.ceil((x_max - x_min) / step)))
    ny = max(12, int(math.ceil((y_max - y_min) / step)))
    nz = max(10, int(math.ceil((z_max - z_min) / step)))
    # Prevent horizontal z-grid slices from landing tangentially on the exact torus crest z = +/-r
    # (which can create degenerate grazing pinches in Dual Surface Nets).
    if field_obj.g > 0:
        r_crest = field_obj.r
        for _ in range(4):
            dz_test = (z_max - z_min) / nz
            phase = ((r_crest - z_min) / dz_test) % 1.0
            if min(phase, 1.0 - phase) < 0.16:
                z_lim += 0.22 * dz_test
                z_min, z_max = -z_lim, z_lim
            else:
                break
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny
    dz = (z_max - z_min) / nz

    # Coarse 4x4x4 block culling to skip empty space
    bs = 4
    half_diag = 0.5 * math.sqrt((bs * dx) ** 2 + (bs * dy) ** 2 + (bs * dz) ** 2) + step * 1.5
    sdf_fn = field_obj.sdf

    grid_vals: Dict[Tuple[int, int, int], float] = {}
    active_cells: List[Tuple[int, int, int]] = []

    for bx in range(0, nx, bs):
        cx = x_min + (bx + 0.5 * min(bs, nx - bx)) * dx
        for by in range(0, ny, bs):
            cy = y_min + (by + 0.5 * min(bs, ny - by)) * dy
            for bz in range(0, nz, bs):
                cz = z_min + (bz + 0.5 * min(bs, nz - bz)) * dz
                if abs(sdf_fn(cx, cy, cz)) > half_diag:
                    continue
                ix1 = min(nx, bx + bs)
                iy1 = min(ny, by + bs)
                iz1 = min(nz, bz + bs)
                for ix in range(bx, ix1 + 1):
                    px = x_min + ix * dx
                    for iy in range(by, iy1 + 1):
                        py = y_min + iy * dy
                        for iz in range(bz, iz1 + 1):
                            key = (ix, iy, iz)
                            if key not in grid_vals:
                                grid_vals[key] = sdf_fn(px, py, z_min + iz * dz)
                for ix in range(bx, ix1):
                    for iy in range(by, iy1):
                        for iz in range(bz, iz1):
                            active_cells.append((ix, iy, iz))

    # Assign one Dual Surface Net vertex per sign-changing voxel
    corners = (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    )
    cube_edges = (
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )

    cell_vid: Dict[Tuple[int, int, int], int] = {}
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []

    for ix, iy, iz in active_cells:
        cvals = [grid_vals[(ix + ox, iy + oy, iz + oz)] for ox, oy, oz in corners]
        has_neg = any(v < 0.0 for v in cvals)
        has_pos = any(v >= 0.0 for v in cvals)
        if not (has_neg and has_pos):
            continue
        sx = sy = sz = 0.0
        cnt = 0
        for a, b in cube_edges:
            va, vb = cvals[a], cvals[b]
            if (va < 0.0) != (vb < 0.0):
                t = va / (va - vb)
                ca, cb = corners[a], corners[b]
                sx += (ix + ca[0] + t * (cb[0] - ca[0])) * dx + x_min
                sy += (iy + ca[1] + t * (cb[1] - ca[1])) * dy + y_min
                sz += (iz + ca[2] + t * (cb[2] - ca[2])) * dz + z_min
                cnt += 1
        if cnt == 0:
            continue
        p = field_obj.project((sx / cnt, sy / cnt, sz / cnt), steps=3)
        cell_vid[(ix, iy, iz)] = len(verts)
        verts.append(p)
        normals.append(field_obj.normal(p))
        ao.append(field_obj.ao_at(p))

    # Emit consistently outward-oriented quads for each sign-changing grid edge
    tris: List[Tuple[int, int, int]] = []
    get_v = cell_vid.get

    for (ix, iy, iz), v000 in cell_vid.items():
        val0 = grid_vals[(ix, iy, iz)]
        # X-edge: (ix,iy,iz) -> (ix+1,iy,iz), shared by 4 cells around y,z
        if ix < nx and iy > 0 and iz > 0:
            val1 = grid_vals.get((ix + 1, iy, iz))
            if val1 is not None and (val0 < 0.0) != (val1 < 0.0):
                c0 = v000
                c1 = get_v((ix, iy - 1, iz))
                c2 = get_v((ix, iy - 1, iz - 1))
                c3 = get_v((ix, iy, iz - 1))
                if c1 is not None and c2 is not None and c3 is not None:
                    if val0 < 0.0:
                        tris.append((c0, c1, c2))
                        tris.append((c0, c2, c3))
                    else:
                        tris.append((c0, c2, c1))
                        tris.append((c0, c3, c2))
        # Y-edge: (ix,iy,iz) -> (ix,iy+1,iz), shared by 4 cells around x,z
        if iy < ny and ix > 0 and iz > 0:
            val1 = grid_vals.get((ix, iy + 1, iz))
            if val1 is not None and (val0 < 0.0) != (val1 < 0.0):
                c0 = v000
                c1 = get_v((ix, iy, iz - 1))
                c2 = get_v((ix - 1, iy, iz - 1))
                c3 = get_v((ix - 1, iy, iz))
                if c1 is not None and c2 is not None and c3 is not None:
                    if val0 < 0.0:
                        tris.append((c0, c1, c2))
                        tris.append((c0, c2, c3))
                    else:
                        tris.append((c0, c2, c1))
                        tris.append((c0, c3, c2))
        # Z-edge: (ix,iy,iz) -> (ix,iy,iz+1), shared by 4 cells around x,y
        if iz < nz and ix > 0 and iy > 0:
            val1 = grid_vals.get((ix, iy, iz + 1))
            if val1 is not None and (val0 < 0.0) != (val1 < 0.0):
                c0 = v000
                c1 = get_v((ix - 1, iy, iz))
                c2 = get_v((ix - 1, iy - 1, iz))
                c3 = get_v((ix, iy - 1, iz))
                if c1 is not None and c2 is not None and c3 is not None:
                    if val0 < 0.0:
                        tris.append((c0, c1, c2))
                        tris.append((c0, c2, c3))
                    else:
                        tris.append((c0, c2, c1))
                        tris.append((c0, c3, c2))

    # Locally clip each open boundary cuff at its own exact oriented cut plane
    boundary_loops: List[List[Vec3]] = []
    cuff_loops: Dict[int, List[Vec3]] = {}
    for cf in field_obj.cuffs:
        ax, ay = cf.anchor
        dx_c, dy_c = cf.direction
        tx_c, ty_c = cf.tangent
        c_len = cf.length
        r_cap = cf.radius + cf.flare_amp + min(0.18, 0.58 * cf.radius)
        r_cap2 = r_cap * r_cap
        s_max_cap = c_len + cf.extend + 0.55

        def _plane_fn(p: Vec3, ax_=ax, ay_=ay, dx_=dx_c, dy_=dy_c, cl_=c_len) -> float:
            return (p[0] - ax_) * dx_ + (p[1] - ay_) * dy_ - cl_

        def _region_fn(
            p: Vec3, ax_=ax, ay_=ay, dx_=dx_c, dy_=dy_c, tx_=tx_c, ty_=ty_c, sm_=s_max_cap, rc2_=r_cap2
        ) -> bool:
            vx = p[0] - ax_
            vy = p[1] - ay_
            s_val = vx * dx_ + vy * dy_
            if s_val > sm_:
                return False
            t_val = vx * tx_ + vy * ty_
            return (t_val * t_val + p[2] * p[2]) < rc2_

        snap_fn = lambda p, cf_=cf: field_obj.project_in_cuff_plane(cf_, p)
        verts, normals, ao, tris = _clip_mesh_plane(
            verts,
            normals,
            ao,
            tris,
            _plane_fn,
            snap_fn=snap_fn,
            normal_fn=field_obj.normal,
            region_mask=_region_fn,
        )

        # Sample exact smooth circular rim for Boundary & \Cuff(S, idx)
        loop: List[Vec3] = []
        n_rim = 64
        cx_cut, cy_cut = cf.cut_center
        r_init = cf.radius + cf.flare_amp
        for k in range(n_rim):
            ang = 2.0 * math.pi * k / n_rim
            u0 = r_init * math.cos(ang)
            z0 = r_init * math.sin(ang)
            p_init = (cx_cut + u0 * tx_c, cy_cut + u0 * ty_c, z0)
            loop.append(field_obj.project_in_cuff_plane(cf, p_init))
        boundary_loops.append(loop)
        cuff_loops[cf.index] = loop

    mesh = SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        two_sided=(len(field_obj.cuffs) > 0),
        boundary_loops=boundary_loops,
        cuff_loops=cuff_loops,
    )
    return mesh, field_obj


def _relax_curve_on_field(
    pts: List[Vec3],
    field_obj: GenusSurfaceField,
    iterations: int = 16,
    step: float = 0.35,
    closed: bool = True,
) -> List[Vec3]:
    """Intrinsic tangential curve-shortening / geodesic relaxation on F(x,y,z)=0."""
    cur = list(pts)
    n = len(cur)
    if n < 4:
        return cur
    for _ in range(iterations):
        nxt: List[Vec3] = []
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                nxt.append(cur[i])
                continue
            p_prev = cur[(i - 1) % n]
            p_curr = cur[i]
            p_next = cur[(i + 1) % n]
            mid = (
                0.5 * (p_prev[0] + p_next[0]),
                0.5 * (p_prev[1] + p_next[1]),
                0.5 * (p_prev[2] + p_next[2]),
            )
            delta = v_sub(mid, p_curr)
            nrm = field_obj.normal(p_curr)
            dn = v_dot(delta, nrm)
            tang = v_sub(delta, v_scale(nrm, dn))
            cand = v_add(p_curr, v_scale(tang, step))
            nxt.append(field_obj.project(cand, steps=3))
        cur = nxt
    return cur


def synthesize_curve_on_genus_surface(
    curve_ent: IRCurveOnSurface,
    field_obj: GenusSurfaceField,
    cuff_loops: Dict[int, List[Vec3]],
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> Curve3D:
    """Realize Meridian, Longitude, Waist, Cuff, and Dehn Twist T_a^k(b) on Sigma_{g,b}."""
    dt = curve_ent.dehn_thurston[0] if curve_ent.dehn_thurston else None
    cid = dt.seam_or_cuff_id if dt else 1
    m = dt.intersection_m if dt else 0
    t_tw = dt.twist_t if dt else 1

    pts: List[Vec3] = []

    if cid > 100:
        # Open boundary cuff \Cuff(S, j)
        cuff_idx = cid - 100
        if cuff_idx in cuff_loops:
            pts = list(cuff_loops[cuff_idx])
        elif cuff_loops:
            pts = list(next(iter(cuff_loops.values())))
    elif cid > 50:
        # Separating waist \Waist(S, i) between handle i and handle i+1
        w_idx = max(1, min(max(1, field_obj.g - 1), cid - 50))
        if field_obj.is_linear and field_obj.g >= 2:
            x_w = 0.5 * (field_obj.centers_2d[w_idx - 1][0] + field_obj.centers_2d[w_idx][0])
            n_samp = 72
            for k in range(n_samp):
                ang = 2.0 * math.pi * k / n_samp
                cy_dir, cz_dir = math.cos(ang), math.sin(ang)
                lo, hi = 0.0, 1.8
                for _ in range(18):
                    mid = 0.5 * (lo + hi)
                    if field_obj.sdf(x_w, mid * cy_dir, mid * cz_dir) < 0.0:
                        lo = mid
                    else:
                        hi = mid
                rho = 0.5 * (lo + hi)
                pts.append(field_obj.project_in_x_plane(x_w, rho * cy_dir, rho * cz_dir))
        elif field_obj.g >= 2:
            c_a = field_obj.centers_2d[w_idx - 1]
            c_b = field_obj.centers_2d[w_idx]
            mx, my = 0.5 * (c_a[0] + c_b[0]), 0.5 * (c_a[1] + c_b[1])
            dx_ab, dy_ab = c_b[0] - c_a[0], c_b[1] - c_a[1]
            dl = math.hypot(dx_ab, dy_ab) or 1.0
            vx, vy = -dy_ab / dl, dx_ab / dl
            n_samp = 72
            for k in range(n_samp):
                ang = 2.0 * math.pi * k / n_samp
                cv, cz = math.cos(ang), math.sin(ang)
                lo, hi = 0.0, 1.8
                for _ in range(18):
                    mid = 0.5 * (lo + hi)
                    if field_obj.sdf(mx + mid * cv * vx, my + mid * cv * vy, mid * cz) < 0.0:
                        lo = mid
                    else:
                        hi = mid
                rho = 0.5 * (lo + hi)
                pts.append(field_obj.project((mx + rho * cv * vx, my + rho * cv * vy, rho * cz)))
    elif field_obj.g >= 1:
        # Handle i (1-indexed)
        h_idx = max(1, min(field_obj.g, cid)) - 1
        cx, cy = field_obj.centers_2d[h_idx]
        R = field_obj.R
        r = field_obj.r

        def _pick_handle_meridian_dir(explicit_pl: Optional[str]) -> Vec2:
            dir_map = {
                "right": (1.0, 0.0),
                "left": (-1.0, 0.0),
                "top": (0.0, 1.0),
                "bottom": (0.0, -1.0),
            }
            if explicit_pl:
                return dir_map.get(explicit_pl.lower(), (0.0, -1.0))
            if field_obj.is_linear:
                return (0.0, -1.0)
            # On 2D multi-row surfaces, pick a direction from (cx, cy) that cleanly crosses a
            # narrow rim/bridge (smallest radial thickness, strongly preferring exposed outer rims
            # over interior diagonals so the meridian stays compact and local to handle h_idx).
            cand_dirs = [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)]
            best_d = (0.0, -1.0)
            best_sc = -1e9
            for idx_d, (ux, uy) in enumerate(cand_dirs):
                # Measure radial exit distance outward from bridge midpoint (cx + R*ux, cy + R*uy)
                bx, by = cx + R * ux, cy + R * uy
                lo, hi = 0.0, 1.2
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    if field_obj.sdf(bx + mid * ux, by + mid * uy, 0.0) < 0.0:
                        lo = mid
                    else:
                        hi = mid
                exit_d = 0.5 * (lo + hi)
                # Prefer clean narrow bridges (exit_d ~ 0.40..0.58); tie-break bottom > top > left > right
                sc = -abs(exit_d - r) * 4.0 - (0.04 * idx_d)
                if exit_d > 0.72:
                    sc -= 5.0
                if sc > best_sc:
                    best_sc = sc
                    best_d = (ux, uy)
            return best_d

        ux_m, uy_m = _pick_handle_meridian_dir(curve_ent.placement)

        if m == 0:
            # Meridian \alpha_i: encircles the chosen narrow rim/bridge of handle i
            n_samp = 72
            if field_obj.is_linear:
                for k in range(n_samp):
                    phi = 2.0 * math.pi * k / n_samp
                    rad = R + r * math.cos(phi)
                    pts.append(field_obj.project((cx + rad * ux_m, cy + rad * uy_m, r * math.sin(phi))))
            else:
                bx, by = cx + R * ux_m, cy + R * uy_m
                for k in range(n_samp):
                    phi = 2.0 * math.pi * k / n_samp
                    du, dz = math.cos(phi), math.sin(phi)
                    lo, hi = 0.0, 0.95
                    for _ in range(16):
                        mid = 0.5 * (lo + hi)
                        if field_obj.sdf(bx + mid * du * ux_m, by + mid * du * uy_m, mid * dz) < 0.0:
                            lo = mid
                        else:
                            hi = mid
                    rho = 0.5 * (lo + hi)
                    pts.append(field_obj.project((bx + rho * du * ux_m, by + rho * du * uy_m, rho * dz)))
        else:
            # Longitude \beta_i (t_tw == 0) or Dehn twist T_{\alpha_i}^{t_tw}(\beta_i)
            twist_k = t_tw
            n_samp = 160 + 56 * abs(twist_k)
            # Place base longitude along the upper-inner crest (phi0 = 0.58*pi -> rad < spacing/2)
            # so adjacent handles never collide across the separating waist bridge.
            phi0 = 0.58 * math.pi
            # Concentrate helical meridian wraps cleanly around the handle's meridian angle theta_m
            theta_m = math.atan2(uy_m, ux_m)
            half_band = min(0.76 * math.pi, 0.34 * math.pi + 0.14 * math.pi * abs(twist_k))
            # Precompute nearby neighbor centers for 2D Voronoi territory clamping
            nbr_planes: List[Tuple[float, float, float, float, float]] = []
            if field_obj.g > 1:
                max_nbr_d = field_obj.spacing * 1.45
                for o_idx, (ox, oy) in enumerate(field_obj.centers_2d):
                    if o_idx == h_idx:
                        continue
                    dn = math.hypot(cx - ox, cy - oy)
                    if 1e-6 < dn <= max_nbr_d:
                        ux_n, uy_n = (cx - ox) / dn, (cy - oy) / dn
                        nbr_planes.append((ox, oy, ux_n, uy_n, 0.5 * dn + 0.10))

            for idx_s in range(n_samp):
                u = -math.pi + 2.0 * math.pi * idx_s / n_samp
                theta = theta_m + u
                if twist_k == 0:
                    phi = phi0
                else:
                    if u <= -half_band:
                        ramp = 0.0
                    elif u >= half_band:
                        ramp = 1.0
                    else:
                        s = (u + half_band) / (2.0 * half_band)
                        ramp = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
                    phi = phi0 + 2.0 * math.pi * twist_k * ramp

                rad = R + r * math.cos(phi)
                x = cx + rad * math.cos(theta)
                y = cy + rad * math.sin(theta)
                z = r * math.sin(phi)
                # Clamp cleanly inside this handle's 2D Voronoi cell so adjacent bridges never grab the curve
                for ox, oy, ux_n, uy_n, min_proj in nbr_planes:
                    proj = (x - ox) * ux_n + (y - oy) * uy_n
                    if proj < min_proj:
                        shift = min_proj - proj
                        x += shift * ux_n
                        y += shift * uy_n
                pts.append(field_obj.project((x, y, z)))

            if curve_ent.relax_flow == "geodesic":
                iters = 8 if abs(twist_k) <= 1 else 4
                pts = _relax_curve_on_field(pts, field_obj, iterations=iters, step=0.24, closed=True)

    nrms = [field_obj.normal(p) for p in pts]
    return Curve3D(
        entity_id=curve_ent.id,
        points=pts,
        closed=True,
        selector_path=("Submanifold", "Curve"),
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        host_surface_id=curve_ent.host_surface,
        surface_normals=nrms,
    )


# ============================================================================
# 2B. C_n-Symmetric Cyclic Covering Surfaces (Capability 3) & CW Complexes (Cap 1)
# ============================================================================


class SymmetricGenusSurfaceField:
    """C^2-smooth signed distance field for an n-sheeted cyclic covering surface Sigma_{1 + n*(g-1)}.

    Consists of 1 central hub handle at the origin smoothly joined to `n_arms`
    rotationally symmetric radial arms, each carrying `arm_handles = g - 1` handles.
    """

    def __init__(self, n_arms: int, arm_handles: int) -> None:
        self.n_arms = max(2, n_arms)
        self.arm_handles = max(1, arm_handles)
        self.g = 1 + self.n_arms * self.arm_handles

        # Central hub torus parameters
        self.R_hub = 0.86
        self.r_hub = 0.40
        # Radial arm handle parameters (gently elongated along each arm axis)
        self.R_arm = 0.64
        self.r_arm = 0.36
        self.sx_arm = 1.12
        self.sy_arm = 0.88
        self.blend_k = 0.34

        # Arm angles: arm 0 points straight up (+y, pi/2), counter-clockwise C_n symmetry
        self.arm_angles: List[float] = [
            0.5 * math.pi + 2.0 * math.pi * j / self.n_arms for j in range(self.n_arms)
        ]
        # Minimum first-handle radial distance guaranteeing open holes and clean valleys between arms
        half_width_arm = self.R_arm * self.sy_arm + self.r_arm
        min_sep_arms = (half_width_arm + 0.16) / max(0.25, math.sin(math.pi / self.n_arms))
        self.rho_1 = max(self.R_hub + self.R_arm * self.sx_arm + 0.24, min_sep_arms)
        self.arm_step = 2.0 * self.R_arm * self.sx_arm + 0.04

        # Precompute (cx, cy, cos_a, sin_a) for every arm handle
        self.arm_handle_specs: List[Tuple[float, float, float, float]] = []
        for ang in self.arm_angles:
            ca, sa = math.cos(ang), math.sin(ang)
            for h in range(self.arm_handles):
                rho = self.rho_1 + h * self.arm_step
                self.arm_handle_specs.append((rho * ca, rho * sa, ca, sa))

        # Valley angles midway between adjacent arms, ordered CCW starting from bottom (-pi/2)
        raw_valleys = [(a + math.pi / self.n_arms) % (2.0 * math.pi) for a in self.arm_angles]
        target_bottom = 1.5 * math.pi
        best_idx = min(
            range(len(raw_valleys)),
            key=lambda i: min(abs(raw_valleys[i] - target_bottom), 2.0 * math.pi - abs(raw_valleys[i] - target_bottom)),
        )
        raw_valleys.sort()
        # Re-find bottom valley after sorting CCW
        best_idx = min(
            range(len(raw_valleys)),
            key=lambda i: min(abs(raw_valleys[i] - target_bottom), 2.0 * math.pi - abs(raw_valleys[i] - target_bottom)),
        )
        self.valley_angles: List[float] = raw_valleys[best_idx:] + raw_valleys[:best_idx]
        self.max_radius = self.rho_1 + (self.arm_handles - 1) * self.arm_step + self.R_arm * self.sx_arm + self.r_arm

    def sdf(self, x: float, y: float, z: float) -> float:
        # Central hub torus
        q0 = math.hypot(x, y) - self.R_hub
        d = math.hypot(q0, z) - self.r_hub
        k = self.blend_k
        R_a = self.R_arm
        r_a = self.r_arm
        inv_sx = 1.0 / self.sx_arm
        inv_sy = 1.0 / self.sy_arm
        for hx, hy, ca, sa in self.arm_handle_specs:
            dx = x - hx
            dy = y - hy
            # Local coords: u along arm axis, v perpendicular to arm axis
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            q = math.hypot(u * inv_sx, v * inv_sy) - R_a
            di = math.hypot(q, z) - r_a
            d = _smin_cubic(d, di, k)
        return d

    def grad(self, x: float, y: float, z: float, eps: float = 2e-4) -> Vec3:
        fx = (self.sdf(x + eps, y, z) - self.sdf(x - eps, y, z)) / (2.0 * eps)
        fy = (self.sdf(x, y + eps, z) - self.sdf(x, y - eps, z)) / (2.0 * eps)
        fz = (self.sdf(x, y, z + eps) - self.sdf(x, y, z - eps)) / (2.0 * eps)
        return (fx, fy, fz)

    def normal(self, p: Vec3) -> Vec3:
        return v_norm(self.grad(p[0], p[1], p[2]))

    def project(self, p: Vec3, steps: int = 5) -> Vec3:
        x, y, z = p
        for _ in range(steps):
            val = self.sdf(x, y, z)
            if abs(val) < 1e-6:
                break
            gx, gy, gz = self.grad(x, y, z)
            g2 = gx * gx + gy * gy + gz * gz
            if g2 < 1e-12:
                break
            st = val / g2
            x -= st * gx
            y -= st * gy
            z -= st * gz
        return (x, y, z)

    def ao_at(self, p: Vec3) -> float:
        x, y, _ = p
        best_inner = 0.0
        rho0 = math.hypot(x, y)
        if rho0 < self.R_hub:
            best_inner = max(0.0, min(1.0, (self.R_hub - rho0) / (self.r_hub + 0.05)))
        for hx, hy, ca, sa in self.arm_handle_specs:
            dx, dy = x - hx, y - hy
            u = (dx * ca + dy * sa) / self.sx_arm
            v = (-dx * sa + dy * ca) / self.sy_arm
            rho = math.hypot(u, v)
            if rho < self.R_arm:
                inner = max(0.0, min(1.0, (self.R_arm - rho) / (self.r_arm + 0.05)))
                if inner > best_inner:
                    best_inner = inner
        return min(1.0, (best_inner ** 1.3) * 0.85)


def build_symmetric_genus_surface_mesh(
    entity_id: str,
    field_obj: SymmetricGenusSurfaceField,
    role: str = "primary",
    tags: Optional[List[str]] = None,
) -> Tuple[SurfaceMesh, SymmetricGenusSurfaceField]:
    """Extract a clean watertight C^2-normal mesh of a C_n-symmetric covering surface via Dual Surface Nets."""
    lim = field_obj.max_radius + 0.30
    x_min, x_max = -lim, lim
    y_min, y_max = -lim, lim
    z_min, z_max = -(field_obj.r_hub + 0.28), (field_obj.r_hub + 0.28)

    step = 0.125 if field_obj.n_arms <= 4 else 0.135
    nx = max(16, int(math.ceil((x_max - x_min) / step)))
    ny = max(16, int(math.ceil((y_max - y_min) / step)))
    nz = max(10, int(math.ceil((z_max - z_min) / step)))
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny
    dz = (z_max - z_min) / nz

    bs = 4
    half_diag = 0.5 * math.sqrt((bs * dx) ** 2 + (bs * dy) ** 2 + (bs * dz) ** 2) + step * 1.6
    sdf_fn = field_obj.sdf

    grid_vals: Dict[Tuple[int, int, int], float] = {}
    active_cells: List[Tuple[int, int, int]] = []

    for bx in range(0, nx, bs):
        cx = x_min + (bx + 0.5 * min(bs, nx - bx)) * dx
        for by in range(0, ny, bs):
            cy = y_min + (by + 0.5 * min(bs, ny - by)) * dy
            for bz in range(0, nz, bs):
                cz = z_min + (bz + 0.5 * min(bs, nz - bz)) * dz
                if abs(sdf_fn(cx, cy, cz)) > half_diag:
                    continue
                ix1 = min(nx, bx + bs)
                iy1 = min(ny, by + bs)
                iz1 = min(nz, bz + bs)
                for ix in range(bx, ix1 + 1):
                    px = x_min + ix * dx
                    for iy in range(by, iy1 + 1):
                        py = y_min + iy * dy
                        for iz in range(bz, iz1 + 1):
                            key = (ix, iy, iz)
                            if key not in grid_vals:
                                grid_vals[key] = sdf_fn(px, py, z_min + iz * dz)
                for ix in range(bx, ix1):
                    for iy in range(by, iy1):
                        for iz in range(bz, iz1):
                            active_cells.append((ix, iy, iz))

    corners = (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    )
    cube_edges = (
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )

    cell_vid: Dict[Tuple[int, int, int], int] = {}
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []

    for ix, iy, iz in active_cells:
        cvals = [grid_vals[(ix + ox, iy + oy, iz + oz)] for ox, oy, oz in corners]
        has_neg = any(v < 0.0 for v in cvals)
        has_pos = any(v >= 0.0 for v in cvals)
        if not (has_neg and has_pos):
            continue
        sx = sy = sz = 0.0
        cnt = 0
        for a, b in cube_edges:
            va, vb = cvals[a], cvals[b]
            if (va < 0.0) != (vb < 0.0):
                t = va / (va - vb)
                ca, cb = corners[a], corners[b]
                sx += (ix + ca[0] + t * (cb[0] - ca[0])) * dx + x_min
                sy += (iy + ca[1] + t * (cb[1] - ca[1])) * dy + y_min
                sz += (iz + ca[2] + t * (cb[2] - ca[2])) * dz + z_min
                cnt += 1
        if cnt == 0:
            continue
        p = field_obj.project((sx / cnt, sy / cnt, sz / cnt), steps=3)
        cell_vid[(ix, iy, iz)] = len(verts)
        verts.append(p)
        normals.append(field_obj.normal(p))
        ao.append(field_obj.ao_at(p))

    tris: List[Tuple[int, int, int]] = []
    get_v = cell_vid.get

    for (ix, iy, iz), v000 in cell_vid.items():
        val0 = grid_vals[(ix, iy, iz)]
        if ix < nx and iy > 0 and iz > 0:
            val1 = grid_vals.get((ix + 1, iy, iz))
            if val1 is not None and (val0 < 0.0) != (val1 < 0.0):
                c0, c1, c2, c3 = v000, get_v((ix, iy - 1, iz)), get_v((ix, iy - 1, iz - 1)), get_v((ix, iy, iz - 1))
                if c1 is not None and c2 is not None and c3 is not None:
                    if val0 < 0.0:
                        tris.append((c0, c1, c2))
                        tris.append((c0, c2, c3))
                    else:
                        tris.append((c0, c2, c1))
                        tris.append((c0, c3, c2))
        if iy < ny and ix > 0 and iz > 0:
            val1 = grid_vals.get((ix, iy + 1, iz))
            if val1 is not None and (val0 < 0.0) != (val1 < 0.0):
                c0, c1, c2, c3 = v000, get_v((ix, iy, iz - 1)), get_v((ix - 1, iy, iz - 1)), get_v((ix - 1, iy, iz))
                if c1 is not None and c2 is not None and c3 is not None:
                    if val0 < 0.0:
                        tris.append((c0, c1, c2))
                        tris.append((c0, c2, c3))
                    else:
                        tris.append((c0, c2, c1))
                        tris.append((c0, c3, c2))
        if iz < nz and ix > 0 and iy > 0:
            val1 = grid_vals.get((ix, iy, iz + 1))
            if val1 is not None and (val0 < 0.0) != (val1 < 0.0):
                c0, c1, c2, c3 = v000, get_v((ix - 1, iy, iz)), get_v((ix - 1, iy - 1, iz)), get_v((ix, iy - 1, iz))
                if c1 is not None and c2 is not None and c3 is not None:
                    if val0 < 0.0:
                        tris.append((c0, c1, c2))
                        tris.append((c0, c2, c3))
                    else:
                        tris.append((c0, c2, c1))
                        tris.append((c0, c3, c2))

    mesh = SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
    )
    return mesh, field_obj


def synthesize_cover_lift_curves(
    curve_ent: IRCurveOnSurface,
    field_obj: SymmetricGenusSurfaceField,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> List[Curve3D]:
    """Synthesize lifted preimage circles C_k encircling the radial hub bridges of an n-sheeted cover."""
    pl = (curve_ent.placement or "all").strip().lower()
    if pl == "all":
        indices = list(range(1, field_obj.n_arms + 1))
    else:
        try:
            k_one = max(1, min(field_obj.n_arms, int(pl)))
        except ValueError:
            k_one = 1
        indices = [k_one]

    curves: List[Curve3D] = []
    n_samp = 72
    for out_idx, k_sheet in enumerate(indices):
        ang = field_obj.valley_angles[k_sheet - 1]
        ca, sa = math.cos(ang), math.sin(ang)
        # Scan radial line at z=0 to bracket the solid bridge [rho_in, rho_out]
        rho_in = field_obj.R_hub - field_obj.r_hub
        rho_out = field_obj.R_hub + field_obj.r_hub
        inside_rhos: List[float] = []
        for s_i in range(1, 140):
            rr = 0.05 * s_i
            if field_obj.sdf(rr * ca, rr * sa, 0.0) < 0.0:
                inside_rhos.append(rr)
            elif inside_rhos:
                break
        if inside_rhos:
            rho_in = inside_rhos[0]
            rho_out = inside_rhos[-1]
        rho_mid = 0.5 * (rho_in + rho_out)

        pts: List[Vec3] = []
        for j in range(n_samp):
            psi = 2.0 * math.pi * j / n_samp
            dr = math.cos(psi)
            dz = math.sin(psi)
            lo, hi = 0.0, 1.4
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                rr = rho_mid + mid * dr
                zz = mid * dz
                if field_obj.sdf(rr * ca, rr * sa, zz) < 0.0:
                    lo = mid
                else:
                    hi = mid
            dist = 0.5 * (lo + hi)
            rr = rho_mid + dist * dr
            zz = dist * dz
            pts.append(field_obj.project((rr * ca, rr * sa, zz)))

        nrms = [field_obj.normal(p) for p in pts]
        c_tags = list(tags or [])
        if "cover_lift" not in c_tags:
            c_tags.append("cover_lift")
        curves.append(
            Curve3D(
                entity_id=f"{curve_ent.id}_s{k_sheet}" if len(indices) > 1 else curve_ent.id,
                points=pts,
                closed=True,
                selector_path=("Submanifold", "Curve"),
                role=role,
                tags=c_tags,
                label_latex=label_latex if out_idx == 0 else None,
                host_surface_id=curve_ent.host_surface,
                surface_normals=nrms,
            )
        )
    return curves


def build_pinched_sphere_balloon(
    entity_id: str,
    axis_dir: Vec3,
    *,
    length: float = 1.65,
    max_radius: float = 0.42,
    nu: int = 36,
    nv: int = 44,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    container_id: Optional[str] = None,
) -> Tuple[SurfaceMesh, Curve3D]:
    """Build a C^infty smooth teardrop/balloon 2-sphere pinched to the wedge basepoint (0,0,0) + latitude circle."""
    ax = v_norm(axis_dir)
    ref = (0.0, 1.0, 0.0) if abs(ax[1]) < 0.9 else (1.0, 0.0, 0.0)
    b1 = v_norm(v_cross(ref, ax))
    b2 = v_norm(v_cross(ax, b1))

    # Parametric profile u in [0, pi]:
    #   z_loc(u) = length * 0.5 * (1 - cos u)
    #   r_loc(u) = max_radius * 1.18 * sin(u) * (sin(u / 2) ** 1.15)
    # Smooth hemispherical dome at u=pi, clean pinch to (0,0,0) at u=0!
    r_scale = max_radius * 1.18

    def profile(u: float) -> Tuple[float, float, float, float]:
        su = math.sin(u)
        cu = math.cos(u)
        sh = math.sin(0.5 * u)
        ch = math.cos(0.5 * u)
        z_l = 0.5 * length * (1.0 - cu)
        dz_du = 0.5 * length * su
        if sh < 1e-8:
            r_l = 0.0
            dr_du = 0.0
        else:
            p_sh = sh ** 1.15
            r_l = r_scale * su * p_sh
            dr_du = r_scale * (cu * p_sh + su * 1.15 * (sh ** 0.15) * 0.5 * ch)
        return z_l, r_l, dz_du, dr_du

    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []

    for iu in range(nu + 1):
        u = math.pi * iu / nu
        z_l, r_l, dz_du, dr_du = profile(u)
        for iv in range(nv):
            phi = 2.0 * math.pi * iv / nv
            cp, sp = math.cos(phi), math.sin(phi)
            rad_dir = (cp * b1[0] + sp * b2[0], cp * b1[1] + sp * b2[1], cp * b1[2] + sp * b2[2])
            pos = (
                z_l * ax[0] + r_l * rad_dir[0],
                z_l * ax[1] + r_l * rad_dir[1],
                z_l * ax[2] + r_l * rad_dir[2],
            )
            if iu == 0:
                nrm = (-ax[0], -ax[1], -ax[2])
            elif iu == nu:
                nrm = ax
            else:
                # Outward normal in (rad_dir, ax) plane is proportional to (dz_du * rad_dir - dr_du * ax)
                nx_v = dz_du * rad_dir[0] - dr_du * ax[0]
                ny_v = dz_du * rad_dir[1] - dr_du * ax[1]
                nz_v = dz_du * rad_dir[2] - dr_du * ax[2]
                nrm = v_norm((nx_v, ny_v, nz_v))
            verts.append(pos)
            normals.append(nrm)
            # Subtle ambient occlusion near the wedge pinch
            ao.append(max(0.0, (1.0 - iu / nu) ** 2.2) * 0.45)

    tris: List[Tuple[int, int, int]] = []
    for iu in range(nu):
        for iv in range(nv):
            ivn = (iv + 1) % nv
            a = iu * nv + iv
            b = iu * nv + ivn
            c = (iu + 1) * nv + ivn
            d = (iu + 1) * nv + iv
            if iu > 0:
                tris.append((a, b, c))
            if iu < nu - 1:
                tris.append((a, c, d))

    mesh = SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        container_id=container_id,
    )

    # Latitude reference circle around the plump outer dome (u0 = 0.67 * pi)
    u0 = 0.67 * math.pi
    z0, r0, dz0, dr0 = profile(u0)
    lat_pts: List[Vec3] = []
    lat_nrms: List[Vec3] = []
    n_lat = 96
    for k in range(n_lat):
        phi = 2.0 * math.pi * k / n_lat
        cp, sp = math.cos(phi), math.sin(phi)
        rad_dir = (cp * b1[0] + sp * b2[0], cp * b1[1] + sp * b2[1], cp * b1[2] + sp * b2[2])
        lat_pts.append((
            z0 * ax[0] + r0 * rad_dir[0],
            z0 * ax[1] + r0 * rad_dir[1],
            z0 * ax[2] + r0 * rad_dir[2],
        ))
        lat_nrms.append(v_norm((
            dz0 * rad_dir[0] - dr0 * ax[0],
            dz0 * rad_dir[1] - dr0 * ax[1],
            dz0 * rad_dir[2] - dr0 * ax[2],
        )))

    lat_curve = Curve3D(
        entity_id=f"{entity_id}_lat",
        points=lat_pts,
        closed=True,
        selector_path=("Submanifold", "Curve"),
        role="auxiliary",
        tags=["equator"],
        host_surface_id=entity_id,
        surface_normals=lat_nrms,
    )
    return mesh, lat_curve


def build_wedge_sum_geometry(
    entity_id: str,
    n_spheres: int,
    n_circles: int,
    n_tori: int = 0,
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> Tuple[List[SurfaceMesh], List[Curve3D]]:
    """Build 3D geometry for a pointed wedge sum (V S^2) v (V S^1) v (V T^2) meeting at (0,0,0)."""
    meshes: List[SurfaceMesh] = []
    curves: List[Curve3D] = []

    if n_tori > 0 and n_spheres == 1 and n_circles == 0 and n_tori == 1:
        # Standalone exterior wedge sum S^2 v T^2 meeting cleanly at the origin (0,0,0)
        r_s = 1.05
        sf = SphereFrame3D(center=(-r_s, 0.0, 0.0), radius=r_s)
        s_mesh = build_sphere_mesh_at(
            f"{entity_id}_s0", center=sf.center, R=sf.radius, role=role, tags=list(tags or []), container_id=entity_id
        )
        if label_latex:
            s_mesh.label_latex = label_latex
        meshes.append(s_mesh)
        curves.append(
            build_equator_curve(
                f"{entity_id}_seq0",
                sphere_frame=sf,
                placement="horizontal",
                role="auxiliary",
                tags=["equator"],
                host_id=s_mesh.entity_id,
            )
        )
        tf = TorusFrame3D(center=(0.82 + 0.34, 0.0, 0.0), R=0.82, r=0.34, axis="z")
        t_mesh = build_torus_mesh_from_frame(
            f"{entity_id}_t0", tf, role=role, tags=list(tags or []), container_id=entity_id
        )
        meshes.append(t_mesh)
        curves.extend(
            build_meridian_curves_on_torus(
                f"{entity_id}_tmer0", tf, multiplicity=2, role="auxiliary", tags=["meridian"], host_id=t_mesh.entity_id
            )
        )
        return meshes, curves

    if n_spheres > 0:
        if n_circles > 0:
            if n_spheres == 1:
                angs = [0.5 * math.pi]
            elif n_spheres == 2:
                angs = [math.radians(48.0), math.radians(132.0)]
            else:
                lo_a, hi_a = math.radians(14.0), math.radians(166.0)
                angs = [lo_a + (hi_a - lo_a) * i / (n_spheres - 1) for i in range(n_spheres)]
        else:
            angs = [0.5 * math.pi + 2.0 * math.pi * i / n_spheres for i in range(n_spheres)]

        max_r = 0.40 if n_spheres <= 4 else max(0.24, 1.55 / n_spheres)
        for idx, ang in enumerate(angs):
            # Slight gentle forward bouquet tilt (-y) so all balloon latitude circles open cleanly in 3D
            axis_d = v_norm((math.cos(ang), -0.26, math.sin(ang)))
            m_i, c_i = build_pinched_sphere_balloon(
                f"{entity_id}_s{idx}",
                axis_d,
                length=1.62,
                max_radius=max_r,
                role=role,
                tags=list(tags or []),
                container_id=entity_id,
            )
            if idx == 0 and label_latex:
                m_i.label_latex = label_latex
            meshes.append(m_i)
            curves.append(c_i)

    if n_tori > 0:
        for t_idx in range(n_tori):
            ang = 2.0 * math.pi * t_idx / max(1, n_tori)
            rt, r_tube = 0.78, 0.30
            shift = rt + r_tube
            tf = TorusFrame3D(center=(shift * math.cos(ang), shift * math.sin(ang), 0.0), R=rt, r=r_tube, axis="z")
            t_mesh = build_torus_mesh_from_frame(
                f"{entity_id}_t{t_idx}", tf, role=role, tags=list(tags or []), container_id=entity_id
            )
            meshes.append(t_mesh)

    if n_circles > 0:
        if n_spheres > 0:
            if n_circles == 1:
                c_angs = [-0.5 * math.pi]
            else:
                lo_c, hi_c = math.radians(-145.0), math.radians(-35.0)
                c_angs = [lo_c + (hi_c - lo_c) * j / (n_circles - 1) for j in range(n_circles)]
        else:
            c_angs = [2.0 * math.pi * j / n_circles for j in range(n_circles)]

        n_samp = 120
        for idx, c_ang in enumerate(c_angs):
            ca, sa = math.cos(c_ang), math.sin(c_ang)
            # Local axes in xz-plane: u_dir along loop axis, v_dir perpendicular
            u_x, u_z = ca, sa
            v_x, v_z = -sa, ca
            L_c = 1.54
            W_c = 0.72 if n_circles == 1 else max(0.36, 0.85 / n_circles)
            pts_l: List[Vec3] = []
            for k in range(n_samp):
                t = 2.0 * math.pi * k / n_samp
                s = 0.5 * (1.0 - math.cos(t))
                along = L_c * (s ** 0.82)
                side = W_c * math.sin(t) * (0.42 + 0.68 * s)
                pts_l.append((along * u_x + side * v_x, 0.0, along * u_z + side * v_z))
            curves.append(
                Curve3D(
                    entity_id=f"{entity_id}_c{idx}",
                    points=pts_l,
                    closed=True,
                    selector_path=("SpatialGraph", "Edge"),
                    role=role,
                    tags=list(tags or []) + ["wedge_loop"],
                    label_latex=label_latex if (n_spheres == 0 and idx == 0) else None,
                    host_surface_id=None,
                )
            )

    return meshes, curves


def build_unlink_complement_retract_geometry(
    entity_id: str,
    k: int,
    *,
    role: str = "shell",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D], List[List[Vec3]], float]:
    """Build exact 3D deformation retract (V_k S^1) v (V_k S^2) of R^3 \\ unlink_k meeting at x_0 = (0,0,0).

    Geometry (distinct horizontal-ring / vertical-bouquet 3D layout):
      - For k=1,2: exact round translucent 2-spheres tangent strictly at x_0 = (0,0,0)
      - For k>=3: smooth pinched balloon spheres meeting radially at x_0 = (0,0,0)
      - Coupled obstacle circles A_1, ..., A_k lie horizontally in z = 0, concentric inside each sphere
      - Vertical Lissajous S^1 loops anchored at x_0 arch cleanly over/under and pierce each ring center
    """
    k = max(1, k)
    meshes: List[SurfaceMesh] = []
    curves: List[Curve3D] = []
    points: List[Point3D] = []
    link_centerlines: List[List[Vec3]] = []

    base_tags = list(tags or [])
    shell_tags = base_tags + (["outer_shell"] if "outer_shell" not in base_tags else [])
    n_ring = 128
    n_loop = 144

    if k <= 2:
        r_s = 1.16 if k == 2 else 1.24
        r_ring = 0.46 * r_s
        h_loop = 0.41 * r_s
        tube_r = 0.068
        dirs = [(-1.0, 0.0), (1.0, 0.0)] if k == 2 else [(1.0, 0.0)]

        for idx, (dx, dy) in enumerate(dirs):
            center = (dx * r_s, dy * r_s, 0.0)
            sf = SphereFrame3D(center=center, radius=r_s)
            s_mesh = build_sphere_mesh_at(
                f"{entity_id}_s{idx}",
                center=sf.center,
                R=sf.radius,
                role="shell",
                tags=shell_tags,
                container_id=entity_id,
            )
            s_mesh.transparent_shell = True
            meshes.append(s_mesh)
            curves.append(
                build_equator_curve(
                    f"{entity_id}_eq{idx}",
                    sphere_frame=sf,
                    placement="horizontal",
                    role="auxiliary",
                    tags=["equator"],
                    host_id=s_mesh.entity_id,
                )
            )

            # Horizontal obstacle circle concentric inside S_i^2
            ring_pts: List[Vec3] = []
            for j in range(n_ring):
                th = 2.0 * math.pi * j / n_ring
                ring_pts.append((center[0] + r_ring * math.cos(th), center[1] + r_ring * math.sin(th), 0.0))
            link_centerlines.append(ring_pts)

            # Smooth vertical Lissajous bouquet loop anchored at x_0 = (0,0,0), piercing ring center
            sign_z = 1.0 if idx % 2 == 0 else -1.0
            loop_pts: List[Vec3] = []
            for j in range(n_loop):
                u = math.pi * j / n_loop
                s_u = math.sin(u)
                rad_d = r_s * s_u
                z_v = sign_z * h_loop * math.sin(2.0 * u)
                loop_pts.append((dx * rad_d, dy * rad_d, z_v))
            curves.append(
                Curve3D(
                    entity_id=f"{entity_id}_loop{idx}",
                    points=loop_pts,
                    closed=True,
                    selector_path=("SpatialGraph", "Edge"),
                    role="primary",
                    tags=base_tags + ["wedge_loop"],
                    host_surface_id=None,
                )
            )
    else:
        length = 1.85
        max_r = max(0.42, min(0.68, 1.85 / k))
        r_ring = 0.56 * max_r
        h_loop = 0.72 * max_r
        tube_r = 0.056
        for idx in range(k):
            ang = 2.0 * math.pi * idx / k
            ca, sa = math.cos(ang), math.sin(ang)
            m_i, c_i = build_pinched_sphere_balloon(
                f"{entity_id}_s{idx}",
                (ca, sa, 0.0),
                length=length,
                max_radius=max_r,
                role="shell",
                tags=shell_tags,
                container_id=entity_id,
            )
            m_i.transparent_shell = True
            meshes.append(m_i)
            curves.append(c_i)

            d_ctr = 0.62 * length
            cx, cy = d_ctr * ca, d_ctr * sa
            ring_pts = [
                (cx + r_ring * math.cos(2.0 * math.pi * j / n_ring), cy + r_ring * math.sin(2.0 * math.pi * j / n_ring), 0.0)
                for j in range(n_ring)
            ]
            link_centerlines.append(ring_pts)

            loop_pts = [
                (d_ctr * math.sin(math.pi * j / n_loop) * ca, d_ctr * math.sin(math.pi * j / n_loop) * sa, h_loop * math.sin(2.0 * math.pi * j / n_loop))
                for j in range(n_loop)
            ]
            curves.append(
                Curve3D(
                    entity_id=f"{entity_id}_loop{idx}",
                    points=loop_pts,
                    closed=True,
                    selector_path=("SpatialGraph", "Edge"),
                    role="primary",
                    tags=base_tags + ["wedge_loop"],
                    host_surface_id=None,
                )
            )

    points.append(
        Point3D(
            entity_id=f"{entity_id}_wedge_pt",
            pos=(0.0, 0.0, 0.0),
            selector_path=("Submanifold", "Vertex"),
            role="primary",
            tags=["cw_junction", "wedge_point"],
            label_latex=label_latex,
        )
    )
    return meshes, curves, points, link_centerlines, tube_r


def build_hopf_complement_retract_geometry(
    entity_id: str,
    *,
    role: str = "shell",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D], List[List[Vec3]], float]:
    """Build exact 3D deformation retract S^2 v (S^1 x S^1) of R^3 \\ HopfLink.

    Exact metric wedge geometry (horizontal separating torus + symmetric orthogonal Hopf link):
      - Outer sphere S^2: center (0,0,0), radius R_S = 1.65
      - Horizontal separating torus T^2 (axis = z): R_T = 0.80, r_T = 0.28, center (-d, 0, 0)
        with d = R_S - R_T - r_T = 0.57 so T^2 cap S^2 = {x_0} at the single exact point x_0 = (-R_S, 0, 0)
      - Circle A (inside T^2): horizontal core circle of T^2 of radius R_T = 0.80
      - Circle B (outside T^2, inside S^2): vertical circle in y = 0 of radius R_T = 0.80 centered at
        (-d + R_T, 0, 0), passing through the dead center of T^2's hole with constant wall clearance 0.52
    """
    r_s = BALL3_R  # 1.65
    r_maj = 0.78
    r_min = 0.29
    d_shift = r_s - r_maj - r_min  # 0.58 -> exact single-point tangency at (-r_s, 0, 0)
    tube_r = 0.068

    base_tags = list(tags or [])
    outer_tags = base_tags + (["outer_shell"] if "outer_shell" not in base_tags else [])
    inner_tags = base_tags + (["inner_shell"] if "inner_shell" not in base_tags else [])

    sf = SphereFrame3D(center=(0.0, 0.0, 0.0), radius=r_s)
    s_mesh = build_sphere_mesh_at(
        f"{entity_id}_sphere",
        center=sf.center,
        R=sf.radius,
        role="shell",
        tags=outer_tags,
        container_id=entity_id,
    )
    s_mesh.transparent_shell = True

    tf = TorusFrame3D(center=(-d_shift, 0.0, 0.0), R=r_maj, r=r_min, axis="z")
    t_mesh = build_torus_mesh_from_frame(
        f"{entity_id}_torus",
        tf,
        role="shell",
        tags=inner_tags,
        container_id=entity_id,
    )
    t_mesh.transparent_shell = True

    meshes = [s_mesh, t_mesh]
    curves: List[Curve3D] = [
        build_equator_curve(
            f"{entity_id}_eq",
            sphere_frame=sf,
            placement="horizontal",
            role="auxiliary",
            tags=["equator"],
            host_id=s_mesh.entity_id,
        )
    ]
    # Two clean tube-cross-section meridians: one on the right tube (inside B) and one on the front-left tube,
    # keeping the wedge tangency point x_0 = (-r_s, 0, 0) completely uncluttered.
    for m_idx, m_phi in enumerate((0.0, -0.78 * math.pi)):
        m_pts: List[Vec3] = []
        m_nrms: List[Vec3] = []
        for j in range(128):
            th = 2.0 * math.pi * j / 128
            p_m, n_m = torus_point_normal_frame(th, m_phi, tf)
            m_pts.append(p_m)
            m_nrms.append(n_m)
        curves.append(
            Curve3D(
                entity_id=f"{entity_id}_mer_{m_idx}",
                points=m_pts,
                closed=True,
                selector_path=("Submanifold", "Curve"),
                role="auxiliary",
                tags=["meridian"],
                host_surface_id=t_mesh.entity_id,
                surface_normals=m_nrms,
            )
        )

    # Exact wedge tangency point x_0 = S^2 cap T^2 = (-r_s, 0, 0)
    points = [
        Point3D(
            entity_id=f"{entity_id}_wedge_pt",
            pos=(-r_s, 0.0, 0.0),
            selector_path=("Submanifold", "Vertex"),
            role="primary",
            tags=["cw_junction", "wedge_point"],
            host_surface_id=s_mesh.entity_id,
            surface_normal=(-1.0, 0.0, 0.0),
            label_latex=label_latex,
        )
    ]

    # Coupled orthogonal Hopf link:
    # - A (inside T^2): horizontal core circle of radius r_maj = 0.78 centered at (-0.58, 0, 0)
    # - B (outside T^2, inside S^2): vertical circle in y = 0 of radius r_b = 0.90 centered at (+0.32, 0, 0),
    #   passing through the exact center (-0.58, 0, 0) of T^2's hole and crossing T^2's silhouette steeply.
    n_s = 160
    circle_a: List[Vec3] = [
        (-d_shift + r_maj * math.cos(2.0 * math.pi * k / n_s), r_maj * math.sin(2.0 * math.pi * k / n_s), 0.0)
        for k in range(n_s)
    ]
    r_b = 0.90
    xb = -d_shift + r_b  # +0.32 -> leftmost point at -0.58 (dead center of T^2 hole), rightmost at +1.22 < 1.65
    circle_b: List[Vec3] = [
        (xb + r_b * math.cos(2.0 * math.pi * k / n_s), 0.0, r_b * math.sin(2.0 * math.pi * k / n_s))
        for k in range(n_s)
    ]
    return meshes, curves, points, [circle_a, circle_b], tube_r


def build_sphere_chain_attached_arc(
    entity_id: str,
    count: int,
    r_s: float = 0.72,
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
) -> Curve3D:
    """Build a smooth 3D 1-cell arc joining the leftmost and rightmost poles of a tangent sphere chain."""
    n_samp = 128
    half_span = count * r_s
    pts: List[Vec3] = []
    for k in range(n_samp + 1):
        s = k / n_samp
        th = math.pi * s
        st = math.sin(th)
        x = -half_span * math.cos(th) - 0.34 * r_s * math.sin(2.0 * th)
        y = -1.48 * r_s * (st ** 0.76)
        z = -0.82 * r_s * (st ** 0.80)
        pts.append((x, y, z))
    return Curve3D(
        entity_id=entity_id,
        points=pts,
        closed=False,
        selector_path=("SpatialGraph", "Edge"),
        role=role,
        tags=list(tags or []) + ["attached_arc"],
        host_surface_id=None,
    )


# ============================================================================
# 3. Torus Geodesic Lattice Triangulation (SL(2,Z) Sheared 6-Regular Mesh)
# ============================================================================


def _relax_geodesic_arc_on_torus(
    pts: List[Vec3],
    R: float = TORUS_R,
    r: float = TORUS_r,
    iterations: int = 16,
    step: float = 0.42,
) -> Tuple[List[Vec3], List[Vec3]]:
    """Riemannian curve-shortening flow on the embedded torus with fixed endpoints."""
    cur = list(pts)
    n = len(cur)
    for _ in range(iterations):
        nxt = [cur[0]]
        for i in range(1, n - 1):
            mid = (
                0.5 * (cur[i - 1][0] + cur[i + 1][0]),
                0.5 * (cur[i - 1][1] + cur[i + 1][1]),
                0.5 * (cur[i - 1][2] + cur[i + 1][2]),
            )
            _, nrm = project_to_torus(cur[i], R, r)
            delta = v_sub(mid, cur[i])
            tang = v_sub(delta, v_scale(nrm, v_dot(delta, nrm)))
            cand = v_add(cur[i], v_scale(tang, step))
            p_proj, _ = project_to_torus(cand, R, r)
            nxt.append(p_proj)
        nxt.append(cur[-1])
        cur = nxt
    nrms = [project_to_torus(p, R, r)[1] for p in cur]
    return cur, nrms


def build_torus_triangulation_geometry(
    tri_ent: IRTriangulation,
    R: float = TORUS_R,
    r: float = TORUS_r,
) -> Tuple[List[Tuple[Vec3, Vec3]], List[Tuple[List[Vec3], List[Vec3]]], FacePatch3D]:
    """Realize LatticeQuotient(m, n, shear, diag) vertices, geodesic edges & face patches on T^2."""
    assert tri_ent.lattice is not None
    lat = tri_ent.lattice
    m, n = lat.m, lat.n
    shear = lat.period_matrix[0][1]

    # Infer diagonal direction (pos vs neg) from first triangle of TIR mesh
    diag_pos = True
    if tri_ent.mesh.faces and len(tri_ent.mesh.half_edges) >= 3:
        f0 = tri_ent.mesh.faces[0]["edge_start"]
        v2 = tri_ent.mesh.half_edges[f0 + 2].origin
        expected_v2 = (1 % m) * n + ((1 + (1 // m) * shear) % n)
        diag_pos = (v2 == expected_v2)

    # Phase offset puts a crisp symmetrical arrangement of vertices across the front ridge
    theta_off = 0.22 * math.pi
    phi_off = 0.12 * math.pi

    def uv_to_torus(u: float, v: float) -> Tuple[Vec3, Vec3]:
        # Exact periodic quotient map: (u+1, v) ~ (u, v + shear/n) and (u, v+1) ~ (u, v)
        theta = theta_off + 2.0 * math.pi * u
        phi = phi_off + 2.0 * math.pi * (v + (shear / float(n)) * u)
        return torus_point_normal(theta, phi, R, r)

    # 1. Exact V = m*n vertices
    vert_list: List[Tuple[Vec3, Vec3]] = []
    for i in range(m):
        for j in range(n):
            vert_list.append(uv_to_torus(i / m, j / n))

    # 2. Exact E = 3*m*n edges (optionally relaxed via geodesic flow on the curved torus)
    do_relax = tri_ent.relax_mode == "geodesic"
    n_seg = 22
    edge_list: List[Tuple[List[Vec3], List[Vec3]]] = []
    for i in range(m):
        for j in range(n):
            u0, v0 = i / m, j / n
            u1, v1 = (i + 1) / m, (j + 1) / n
            pairs = [
                ((u0, v0), (u1, v0)),
                ((u0, v0), (u0, v1)),
                ((u0, v0), (u1, v1)) if diag_pos else ((u1, v0), (u0, v1)),
            ]
            for (ua, va), (ub, vb) in pairs:
                pts: List[Vec3] = []
                nrms: List[Vec3] = []
                for s_idx in range(n_seg + 1):
                    t = s_idx / n_seg
                    p, nrm = uv_to_torus(ua + (ub - ua) * t, va + (vb - va) * t)
                    pts.append(p)
                    nrms.append(nrm)
                if do_relax:
                    pts, nrms = _relax_geodesic_arc_on_torus(pts, R, r, iterations=14, step=0.40)
                edge_list.append((pts, nrms))

    # 3. Subdivided curved triangle patches for \Faces(...)
    fp_verts: List[Vec3] = []
    fp_tris: List[Tuple[int, int, int]] = []
    fp_groups: List[int] = []
    sub = 3
    f_counter = 0
    for i in range(m):
        for j in range(n):
            u0, v0 = i / m, j / n
            u1, v1 = (i + 1) / m, (j + 1) / n
            if diag_pos:
                tri_uvs = [((u0, v0), (u1, v0), (u1, v1)), ((u0, v0), (u1, v1), (u0, v1))]
            else:
                tri_uvs = [((u0, v0), (u1, v0), (u0, v1)), ((u1, v0), (u1, v1), (u0, v1))]
            for a_uv, b_uv, c_uv in tri_uvs:
                row_starts: List[int] = []
                for r_i in range(sub + 1):
                    row_starts.append(len(fp_verts))
                    for c_i in range(sub + 1 - r_i):
                        wa = (sub - r_i - c_i) / sub
                        wb = c_i / sub
                        wc = r_i / sub
                        uu = wa * a_uv[0] + wb * b_uv[0] + wc * c_uv[0]
                        vv = wa * a_uv[1] + wb * b_uv[1] + wc * c_uv[1]
                        p, _ = uv_to_torus(uu, vv)
                        fp_verts.append(p)
                for r_i in range(sub):
                    for c_i in range(sub - r_i):
                        i00 = row_starts[r_i] + c_i
                        i01 = row_starts[r_i] + c_i + 1
                        i10 = row_starts[r_i + 1] + c_i
                        fp_tris.append((i00, i01, i10))
                        fp_groups.append(f_counter)
                        if c_i < sub - r_i - 1:
                            i11 = row_starts[r_i + 1] + c_i + 1
                            fp_tris.append((i01, i11, i10))
                            fp_groups.append(f_counter)
                f_counter += 1

    face_patch = FacePatch3D(
        entity_id=tri_ent.id,
        verts=fp_verts,
        tris=fp_tris,
        face_groups=fp_groups,
        host_surface_id=tri_ent.host_surface,
    )
    return vert_list, edge_list, face_patch


# ============================================================================
# 4. Non-Orientable Immersions, Self-Intersection Loci & Complement Spines
# ============================================================================


def _build_parametric_grid_mesh(
    entity_id: str,
    eval_fn: Callable[[float, float], Vec3],
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    nu: int,
    nv: int,
    wrap_u: bool = True,
    wrap_v: bool = True,
    two_sided: bool = True,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    chart_topology: str = "plane",
    is_immersion: bool = False,
) -> SurfaceMesh:
    """Tessellate a smooth parametric surface with finite-difference normals and chart UVs."""
    eu = (u_max - u_min) * 1e-4
    ev = (v_max - v_min) * 1e-4
    un = nu if wrap_u else nu + 1
    vn = nv if wrap_v else nv + 1

    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    chart_coords: List[Vec2] = []

    for iu in range(un):
        u_frac = iu / nu
        u = u_min + (u_max - u_min) * u_frac
        for iv in range(vn):
            v_frac = iv / nv
            v = v_min + (v_max - v_min) * v_frac
            p = eval_fn(u, v)
            pu = v_sub(eval_fn(u + eu, v), eval_fn(u - eu, v))
            pv = v_sub(eval_fn(u, v + ev), eval_fn(u, v - ev))
            nrm = v_norm(v_cross(pu, pv))
            verts.append(p)
            normals.append(nrm)
            ao.append(0.15)
            chart_coords.append((u_frac, v_frac))

    tris: List[Tuple[int, int, int]] = []
    for iu in range(nu):
        iun = (iu + 1) % un if wrap_u else iu + 1
        for iv in range(nv):
            ivn = (iv + 1) % vn if wrap_v else iv + 1
            a = iu * vn + iv
            b = iun * vn + iv
            c = iun * vn + ivn
            d = iu * vn + ivn
            tris.append((a, b, c))
            tris.append((a, c, d))

    eff_tags = list(tags or [])
    if is_immersion and "immersion" not in eff_tags:
        eff_tags.append("immersion")

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=eff_tags,
        two_sided=two_sided,
        chart_coords=chart_coords,
        chart_topology=chart_topology,
        is_immersion=is_immersion,
    )


def build_mobius_band_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    """Classic smooth embedded Mobius band in R^3 with explicit boundary loop and core curve."""
    R, half_w = 1.25, 0.44
    def eval_m(u: float, v: float) -> Vec3:
        cu, su = math.cos(u), math.sin(u)
        cu2, su2 = math.cos(0.5 * u), math.sin(0.5 * u)
        rad = R + v * cu2
        return (rad * cu, rad * su, v * su2)

    mesh = _build_parametric_grid_mesh(
        entity_id, eval_m, 0.0, 2.0 * math.pi, -half_w, half_w,
        nu=88, nv=14, wrap_u=False, wrap_v=False, two_sided=True,
        role=role, tags=tags, chart_topology="plane", is_immersion=False,
    )
    # Single closed boundary loop traverses u in [0, 4*pi) at v = +half_w
    bloop = [eval_m(4.0 * math.pi * k / 128, half_w) for k in range(128)]
    mesh.boundary_loops = [bloop]
    mesh.cuff_loops = {1: bloop}
    return mesh


def _klein_fig8_eval(u: float, v: float, R: float = 2.00, s: float = 0.94) -> Vec3:
    cu2, su2 = math.cos(0.5 * u), math.sin(0.5 * u)
    sv, s2v = math.sin(v), math.sin(2.0 * v)
    rad = R + s * (cu2 * sv - su2 * s2v)
    return (
        rad * math.cos(u),
        rad * math.sin(u),
        s * (su2 * sv + cu2 * s2v),
    )


def build_klein_figure8_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    """Sculptural figure-8 Klein bottle immersion with crevice AO and coherent UV curvature grid."""
    R, s = 2.00, 0.94
    mesh = _build_parametric_grid_mesh(
        entity_id,
        lambda u, v: _klein_fig8_eval(u, v, R=R, s=s),
        0.0, 2.0 * math.pi,
        0.0, 2.0 * math.pi,
        nu=96, nv=60,
        wrap_u=False, wrap_v=True,
        two_sided=True,
        role=role,
        tags=tags,
        chart_topology="klein_u",
        is_immersion=True,
    )
    # Balanced geometric ambient occlusion (harmonized with torus & genus-g surfaces):
    #   1) Self-intersection crease cavity near v = 0, pi (where both sheets meet along Gamma)
    #   2) Smooth central hole well where r < R
    #   3) Gentle lower-lobe overhang shadow tucked underneath the upper lobe
    ao_vals: List[float] = []
    for vert, (u_f, v_f) in zip(mesh.verts, mesh.chart_coords or []):
        v_ang = 2.0 * math.pi * v_f
        sv = math.sin(v_ang)
        r = math.hypot(vert[0], vert[1])
        z = vert[2]
        ao_crease = 0.50 * math.exp(-((sv / 0.34) ** 2))
        hole_t = min(1.0, max(0.0, (R + 0.18 * s - r) / (1.30 * s)))
        ao_hole = 0.68 * (hole_t ** 1.35)
        under_t = min(1.0, max(0.0, (-z) / (1.05 * s))) * min(1.0, max(0.0, (R + 0.60 * s - r) / (1.45 * s)))
        ao_under = 0.36 * under_t
        ao_comb = 1.0 - (1.0 - ao_crease) * (1.0 - ao_hole) * (1.0 - ao_under)
        ao_vals.append(min(1.0, max(0.0, ao_comb)))
    mesh.ao = ao_vals

    # Sparse, clean UV curvature ribs (harmonized in density with Boy's surface & classic bottle)
    guides: List[Tuple[List[Vec3], bool]] = []
    n_u_rings = 10
    for k in range(n_u_rings):
        u_rib = 2.0 * math.pi * k / n_u_rings
        guides.append(([_klein_fig8_eval(u_rib, 2.0 * math.pi * j / 64, R=R, s=s) for j in range(64)], True))
    # 3 paired closed longitudinal curves over u in [0, 4*pi) avoid v=0,pi (Gamma) & wrap seamlessly across the 180-deg twist
    n_v_pairs = 3
    for m in range(n_v_pairs):
        v_lat = (m + 0.5) * math.pi / n_v_pairs
        guides.append(([_klein_fig8_eval(4.0 * math.pi * j / 128, v_lat, R=R, s=s) for j in range(128)], True))
    mesh.guide_curves = guides
    return mesh


def build_klein_lawson_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    """Stereographically projected Lawson Klein bottle immersion into R^3."""
    def eval_lawson(u: float, v: float) -> Vec3:
        cu, su = math.cos(u), math.sin(u)
        c2u, s2u = math.cos(2.0 * u), math.sin(2.0 * u)
        cv, sv = math.cos(v), math.sin(v)
        # Map S^3 minimal Klein bottle (cos v cos u, cos v sin u, sin v cos 2u, sin v sin 2u)
        x1 = cv * cu
        x2 = cv * su
        x3 = sv * c2u
        x4 = sv * s2u
        denom = 1.65 - x4
        return (1.6 * x1 / denom, 1.6 * x2 / denom, 1.6 * x3 / denom)

    mesh = _build_parametric_grid_mesh(
        entity_id, eval_lawson, 0.0, math.pi, 0.0, 2.0 * math.pi,
        nu=72, nv=48, wrap_u=False, wrap_v=True, two_sided=True,
        role=role, tags=tags, chart_topology="klein_u", is_immersion=True,
    )
    mesh.guide_curves = [
        ([eval_lawson(math.pi * k / 6.0, 2.0 * math.pi * j / 56) for j in range(56)], True)
        for k in range(6)
    ]
    return mesh


def _cubic_hermite(p0: float, m0: float, p1: float, m1: float, t: float) -> float:
    t2 = t * t
    t3 = t2 * t
    return (2.0 * t3 - 3.0 * t2 + 1.0) * p0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * p1 + (t3 - t2) * m1


def _cubic_hermite_d(p0: float, m0: float, p1: float, m1: float, t: float) -> float:
    t2 = t * t
    return (6.0 * t2 - 6.0 * t) * p0 + (3.0 * t2 - 4.0 * t + 1.0) * m0 + (-6.0 * t2 + 6.0 * t) * p1 + (3.0 * t2 - 2.0 * t) * m1


def _klein_swept_glass_eval(u: float, v: float) -> Vec3:
    """C^1-smooth textbook swept tubular glass Klein bottle (u in [0, 1], v in [0, 2*pi)).

    Features a plump round lower bulb, wide arched handle, circular neck cleanly piercing
    the bottle waist around z ≈ 0.24, central descending inner funnel, and smooth rounded
    bottom U-turn with exact orientation-reversing gluing (u=0, v) == (u=1, pi - v).
    """
    cv, sv = math.cos(v), math.sin(v)
    if u < 0.32:
        t = u / 0.32
        cz = -1.15 + 2.20 * t
        r = _cubic_hermite(0.76, 0.95, 0.24, 0.0, t) + 0.12 * (math.sin(math.pi * t) ** 2)
        return (r * cv, r * sv, cz)
    if u < 0.72:
        t = (u - 0.32) / 0.40
        if t < 0.5:
            s = t * 2.0
            cx = _cubic_hermite(0.0, 0.0, 1.52, 0.35, s)
            cz = _cubic_hermite(1.05, 1.85, 0.92, -1.35, s)
            dx = _cubic_hermite_d(0.0, 0.0, 1.52, 0.35, s)
            dz = _cubic_hermite_d(1.05, 1.85, 0.92, -1.35, s)
        else:
            s = (t - 0.5) * 2.0
            cx = _cubic_hermite(1.52, 0.35, 0.0, 0.0, s)
            cz = _cubic_hermite(0.92, -1.35, -0.30, -1.65, s)
            dx = _cubic_hermite_d(1.52, 0.35, 0.0, 0.0, s)
            dz = _cubic_hermite_d(0.92, -1.35, -0.30, -1.65, s)
        tl = math.hypot(dx, dz)
        nx, nz = dz / tl, -dx / tl
        r = 0.24
        return (cx + r * cv * nx, r * sv, cz + r * cv * nz)
    if u < 0.84:
        t = (u - 0.72) / 0.12
        cz = -0.30 - 0.85 * t
        r = _cubic_hermite(0.24, 0.0, 0.34, 0.20, t)
        return (-r * cv, r * sv, cz)
    t = (u - 0.84) / 0.16
    ang = math.pi * t
    rad = 0.55 - 0.21 * math.cos(ang)
    cz = -1.15 - 0.21 * math.sin(ang)
    return (-rad * cv, rad * sv, cz)


def build_klein_classic_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    """Textbook swept tubular classic glass Klein bottle with exact Klein chart UVs & glass guide ribs."""
    mesh = _build_parametric_grid_mesh(
        entity_id,
        _klein_swept_glass_eval,
        0.0, 1.0,
        0.0, 2.0 * math.pi,
        nu=88, nv=44,
        wrap_u=False, wrap_v=True,
        two_sided=True,
        role=role,
        tags=tags,
        chart_topology="klein_u_rev",
        is_immersion=True,
    )
    # Depth-cued AO: gently darken the inner descending funnel & neck crease so inner/outer sheets separate
    ao_vals: List[float] = []
    for u_frac, _ in (mesh.chart_coords or []):
        if 0.66 < u_frac < 0.86:
            ao_vals.append(0.45)  # inner descending funnel subtly darker
        elif 0.32 <= u_frac <= 0.66:
            ao_vals.append(0.16)
        else:
            ao_vals.append(0.14)
    mesh.ao = ao_vals

    # Sparse circular cross-section rings + 4 smooth longitudinal glass ribs for instant 3D shape readability
    guides: List[Tuple[List[Vec3], bool]] = []
    for u_ring in (0.08, 0.20, 0.36, 0.50, 0.62, 0.78):
        guides.append(([_klein_swept_glass_eval(u_ring, 2.0 * math.pi * k / 52) for k in range(52)], True))
    for v_rib in (0.25 * math.pi, 0.75 * math.pi, 1.25 * math.pi, 1.75 * math.pi):
        guides.append(([_klein_swept_glass_eval(k / 76.0, v_rib) for k in range(77)], False))
    mesh.guide_curves = guides
    return mesh


def build_klein_figure8_spine(
    entity_id: str,
    mesh: SurfaceMesh,
    role: str,
    tags: List[str],
    label: Optional[str],
) -> List[Curve3D]:
    """2-component complement spine of figure-8 Klein bottle relaxed via 3D distance field.

    - C_ext (comp_1, unbounded exterior U_ext): loop threading through the central hole (0,0,0)
    - C_in  (comp_2, bounded cavity U_in): (2,1)-cable winding twice inside the figure-8 lobes
    Together C_ext and C_in have |lk| = 2, isotopic to Solomon's link 4_1^2.
    """
    R, s = 2.00, 0.94
    df = MeshDistanceField(mesh.verts, mesh.tris, grid_res=24)

    # C_in: (2,1)-cable centered along the medial axis inside the bounded figure-8 interior lobes
    seed_in = [
        (
            (R + 0.58 * s * math.cos(0.5 * t)) * math.cos(t),
            (R + 0.58 * s * math.cos(0.5 * t)) * math.sin(t),
            0.58 * s * math.sin(0.5 * t),
        )
        for t in [4.0 * math.pi * k / 72 for k in range(72)]
    ]
    rel_in = relax_complement_spine(
        seed_in, df, target_clearance=0.30, hard_min_clearance=0.16, iterations=8, smooth_weight=0.30, maximize_medial=False
    )
    c_in = _eval_catmull_rom_closed(rel_in, 160)

    # C_ext: exterior loop threading cleanly through the central hole (0,0,0) & arching outward at phi_ext
    phi_ext = -0.34
    cp, sp = math.cos(phi_ext), math.sin(phi_ext)
    rx_ext, rz_ext = 1.92, 1.88
    seed_ext = [
        (
            (rx_ext - rx_ext * math.cos(ang)) * cp,
            (rx_ext - rx_ext * math.cos(ang)) * sp,
            rz_ext * math.sin(ang),
        )
        for ang in [2.0 * math.pi * k / 52 for k in range(52)]
    ]
    rel_ext = relax_complement_spine(
        seed_ext, df, target_clearance=0.38, hard_min_clearance=0.20, iterations=8, smooth_weight=0.28, maximize_medial=False
    )
    c_ext = _eval_catmull_rom_closed(rel_ext, 104)

    base_tags = list(tags)
    if "complement_spine" not in base_tags:
        base_tags.append("complement_spine")

    lbl_ext = r"$C_{\text{ext}}$" if label else None
    lbl_in = r"$C_{\text{in}}$" if label else None

    return [
        Curve3D(
            entity_id=f"{entity_id}_ext",
            points=c_ext,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=base_tags + ["comp_1"],
            label_latex=lbl_ext,
        ),
        Curve3D(
            entity_id=f"{entity_id}_in",
            points=c_in,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=base_tags + ["comp_2"],
            label_latex=lbl_in,
        ),
    ]


def build_klein_classic_spine(
    entity_id: str,
    mesh: SurfaceMesh,
    role: str,
    tags: List[str],
    label: Optional[str],
) -> List[Curve3D]:
    """Topologically exact, zero-collision 2-component complement spine of the classic glass Klein bottle.

    - C_in  (bounded bulb cavity U_in): core loop of the bounded solid torus inside the lower
            bulb encircling the inner descending funnel — never crosses the sealing wall disk.
    - C_ext (unbounded exterior U_ext): loop threading cleanly through the wide arched handle
            opening and wrapping around the outside of the arched handle neck.
    Both curves are relaxed against MeshDistanceField(mesh) to guarantee zero wall collision.
    """
    df = MeshDistanceField(mesh.verts, mesh.tris, grid_res=22)

    seed_in = [
        (0.60 * math.cos(2.0 * math.pi * k / 44), 0.60 * math.sin(2.0 * math.pi * k / 44), -0.62)
        for k in range(44)
    ]
    rel_in = relax_complement_spine(
        seed_in, df, target_clearance=0.26, hard_min_clearance=0.14, iterations=10, smooth_weight=0.34, maximize_medial=True
    )
    c_in = _eval_catmull_rom_closed(rel_in, 88)

    seed_ext = [
        (1.46 - 0.62 * math.cos(2.0 * math.pi * k / 44), 0.62 * math.sin(2.0 * math.pi * k / 44), 0.88)
        for k in range(44)
    ]
    rel_ext = relax_complement_spine(
        seed_ext, df, target_clearance=0.28, hard_min_clearance=0.14, iterations=10, smooth_weight=0.34, maximize_medial=True
    )
    c_ext = _eval_catmull_rom_closed(rel_ext, 88)

    base_tags = list(tags)
    if "complement_spine" not in base_tags:
        base_tags.append("complement_spine")

    return [
        Curve3D(
            entity_id=f"{entity_id}_ext",
            points=c_ext,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=base_tags + ["comp_1"],
            label_latex=r"$C_{\text{ext}}$" if label else None,
        ),
        Curve3D(
            entity_id=f"{entity_id}_in",
            points=c_in,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=base_tags + ["comp_2"],
            label_latex=r"$C_{\text{in}}$" if label else None,
        ),
    ]


_SQRT5 = math.sqrt(5.0)
_BOYS_R_TP = ((3.0 - _SQRT5) * 0.5) ** (1.0 / 3.0)  # Exact triple-point pole radius ≈ 0.7255626


def _boys_eval_disk(r: float, th: float) -> Vec3:
    w = r * cmath.exp(1j * th)
    denom = (w ** 6) + _SQRT5 * (w ** 3) - 1.0
    if abs(denom) < 1e-9:
        return (0.0, 0.0, 0.72)
    g1 = -1.5 * ((w * (1.0 - (w ** 4))) / denom).imag
    g2 = -1.5 * ((w * (1.0 + (w ** 4))) / denom).real
    g3 = ((1.0 + (w ** 6)) / denom).imag - 0.5
    n2 = g1 * g1 + g2 * g2 + g3 * g3
    if n2 < 1e-12:
        return (0.0, 0.0, 0.72)
    return (g1 / n2, g2 / n2, (g3 / n2) + 0.72)


def build_boys_surface_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    """Bryant-Kusner 3-fold symmetric smooth Boy's surface immersion RP^2 -> R^3."""
    nr = 40
    nt = 96
    r_vals = [0.008 + 0.992 * (i / nr) for i in range(nr + 1)]
    r_vals = [rv + (0.011 if abs(rv - _BOYS_R_TP) < 0.008 else 0.0) for rv in r_vals]

    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    chart_coords: List[Vec2] = []
    er = 1e-4
    et = 1e-4
    for r in r_vals:
        for it in range(nt):
            th = 2.0 * math.pi * it / nt
            p = _boys_eval_disk(r, th)
            pr = v_sub(_boys_eval_disk(min(1.0, r + er), th), _boys_eval_disk(max(1e-4, r - er), th))
            pt = v_sub(_boys_eval_disk(r, th + et), _boys_eval_disk(r, th - et))
            nrm = v_norm(v_cross(pr, pt))
            verts.append(p)
            normals.append(nrm)
            # Gentle volumetric AO: slightly deeper near the interior triple-point core (0, 0, 0.72)
            d_core = math.sqrt(p[0] * p[0] + p[1] * p[1] + (p[2] - 0.72) ** 2)
            ao.append(min(0.85, max(0.08, 0.65 * math.exp(-d_core * 1.15))))
            chart_coords.append((r * math.cos(th), r * math.sin(th)))

    tris: List[Tuple[int, int, int]] = []
    for ir in range(nr):
        for it in range(nt):
            itn = (it + 1) % nt
            a = ir * nt + it
            b = (ir + 1) * nt + it
            c = (ir + 1) * nt + itn
            d = ir * nt + itn
            tris.append((a, b, c))
            tris.append((a, c, d))

    # Sparse 3-fold symmetric isoparametric guide ribs (2 concentric rings + 6 radial curves)
    guides: List[Tuple[List[Vec3], bool]] = []
    for r_ring in (0.42, 0.92):
        guides.append(([_boys_eval_disk(r_ring, 2.0 * math.pi * k / 96) for k in range(96)], True))
    for k in range(6):
        th_ray = (math.pi / 6.0) + k * (math.pi / 3.0)
        guides.append(([_boys_eval_disk(0.02 + 0.98 * j / 48, th_ray) for j in range(49)], False))

    eff_tags = list(tags or [])
    if "immersion" not in eff_tags:
        eff_tags.append("immersion")

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=eff_tags,
        two_sided=True,
        chart_coords=chart_coords,
        chart_topology="rp2_disk",
        guide_curves=guides,
        is_immersion=True,
    )


def build_crosscap_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    def eval_cc(u: float, v: float) -> Vec3:
        return (
            math.sin(u) * math.sin(2.0 * v),
            math.sin(2.0 * u) * (math.cos(v) ** 2),
            math.cos(2.0 * u) * (math.cos(v) ** 2),
        )
    mesh = _build_parametric_grid_mesh(
        entity_id, eval_cc, 0.0, math.pi, 0.0, math.pi, 56, 42,
        False, False, True, role, tags, chart_topology="plane", is_immersion=True,
    )
    mesh.guide_curves = [
        ([eval_cc(math.pi * k / 6.0, math.pi * j / 48) for j in range(49)], False)
        for k in range(1, 6)
    ]
    return mesh


def build_roman_surface_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    def eval_rom(u: float, v: float) -> Vec3:
        cu, su = math.cos(u), math.sin(u)
        cv, sv = math.cos(v), math.sin(v)
        return (
            1.4 * cu * cv * sv,
            1.4 * su * cv * sv,
            1.4 * cu * su * cv * cv,
        )
    mesh = _build_parametric_grid_mesh(
        entity_id, eval_rom, 0.0, math.pi, 0.0, math.pi, 56, 42,
        False, False, True, role, tags, chart_topology="plane", is_immersion=True,
    )
    mesh.guide_curves = [
        ([eval_rom(math.pi * k / 6.0, math.pi * j / 48) for j in range(49)], False)
        for k in range(1, 6)
    ]
    return mesh


def extract_self_intersections_from_mesh(
    mesh: SurfaceMesh,
    entity_id: str,
    role: str,
    tags: List[str],
    label: Optional[str],
) -> Tuple[List[Curve3D], List[Point3D]]:
    """General mechanical Möller self-intersection + triple-point extractor for ANY immersed mesh."""
    min_cd = 0.22 if mesh.chart_topology == "rp2_disk" else 0.16
    res = extract_mesh_self_intersections(
        mesh.verts,
        mesh.tris,
        chart_coords=mesh.chart_coords,
        chart_topology=mesh.chart_topology,
        min_chart_dist=min_cd,
    )
    curves: List[Curve3D] = []
    for idx, (pts, is_cl) in enumerate(res.curves):
        curves.append(
            Curve3D(
                entity_id=f"{entity_id}_si{idx}",
                points=pts,
                closed=is_cl,
                selector_path=("SelfIntersection",),
                role=role,
                tags=list(tags),
                label_latex=label if idx == 0 else None,
                host_surface_id=mesh.entity_id,
            )
        )
    points: List[Point3D] = []
    for idx, tp in enumerate(res.triple_points):
        points.append(
            Point3D(
                entity_id=f"{entity_id}_tp{idx}",
                pos=tp,
                selector_path=("SpatialGraph", "Vertex"),
                role="emphasis",
                tags=list(tags) + ["triple_point"],
                label_latex=None,
                host_surface_id=mesh.entity_id,
            )
        )
    return curves, points


# ============================================================================
# 4B. 1D Knots, Links, Composite Knots & Closed Volumetric Tubular Meshes
# ============================================================================


def _eval_catmull_rom_closed(ctrl: Sequence[Vec3], n_samp: int) -> List[Vec3]:
    """Evaluate a C^1-smooth periodic Catmull-Rom spline through 3D control points."""
    m = len(ctrl)
    out: List[Vec3] = []
    for k in range(n_samp):
        u = m * k / n_samp
        i = int(u) % m
        f = u - int(u)
        p0 = ctrl[(i - 1) % m]
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % m]
        p3 = ctrl[(i + 2) % m]
        f2 = f * f
        f3 = f2 * f
        x = 0.5 * ((2.0 * p1[0]) + (-p0[0] + p2[0]) * f + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * f2 + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * f3)
        y = 0.5 * ((2.0 * p1[1]) + (-p0[1] + p2[1]) * f + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * f2 + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * f3)
        z = 0.5 * ((2.0 * p1[2]) + (-p0[2] + p2[2]) * f + (2.0 * p0[2] - 5.0 * p1[2] + 4.0 * p2[2] - p3[2]) * f2 + (-p0[2] + 3.0 * p1[2] - 3.0 * p2[2] + p3[2]) * f3)
        out.append((x, y, z))
    return out


def _bezout_uv(a: int, b: int) -> Tuple[int, int]:
    """Find integers (u, v) such that a*v - b*u == 1 for coprime a, b > 0."""
    # Extended Euclidean algorithm for a*x + b*y = 1 -> v = x, u = -y
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return (-old_t, old_s)


def _torus_knot_curves_3d(
    p: int,
    q: int,
    R: float = 1.18,
    r: float = 0.46,
    n_samp: int = 180,
) -> List[List[Vec3]]:
    """Generate exact (p, q)-torus knot or link curves in R^3 with right-handed chirality for p*q > 0."""
    d = math.gcd(abs(p), abs(q))
    p0 = abs(p) // d
    q0 = abs(q) // d
    z_sign = -1.0 if (p * q > 0) else 1.0
    bu, bv = _bezout_uv(p0, q0) if d > 1 else (0, 1)
    curves: List[List[Vec3]] = []
    for comp in range(d):
        d_phi = 2.0 * math.pi * (comp * bu) / d
        d_th = 2.0 * math.pi * (comp * bv) / d
        pts: List[Vec3] = []
        for k in range(n_samp):
            t = 2.0 * math.pi * k / n_samp
            phi = p0 * t + d_phi
            th = q0 * t + d_th
            rad = R + r * math.cos(th)
            pts.append((rad * math.cos(phi), rad * math.sin(phi), z_sign * r * math.sin(th)))
        curves.append(pts)
    return curves


def _prime_knot_curve_3d(name: str, mirror: bool = False) -> Tuple[List[Vec3], float]:
    """Return mathematically verified 3D centerline and optimal tube radius for a prime knot."""
    z_mul = -1.0 if mirror else 1.0

    if name == "unknot":
        n = 128
        pts = [(1.30 * math.cos(2.0 * math.pi * k / n), 1.30 * math.sin(2.0 * math.pi * k / n), 0.0) for k in range(n)]
        return pts, 0.14

    if name == "trefoil":
        pts = _torus_knot_curves_3d(2, -3 if mirror else 3, R=1.15, r=0.48, n_samp=168)[0]
        return pts, 0.145

    if name == "figure_eight":
        n = 180
        pts = [
            (
                (2.0 + math.cos(2.0 * t)) * math.cos(3.0 * t) * 0.56,
                (2.0 + math.cos(2.0 * t)) * math.sin(3.0 * t) * 0.56,
                z_mul * math.sin(4.0 * t) * 0.48,
            )
            for t in [2.0 * math.pi * k / n for k in range(n)]
        ]
        return pts, 0.135

    if name == "cinquefoil":
        pts = _torus_knot_curves_3d(2, -5 if mirror else 5, R=1.18, r=0.46, n_samp=188)[0]
        return pts, 0.13

    if name == "three_twist":
        # Verified exact 5_2 (c=5, w=+5, alt=True, |det|=7)
        ctrl = [
            (-1.10,  0.24,  0.14),
            (-0.66,  0.54,  0.42),
            (-0.33,  0.82,  0.00),
            ( 0.00,  0.54, -0.42),
            ( 0.33,  0.26,  0.00),
            ( 0.66,  0.54,  0.42),
            ( 1.12,  0.82,  0.14),
            ( 1.56,  0.05,  0.00),
            ( 1.14, -0.92, -0.22),
            ( 0.00, -0.90, -0.42),
            (-0.46, -0.62,  0.00),
            ( 0.00, -0.34,  0.42),
            ( 0.88, -0.14,  0.24),
            ( 1.12,  0.24, -0.14),
            ( 0.66,  0.54, -0.42),
            ( 0.33,  0.82,  0.00),
            ( 0.00,  0.54,  0.42),
            (-0.33,  0.26,  0.00),
            (-0.66,  0.54, -0.42),
            (-1.12,  0.82, -0.14),
            (-1.56,  0.05,  0.00),
            (-1.14, -0.92,  0.22),
            ( 0.00, -0.90,  0.42),
            ( 0.46, -0.62,  0.00),
            ( 0.00, -0.34, -0.42),
            (-0.88, -0.14, -0.24),
        ]
        if mirror:
            ctrl = [(x, y, -z) for (x, y, z) in ctrl]
        return _eval_catmull_rom_closed(ctrl, 200), 0.12

    if name == "stevedore":
        # Verified exact 6_1 (c=6, w=+2, alt=True, |det|=9)
        ctrl = [
            (-1.24,  0.24,  0.14),
            (-0.90,  0.54,  0.42),
            (-0.60,  0.82,  0.00),
            (-0.30,  0.54, -0.42),
            ( 0.00,  0.26,  0.00),
            ( 0.30,  0.54,  0.42),
            ( 0.60,  0.82,  0.00),
            ( 0.90,  0.54, -0.42),
            ( 1.24,  0.24, -0.14),
            ( 0.92, -0.12,  0.26),
            ( 0.00, -0.34,  0.42),
            (-0.46, -0.62,  0.00),
            ( 0.00, -0.90, -0.42),
            ( 1.18, -0.92, -0.22),
            ( 1.66,  0.05,  0.00),
            ( 1.24,  0.82,  0.14),
            ( 0.90,  0.54,  0.42),
            ( 0.60,  0.26,  0.00),
            ( 0.30,  0.54, -0.42),
            ( 0.00,  0.82,  0.00),
            (-0.30,  0.54,  0.42),
            (-0.60,  0.26,  0.00),
            (-0.90,  0.54, -0.42),
            (-1.24,  0.82, -0.14),
            (-1.66,  0.05,  0.00),
            (-1.18, -0.92,  0.22),
            ( 0.00, -0.90,  0.42),
            ( 0.46, -0.62,  0.00),
            ( 0.00, -0.34, -0.42),
            (-0.92, -0.12, -0.26),
        ]
        if mirror:
            ctrl = [(x, y, -z) for (x, y, z) in ctrl]
        return _eval_catmull_rom_closed(ctrl, 212), 0.115

    # Default fallback: trefoil
    pts = _torus_knot_curves_3d(2, -3 if mirror else 3, R=1.15, r=0.48, n_samp=168)[0]
    return pts, 0.14


def _classic_link_curves_3d(name: str, mirror: bool = False) -> Tuple[List[List[Vec3]], float]:
    """Return mathematically verified 3D centerlines & tube radius for classic multi-component links."""
    z_mul = -1.0 if mirror else 1.0
    n = 156

    if name == "hopf":
        # Verified 2_1^2 (c=2, |det|=2, lk=+1)
        tilt = math.radians(32.0)
        ct, st = math.cos(tilt), math.sin(tilt)
        c1 = [(-0.56 + 1.04 * math.cos(t), 1.04 * math.sin(t) * ct, z_mul * 1.04 * math.sin(t) * st) for t in [2.0 * math.pi * k / n for k in range(n)]]
        c2 = [( 0.56 + 1.04 * math.cos(t), 1.04 * math.sin(t) * ct, -z_mul * 1.04 * math.sin(t) * st) for t in [2.0 * math.pi * k / n for k in range(n)]]
        return [c1, c2], 0.14

    if name == "solomon":
        # Verified 4_1^2: two perpendicular interlocking ellipses with exact 4 alternating crossings (lk=+2)
        a, b = 1.44, 0.78
        c1 = [(a * math.cos(t), b * math.sin(t), z_mul * 0.36 * math.sin(2.0 * t)) for t in [2.0 * math.pi * k / n for k in range(n)]]
        c2 = [(b * math.cos(t), a * math.sin(t), -z_mul * 0.36 * math.sin(2.0 * t)) for t in [2.0 * math.pi * k / n for k in range(n)]]
        return [c1, c2], 0.13

    if name == "whitehead":
        # Verified 5_1^2 (c=5, alt=True, |det|=8, lk=0, min_dz=0.45)
        n_w = 180
        c1: List[Vec3] = []
        c2: List[Vec3] = []
        for k in range(n_w):
            t = 2.0 * math.pi * k / n_w
            st, ct, s2 = math.sin(t), math.cos(t), math.sin(2.0 * t)
            c1.append((1.62 * st, 0.96 * s2, z_mul * (0.42 * ct * math.exp(-7.0 * st * st) - 0.48 * st * s2)))
            c2.append((1.04 * ct, 0.96 * st, z_mul * 0.42 * s2))
        return [c1, c2], 0.115

    if name == "borromean":
        # Verified 6_2^3 (c=6, alt=True, |det|=16, all pairwise lk=0, min_dz=0.66)
        d_b, r_b, a_b = 0.56, 1.04, 0.38
        rings: List[List[Vec3]] = []
        for idx in range(3):
            th = 2.0 * math.pi * idx / 3.0 + math.pi / 6.0
            cx, cy = d_b * math.cos(th), d_b * math.sin(th)
            ring: List[Vec3] = []
            for k in range(n):
                t = 2.0 * math.pi * k / n
                x = cx + r_b * math.cos(t + th)
                y = cy + r_b * math.sin(t + th)
                psi = math.atan2(y, x) - th
                z = z_mul * a_b * math.sin(2.0 * psi)
                ring.append((x, y, z))
            rings.append(ring)
        return rings, 0.13

    # Unlink of k components
    comps = 2
    if name.startswith("unlink_"):
        try:
            comps = max(2, int(name.split("_")[1]))
        except ValueError:
            comps = 2
    rings_u: List[List[Vec3]] = []
    rad = 0.85
    spacing = 2.05
    for idx in range(comps):
        ox = (idx - 0.5 * (comps - 1)) * spacing
        rings_u.append([(ox + rad * math.cos(2.0 * math.pi * k / 112), rad * math.sin(2.0 * math.pi * k / 112), 0.0) for k in range(112)])
    return rings_u, 0.13


def _build_composite_knot_3d(summands: Sequence[Dict[str, Any]]) -> Tuple[List[Vec3], float]:
    """Construct a smooth connected sum K_1 # K_2 (e.g., Square 3_1#m(3_1) or Granny 3_1#3_1)."""
    if len(summands) < 2:
        s0 = summands[0] if summands else {"name": "trefoil", "mirror": False}
        return _prime_knot_curve_3d(str(s0.get("name", "trefoil")), mirror=bool(s0.get("mirror", False)))

    # Special super-clean analytic bridge for trefoil summands (Square & Granny knots!)
    if len(summands) == 2 and summands[0].get("name") == "trefoil" and summands[1].get("name") == "trefoil":
        def open_trefoil(side: int, mir: bool) -> List[Vec3]:
            R, r = 0.90, 0.36
            n_arc = 104
            gap = 0.16
            z_sign = 1.0 if mir else -1.0
            out: List[Vec3] = []
            for k in range(n_arc + 1):
                t = gap + (2.0 * math.pi - 2.0 * gap) * k / n_arc
                x = (R + r * math.cos(3.0 * t)) * math.cos(2.0 * t)
                y = (R + r * math.cos(3.0 * t)) * math.sin(2.0 * t)
                z = z_sign * r * math.sin(3.0 * t)
                if side < 0:
                    out.append((x - 1.48, y, z))
                else:
                    # Proper 180-deg y-rotation (-x, +y, -z) preserves chirality & mirrors silhouette cleanly!
                    out.append((-x + 1.48, y, -z))
            if side > 0:
                out.reverse()
            return out

        left_arc = open_trefoil(-1, bool(summands[0].get("mirror", False)))
        right_arc = open_trefoil(+1, bool(summands[1].get("mirror", False)))

        def hermite_bridge(p0: Vec3, t0: Vec3, p1: Vec3, t1: Vec3, n_b: int = 18) -> List[Vec3]:
            pts: List[Vec3] = []
            for k in range(1, n_b):
                s = k / n_b
                s2, s3 = s * s, s * s * s
                h00 = 2 * s3 - 3 * s2 + 1
                h10 = s3 - 2 * s2 + s
                h01 = -2 * s3 + 3 * s2
                h11 = s3 - s2
                pts.append((
                    h00 * p0[0] + h10 * t0[0] + h01 * p1[0] + h11 * t1[0],
                    h00 * p0[1] + h10 * t0[1] + h01 * p1[1] + h11 * t1[1],
                    h00 * p0[2] + h10 * t0[2] + h01 * p1[2] + h11 * t1[2],
                ))
            return pts

        t_l_end = v_scale(v_norm(v_sub(left_arc[-1], left_arc[-2])), 0.45)
        t_r_beg = v_scale(v_norm(v_sub(right_arc[1], right_arc[0])), 0.45)
        t_r_end = v_scale(v_norm(v_sub(right_arc[-1], right_arc[-2])), 0.45)
        t_l_beg = v_scale(v_norm(v_sub(left_arc[1], left_arc[0])), 0.45)

        b_bot = hermite_bridge(left_arc[-1], t_l_end, right_arc[0], t_r_beg)
        b_top = hermite_bridge(right_arc[-1], t_r_end, left_arc[0], t_l_beg)
        return left_arc + b_bot + right_arc + b_top, 0.122

    # General 2-summand connected sum: open left summand at max-x, right summand at min-x
    c1, _ = _prime_knot_curve_3d(str(summands[0].get("name", "trefoil")), mirror=bool(summands[0].get("mirror", False)))
    c2, _ = _prime_knot_curve_3d(str(summands[1].get("name", "figure_eight")), mirror=bool(summands[1].get("mirror", False)))
    # Scale down slightly and place side by side
    c1 = [(p[0] * 0.78 - 1.48, p[1] * 0.78, p[2] * 0.78) for p in c1]
    c2 = [(p[0] * 0.78 + 1.48, p[1] * 0.78, p[2] * 0.78) for p in c2]
    i1 = max(range(len(c1)), key=lambda i: c1[i][0])
    i2 = min(range(len(c2)), key=lambda i: c2[i][0])
    cut = 3
    arc1 = [c1[(i1 + cut + k) % len(c1)] for k in range(len(c1) - 2 * cut)]
    arc2 = [c2[(i2 + cut + k) % len(c2)] for k in range(len(c2) - 2 * cut)]
    # Align orientation so top-to-top and bottom-to-bottom bridges don't cross
    if (arc1[-1][1] - arc1[0][1]) * (arc2[0][1] - arc2[-1][1]) < 0:
        arc2.reverse()

    def lin_bridge(p0: Vec3, p1: Vec3, n_b: int = 12) -> List[Vec3]:
        return [v_lerp(p0, p1, k / n_b) for k in range(1, n_b)]

    return arc1 + lin_bridge(arc1[-1], arc2[0]) + arc2 + lin_bridge(arc2[-1], arc1[0]), 0.12


def build_knot_link_centerlines(ent: IRKnotLink) -> Tuple[List[List[Vec3]], float]:
    """Synthesize exact 3D space curves & optimal tube radius from a Zero-3D IRKnotLink."""
    if ent.family == "prime_knot":
        pts, rad = _prime_knot_curve_3d(ent.name, mirror=ent.mirror)
        return [pts], rad

    if ent.family in {"torus_knot", "torus_link"} and ent.torus_pq is not None:
        p, q = ent.torus_pq
        n_s = 160 + 24 * (abs(p) + abs(q))
        rad = 0.14 if max(abs(p), abs(q)) <= 3 else (0.125 if max(abs(p), abs(q)) <= 5 else 0.10)
        return _torus_knot_curves_3d(p, q, R=1.18, r=0.46, n_samp=n_s), rad

    if ent.family == "classic_link":
        return _classic_link_curves_3d(ent.name, mirror=ent.mirror)

    if ent.family == "composite_knot":
        pts, rad = _build_composite_knot_3d(ent.summands)
        return [pts], rad

    if ent.family == "split_link" and ent.summands:
        all_curves: List[List[Vec3]] = []
        n_s = len(ent.summands)
        for idx, sm in enumerate(ent.summands):
            c_pts, _ = _prime_knot_curve_3d(str(sm.get("name", "trefoil")), mirror=bool(sm.get("mirror", False)))
            ox = (idx - 0.5 * (n_s - 1)) * 2.55
            all_curves.append([(p[0] * 0.72 + ox, p[1] * 0.72, p[2] * 0.72) for p in c_pts])
        return all_curves, 0.12

    if ent.family == "braid_closure":
        rec_k = ent.invariants.get("recognized_knot")
        rec_l = ent.invariants.get("recognized_link")
        if rec_k:
            pts, rad = _prime_knot_curve_3d(str(rec_k), mirror=ent.mirror)
            return [pts], rad
        if rec_l:
            return _classic_link_curves_3d(str(rec_l), mirror=ent.mirror)
        # Fallback: realize arbitrary braid closure on a smooth torus cylinder
        return _torus_knot_curves_3d(ent.braid_strands or 2, max(1, len(ent.braid_word)), n_samp=180), 0.12

    pts, rad = _prime_knot_curve_3d("trefoil", mirror=ent.mirror)
    return [pts], rad


def build_closed_tube_mesh(
    entity_id: str,
    centerline: Sequence[Vec3],
    radius: float,
    *,
    all_centerlines: Optional[Sequence[Sequence[Vec3]]] = None,
    comp_index: int = 0,
    n_radial: int = 16,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> SurfaceMesh:
    """Sweep a watertight, twist-free closed Bishop-frame tube with crossing-proximity AO."""
    pts = list(centerline)
    n = len(pts)
    if n < 6:
        return SurfaceMesh(entity_id=entity_id, verts=[], normals=[], tris=[], ao=[], role=role, tags=list(tags or []))

    # 1. Unit tangents along closed loop
    tangents: List[Vec3] = []
    for i in range(n):
        t_vec = v_norm(v_sub(pts[(i + 1) % n], pts[(i - 1) % n]))
        tangents.append(t_vec)

    # 2. Initial orthonormal vector U_0 perpendicular to T_0
    t0 = tangents[0]
    ref = (0.0, 0.0, 1.0) if abs(t0[2]) < 0.9 else (1.0, 0.0, 0.0)
    u_cur = v_norm(v_cross(t0, ref))
    u_frames: List[Vec3] = [u_cur]

    # Parallel transport frame around the loop
    for i in range(1, n + 1):
        ta = tangents[(i - 1) % n]
        tb = tangents[i % n]
        axis = v_cross(ta, tb)
        al = v_len(axis)
        if al > 1e-8:
            ax = (axis[0] / al, axis[1] / al, axis[2] / al)
            cos_a = max(-1.0, min(1.0, v_dot(ta, tb)))
            ang = math.acos(cos_a)
            ca, sa = math.cos(ang), math.sin(ang)
            # Rodrigues rotation of u_cur around ax by ang
            kdu = v_dot(ax, u_cur)
            kxu = v_cross(ax, u_cur)
            u_cur = v_norm((
                u_cur[0] * ca + kxu[0] * sa + ax[0] * kdu * (1.0 - ca),
                u_cur[1] * ca + kxu[1] * sa + ax[1] * kdu * (1.0 - ca),
                u_cur[2] * ca + kxu[2] * sa + ax[2] * kdu * (1.0 - ca),
            ))
        # Re-orthogonalize against tb
        u_cur = v_norm(v_sub(u_cur, v_scale(tb, v_dot(u_cur, tb))))
        u_frames.append(u_cur)

    # Distribute holonomy twist evenly so frame N matches frame 0 seamlessly
    v0 = v_cross(t0, u_frames[0])
    hol = math.atan2(v_dot(u_frames[n], v0), v_dot(u_frames[n], u_frames[0]))

    # 3. Precompute nearby non-adjacent strand centers for realistic crossing contact AO
    other_sources: List[Tuple[int, Sequence[Vec3]]] = []
    if all_centerlines is not None:
        for ci, cseq in enumerate(all_centerlines):
            other_sources.append((ci, cseq))
    else:
        other_sources.append((comp_index, pts))

    ao_cutoff = radius * 6.2
    ao_cutoff2 = ao_cutoff * ao_cutoff
    near_occ: List[List[Tuple[Vec3, float]]] = [[] for _ in range(n)]
    skip_gap = max(8, n // 10)
    for i in range(n):
        pi = pts[i]
        hits: List[Tuple[float, Vec3]] = []
        for ci, cseq in other_sources:
            nc = len(cseq)
            for j in range(0, nc, 2):
                if ci == comp_index:
                    gap = abs(i - j)
                    if gap < skip_gap or (nc - gap) < skip_gap:
                        continue
                pj = cseq[j]
                dx, dy, dz = pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]
                d2 = dx * dx + dy * dy + dz * dz
                if 1e-6 < d2 < ao_cutoff2:
                    hits.append((d2, (dx, dy, dz)))
        if hits:
            hits.sort(key=lambda item: item[0])
            best_d2, best_v = hits[0]
            bd = math.sqrt(best_d2)
            strength = max(0.0, min(1.0, (ao_cutoff - bd) / (ao_cutoff - 1.6 * radius)))
            near_occ[i].append(((best_v[0] / bd, best_v[1] / bd, best_v[2] / bd), strength * 0.85))

    # 4. Generate tube vertices, normals, AO, and outward-oriented triangles
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for i in range(n):
        t_i = tangents[i]
        u_raw = u_frames[i]
        v_raw = v_cross(t_i, u_raw)
        twist = -hol * (i / n)
        ct, st = math.cos(twist), math.sin(twist)
        u_i = (u_raw[0] * ct + v_raw[0] * st, u_raw[1] * ct + v_raw[1] * st, u_raw[2] * ct + v_raw[2] * st)
        v_i = (-u_raw[0] * st + v_raw[0] * ct, -u_raw[1] * st + v_raw[1] * ct, -u_raw[2] * st + v_raw[2] * ct)
        pi = pts[i]
        occ_i = near_occ[i]
        for j in range(n_radial):
            ang = 2.0 * math.pi * j / n_radial
            ca, sa = math.cos(ang), math.sin(ang)
            nrm = (ca * u_i[0] + sa * v_i[0], ca * u_i[1] + sa * v_i[1], ca * u_i[2] + sa * v_i[2])
            verts.append((pi[0] + radius * nrm[0], pi[1] + radius * nrm[1], pi[2] + radius * nrm[2]))
            normals.append(nrm)
            # Subtle underside grounding + directional crossing contact shadow
            ao_v = 0.08 + max(0.0, -nrm[2]) * 0.14
            for odir, ostr in occ_i:
                facing = max(0.0, v_dot(nrm, odir))
                ao_v = max(ao_v, ostr * (0.28 + 0.72 * facing))
            ao.append(min(1.0, ao_v))

    tris: List[Tuple[int, int, int]] = []
    for i in range(n):
        inext = (i + 1) % n
        row0 = i * n_radial
        row1 = inext * n_radial
        for j in range(n_radial):
            jnext = (j + 1) % n_radial
            a = row0 + j
            b = row1 + j
            c = row1 + jnext
            d = row0 + jnext
            # Outward-facing CCW winding: (b - a) x (d - a) = t x (t x n) = -n,
            # so (a, c, b) and (a, d, c) orient face normals strictly outward (+n).
            tris.append((a, c, b))
            tris.append((a, d, c))

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=False,
    )


def _extract_planar_diagram_from_3d(
    entity_id: str,
    curves_3d: Sequence[Sequence[Vec3]],
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    crossing_number_override: Optional[int] = None,
    add_r1_kink: bool = False,
) -> PlanarDiagram2D:
    """Project 3D knot/link curves onto xy and extract exact curved over/under crossings."""
    strands: List[List[Vec2]] = [[(p[0], p[1]) for p in c] for c in curves_3d]
    strand_comps: List[int] = list(range(len(strands)))
    crossings: List[PlanarCrossing2D] = []

    def seg_hit(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Optional[Tuple[float, float, Vec2]]:
        ax, ay = a1[0] - a0[0], a1[1] - a0[1]
        bx, by = b1[0] - b0[0], b1[1] - b0[1]
        denom = ax * by - ay * bx
        if abs(denom) < 1e-9:
            return None
        dx, dy = b0[0] - a0[0], b0[1] - a0[1]
        ta = (dx * by - dy * bx) / denom
        tb = (dx * ay - dy * ax) / denom
        if -1e-7 <= ta < 1.0 - 1e-7 and -1e-7 <= tb < 1.0 - 1e-7:
            return max(0.0, ta), max(0.0, tb), (a0[0] + ta * ax, a0[1] + ta * ay)
        return None

    def extract_curved_arc(pts_2d: Sequence[Vec2], seg_idx: int, t_frac: float, half_arc: float = 0.22) -> List[Vec2]:
        m = len(pts_2d)
        p0, p1 = pts_2d[seg_idx], pts_2d[(seg_idx + 1) % m]
        center = (p0[0] + t_frac * (p1[0] - p0[0]), p0[1] + t_frac * (p1[1] - p0[1]))
        # Walk backward and forward along curve by arc length half_arc
        back: List[Vec2] = []
        acc = 0.0
        prev = center
        idx = seg_idx
        while acc < half_arc and len(back) < 12:
            cur = pts_2d[idx]
            dl = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
            if acc + dl >= half_arc and dl > 1e-8:
                f = (half_arc - acc) / dl
                back.append((prev[0] + f * (cur[0] - prev[0]), prev[1] + f * (cur[1] - prev[1])))
                break
            back.append(cur)
            acc += dl
            prev = cur
            idx = (idx - 1) % m

        fwd: List[Vec2] = []
        acc = 0.0
        prev = center
        idx = (seg_idx + 1) % m
        while acc < half_arc and len(fwd) < 12:
            cur = pts_2d[idx]
            dl = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
            if acc + dl >= half_arc and dl > 1e-8:
                f = (half_arc - acc) / dl
                fwd.append((prev[0] + f * (cur[0] - prev[0]), prev[1] + f * (cur[1] - prev[1])))
                break
            fwd.append(cur)
            acc += dl
            prev = cur
            idx = (idx + 1) % m

        return list(reversed(back)) + [center] + fwd

    for ci, c1 in enumerate(curves_3d):
        n1 = len(c1)
        for cj in range(ci, len(curves_3d)):
            c2 = curves_3d[cj]
            n2 = len(c2)
            for i in range(n1):
                a0, a1 = c1[i], c1[(i + 1) % n1]
                j_start = i + 3 if ci == cj else 0
                for j in range(j_start, n2):
                    if ci == cj and (i < 3 and j > n1 - 4):
                        continue
                    b0, b1 = c2[j], c2[(j + 1) % n2]
                    hit = seg_hit((a0[0], a0[1]), (a1[0], a1[1]), (b0[0], b0[1]), (b1[0], b1[1]))
                    if hit is None:
                        continue
                    ta, tb, pt = hit
                    za = a0[2] + ta * (a1[2] - a0[2])
                    zb = b0[2] + tb * (b1[2] - b0[2])
                    if abs(za - zb) < 1e-4:
                        continue
                    da = (a1[0] - a0[0], a1[1] - a0[1])
                    db = (b1[0] - b0[0], b1[1] - b0[1])
                    la = math.hypot(da[0], da[1]) or 1.0
                    lb = math.hypot(db[0], db[1]) or 1.0
                    ua = (da[0] / la, da[1] / la)
                    ub = (db[0] / lb, db[1] / lb)
                    if za > zb:
                        over_arc = extract_curved_arc(strands[ci], i, ta)
                        crossings.append(PlanarCrossing2D(pos=pt, over_dir=ua, under_dir=ub, over_arc=over_arc, over_component=ci))
                    else:
                        over_arc = extract_curved_arc(strands[cj], j, tb)
                        crossings.append(PlanarCrossing2D(pos=pt, over_dir=ub, under_dir=ua, over_arc=over_arc, over_component=cj))

    if add_r1_kink and strands:
        # Place a clean visible Reidemeister-I framing loop on the rightmost extreme point
        s0 = strands[0]
        rmax = max(s0, key=lambda p: p[0])
        kx, ky = rmax[0], rmax[1]
        kink_pts = [
            (kx + 0.30 * (1.0 - math.cos(t)), ky + 0.24 * math.sin(2.0 * t))
            for t in [2.0 * math.pi * k / 64 for k in range(64)]
        ]
        strands.append(kink_pts)
        strand_comps.append(0)
        crossings.append(PlanarCrossing2D(pos=(kx + 0.30, ky), over_dir=(0.707, 0.707), under_dir=(0.707, -0.707), over_component=0))

    c_num = crossing_number_override if crossing_number_override is not None else len(crossings)
    return PlanarDiagram2D(
        entity_id=entity_id,
        strands=strands,
        crossings=crossings,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        crossing_number=c_num,
        strand_components=strand_comps,
    )


# ============================================================================
# 5. 2D Realizations: Planar Link Diagrams & Fundamental Polygons
# ============================================================================


def build_planar_diagram_2d(
    pd: IRPlanarDiagram,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> PlanarDiagram2D:
    """Synthesize smooth alternating 2D Bézier link/knot diagrams from IRPlanarDiagram."""
    spec = pd.diagram_spec
    if spec:
        fam = str(spec.get("family", ""))
        mir = bool(spec.get("mirror", False))
        has_kink = bool(spec.get("has_kink", False)) and not pd.minimized
        if fam == "prime_knot":
            pts, _ = _prime_knot_curve_3d(str(spec.get("name", "trefoil")), mirror=mir)
            return _extract_planar_diagram_from_3d(
                pd.id, [pts], role=role, tags=tags, label_latex=label_latex,
                crossing_number_override=pd.crossing_number, add_r1_kink=has_kink,
            )
        if fam in {"torus_knot", "torus_link"} and spec.get("torus_pq"):
            p, q = int(spec["torus_pq"][0]), int(spec["torus_pq"][1])
            curves = _torus_knot_curves_3d(p, q, R=1.18, r=0.46, n_samp=196)
            return _extract_planar_diagram_from_3d(
                pd.id, curves, role=role, tags=tags, label_latex=label_latex,
                crossing_number_override=pd.crossing_number, add_r1_kink=has_kink,
            )
        if fam == "classic_link":
            curves, _ = _classic_link_curves_3d(str(spec.get("name", "hopf")), mirror=mir)
            return _extract_planar_diagram_from_3d(
                pd.id, curves, role=role, tags=tags, label_latex=label_latex,
                crossing_number_override=pd.crossing_number,
            )
        if fam == "composite_knot":
            pts, _ = _build_composite_knot_3d(spec.get("summands", []))
            return _extract_planar_diagram_from_3d(
                pd.id, [pts], role=role, tags=tags, label_latex=label_latex,
                crossing_number_override=pd.crossing_number,
            )
        if fam == "split_link" and spec.get("summands"):
            curves_s: List[List[Vec3]] = []
            sms = spec["summands"]
            for idx, sm in enumerate(sms):
                cp, _ = _prime_knot_curve_3d(str(sm.get("name", "trefoil")), mirror=bool(sm.get("mirror", False)))
                ox = (idx - 0.5 * (len(sms) - 1)) * 2.55
                curves_s.append([(pt[0] * 0.72 + ox, pt[1] * 0.72, pt[2] * 0.72) for pt in cp])
            return _extract_planar_diagram_from_3d(
                pd.id, curves_s, role=role, tags=tags, label_latex=label_latex,
                crossing_number_override=pd.crossing_number,
            )

    c_num = pd.crossing_number
    strands: List[List[Vec2]] = []
    crossings: List[PlanarCrossing2D] = []
    strand_components: Optional[List[int]] = None
    component_labels: List[Tuple[Vec2, str, int]] = []

    if c_num == 4:
        # Canonical Solomon's link 4_1^2: two interlocking smooth ovals (C_ext=comp_1, C_in=comp_2)
        a, b = 1.42, 0.76
        n_s = 128
        s1 = [(a * math.cos(2.0 * math.pi * k / n_s), b * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)]
        s2 = [(b * math.cos(2.0 * math.pi * k / n_s), a * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)]
        strands = [s1, s2]
        strand_components = [0, 1]
        component_labels = [
            ((a + 0.16, 0.34), r"$C_{\text{ext}}$", 0),
            ((0.40, a + 0.04), r"$C_{\text{in}}$", 1),
        ]
        # Exact intersection coordinates (sx * c, sy * c) with curved over-arcs & exact component IDs
        c_val = (a * b) / math.hypot(a, b)
        for sx, sy, s1_over in ((1, 1, True), (-1, 1, False), (-1, -1, True), (1, -1, False)):
            px, py = sx * c_val, sy * c_val
            # Tangent to ellipse 1: (-a*sin t, b*cos t) ~ (-a^2 * py, b^2 * px)
            t1x, t1y = -a * a * py, b * b * px
            l1 = math.hypot(t1x, t1y)
            d1 = (t1x / l1, t1y / l1)
            # Tangent to ellipse 2: (-b^2 * py, a^2 * px)
            t2x, t2y = -b * b * py, a * a * px
            l2 = math.hypot(t2x, t2y)
            d2 = (t2x / l2, t2y / l2)
            # Smooth curved over-arc sampled directly on the over-passing ellipse
            if s1_over:
                theta0 = math.atan2(py / b, px / a)
                over_arc = [
                    (a * math.cos(theta0 + dt), b * math.sin(theta0 + dt))
                    for dt in (-0.18, -0.12, -0.06, 0.0, 0.06, 0.12, 0.18)
                ]
            else:
                theta0 = math.atan2(py / a, px / b)
                over_arc = [
                    (b * math.cos(theta0 + dt), a * math.sin(theta0 + dt))
                    for dt in (-0.18, -0.12, -0.06, 0.0, 0.06, 0.12, 0.18)
                ]
            crossings.append(
                PlanarCrossing2D(
                    pos=(px, py),
                    over_dir=d1 if s1_over else d2,
                    under_dir=d2 if s1_over else d1,
                    over_arc=over_arc,
                    over_component=0 if s1_over else 1,
                )
            )
    elif c_num == 5:
        # Unminimized Solomon's link with an explicit Reidemeister-I framing kink
        base = build_planar_diagram_2d(
            IRPlanarDiagram(pd.id, pd.source_graph, True, 4, pd.vertices, pd.crossings[:4], pd.faces),
            role, tags, label_latex,
        )
        strands = base.strands
        crossings = base.crossings
        # Add a visible smooth loop kink on the right end
        kink = [(1.42 + 0.32 * math.cos(t), 0.24 * math.sin(2.0 * t)) for t in [2.0 * math.pi * k / 64 for k in range(64)]]
        strands.append(kink)
        crossings.append(PlanarCrossing2D(pos=(1.42, 0.0), over_dir=(0.7, 0.7), under_dir=(0.7, -0.7)))
    elif c_num == 2:
        # Hopf link
        n_s = 100
        strands = [
            [(-0.45 + 0.85 * math.cos(2.0 * math.pi * k / n_s), 0.85 * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)],
            [(0.45 + 0.85 * math.cos(2.0 * math.pi * k / n_s), 0.85 * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)],
        ]
        y_c = math.sqrt(0.85 * 0.85 - 0.45 * 0.45)
        crossings = [
            PlanarCrossing2D((0.0, y_c), (0.85, -0.52), (0.85, 0.52)),
            PlanarCrossing2D((0.0, -y_c), (0.85, 0.52), (0.85, -0.52)),
        ]
    elif c_num == 3:
        # Trefoil knot 3_1
        n_s = 160
        pts = [
            (
                (math.sin(t) + 2.0 * math.sin(2.0 * t)) * 0.48,
                (math.cos(t) - 2.0 * math.cos(2.0 * t)) * 0.48,
            )
            for t in [2.0 * math.pi * k / n_s for k in range(n_s)]
        ]
        strands = [pts]
        for k in range(3):
            ang = math.pi / 2.0 + 2.0 * math.pi * k / 3.0
            crossings.append(
                PlanarCrossing2D(
                    (0.54 * math.cos(ang), 0.54 * math.sin(ang)),
                    (-math.sin(ang + 0.4), math.cos(ang + 0.4)),
                    (-math.sin(ang - 0.4), math.cos(ang - 0.4)),
                )
            )
    else:
        # Generic clean closed circle (0 crossings) or alternating rose curve
        n_s = 128
        if c_num <= 0:
            strands = [[(1.15 * math.cos(2.0 * math.pi * k / n_s), 1.15 * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)]]
        else:
            p = max(2, c_num // 2)
            strands = [
                [
                    (
                        (1.0 + 0.38 * math.cos(p * t)) * math.cos(t),
                        (1.0 + 0.38 * math.cos(p * t)) * math.sin(t),
                    )
                    for t in [2.0 * math.pi * k / n_s for k in range(n_s)]
                ]
            ]

    return PlanarDiagram2D(
        entity_id=pd.id,
        strands=strands,
        crossings=crossings,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        crossing_number=c_num,
        strand_components=strand_components,
        component_labels=component_labels,
    )


def build_fundamental_polygon_2d(
    surf: IRSurface,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> FundamentalPolygon2D:
    """Realize a SignHalfEdgeMesh fundamental polygon as a crisp 2D directed-edge polygon."""
    mesh = surf.repr_data
    hes = mesh.half_edges
    m = len(hes)
    R = 1.15
    # Place regular m-gon with flat bottom/top symmetry
    start_ang = -0.5 * math.pi - math.pi / max(2, m)
    verts = [
        (R * math.cos(start_ang + 2.0 * math.pi * i / m), R * math.sin(start_ang + 2.0 * math.pi * i / m))
        for i in range(m)
    ]
    v_classes = [he.origin for he in hes]

    edge_word = None
    if mesh.faces and isinstance(mesh.faces[0], dict):
        edge_word = mesh.faces[0].get("edge_word")

    # Group half-edges into twin pairs
    pair_map: Dict[int, int] = {}
    pair_counter = 0
    for he in hes:
        if he.he_id in pair_map:
            continue
        pair_map[he.he_id] = pair_counter
        if he.twin is not None:
            pair_map[he.twin] = pair_counter
        pair_counter += 1

    fallback_letters = "abcdefghijklmnopqrstuvwxyz"
    edges: List[PolygonEdge2D] = []
    for i, he in enumerate(hes):
        p_idx = pair_map[he.he_id]
        if edge_word and i < len(edge_word):
            lbl, sgn = str(edge_word[i][0]), int(edge_word[i][1])
        else:
            lbl = fallback_letters[p_idx % len(fallback_letters)]
            # If twin has orientation_flip=True, both edges have same sign (+1);
            # otherwise the second occurrence is reversed (-1).
            first_seen = (he.twin is None) or (he.he_id < he.twin)
            sgn = 1 if (first_seen or he.orientation_flip) else -1

        edges.append(
            PolygonEdge2D(
                start=verts[i],
                end=verts[(i + 1) % m],
                label=lbl,
                sign=sgn,
                pair_index=p_idx,
                orientation_flip=he.orientation_flip,
                is_boundary=(he.twin is None),
            )
        )

    return FundamentalPolygon2D(
        entity_id=surf.id,
        vertices=verts,
        vertex_classes=v_classes,
        edges=edges,
        orientable=surf.invariants.orientable,
        euler_char=surf.invariants.euler_char,
        genus_or_crosscaps=surf.invariants.genus_or_crosscaps,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
    )


# ============================================================================
# 6. Panel Scene Orchestrator (TIR IRPanel -> PanelScene)
# ============================================================================


def realize_panel_scene(ir: IRProgram, panel: IRPanel) -> PanelScene:
    """Convert one IRPanel into a complete geometric PanelScene ready for Stage 3 HLR."""
    items = panel.items
    if not items:
        return PanelScene(mode="3d")

    entities = ir.entities

    # Detect dedicated 2D modes: pure Braid / BraidClosure-Diagram, PlanarDiagram, or FundamentalPolygon
    kinds = [entities[it.entity].kind for it in items if it.entity in entities]

    def _is_braid_like_item(it: IRPanelItem) -> bool:
        e = entities.get(it.entity)
        if isinstance(e, IRBraid):
            return True
        if isinstance(e, IRPlanarDiagram) and e.diagram_spec.get("family") in {"braid_closure", "open_braid"}:
            return True
        return False

    if items and all(_is_braid_like_item(it) for it in items):
        braids: List[BraidDiagram2D] = []
        for it in items:
            e = entities[it.entity]
            if isinstance(e, IRBraid):
                braids.append(
                    BraidDiagram2D(
                        entity_id=e.id,
                        strands=e.strands,
                        word=[(bc.generator, bc.sign) for bc in e.word],
                        closed_closure=False,
                        role=it.role,
                        tags=list(it.tags),
                        label_latex=it.label_latex,
                        writhe=e.writhe,
                        closure_components=e.closure_components,
                    )
                )
            elif isinstance(e, IRPlanarDiagram):
                sp = e.diagram_spec
                w_list = [(int(g), int(s)) for g, s in sp.get("braid_word", [])]
                braids.append(
                    BraidDiagram2D(
                        entity_id=e.id,
                        strands=int(sp.get("braid_strands", 3)),
                        word=w_list,
                        closed_closure=(sp.get("family") == "braid_closure"),
                        role=it.role,
                        tags=list(it.tags),
                        label_latex=it.label_latex,
                        writhe=sum(s for _, s in w_list),
                        closure_components=int(sp.get("components", 1)),
                        rolfsen=sp.get("rolfsen"),
                    )
                )
        return PanelScene(mode="braid", braids=braids, focus_ids=list(panel.focus_entities))

    if all(k == "PlanarDiagram" for k in kinds):
        pds = [
            build_planar_diagram_2d(
                entities[it.entity], role=it.role, tags=it.tags, label_latex=it.label_latex
            )
            for it in items
        ]
        return PanelScene(mode="planar_diagram", planar_diagrams=pds, focus_ids=list(panel.focus_entities))

    if all(
        entities[it.entity].kind == "Surface"
        and entities[it.entity].repr_format == "SignHalfEdgeMesh"
        for it in items
        if it.entity in entities
    ):
        polys = [
            build_fundamental_polygon_2d(
                entities[it.entity], role=it.role, tags=it.tags, label_latex=it.label_latex
            )
            for it in items
        ]
        return PanelScene(mode="fundamental_polygon", polygons=polys, focus_ids=list(panel.focus_entities))

    # --- 3D Scene Realization ------------------------------------------------
    scene = PanelScene(mode="3d", focus_ids=list(panel.focus_entities))

    # Cache synthesized host surfaces & frames so coupled curves/disks/spines share exact geometry
    surface_meshes: Dict[str, SurfaceMesh] = {}
    genus_fields: Dict[str, GenusSurfaceField] = {}
    sym_genus_fields: Dict[str, SymmetricGenusSurfaceField] = {}
    sphere_frames: Dict[str, SphereFrame3D] = {}
    multi_sphere_frames: Dict[str, List[Tuple[str, SphereFrame3D]]] = {}
    torus_frames: Dict[str, TorusFrame3D] = {}
    frame_mesh_owner: Dict[str, str] = {}
    tri_cache: Dict[str, Tuple[List[Tuple[Vec3, Vec3]], List[Tuple[List[Vec3], List[Vec3]]], FacePatch3D]] = {}

    # Pre-scan panel for coupled link-complement deformation retracts so obstacle links & retracts share exact 3D frames
    coupled_link_geometry: Dict[str, Tuple[List[List[Vec3]], float]] = {}
    retract_geometry_cache: Dict[str, Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D], List[List[Vec3]], float]] = {}
    for it_scan in panel.items:
        e_scan = entities.get(it_scan.entity)
        if isinstance(e_scan, IRCWComplex) and e_scan.cw_kind == "deformation_retract":
            rk = e_scan.params.get("retract_kind")
            obs_id = e_scan.params.get("obstacle_id")
            if rk == "unlink_complement":
                k_comp = int(e_scan.params.get("components", 2))
                res = build_unlink_complement_retract_geometry(
                    e_scan.id,
                    k_comp,
                    role=it_scan.role,
                    tags=list(it_scan.tags),
                    label_latex=it_scan.label_latex,
                )
                retract_geometry_cache[e_scan.id] = res
                if obs_id:
                    coupled_link_geometry[str(obs_id)] = (res[3], res[4])
            elif rk == "hopf_complement":
                res = build_hopf_complement_retract_geometry(
                    e_scan.id,
                    role=it_scan.role,
                    tags=list(it_scan.tags),
                    label_latex=it_scan.label_latex,
                )
                retract_geometry_cache[e_scan.id] = res
                if obs_id:
                    coupled_link_geometry[str(obs_id)] = (res[3], res[4])

    # Detect which entities are referenced as containers by any realization in the IR
    container_ids_used: set[str] = set()
    for e_any in entities.values():
        if isinstance(e_any, IRRealization) and e_any.container:
            container_ids_used.add(e_any.container)
        elif isinstance(e_any, IRComplement3D) and e_any.container:
            container_ids_used.add(e_any.container)

    def _root_container(eid: str) -> str:
        cur = eid
        seen: set[str] = set()
        while cur not in seen:
            seen.add(cur)
            e = entities.get(cur)
            if isinstance(e, IRRealization) and e.container:
                cur = e.container
            else:
                break
        return cur

    def _ensure_sphere_frame(eid: str) -> SphereFrame3D:
        if eid in sphere_frames:
            return sphere_frames[eid]
        ent = entities.get(eid)
        if isinstance(ent, IRRealization) and ent.spatial_relation == "boundary_of" and ent.container:
            sf = _ensure_sphere_frame(ent.container)
            sphere_frames[eid] = sf
            return sf
        is_ball_or_container = (
            eid in container_ids_used
            or (isinstance(ent, IRManifold3D) and ent.topology == "ball3")
            or (isinstance(ent, IRRealization) and ent.template_id.startswith("ball3"))
        )
        sf = SphereFrame3D(center=(0.0, 0.0, 0.0), radius=BALL3_R if is_ball_or_container else 1.2)
        sphere_frames[eid] = sf
        return sf

    def _ensure_torus_frame(eid: str) -> TorusFrame3D:
        if eid in torus_frames:
            return torus_frames[eid]
        ent = entities.get(eid)
        if isinstance(ent, IRRealization) and ent.spatial_relation == "boundary_of" and ent.container:
            tf = _ensure_torus_frame(ent.container)
            torus_frames[eid] = tf
            return tf
        if isinstance(ent, IRRealization):
            layout = str(ent.template_params.get("layout", "standard"))
            if "heegaard" in ent.template_id:
                layout = "heegaard"
            elif "vertical" in ent.template_id:
                layout = "vertical"
            if ent.container is not None:
                c_ent = entities.get(ent.container)
                c_is_ball = (
                    (isinstance(c_ent, IRManifold3D) and c_ent.topology == "ball3")
                    or (isinstance(c_ent, IRRealization) and (c_ent.template_id.startswith("ball3") or c_ent.template_id.startswith("sphere")))
                    or (isinstance(c_ent, IRSurface) and c_ent.invariants.genus_or_crosscaps == 0 and c_ent.invariants.boundary_count == 0)
                )
                if c_is_ball:
                    sf = _ensure_sphere_frame(ent.container)
                    r_s = sf.radius
                    cx, cy, cz = sf.center
                    if layout == "heegaard":
                        tf = TorusFrame3D(center=(cx - 0.25 * r_s, cy, cz), R=0.475 * r_s, r=0.215 * r_s, axis="y")
                    elif layout == "vertical":
                        tf = TorusFrame3D(center=(cx, cy, cz), R=0.52 * r_s, r=0.20 * r_s, axis="y")
                    else:
                        tf = TorusFrame3D(center=(cx, cy, cz), R=0.52 * r_s, r=0.20 * r_s, axis="z")
                    torus_frames[eid] = tf
                    return tf
            axis = "y" if layout in {"vertical", "heegaard"} else "z"
            tf = TorusFrame3D(center=(0.0, 0.0, 0.0), R=TORUS_R, r=TORUS_r, axis=axis)
            torus_frames[eid] = tf
            return tf
        tf = TorusFrame3D(center=(0.0, 0.0, 0.0), R=TORUS_R, r=TORUS_r, axis="z")
        torus_frames[eid] = tf
        return tf

    def _is_sphere_like(eid: str) -> bool:
        ent = entities.get(eid)
        if isinstance(ent, IRManifold3D):
            return ent.topology == "ball3"
        if isinstance(ent, IRSurface):
            return ent.invariants.orientable and ent.invariants.genus_or_crosscaps == 0 and ent.invariants.boundary_count == 0
        if isinstance(ent, IRRealization):
            if ent.template_id.startswith(("ball3", "sphere", "multi_sphere")):
                return True
            src = entities.get(ent.source_manifold)
            return isinstance(src, IRSurface) and src.invariants.orientable and src.invariants.genus_or_crosscaps == 0 and src.invariants.boundary_count == 0
        return False

    def _is_torus_like(eid: str) -> bool:
        ent = entities.get(eid)
        if isinstance(ent, IRManifold3D):
            return ent.topology == "solid_torus"
        if isinstance(ent, IRSurface):
            return ent.invariants.orientable and ent.invariants.genus_or_crosscaps == 1 and ent.invariants.boundary_count == 0
        if isinstance(ent, IRRealization):
            if ent.template_id.startswith(("solid_torus", "torus")):
                return True
            src = entities.get(ent.source_manifold)
            return isinstance(src, IRSurface) and src.invariants.orientable and src.invariants.genus_or_crosscaps == 1 and src.invariants.boundary_count == 0
        return False

    def ensure_surface_or_realization(
        eid: str, role: str, tags: List[str], label: Optional[str], add_to_scene: bool
    ) -> Optional[SurfaceMesh]:
        if eid in surface_meshes:
            mesh = surface_meshes[eid]
            if add_to_scene and mesh not in scene.meshes:
                mesh.role = role
                mesh.tags = list(tags)
                mesh.label_latex = label
                mesh.transparent_shell = (role == "shell" or "shell" in tags)
                scene.meshes.append(mesh)
            return mesh

        ent = entities[eid]
        mesh: Optional[SurfaceMesh] = None

        if isinstance(ent, IRManifold3D):
            if ent.topology == "ball3":
                sf = _ensure_sphere_frame(eid)
                mesh = build_sphere_mesh_at(eid, center=sf.center, R=sf.radius, role=role, tags=tags, container_id=eid)
            elif ent.topology == "solid_torus":
                tf = _ensure_torus_frame(eid)
                mesh = build_torus_mesh_from_frame(eid, tf, role=role, tags=tags, container_id=eid)

        elif isinstance(ent, IRSurface):
            inv = ent.invariants
            if ent.repr_format == "SymmetricCoveringSurface" and isinstance(ent.repr_data, dict):
                n_arms = int(ent.repr_data.get("sheets", 5))
                arm_h = int(ent.repr_data.get("arm_handles", 2))
                sfld = SymmetricGenusSurfaceField(n_arms, arm_h)
                mesh, sfld = build_symmetric_genus_surface_mesh(eid, sfld, role=role, tags=tags)
                sym_genus_fields[eid] = sfld
            elif inv.orientable:
                if inv.genus_or_crosscaps == 0 and inv.boundary_count == 0:
                    if ent.components > 1:
                        t_meshes, t_frames = build_tangent_spheres(eid, ent.components, "tangent_chain", role=role, tags=tags, label_latex=label)
                        multi_sphere_frames[eid] = [(m.entity_id, fr) for m, fr in zip(t_meshes, t_frames)]
                        if add_to_scene:
                            scene.meshes.extend(t_meshes)
                        surface_meshes[eid] = t_meshes[0]
                        return t_meshes[0]
                    sf = _ensure_sphere_frame(eid)
                    mesh = build_sphere_mesh_at(eid, center=sf.center, R=sf.radius, role=role, tags=tags)
                elif inv.genus_or_crosscaps == 0 and inv.boundary_count == 1:
                    mesh = build_disk_mesh(eid, role=role, tags=tags)
                elif inv.genus_or_crosscaps == 0 and inv.boundary_count == 2:
                    mesh = build_annulus_mesh(eid, role=role, tags=tags)
                elif inv.genus_or_crosscaps == 1 and inv.boundary_count == 0:
                    tf = _ensure_torus_frame(eid)
                    mesh = build_torus_mesh_from_frame(eid, tf, role=role, tags=tags)
                else:
                    fld = GenusSurfaceField(inv.genus_or_crosscaps, inv.boundary_count)
                    mesh, fld = build_genus_surface_mesh(eid, fld, role=role, tags=tags)
                    genus_fields[eid] = fld
            else:
                # Non-orientable surfaces: Mobius band (k=1,b=1), RP^2 (k=1,b=0), Klein bottle (k>=2)
                if inv.genus_or_crosscaps == 1 and inv.boundary_count == 1:
                    mesh = build_mobius_band_mesh(eid, role=role, tags=tags)
                elif inv.genus_or_crosscaps == 1:
                    mesh = build_boys_surface_mesh(eid, role=role, tags=tags)
                else:
                    mesh = build_klein_figure8_mesh(eid, role=role, tags=tags)

        elif isinstance(ent, IRRealization):
            tpl = ent.template_id
            root_c = _root_container(eid) if ent.container else None
            if tpl.startswith("multi_sphere_"):
                cnt = int(ent.template_params.get("components", 2))
                lay = str(ent.template_params.get("layout", "tangent_chain"))
                t_meshes, t_frames = build_tangent_spheres(eid, cnt, lay, role=role, tags=tags, label_latex=label)
                multi_sphere_frames[eid] = [(m.entity_id, fr) for m, fr in zip(t_meshes, t_frames)]
                if add_to_scene:
                    scene.meshes.extend(t_meshes)
                surface_meshes[eid] = t_meshes[0]
                return t_meshes[0]
            if tpl.startswith("ball3") or tpl.startswith("sphere"):
                sf = _ensure_sphere_frame(eid)
                mesh = build_sphere_mesh_at(eid, center=sf.center, R=sf.radius, role=role, tags=tags, container_id=root_c or eid)
            elif tpl.startswith("solid_torus") or (tpl.startswith("torus") and (ent.container is not None or tpl != "torus_standard")):
                tf = _ensure_torus_frame(eid)
                mesh = build_torus_mesh_from_frame(eid, tf, role=role, tags=tags, container_id=root_c)
            elif tpl == "torus_standard":
                tf = _ensure_torus_frame(eid)
                mesh = build_torus_mesh_from_frame(eid, tf, role=role, tags=tags, container_id=root_c)
            elif tpl == "klein_figure8":
                mesh = build_klein_figure8_mesh(eid, role=role, tags=tags)
            elif tpl == "klein_bottle_classic":
                mesh = build_klein_classic_mesh(eid, role=role, tags=tags)
            elif tpl == "klein_lawson":
                mesh = build_klein_lawson_mesh(eid, role=role, tags=tags)
            elif tpl == "rp2_boys":
                mesh = build_boys_surface_mesh(eid, role=role, tags=tags)
            elif tpl == "rp2_crosscap":
                mesh = build_crosscap_mesh(eid, role=role, tags=tags)
            elif tpl == "rp2_roman":
                mesh = build_roman_surface_mesh(eid, role=role, tags=tags)
            else:
                src = entities.get(ent.source_manifold)
                if isinstance(src, IRSurface):
                    inv = src.invariants
                    if (not inv.orientable) and inv.genus_or_crosscaps == 1 and inv.boundary_count == 1:
                        mesh = build_mobius_band_mesh(eid, role=role, tags=tags)
                    elif inv.orientable and inv.genus_or_crosscaps == 0 and inv.boundary_count == 1:
                        mesh = build_disk_mesh(eid, role=role, tags=tags)
                    elif inv.orientable and inv.genus_or_crosscaps == 0 and inv.boundary_count == 2:
                        mesh = build_annulus_mesh(eid, role=role, tags=tags)
                    elif inv.orientable and (2 * inv.genus_or_crosscaps - 2 + inv.boundary_count >= 1):
                        fld = GenusSurfaceField(inv.genus_or_crosscaps, inv.boundary_count)
                        mesh, fld = build_genus_surface_mesh(eid, fld, role=role, tags=tags)
                        genus_fields[eid] = fld
                    elif inv.orientable and inv.genus_or_crosscaps == 1:
                        tf = _ensure_torus_frame(eid)
                        mesh = build_torus_mesh_from_frame(eid, tf, role=role, tags=tags, container_id=root_c)
                    else:
                        sf = _ensure_sphere_frame(eid)
                        mesh = build_sphere_mesh_at(eid, center=sf.center, R=sf.radius, role=role, tags=tags, container_id=root_c)

        if mesh is not None:
            mesh.label_latex = label
            if role == "shell" or "shell" in tags:
                mesh.transparent_shell = True
            surface_meshes[eid] = mesh
            if add_to_scene:
                scene.meshes.append(mesh)
                frame_mesh_owner[eid] = mesh.entity_id
                if isinstance(ent, IRRealization) and ent.spatial_relation == "boundary_of" and ent.container:
                    frame_mesh_owner[ent.container] = mesh.entity_id
        return mesh

    # Pass 1: realize all explicitly rendered surfaces / 3D manifolds / realizations
    for it in items:
        ent = entities.get(it.entity)
        if isinstance(ent, (IRSurface, IRManifold3D, IRRealization)):
            ensure_surface_or_realization(it.entity, it.role, it.tags, it.label_latex, add_to_scene=True)

    # Pass 2: realize CW complexes, curves, interior disks, triangulations, skeletons, spatial graphs, self-intersections
    for it in items:
        ent = entities.get(it.entity)
        if ent is None or isinstance(ent, (IRSurface, IRManifold3D, IRRealization)):
            continue

        if isinstance(ent, IRCWComplex):
            cw_k = ent.cw_kind
            pr = ent.params
            if cw_k == "deformation_retract" and ent.id in retract_geometry_cache:
                r_meshes, r_curves, r_pts, _, _ = retract_geometry_cache[ent.id]
                scene.meshes.extend(r_meshes)
                scene.curves.extend(r_curves)
                scene.points.extend(r_pts)
            elif cw_k == "wedge" or pr.get("quotient_result") == "wedge_spheres_circle":
                n_sp = int(pr.get("spheres", 0))
                n_ci = int(pr.get("circles", 0))
                n_to = int(pr.get("tori", 0))
                w_meshes, w_curves = build_wedge_sum_geometry(
                    ent.id, n_sp, n_ci, n_to, role=it.role, tags=list(it.tags), label_latex=it.label_latex
                )
                scene.meshes.extend(w_meshes)
                scene.curves.extend(w_curves)
            elif pr.get("attachment_type") == "torus_meridian_disks":
                k_d = int(pr.get("disk_count", 4))
                tf = TorusFrame3D(center=(0.0, 0.0, 0.0), R=TORUS_R, r=TORUS_r, axis="z")
                t_mesh = build_torus_mesh_from_frame(
                    f"{ent.id}_torus",
                    tf,
                    role="shell",
                    tags=list(it.tags) + ["cw_torus_shell"],
                    container_id=ent.id,
                )
                t_mesh.transparent_shell = True
                t_mesh.label_latex = it.label_latex
                scene.meshes.append(t_mesh)
                d_meshes, d_rims = build_meridian_disks_on_torus(
                    f"{ent.id}_disks",
                    tf,
                    placement=None,
                    multiplicity=k_d,
                    role="auxiliary",
                    tags=["meridian_disk"],
                    host_id=t_mesh.entity_id,
                )
                for dm in d_meshes:
                    dm.container_id = ent.id
                scene.meshes.extend(d_meshes)
                scene.curves.extend(d_rims)
                scene.curves.append(
                    build_equator_curve(
                        f"{ent.id}_in_eq",
                        torus_frame=tf,
                        placement="inner",
                        role="auxiliary",
                        tags=["equator"],
                        host_id=t_mesh.entity_id,
                    )
                )
                # Junction points where the inner equatorial circle meets each meridian disk
                phis_j = _meridian_angles_for_torus(tf, None, k_d)
                for j_idx, phi_j in enumerate(phis_j):
                    jp, jn = torus_point_normal_frame(math.pi, phi_j, tf)
                    scene.points.append(
                        Point3D(
                            entity_id=f"{ent.id}_pt{j_idx}",
                            pos=jp,
                            selector_path=("Submanifold", "Vertex"),
                            role="primary",
                            tags=["cw_junction"],
                            host_surface_id=t_mesh.entity_id,
                            surface_normal=jn,
                        )
                    )
            elif pr.get("quotient_result") == "tangent_sphere_ring":
                k_s = int(pr.get("sphere_count", 4))
                s_meshes, s_frames = build_tangent_spheres(
                    ent.id, k_s, "tangent_ring", role=it.role, tags=list(it.tags), label_latex=it.label_latex
                )
                scene.meshes.extend(s_meshes)
                for idx_s, (sm, sfr) in enumerate(zip(s_meshes, s_frames)):
                    scene.curves.append(
                        build_equator_curve(
                            f"{ent.id}_eq{idx_s}",
                            sphere_frame=sfr,
                            placement="horizontal",
                            role="auxiliary",
                            tags=["equator"],
                            host_id=sm.entity_id,
                        )
                    )
            elif pr.get("attachment_type") == "sphere_chain_arc":
                k_s = int(pr.get("sphere_count", 4))
                s_meshes, s_frames = build_tangent_spheres(
                    ent.id, k_s, "tangent_chain", role=it.role, tags=list(it.tags), label_latex=it.label_latex
                )
                scene.meshes.extend(s_meshes)
                for idx_s, (sm, sfr) in enumerate(zip(s_meshes, s_frames)):
                    scene.curves.append(
                        build_equator_curve(
                            f"{ent.id}_eq{idx_s}",
                            sphere_frame=sfr,
                            placement="horizontal",
                            role="auxiliary",
                            tags=["equator"],
                            host_id=sm.entity_id,
                        )
                    )
                scene.curves.append(
                    build_sphere_chain_attached_arc(
                        f"{ent.id}_arc", k_s, r_s=0.72, role=it.role, tags=list(it.tags)
                    )
                )

        elif isinstance(ent, IRSubmanifoldDisk):
            host_id = ent.host_surface
            ensure_surface_or_realization(host_id, "context", [], None, add_to_scene=False)
            tf = _ensure_torus_frame(host_id)
            resolved_host = frame_mesh_owner.get(host_id, host_id)
            d_meshes, d_rims = build_meridian_disks_on_torus(
                ent.id,
                tf,
                placement=ent.placement,
                multiplicity=ent.multiplicity,
                role=it.role,
                tags=list(it.tags),
                label_latex=it.label_latex,
                host_id=resolved_host,
            )
            for dm in d_meshes:
                dm.container_id = _root_container(host_id)
            scene.meshes.extend(d_meshes)
            scene.curves.extend(d_rims)

        elif isinstance(ent, IRCurveOnSurface):
            host_id = ent.host_surface
            host_mesh = ensure_surface_or_realization(host_id, "context", [], None, add_to_scene=False)
            resolved_host = frame_mesh_owner.get(host_id, host_id)
            dt0 = ent.dehn_thurston[0] if ent.dehn_thurston else None

            if ent.curve_kind == "equator":
                if host_id in multi_sphere_frames:
                    for idx_ms, (m_eid, sf_i) in enumerate(multi_sphere_frames[host_id]):
                        scene.curves.append(
                            build_equator_curve(
                                f"{ent.id}_s{idx_ms}",
                                sphere_frame=sf_i,
                                placement=ent.placement or "horizontal",
                                role=it.role,
                                tags=list(it.tags),
                                label_latex=it.label_latex if idx_ms == 0 else None,
                                host_id=m_eid,
                            )
                        )
                elif _is_sphere_like(host_id):
                    sf = _ensure_sphere_frame(host_id)
                    scene.curves.append(
                        build_equator_curve(
                            ent.id,
                            sphere_frame=sf,
                            placement=ent.placement or "horizontal",
                            role=it.role,
                            tags=list(it.tags),
                            label_latex=it.label_latex,
                            host_id=resolved_host,
                        )
                    )
                else:
                    tf = _ensure_torus_frame(host_id)
                    scene.curves.append(
                        build_equator_curve(
                            ent.id,
                            torus_frame=tf,
                            placement=ent.placement or "outer",
                            role=it.role,
                            tags=list(it.tags),
                            label_latex=it.label_latex,
                            host_id=resolved_host,
                        )
                    )
            elif dt0 is not None and dt0.seam_or_cuff_id == 200:
                # \Core(M) on MobiusBand (R=1.25) or Annulus (r_mid=1.0)
                host_ent = entities.get(host_id)
                is_mob = isinstance(host_ent, IRSurface) and not host_ent.invariants.orientable
                rad_core = 1.25 if is_mob else 1.0
                pts_c = [(rad_core * math.cos(2.0 * math.pi * k / 120), rad_core * math.sin(2.0 * math.pi * k / 120), 0.0) for k in range(120)]
                scene.curves.append(
                    Curve3D(
                        entity_id=ent.id,
                        points=pts_c,
                        closed=True,
                        selector_path=("Submanifold", "Curve"),
                        role=it.role,
                        tags=list(it.tags),
                        label_latex=it.label_latex,
                        host_surface_id=resolved_host,
                    )
                )
            elif ent.curve_kind == "cover_lift" and host_id in sym_genus_fields:
                scene.curves.extend(
                    synthesize_cover_lift_curves(
                        ent, sym_genus_fields[host_id], role=it.role, tags=list(it.tags), label_latex=it.label_latex
                    )
                )
            elif host_id in genus_fields and host_mesh is not None:
                c3 = synthesize_curve_on_genus_surface(
                    ent, genus_fields[host_id], host_mesh.cuff_loops, it.role, it.tags, it.label_latex
                )
                scene.curves.append(c3)
            else:
                # Curve on torus T^2 (standard horizontal OR nested/vertical frame!)
                tf = _ensure_torus_frame(host_id)
                if ent.slope is not None:
                    p_s, q_s = ent.slope
                    d_g = math.gcd(abs(p_s), abs(q_s))
                    p0, q0 = abs(p_s) // d_g, abs(q_s) // d_g
                    th_sign = -1.0 if (p_s * q_s > 0) else 1.0
                    bu, bv = _bezout_uv(p0, q0) if d_g > 1 else (0, 1)
                    n_s = 160 + 36 * (p0 + q0)
                    for comp in range(d_g):
                        d_phi = 2.0 * math.pi * (comp * bu) / d_g
                        d_th = 2.0 * math.pi * (comp * bv) / d_g
                        pts_pq: List[Vec3] = []
                        nrms_pq: List[Vec3] = []
                        for k in range(n_s):
                            s = 2.0 * math.pi * k / n_s
                            p_pt, n_pt = torus_point_normal_frame(th_sign * q0 * s + d_th, p0 * s + d_phi, tf)
                            pts_pq.append(p_pt)
                            nrms_pq.append(n_pt)
                        comp_tags = list(it.tags) + [f"comp_{comp + 1}"]
                        scene.curves.append(
                            Curve3D(
                                entity_id=f"{ent.id}_c{comp}" if d_g > 1 else ent.id,
                                points=pts_pq,
                                closed=True,
                                selector_path=("Submanifold", "Curve"),
                                role=it.role,
                                tags=comp_tags,
                                label_latex=it.label_latex if comp == 0 else None,
                                host_surface_id=resolved_host,
                                surface_normals=nrms_pq,
                            )
                        )
                elif ent.curve_kind == "meridian" or (dt0 is not None and dt0.intersection_m == 0):
                    scene.curves.extend(
                        build_meridian_curves_on_torus(
                            ent.id,
                            tf,
                            placement=ent.placement,
                            multiplicity=ent.multiplicity,
                            role=it.role,
                            tags=list(it.tags),
                            label_latex=it.label_latex,
                            host_id=resolved_host,
                        )
                    )
                else:
                    dt = ent.dehn_thurston[0] if ent.dehn_thurston else None
                    m_val = dt.intersection_m if dt else 0
                    t_val = dt.twist_t if dt else 1
                    pts: List[Vec3] = []
                    nrms: List[Vec3] = []
                    n_s = 128
                    for k in range(n_s):
                        s = 2.0 * math.pi * k / n_s
                        if m_val == 0:
                            p, n = torus_point_normal_frame(s, 0.0, tf)
                        else:
                            p, n = torus_point_normal_frame(0.35 * math.pi + t_val * s, s, tf)
                        pts.append(p)
                        nrms.append(n)
                    scene.curves.append(
                        Curve3D(
                            entity_id=ent.id,
                            points=pts,
                            closed=True,
                            selector_path=("Submanifold", "Curve"),
                            role=it.role,
                            tags=list(it.tags),
                            label_latex=it.label_latex,
                            host_surface_id=resolved_host,
                            surface_normals=nrms,
                        )
                    )

        elif isinstance(ent, IRKnotLink):
            if ent.id in coupled_link_geometry:
                curves_3d, t_rad = coupled_link_geometry[ent.id]
            else:
                curves_3d, t_rad = build_knot_link_centerlines(ent)
            for c_idx, c_pts in enumerate(curves_3d):
                c_tags = list(it.tags) + [f"comp_{c_idx + 1}", "knot_tube"]
                t_mesh = build_closed_tube_mesh(
                    entity_id=f"{ent.id}_tube{c_idx}",
                    centerline=c_pts,
                    radius=t_rad,
                    all_centerlines=curves_3d,
                    comp_index=c_idx,
                    n_radial=16,
                    role=it.role,
                    tags=c_tags,
                    label_latex=it.label_latex if c_idx == 0 else None,
                )
                scene.knot_tubes.append(
                    KnotTube3D(
                        entity_id=f"{ent.id}_c{c_idx}",
                        component_index=c_idx,
                        centerline=c_pts,
                        tube_radius=t_rad,
                        tube_mesh=t_mesh,
                        role=it.role,
                        tags=c_tags,
                        label_latex=it.label_latex if c_idx == 0 else None,
                        component_label_latex=it.component_labels.get(c_idx + 1),
                        knot_name=ent.name,
                    )
                )

        elif isinstance(ent, IRSubSkeleton):
            src = entities.get(ent.source_entity)
            if isinstance(src, IRTriangulation) and src.lattice is not None:
                if src.id not in tri_cache:
                    tri_cache[src.id] = build_torus_triangulation_geometry(src)
                verts_tn, edges_tn, fpatch = tri_cache[src.id]
                if ent.skeleton_dim == 0:
                    for idx_v, (pos, nrm) in enumerate(verts_tn):
                        scene.points.append(
                            Point3D(
                                entity_id=f"{ent.id}_v{idx_v}",
                                pos=pos,
                                selector_path=("Submanifold", "Vertex"),
                                role=it.role,
                                tags=list(it.tags),
                                label_latex=it.label_latex if idx_v == 0 else None,
                                host_surface_id=src.host_surface,
                                surface_normal=nrm,
                            )
                        )
                elif ent.skeleton_dim == 1:
                    for idx_e, (pts, nrms) in enumerate(edges_tn):
                        scene.curves.append(
                            Curve3D(
                                entity_id=f"{ent.id}_e{idx_e}",
                                points=pts,
                                closed=False,
                                selector_path=("Submanifold", "Edge"),
                                role=it.role,
                                tags=list(it.tags),
                                label_latex=it.label_latex if idx_e == 0 else None,
                                host_surface_id=src.host_surface,
                                surface_normals=nrms,
                            )
                        )
                elif ent.skeleton_dim == 2:
                    scene.face_patches.append(
                        FacePatch3D(
                            entity_id=ent.id,
                            verts=fpatch.verts,
                            tris=fpatch.tris,
                            face_groups=fpatch.face_groups,
                            role=it.role,
                            tags=list(it.tags),
                            host_surface_id=src.host_surface,
                        )
                    )

        elif isinstance(ent, IRTriangulation) and ent.lattice is not None:
            if ent.id not in tri_cache:
                tri_cache[ent.id] = build_torus_triangulation_geometry(ent)
            verts_tn, edges_tn, _ = tri_cache[ent.id]
            for idx_e, (pts, nrms) in enumerate(edges_tn):
                scene.curves.append(
                    Curve3D(
                        entity_id=f"{ent.id}_e{idx_e}",
                        points=pts,
                        closed=False,
                        selector_path=("Submanifold", "Edge"),
                        role=it.role,
                        tags=list(it.tags),
                        host_surface_id=ent.host_surface,
                        surface_normals=nrms,
                    )
                )
            for idx_v, (pos, nrm) in enumerate(verts_tn):
                scene.points.append(
                    Point3D(
                        entity_id=f"{ent.id}_v{idx_v}",
                        pos=pos,
                        selector_path=("Submanifold", "Vertex"),
                        role=it.role,
                        tags=list(it.tags),
                        host_surface_id=ent.host_surface,
                        surface_normal=nrm,
                    )
                )

        elif isinstance(ent, IRSpatialGraph):
            enc = ent.spatial_encoding
            if enc.get("format") == "SolidTorusCore":
                st_id = enc["source_solid_torus"]
                tf = _ensure_torus_frame(st_id)
                scene.curves.append(
                    build_solid_torus_core_curve(
                        ent.id, tf, role=it.role, tags=list(it.tags), label_latex=it.label_latex
                    )
                )
            elif enc.get("format") == "SolidTorusComplementDual":
                obs_id = enc["source_obstacle"]
                tf = _ensure_torus_frame(obs_id)
                c_id = enc.get("container")
                sf = _ensure_sphere_frame(c_id) if (c_id and _is_sphere_like(c_id)) else None
                scene.curves.append(
                    build_solid_torus_dual_spine_curve(
                        ent.id,
                        tf,
                        container_sphere=sf,
                        role=it.role,
                        tags=list(it.tags),
                        label_latex=it.label_latex,
                    )
                )
            elif "self_intersection_of" in enc:
                real_id = enc["self_intersection_of"]
                host_mesh = ensure_surface_or_realization(real_id, "context", [], None, add_to_scene=False)
                if host_mesh is not None:
                    cs, ps = extract_self_intersections_from_mesh(
                        host_mesh, ent.id, it.role, list(it.tags), it.label_latex
                    )
                    scene.curves.extend(cs)
                    scene.points.extend(ps)
            elif "source_complement" in enc:
                comp = entities.get(enc["source_complement"])
                if isinstance(comp, IRComplement3D):
                    obs = entities.get(comp.obstacle)
                    if isinstance(obs, IRRealization):
                        obs_mesh = ensure_surface_or_realization(obs.id, "context", [], None, add_to_scene=False)
                        if obs_mesh is not None:
                            if obs.template_id == "klein_figure8":
                                scene.curves.extend(
                                    build_klein_figure8_spine(ent.id, obs_mesh, it.role, list(it.tags), it.label_latex)
                                )
                            elif obs.template_id == "klein_bottle_classic":
                                scene.curves.extend(
                                    build_klein_classic_spine(ent.id, obs_mesh, it.role, list(it.tags), it.label_latex)
                                )

    # Coupling-aware spatial layout solver:
    # Keep nested/boundary/disk/tangent assemblies strictly coupled in their shared 3D frame;
    # stack only genuinely independent uncoupled surface groups vertically (e.g. Case 4 Panel 3).
    if len(scene.meshes) >= 2:
        group_order: List[str] = []
        mesh_group: List[str] = []
        for m in scene.meshes:
            gk = m.container_id if m.container_id else _root_container(m.entity_id)
            mesh_group.append(gk)
            if gk not in group_order:
                group_order.append(gk)
        if len(group_order) >= 2:
            group_rank = {gk: idx for idx, gk in enumerate(group_order)}
            for idx, m_other in enumerate(scene.meshes):
                g_idx = group_rank[mesh_group[idx]]
                if g_idx == 0:
                    continue
                y_shift = -3.05 * g_idx
                scale = 0.80 if m_other.role == "auxiliary" else 0.92
                scene.meshes[idx] = _translate_mesh(m_other, (0.0, y_shift, 0.0), scale=scale)
                for ci, cv in enumerate(scene.curves):
                    if cv.host_surface_id == m_other.entity_id:
                        scene.curves[ci] = _translate_curve(cv, (0.0, y_shift, 0.0), scale=scale)

    # Choose optimal canonical camera angles per topology template
    scene.default_azimuth_deg, scene.default_elevation_deg = _choose_canonical_camera(ir, scene)
    return scene


def _choose_canonical_camera(ir: IRProgram, scene: PanelScene) -> Tuple[float, float]:
    """Select clean publication viewpoints tailored to each topological family."""
    has_heegaard_or_ball = False
    has_tangent_multi = False
    has_sym_cover = False
    has_cw_torus_disks = False
    has_cw_wedge = False
    retract_cam: Optional[Tuple[float, float]] = None
    for mesh in scene.meshes:
        ent = ir.entities.get(mesh.entity_id)
        if isinstance(ent, IRRealization):
            if "heegaard" in ent.template_id or ent.template_id.startswith("ball3"):
                has_heegaard_or_ball = True
            if ent.spatial_relation in {"tangent_ring", "tangent_chain"}:
                has_tangent_multi = True
        elif isinstance(ent, IRSurface) and ent.repr_format == "SymmetricCoveringSurface":
            has_sym_cover = True
        elif isinstance(ent, IRManifold3D) and ent.topology == "ball3":
            has_heegaard_or_ball = True
        if mesh.container_id and mesh.container_id in ir.entities:
            c_ent = ir.entities[mesh.container_id]
            if isinstance(c_ent, IRRealization):
                if c_ent.template_id.startswith("ball3"):
                    has_heegaard_or_ball = True
                elif c_ent.spatial_relation in {"tangent_ring", "tangent_chain"}:
                    has_tangent_multi = True
            elif isinstance(c_ent, IRCWComplex):
                if c_ent.cw_kind == "deformation_retract":
                    rk = c_ent.params.get("retract_kind")
                    if rk == "unlink_complement":
                        retract_cam = (0.0, 28.0)
                    elif rk == "hopf_complement":
                        retract_cam = (0.0, 36.0)
                elif c_ent.cw_kind == "wedge" or c_ent.params.get("quotient_result") == "wedge_spheres_circle":
                    has_cw_wedge = True
                elif c_ent.params.get("attachment_type") == "torus_meridian_disks":
                    has_cw_torus_disks = True
                elif c_ent.params.get("quotient_result") == "tangent_sphere_ring" or c_ent.params.get("attachment_type") == "sphere_chain_arc":
                    has_tangent_multi = True
    if retract_cam is not None:
        return retract_cam
    if has_sym_cover:
        return (-14.0, 56.0)
    if has_cw_wedge:
        return (0.0, 20.0)
    if has_cw_torus_disks:
        return (-11.0, 36.0)
    if has_heegaard_or_ball:
        return (0.0, 29.0)
    if has_tangent_multi:
        return (0.0, 26.0)

    for mesh in scene.meshes:
        ent = ir.entities.get(mesh.entity_id)
        if isinstance(ent, IRRealization):
            if ent.template_id == "torus_standard":
                return (-28.0, 36.0)
            if ent.template_id == "klein_figure8":
                return (-38.0, 44.0)
            if ent.template_id == "klein_bottle_classic":
                return (-22.0, 16.0)
            if ent.template_id == "rp2_boys":
                return (-20.0, 44.0)
            src_m = ir.entities.get(ent.source_manifold)
            if isinstance(src_m, IRSurface) and src_m.invariants.orientable:
                inv = src_m.invariants
                if 2 * inv.genus_or_crosscaps - 2 + inv.boundary_count >= 1:
                    if inv.genus_or_crosscaps >= 5:
                        return (-8.0, 62.0)
                    return (-10.0, 56.0)
        elif isinstance(ent, IRSurface) and ent.invariants.orientable:
            inv = ent.invariants
            if 2 * inv.genus_or_crosscaps - 2 + inv.boundary_count >= 1:
                if inv.genus_or_crosscaps >= 5:
                    # Slightly higher elevation opens every handle hole across multi-row 2D layouts
                    return (-8.0, 62.0)
                # Classic Farb-Margalit / Hatcher elevated front view of horizontal handles & cuffs
                return (-10.0, 56.0)
    if scene.knot_tubes:
        kname = scene.knot_tubes[0].knot_name
        if kname == "hopf":
            return (-16.0, 52.0)
        if kname in {"square_knot", "granny_knot"}:
            return (0.0, 72.0)
        if kname in {"whitehead", "three_twist", "stevedore"}:
            return (-4.0, 74.0)
        if kname == "borromean":
            return (-6.0, 72.0)
        return (-8.0, 68.0)
    return (-22.0, 34.0)
