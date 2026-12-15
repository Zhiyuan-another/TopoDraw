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
    IRComplement3D,
    IRCurveOnSurface,
    IRKnotLink,
    IRPanel,
    IRPanelItem,
    IRPlanarDiagram,
    IRProgram,
    IRRealization,
    IRSpatialGraph,
    IRSubSkeleton,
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
    side: str  # "right" | "left" | "top_right" | "bottom_right"
    x_cut: float
    center_y: float
    radius: float
    axis_sign: float  # +1 for right (+x), -1 for left (-x)


class GenusSurfaceField:
    """C^2-smooth signed distance field for orientable surface Sigma_{g,b} in R^3.

    Handles lie cleanly in the xy-plane along the x-axis (classic Farb-Margalit &
    Hatcher orientation), with smooth flared tubular cuffs at the ends.
    """

    def __init__(self, g: int, b: int) -> None:
        self.g = max(1, g)
        self.b = max(0, b)
        self.R = 0.96
        self.r = 0.40
        self.spacing = 2.08
        self.blend_k = 0.34
        self.centers: List[float] = [(i - (self.g - 1) * 0.5) * self.spacing for i in range(self.g)]
        self.cuffs: List[CuffSpec] = []

        # Place boundary cuffs symmetrically:
        # b=1 -> flared cuff on right (+x) like Farb-Margalit Sigma_{2,1}
        # b=2 -> flared cuffs on left (-x) and right (+x) like Sigma_{3,2}
        # b>=3 -> left, right, plus flared side cuffs
        cuff_r = 0.32
        if self.b >= 1:
            x_right = self.centers[-1] + self.R + self.r + 0.58
            self.cuffs.append(CuffSpec(index=1, side="right", x_cut=x_right, center_y=0.0, radius=cuff_r, axis_sign=1.0))
        if self.b >= 2:
            x_left = self.centers[0] - self.R - self.r - 0.58
            self.cuffs.append(CuffSpec(index=2, side="left", x_cut=x_left, center_y=0.0, radius=cuff_r, axis_sign=-1.0))
        for extra in range(3, self.b + 1):
            sign_y = 1.0 if (extra % 2 == 1) else -1.0
            x_extra = self.centers[-1] + self.R + self.r + 0.52
            self.cuffs.append(
                CuffSpec(
                    index=extra,
                    side="extra",
                    x_cut=x_extra,
                    center_y=sign_y * 0.72,
                    radius=0.26,
                    axis_sign=1.0,
                )
            )

    def sdf(self, x: float, y: float, z: float) -> float:
        R = self.R
        r = self.r
        k = self.blend_k
        # Smooth union of g horizontal tori
        c0 = self.centers[0]
        dx0 = x - c0
        q0 = math.hypot(dx0, y) - R
        d = math.hypot(q0, z) - r
        for cx in self.centers[1:]:
            dx = x - cx
            q = math.hypot(dx, y) - R
            di = math.hypot(q, z) - r
            d = _smin_cubic(d, di, k)

        # Smooth union of flared cylindrical boundary cuff necks
        for cf in self.cuffs:
            # Start cylinder safely outside the handle's inner hole so the hole stays 100% circular
            if cf.axis_sign > 0:
                x_start = self.centers[-1] + R + 0.14
                x_end = cf.x_cut + 0.55
            else:
                x_start = cf.x_cut - 0.55
                x_end = self.centers[0] - R - 0.14
            xc = min(max(x, x_start), x_end)
            # Gentle textbook flare near the cuff rim
            dist_from_cut = abs(x - cf.x_cut)
            flare = 0.055 * math.exp(-dist_from_cut * dist_from_cut * 4.5)
            rad = cf.radius + flare
            dc = math.sqrt((x - xc) ** 2 + (y - cf.center_y) ** 2 + z * z) - rad
            d = _smin_cubic(d, dc, 0.25)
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

    def ao_at(self, p: Vec3) -> float:
        # Smooth ambient occlusion: deepest near each handle hole inner wall & saddle
        x, y, z = p
        best_inner = 0.0
        for cx in self.centers:
            rho = math.hypot(x - cx, y)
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
) -> Tuple[List[Vec3], List[Vec3], List[float], List[Tuple[int, int, int]]]:
    """Clip a triangle mesh cleanly to the half-space plane_val(p) <= 0."""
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
    out_tris: List[Tuple[int, int, int]] = []
    for i0, i1, i2 in tris:
        d0, d1, d2 = vals[i0], vals[i1], vals[i2]
        in0, in1, in2 = d0 <= 0.0, d1 <= 0.0, d2 <= 0.0
        cnt = int(in0) + int(in1) + int(in2)
        if cnt == 3:
            out_tris.append((i0, i1, i2))
        elif cnt == 0:
            continue
        elif cnt == 1:
            # Rotate so v0 is the single inside vertex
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
            # cnt == 2: rotate so v2 is the single outside vertex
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
    # Compute tight bounding box
    x_min = field_obj.centers[0] - field_obj.R - field_obj.r - 0.35
    x_max = field_obj.centers[-1] + field_obj.R + field_obj.r + 0.35
    for cf in field_obj.cuffs:
        if cf.axis_sign > 0:
            x_max = max(x_max, cf.x_cut + 0.45)
        else:
            x_min = min(x_min, cf.x_cut - 0.45)
    y_min = -(field_obj.R + field_obj.r + 0.32)
    y_max = field_obj.R + field_obj.r + 0.32
    z_min = -(field_obj.r + 0.30)
    z_max = field_obj.r + 0.30

    # Target isotropic grid step (finer for g<=2, balanced for g>=3 so meshing takes <120ms)
    step = 0.088 if field_obj.g <= 2 else 0.105
    nx = max(12, int(math.ceil((x_max - x_min) / step)))
    ny = max(12, int(math.ceil((y_max - y_min) / step)))
    nz = max(10, int(math.ceil((z_max - z_min) / step)))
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

    # Clip open boundary cuffs cleanly to produce exact circular rims
    boundary_loops: List[List[Vec3]] = []
    cuff_loops: Dict[int, List[Vec3]] = {}
    for cf in field_obj.cuffs:
        if cf.axis_sign > 0:
            plane_fn = lambda p, xc=cf.x_cut: p[0] - xc
        else:
            plane_fn = lambda p, xc=cf.x_cut: xc - p[0]
        snap_fn = lambda p, xc=cf.x_cut: field_obj.project_in_x_plane(xc, p[1], p[2])
        verts, normals, ao, tris = _clip_mesh_plane(
            verts, normals, ao, tris, plane_fn, snap_fn=snap_fn, normal_fn=field_obj.normal
        )
        # Sample exact smooth circular rim for Boundary & \Cuff(S, idx)
        loop: List[Vec3] = []
        n_rim = 64
        for k in range(n_rim):
            ang = 2.0 * math.pi * k / n_rim
            y0 = cf.center_y + (cf.radius + 0.06) * math.cos(ang)
            z0 = (cf.radius + 0.06) * math.sin(ang)
            loop.append(field_obj.project_in_x_plane(cf.x_cut, y0, z0))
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
        w_idx = max(1, min(field_obj.g - 1, cid - 50))
        x_w = 0.5 * (field_obj.centers[w_idx - 1] + field_obj.centers[w_idx])
        n_samp = 72
        for k in range(n_samp):
            ang = 2.0 * math.pi * k / n_samp
            # Ray-march outward in (y, z) plane from (x_w, 0, 0) until sdf changes sign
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
    else:
        # Handle i (1-indexed)
        h_idx = max(1, min(field_obj.g, cid)) - 1
        cx = field_obj.centers[h_idx]
        R = field_obj.R
        r = field_obj.r

        if m == 0:
            # Meridian \alpha_i: encircles the bottom bridge of handle i
            n_samp = 72
            for k in range(n_samp):
                phi = 2.0 * math.pi * k / n_samp
                x = cx
                y = -(R + r * math.cos(phi))
                z = r * math.sin(phi)
                pts.append(field_obj.project((x, y, z)))
        else:
            # Longitude \beta_i (t_tw == 0) or Dehn twist T_{\alpha_i}^{t_tw}(\beta_i)
            twist_k = t_tw
            n_samp = 160 + 56 * abs(twist_k)
            # Place base longitude along the upper-inner crest (phi0 = 0.58*pi -> rad < spacing/2)
            # so adjacent handles never collide across the separating waist bridge.
            phi0 = 0.58 * math.pi
            # Concentrate helical meridian wraps cleanly along the bottom arc around theta = -pi/2
            half_band = min(0.76 * math.pi, 0.34 * math.pi + 0.14 * math.pi * abs(twist_k))
            for idx_s in range(n_samp):
                u = -math.pi + 2.0 * math.pi * idx_s / n_samp
                theta = -0.5 * math.pi + u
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
                y = rad * math.sin(theta)
                z = r * math.sin(phi)
                # Clamp x cleanly inside this handle's territory so waist never grabs the curve
                if field_obj.g > 1:
                    if h_idx > 0:
                        x_left_lim = 0.5 * (field_obj.centers[h_idx - 1] + cx) + 0.10
                        if x < x_left_lim:
                            x = x_left_lim
                    if h_idx < field_obj.g - 1:
                        x_right_lim = 0.5 * (cx + field_obj.centers[h_idx + 1]) - 0.10
                        if x > x_right_lim:
                            x = x_right_lim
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

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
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


def _klein_fig8_eval(u: float, v: float, R: float = 1.92, s: float = 0.66) -> Vec3:
    cu2, su2 = math.cos(0.5 * u), math.sin(0.5 * u)
    sv, s2v = math.sin(v), math.sin(2.0 * v)
    rad = R + s * (cu2 * sv - su2 * s2v)
    return (
        rad * math.cos(u),
        rad * math.sin(u),
        s * (su2 * sv + cu2 * s2v),
    )


def build_klein_figure8_mesh(entity_id: str, role: str = "primary", tags: Optional[List[str]] = None) -> SurfaceMesh:
    """Smooth figure-8 Klein bottle immersion with exact Klein chart UVs and sparse cross-section ribs."""
    mesh = _build_parametric_grid_mesh(
        entity_id,
        _klein_fig8_eval,
        0.0, 2.0 * math.pi,
        0.0, 2.0 * math.pi,
        nu=84, nv=52,
        wrap_u=False, wrap_v=True,
        two_sided=True,
        role=role,
        tags=tags,
        chart_topology="klein_u",
        is_immersion=True,
    )
    mesh.ao = [
        min(1.0, max(0.0, (1.92 - math.hypot(v[0], v[1])) / 0.85) * 0.72)
        for v in mesh.verts
    ]
    # Sparse cross-section figure-8 ribs so the twisted immersion geometry reads immediately
    guides: List[Tuple[List[Vec3], bool]] = []
    for k in range(6):
        u_rib = 2.0 * math.pi * k / 6.0
        guides.append(([_klein_fig8_eval(u_rib, 2.0 * math.pi * j / 64) for j in range(64)], True))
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
    """2-component complement spine of figure-8 Klein bottle relaxed via 3D distance field."""
    R, s = 1.92, 0.66
    df = MeshDistanceField(mesh.verts, mesh.tris, grid_res=22)

    # C_in: (2,1)-cable centered inside the bounded figure-8 interior lobes
    seed_in = [
        (
            (R + 0.56 * s * math.cos(0.5 * t)) * math.cos(t),
            (R + 0.56 * s * math.cos(0.5 * t)) * math.sin(t),
            0.56 * s * math.sin(0.5 * t),
        )
        for t in [4.0 * math.pi * k / 64 for k in range(64)]
    ]
    rel_in = relax_complement_spine(
        seed_in, df, target_clearance=0.22, hard_min_clearance=0.10, iterations=8, smooth_weight=0.28, maximize_medial=False
    )
    c_in = _eval_catmull_rom_closed(rel_in, 144)

    # C_ext: exterior loop threading cleanly through the central hole (0,0,0)
    seed_ext = [
        (1.62 - 1.62 * math.cos(ang), 0.0, 1.48 * math.sin(ang))
        for ang in [2.0 * math.pi * k / 48 for k in range(48)]
    ]
    rel_ext = relax_complement_spine(
        seed_ext, df, target_clearance=0.30, hard_min_clearance=0.16, iterations=8, smooth_weight=0.28, maximize_medial=False
    )
    c_ext = _eval_catmull_rom_closed(rel_ext, 96)

    return [
        Curve3D(
            entity_id=f"{entity_id}_ext",
            points=c_ext,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=tags,
            label_latex=label,
        ),
        Curve3D(
            entity_id=f"{entity_id}_in",
            points=c_in,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=tags,
            label_latex=None,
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

    return [
        Curve3D(
            entity_id=f"{entity_id}_ext",
            points=c_ext,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=tags,
            label_latex=label,
        ),
        Curve3D(
            entity_id=f"{entity_id}_in",
            points=c_in,
            closed=True,
            selector_path=("SpatialGraph", "Edge"),
            role=role,
            tags=tags,
            label_latex=None,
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

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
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

    if c_num == 4:
        # Canonical Solomon's link 4_1^2: two interlocking smooth ovals meeting at 4 symmetric crossings
        a, b = 1.42, 0.74
        n_s = 128
        s1 = [(a * math.cos(2.0 * math.pi * k / n_s), b * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)]
        s2 = [(b * math.cos(2.0 * math.pi * k / n_s), a * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)]
        strands = [s1, s2]
        # Exact intersection coordinates (sx * c, sy * c)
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
            crossings.append(
                PlanarCrossing2D(
                    pos=(px, py),
                    over_dir=d1 if s1_over else d2,
                    under_dir=d2 if s1_over else d1,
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

    # Cache synthesized host surfaces & fields so curves/skeletons share exact geometry
    surface_meshes: Dict[str, SurfaceMesh] = {}
    genus_fields: Dict[str, GenusSurfaceField] = {}
    tri_cache: Dict[str, Tuple[List[Tuple[Vec3, Vec3]], List[Tuple[List[Vec3], List[Vec3]]], FacePatch3D]] = {}

    def ensure_surface_or_realization(
        eid: str, role: str, tags: List[str], label: Optional[str], add_to_scene: bool
    ) -> Optional[SurfaceMesh]:
        if eid in surface_meshes:
            mesh = surface_meshes[eid]
            if add_to_scene and mesh not in scene.meshes:
                mesh.role = role
                mesh.tags = list(tags)
                mesh.label_latex = label
                scene.meshes.append(mesh)
            return mesh

        ent = entities[eid]
        mesh: Optional[SurfaceMesh] = None

        if isinstance(ent, IRSurface):
            inv = ent.invariants
            if inv.orientable:
                if inv.genus_or_crosscaps == 0 and inv.boundary_count == 0:
                    mesh = build_sphere_mesh(eid, role=role, tags=tags)
                elif inv.genus_or_crosscaps == 0 and inv.boundary_count == 1:
                    mesh = build_disk_mesh(eid, role=role, tags=tags)
                elif inv.genus_or_crosscaps == 0 and inv.boundary_count == 2:
                    mesh = build_annulus_mesh(eid, role=role, tags=tags)
                elif inv.genus_or_crosscaps == 1 and inv.boundary_count == 0:
                    mesh = build_torus_mesh(eid, role=role, tags=tags)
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
            if tpl == "torus_standard":
                mesh = build_torus_mesh(eid, role=role, tags=tags)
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
                    elif inv.orientable and (inv.genus_or_crosscaps >= 2 or inv.boundary_count >= 1):
                        fld = GenusSurfaceField(inv.genus_or_crosscaps, inv.boundary_count)
                        mesh, fld = build_genus_surface_mesh(eid, fld, role=role, tags=tags)
                        genus_fields[eid] = fld
                    elif inv.orientable and inv.genus_or_crosscaps == 1:
                        mesh = build_torus_mesh(eid, role=role, tags=tags)
                    else:
                        mesh = build_sphere_mesh(eid, role=role, tags=tags)

        if mesh is not None:
            mesh.label_latex = label
            surface_meshes[eid] = mesh
            if add_to_scene:
                scene.meshes.append(mesh)
        return mesh

    # Pass 1: realize all explicitly rendered surfaces / realizations
    for it in items:
        ent = entities.get(it.entity)
        if isinstance(ent, (IRSurface, IRRealization)):
            ensure_surface_or_realization(it.entity, it.role, it.tags, it.label_latex, add_to_scene=True)

    # Pass 2: realize curves, triangulations, skeletons, spatial graphs, self-intersections
    for it in items:
        ent = entities.get(it.entity)
        if ent is None or isinstance(ent, (IRSurface, IRRealization)):
            continue

        if isinstance(ent, IRCurveOnSurface):
            host_id = ent.host_surface
            host_mesh = ensure_surface_or_realization(host_id, "context", [], None, add_to_scene=False)
            dt0 = ent.dehn_thurston[0] if ent.dehn_thurston else None
            if dt0 is not None and dt0.seam_or_cuff_id == 200:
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
                        host_surface_id=host_id,
                    )
                )
            elif host_id in genus_fields and host_mesh is not None:
                c3 = synthesize_curve_on_genus_surface(
                    ent, genus_fields[host_id], host_mesh.cuff_loops, it.role, it.tags, it.label_latex
                )
                scene.curves.append(c3)
            else:
                # Curve on standard torus T^2 (supports exact (p, q) torus knots & links!)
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
                            p_pt, n_pt = torus_point_normal(th_sign * q0 * s + d_th, p0 * s + d_phi)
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
                                host_surface_id=host_id,
                                surface_normals=nrms_pq,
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
                            p, n = torus_point_normal(s, 0.0)
                        else:
                            p, n = torus_point_normal(0.35 * math.pi + t_val * s, s)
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
                            host_surface_id=host_id,
                            surface_normals=nrms,
                        )
                    )

        elif isinstance(ent, IRKnotLink):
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
            if "self_intersection_of" in enc:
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

    # Multi-surface non-overlapping layout (e.g., Case 4 Panel 3: S alongside M_sum)
    if len(scene.meshes) >= 2:
        # Stack independent surfaces cleanly along screen-vertical (world y/z)
        # Keep primary/focused surface at top, auxiliary surface slightly smaller below
        first_mesh = scene.meshes[0]
        for idx in range(1, len(scene.meshes)):
            m_other = scene.meshes[idx]
            # Offset secondary mesh downward in world y so it never collides with first_mesh
            y_shift = -3.05 * idx
            scale = 0.80 if m_other.role == "auxiliary" else 0.92
            scene.meshes[idx] = _translate_mesh(m_other, (0.0, y_shift, 0.0), scale=scale)
            # Also translate any curves attached to that secondary mesh
            for ci, cv in enumerate(scene.curves):
                if cv.host_surface_id == m_other.entity_id:
                    scene.curves[ci] = _translate_curve(cv, (0.0, y_shift, 0.0), scale=scale)

    # Choose optimal canonical camera angles per topology template
    scene.default_azimuth_deg, scene.default_elevation_deg = _choose_canonical_camera(ir, scene)
    return scene


def _choose_canonical_camera(ir: IRProgram, scene: PanelScene) -> Tuple[float, float]:
    """Select clean publication viewpoints tailored to each topological family."""
    for mesh in scene.meshes:
        ent = ir.entities.get(mesh.entity_id)
        if isinstance(ent, IRRealization):
            if ent.template_id == "torus_standard":
                return (-28.0, 36.0)
            if ent.template_id == "klein_figure8":
                return (-24.0, 34.0)
            if ent.template_id == "klein_bottle_classic":
                return (-22.0, 16.0)
            if ent.template_id == "rp2_boys":
                return (-20.0, 44.0)
        elif isinstance(ent, IRSurface):
            if ent.invariants.genus_or_crosscaps >= 2:
                # Classic Farb-Margalit / Hatcher elevated front view of horizontal handles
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
