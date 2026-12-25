"""Shared 3D/2D scene primitives, vector utilities, and basic analytic mesh builders.

Used across Stage 2 engines (geometry.py, constraint_solver.py, graph_surface.py, cell_solver.py)
and Stage 3 renderer.py with zero circular dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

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


def ortho_basis(axis: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    """Return a right-handed orthonormal basis (u, v, n) with n = normalize(axis)."""
    n = v_norm(axis)
    ref = (1.0, 0.0, 0.0) if abs(n[0]) < 0.85 else (0.0, 1.0, 0.0)
    u = v_norm(v_cross(ref, n))
    v = v_cross(n, u)
    return u, v, n


def smin_cubic(a: float, b: float, k: float) -> float:
    """C^2-smooth polynomial cubic minimum for SDF smooth-union."""
    if k <= 1e-9:
        return a if a < b else b
    h = max(k - abs(a - b), 0.0) / k
    return (a if a < b else b) - h * h * h * k * (1.0 / 6.0)


def gauss_linking_number(loop_a: Sequence[Vec3], loop_b: Sequence[Vec3]) -> float:
    """Compute exact discrete Gauss linking integral lk(A, B) between two closed 3D polylines."""
    na, nb = len(loop_a), len(loop_b)
    if na < 3 or nb < 3:
        return 0.0
    # Subsample slightly if dense for fast O(N*M) verification
    step_a = max(1, na // 48)
    step_b = max(1, nb // 48)
    pa = [loop_a[i] for i in range(0, na, step_a)]
    pb = [loop_b[j] for j in range(0, nb, step_b)]
    ma, mb = len(pa), len(pb)
    acc = 0.0
    for i in range(ma):
        a0 = pa[i]
        a1 = pa[(i + 1) % ma]
        da = v_sub(a1, a0)
        am = v_scale(v_add(a0, a1), 0.5)
        for j in range(mb):
            b0 = pb[j]
            b1 = pb[(j + 1) % mb]
            db = v_sub(b1, b0)
            bm = v_scale(v_add(b0, b1), 0.5)
            r = v_sub(am, bm)
            r2 = v_dot(r, r)
            if r2 < 1e-10:
                continue
            r3 = r2 * math.sqrt(r2)
            acc += v_dot(r, v_cross(da, db)) / r3
    return acc / (4.0 * math.pi)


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
    face_groups: List[int]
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
    word: List[Tuple[int, int]]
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


# ============================================================================
# Shared Basic Analytic Mesh Builders (Sphere, Oriented Torus, Pinched Balloon, Tube)
# ============================================================================


def build_sphere_mesh_at(
    entity_id: str,
    center: Vec3 = (0.0, 0.0, 0.0),
    R: float = 1.2,
    nu: int = 64,
    nv: int = 32,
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
    t_list = list(tags or [])
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=t_list,
        container_id=container_id,
        transparent_shell=(role == "shell" or "shell" in t_list or "outer_shell" in t_list),
    )


def build_oriented_torus_mesh(
    entity_id: str,
    center: Vec3,
    R: float,
    r: float,
    axis: Vec3 = (0.0, 0.0, 1.0),
    n_phi: int = 84,
    n_theta: int = 40,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    container_id: Optional[str] = None,
) -> SurfaceMesh:
    u_vec, v_vec, n_vec = ortho_basis(axis)
    cx, cy, cz = center
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for i in range(n_phi):
        phi = 2.0 * math.pi * i / n_phi
        cp, sp = math.cos(phi), math.sin(phi)
        rad_dir = (cp * u_vec[0] + sp * v_vec[0], cp * u_vec[1] + sp * v_vec[1], cp * u_vec[2] + sp * v_vec[2])
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            ct, st = math.cos(th), math.sin(th)
            nrm = (ct * rad_dir[0] + st * n_vec[0], ct * rad_dir[1] + st * n_vec[1], ct * rad_dir[2] + st * n_vec[2])
            rad = R + r * ct
            pos = (cx + rad * rad_dir[0] + r * st * n_vec[0], cy + rad * rad_dir[1] + r * st * n_vec[1], cz + rad * rad_dir[2] + r * st * n_vec[2])
            verts.append(pos)
            normals.append(nrm)
            inner = max(0.0, -ct)
            ao.append(min(1.0, (inner ** 1.35) * 0.92 + max(0.0, -st) * 0.10))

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

    t_list = list(tags or [])
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=t_list,
        container_id=container_id,
        transparent_shell=(role == "shell" or "shell" in t_list),
    )


def build_pinched_balloon_mesh(
    entity_id: str,
    origin: Vec3,
    direction: Vec3,
    length: float = 1.65,
    max_radius: float = 0.56,
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    container_id: Optional[str] = None,
) -> Tuple[SurfaceMesh, Curve3D]:
    """Smooth teardrop 2-sphere pinched strictly at `origin`, extending along `direction`."""
    d_unit = v_norm(direction)
    u_vec, v_vec, _ = ortho_basis(d_unit)
    ox, oy, oz = origin

    def profile(t: float) -> Tuple[float, float]:
        if t <= 0.0 or t >= 1.0:
            return (t * length, 0.0)
        rho = max_radius * (t ** 0.78) * math.sqrt(max(0.0, 1.0 - t)) * 2.15
        return (t * length, rho)

    n_t = 34
    n_p = 44
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []

    for it in range(n_t + 1):
        t = it / n_t
        s_val, rho = profile(t)
        dt = 1e-4
        s_p, r_p = profile(min(1.0, t + dt))
        s_m, r_m = profile(max(0.0, t - dt))
        ds = max(1e-9, s_p - s_m)
        dr_ds = (r_p - r_m) / ds
        for ip in range(n_p):
            phi = 2.0 * math.pi * ip / n_p
            cp, sp = math.cos(phi), math.sin(phi)
            rad_dir = (cp * u_vec[0] + sp * v_vec[0], cp * u_vec[1] + sp * v_vec[1], cp * u_vec[2] + sp * v_vec[2])
            pos = (ox + s_val * d_unit[0] + rho * rad_dir[0], oy + s_val * d_unit[1] + rho * rad_dir[1], oz + s_val * d_unit[2] + rho * rad_dir[2])
            if it == 0:
                nrm = (-d_unit[0], -d_unit[1], -d_unit[2])
            elif it == n_t:
                nrm = d_unit
            else:
                nrm = v_norm((rad_dir[0] - dr_ds * d_unit[0], rad_dir[1] - dr_ds * d_unit[1], rad_dir[2] - dr_ds * d_unit[2]))
            verts.append(pos)
            normals.append(nrm)
            ao.append(0.30 * max(0.0, 1.0 - 2.2 * t))

    tris: List[Tuple[int, int, int]] = []
    for it in range(n_t):
        for ip in range(n_p):
            ipn = (ip + 1) % n_p
            a = it * n_p + ip
            b = it * n_p + ipn
            c = (it + 1) * n_p + ipn
            d = (it + 1) * n_p + ip
            if it > 0:
                fn = v_cross(v_sub(verts[b], verts[a]), v_sub(verts[c], verts[a]))
                tris.append((a, b, c) if v_dot(fn, normals[b]) >= 0.0 else (a, c, b))
            if it < n_t - 1:
                fn = v_cross(v_sub(verts[c], verts[a]), v_sub(verts[d], verts[a]))
                tris.append((a, c, d) if v_dot(fn, normals[d]) >= 0.0 else (a, d, c))

    # Equatorial ring at peak girth (t = 0.61)
    t_eq = 0.61
    s_eq, r_eq = profile(t_eq)
    eq_pts: List[Vec3] = []
    eq_nrms: List[Vec3] = []
    for k in range(96):
        phi = 2.0 * math.pi * k / 96
        cp, sp = math.cos(phi), math.sin(phi)
        rad_dir = (cp * u_vec[0] + sp * v_vec[0], cp * u_vec[1] + sp * v_vec[1], cp * u_vec[2] + sp * v_vec[2])
        eq_pts.append((ox + s_eq * d_unit[0] + r_eq * rad_dir[0], oy + s_eq * d_unit[1] + r_eq * rad_dir[1], oz + s_eq * d_unit[2] + r_eq * rad_dir[2]))
        eq_nrms.append(rad_dir)

    t_list = list(tags or [])
    mesh = SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=t_list,
        container_id=container_id,
        transparent_shell=(role == "shell" or "shell" in t_list or "outer_shell" in t_list),
    )
    eq_curve = Curve3D(
        entity_id=f"{entity_id}_eq",
        points=eq_pts,
        closed=True,
        selector_path=("Submanifold", "Curve"),
        role="auxiliary",
        tags=["equator"],
        host_surface_id=entity_id,
        surface_normals=eq_nrms,
    )
    return mesh, eq_curve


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

    tangents: List[Vec3] = [v_norm(v_sub(pts[(i + 1) % n], pts[(i - 1) % n])) for i in range(n)]

    t0 = tangents[0]
    ref = (1.0, 0.0, 0.0) if abs(t0[0]) < 0.85 else (0.0, 1.0, 0.0)
    u0 = v_norm(v_cross(t0, ref))
    u_frames: List[Vec3] = [u0]
    v_frames: List[Vec3] = [v_norm(v_cross(t0, u0))]
    for i in range(1, n):
        ti = tangents[i]
        u_prev = u_frames[-1]
        proj = v_sub(u_prev, v_scale(ti, v_dot(u_prev, ti)))
        if v_len(proj) < 1e-8:
            alt = (0.0, 0.0, 1.0) if abs(ti[2]) < 0.85 else (1.0, 0.0, 0.0)
            proj = v_cross(ti, alt)
        ui = v_norm(proj)
        vi = v_norm(v_cross(ti, ui))
        u_frames.append(ui)
        v_frames.append(vi)

    # Distribute holonomy twist uniformly around closed loop
    t_end = tangents[0]
    u_last = u_frames[-1]
    u_back = v_norm(v_sub(u_last, v_scale(t_end, v_dot(u_last, t_end))))
    holonomy = math.atan2(v_dot(u_back, v_frames[0]), v_dot(u_back, u_frames[0]))
    for i in range(n):
        ang = -holonomy * (i / n)
        ca, sa = math.cos(ang), math.sin(ang)
        ui, vi = u_frames[i], v_frames[i]
        u_frames[i] = v_add(v_scale(ui, ca), v_scale(vi, sa))
        v_frames[i] = v_add(v_scale(ui, -sa), v_scale(vi, ca))

    ao_per_sample = [0.0] * n
    other_pts: List[Tuple[int, int, Vec3]] = []
    if all_centerlines:
        for ci, cl in enumerate(all_centerlines):
            step = max(1, len(cl) // 64)
            for idx in range(0, len(cl), step):
                other_pts.append((ci, idx, cl[idx]))
    else:
        step = max(1, n // 64)
        for idx in range(0, n, step):
            other_pts.append((comp_index, idx, pts[idx]))

    r_ao_cut = radius * 5.2
    r_ao_cut2 = r_ao_cut * r_ao_cut
    for i in range(n):
        pi = pts[i]
        min_d2 = r_ao_cut2
        for ci, idx, q in other_pts:
            if ci == comp_index:
                cd = min((i - idx) % n, (idx - i) % n)
                if cd < max(6, n // 14):
                    continue
            dx, dy, dz = pi[0] - q[0], pi[1] - q[1], pi[2] - q[2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min_d2:
                min_d2 = d2
        if min_d2 < r_ao_cut2:
            d = math.sqrt(min_d2)
            ao_per_sample[i] = max(0.0, min(0.85, (1.0 - (d - 2.0 * radius) / (r_ao_cut - 2.0 * radius)) * 0.72))

    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for i in range(n):
        pi = pts[i]
        ui = u_frames[i]
        vi = v_frames[i]
        aoi = ao_per_sample[i]
        for j in range(n_radial):
            th = 2.0 * math.pi * j / n_radial
            ct, st = math.cos(th), math.sin(th)
            nrm = (ct * ui[0] + st * vi[0], ct * ui[1] + st * vi[1], ct * ui[2] + st * vi[2])
            verts.append((pi[0] + radius * nrm[0], pi[1] + radius * nrm[1], pi[2] + radius * nrm[2]))
            normals.append(nrm)
            ao.append(aoi)

    tris: List[Tuple[int, int, int]] = []
    for i in range(n):
        inext = (i + 1) % n
        for j in range(n_radial):
            jnext = (j + 1) % n_radial
            a = i * n_radial + j
            b = inext * n_radial + j
            c = inext * n_radial + jnext
            d = i * n_radial + jnext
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
    )
