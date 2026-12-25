"""Stage 2: General 3D Cellular Building-Block Realization Engine (\\begin{assemble}).

Realizes Zero-3D IRCellComplex (0/1/2/3-skeletons composed of planar & curved
building-block tiles) into smooth, watertight, outward-oriented 3D meshes,
1-skeleton edges/seams, and 0-skeleton vertices.

Zero hardcoded case templates — 4 unified geometric engines:
  1. Seam-Port Curved Lego Engine: arbitrary orientable assemblies of \\Pants,
     \\Tube / \\Cylinder, \\Arch, \\Dome, \\FlatDisk / \\Disk, \\Cone, \\Annulus,
     \\Plate, \\Hub / \\Patch, \\WedgeCap / \\WedgeDome, \\Homotopy / \\PinchTube
     glued along \\mathbb{S}^1, \\Loop(v), or wedge bouquet seam cycles (plus optional 3-cells).
  2. Fundamental-Polygon Self-Glued CW Surface Engine: orientable self-glued
     2-cells (e.g. 1-quad torus \\Quad(a,b,a^{-1},b^{-1}) or 4g-gon \\Sigma_g)
     realized smoothly in R^3 with their 1-skeleton loops.
  3. Parallel-Arc Globe & Multi-Edge Sphere Engine: 2-vertex / k-arc equators
     and meridian lunes with curved domes, strips, and disks.
  4. General Polyhedral & Mixed Planar/Curved 0-1-2-3 Complex Solver:
     topology-aware layered/apex/saddle/book initialization + continuous 3D
     stress/planarity/volume optimization + exact planar & curved tile synthesis
     (\\Tri, \\Quad, \\Face, \\FlatDisk, \\Dome, \\Cone, \\Strip, \\Saddle, \\Tube,
     \\Arch, \\Annulus) and 3-cell chambers (\\Ball, \\Solid).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .ir import (
    IRCellComplex,
    IRCellEdge,
    IRCellFace,
    IRCellSolid,
    IRCellVertex,
)
from .scene_types import (
    Curve3D,
    Point3D,
    SurfaceMesh,
    Vec3,
    build_oriented_torus_mesh,
    build_sphere_mesh_at,
    ortho_basis,
    smin_cubic,
    v_add,
    v_cross,
    v_dot,
    v_len,
    v_lerp,
    v_norm,
    v_scale,
    v_sub,
)


# ============================================================================
# Shared Geometry Helpers
# ============================================================================


def _resample_polyline(pts: Sequence[Vec3], n_out: int, closed: bool = False) -> List[Vec3]:
    """Resample an open or closed 3D polyline uniformly by arc length."""
    if not pts:
        return []
    seq = list(pts)
    if closed:
        if len(seq) >= 2 and v_len(v_sub(seq[0], seq[-1])) > 1e-8:
            seq.append(seq[0])
    m = len(seq)
    if m == 1:
        return [seq[0]] * n_out
    cum = [0.0]
    for i in range(1, m):
        cum.append(cum[-1] + v_len(v_sub(seq[i], seq[i - 1])))
    total = cum[-1]
    if total < 1e-10:
        return [seq[0]] * n_out

    out: List[Vec3] = []
    j = 0
    for k in range(n_out):
        s = (total * k / n_out) if closed else (total * k / max(1, n_out - 1))
        while j < m - 2 and cum[j + 1] < s:
            j += 1
        seg_l = cum[j + 1] - cum[j]
        t = (s - cum[j]) / seg_l if seg_l > 1e-12 else 0.0
        t = max(0.0, min(1.0, t))
        out.append(v_lerp(seq[j], seq[j + 1], t))
    return out


def _newell_normal(pts: Sequence[Vec3]) -> Vec3:
    nx = ny = nz = 0.0
    n = len(pts)
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        nx += (p[1] - q[1]) * (p[2] + q[2])
        ny += (p[2] - q[2]) * (p[0] + q[0])
        nz += (p[0] - q[0]) * (p[1] + q[1])
    l = math.sqrt(nx * nx + ny * ny + nz * nz)
    if l < 1e-10:
        return (0.0, 0.0, 1.0)
    return (nx / l, ny / l, nz / l)


def _centroid(pts: Sequence[Vec3]) -> Vec3:
    if not pts:
        return (0.0, 0.0, 0.0)
    inv = 1.0 / len(pts)
    return (
        sum(p[0] for p in pts) * inv,
        sum(p[1] for p in pts) * inv,
        sum(p[2] for p in pts) * inv,
    )


def _circle_points(center: Vec3, normal: Vec3, radius: float, n: int = 64, start_dir: Optional[Vec3] = None) -> List[Vec3]:
    nrm = v_norm(normal)
    if start_dir is not None:
        proj = v_sub(start_dir, v_scale(nrm, v_dot(start_dir, nrm)))
        u = v_norm(proj) if v_len(proj) > 1e-6 else ortho_basis(nrm)[0]
        v = v_cross(nrm, u)
    else:
        u, v, _ = ortho_basis(nrm)
    return [
        v_add(center, v_add(v_scale(u, radius * math.cos(2.0 * math.pi * k / n)), v_scale(v, radius * math.sin(2.0 * math.pi * k / n))))
        for k in range(n)
    ]


def _ensure_outward_winding(
    verts: Sequence[Vec3],
    normals: Sequence[Vec3],
    tris: Sequence[Tuple[int, int, int]],
) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    for i0, i1, i2 in tris:
        e1 = v_sub(verts[i1], verts[i0])
        e2 = v_sub(verts[i2], verts[i0])
        fn = v_cross(e1, e2)
        n_avg = v_add(v_add(normals[i0], normals[i1]), normals[i2])
        if v_dot(fn, n_avg) < 0.0:
            out.append((i0, i2, i1))
        else:
            out.append((i0, i1, i2))
    return out


def _compute_smooth_normals_from_tris(
    verts: Sequence[Vec3],
    tris: Sequence[Tuple[int, int, int]],
    fallback: Vec3 = (0.0, 0.0, 1.0),
) -> List[Vec3]:
    acc = [[0.0, 0.0, 0.0] for _ in range(len(verts))]
    for i0, i1, i2 in tris:
        fn = v_cross(v_sub(verts[i1], verts[i0]), v_sub(verts[i2], verts[i0]))
        for idx in (i0, i1, i2):
            acc[idx][0] += fn[0]
            acc[idx][1] += fn[1]
            acc[idx][2] += fn[2]
    out: List[Vec3] = []
    for a in acc:
        l = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        if l < 1e-10:
            out.append(fallback)
        else:
            out.append((a[0] / l, a[1] / l, a[2] / l))
    return out


def _flip_mesh_orientation(mesh: SurfaceMesh) -> SurfaceMesh:
    return SurfaceMesh(
        entity_id=mesh.entity_id,
        verts=list(mesh.verts),
        normals=[(-n[0], -n[1], -n[2]) for n in mesh.normals],
        tris=[(a, c, b) for a, b, c in mesh.tris],
        ao=list(mesh.ao),
        role=mesh.role,
        tags=list(mesh.tags),
        label_latex=mesh.label_latex,
        two_sided=mesh.two_sided,
        boundary_loops=list(mesh.boundary_loops),
        cuff_loops=dict(mesh.cuff_loops),
        skip_silhouette=mesh.skip_silhouette,
        container_id=mesh.container_id,
        transparent_shell=mesh.transparent_shell,
        flat_fill_polygon=list(mesh.flat_fill_polygon) if mesh.flat_fill_polygon is not None else None,
    )


def _signed_volume_of_meshes(meshes: Sequence[SurfaceMesh]) -> float:
    vol = 0.0
    for m in meshes:
        vs = m.verts
        for i0, i1, i2 in m.tris:
            vol += v_dot(vs[i0], v_cross(vs[i1], vs[i2]))
    return vol / 6.0


# ============================================================================
# Reusable 2D Building-Block Mesh Synthesizers (Planar & Curved Bricks)
# ============================================================================


def _build_planar_tile_mesh(
    entity_id: str,
    rim_pts: Sequence[Vec3],
    *,
    outward_hint: Optional[Vec3] = None,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = False,
    transparent_shell: bool = False,
    is_interior: bool = False,
    nr: int = 7,
) -> SurfaceMesh:
    """Build a crisp subdivided planar / radial polygon tile matching `rim_pts`."""
    n_rim = max(24, len(rim_pts))
    ring = _resample_polyline(rim_pts, n_rim, closed=True)
    ctr = _centroid(ring)
    nrm = _newell_normal(ring)
    if outward_hint is not None and v_dot(nrm, outward_hint) < 0.0:
        nrm = (-nrm[0], -nrm[1], -nrm[2])
        ring = list(reversed(ring))

    verts: List[Vec3] = [ctr]
    normals: List[Vec3] = [nrm]
    ao: List[float] = [0.06]
    for ir in range(1, nr + 1):
        t = ir / nr
        for p in ring:
            verts.append(v_lerp(ctr, p, t))
            normals.append(nrm)
            ao.append(0.06 + 0.06 * (1.0 - t))

    tris: List[Tuple[int, int, int]] = []
    for k in range(n_rim):
        kn = (k + 1) % n_rim
        tris.append((0, 1 + k, 1 + kn))
    for ir in range(1, nr):
        b0 = 1 + (ir - 1) * n_rim
        b1 = 1 + ir * n_rim
        for k in range(n_rim):
            kn = (k + 1) % n_rim
            tris.append((b0 + k, b1 + k, b1 + kn))
            tris.append((b0 + k, b1 + kn, b0 + kn))
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=(two_sided or is_interior),
        skip_silhouette=True,
        container_id=container_id,
        transparent_shell=(transparent_shell or is_interior or role == "shell"),
        flat_fill_polygon=list(ring) if is_interior else None,
    )


def _build_dome_mesh(
    entity_id: str,
    rim_pts: Sequence[Vec3],
    bulge_dir: Vec3,
    *,
    dome_height: Optional[float] = None,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = False,
    transparent_shell: bool = False,
    n_rings: int = 16,
    n_seg: int = 56,
) -> SurfaceMesh:
    """Build a C^1-smooth curved hemispherical / cloister dome spanning any closed rim polyline."""
    ring = _resample_polyline(rim_pts, n_seg, closed=True)
    ctr = _centroid(ring)
    n0 = v_norm(bulge_dir)
    # Orient ring CCW around +n0
    if v_dot(_newell_normal(ring), n0) < 0.0:
        ring = list(reversed(ring))

    r_mean = sum(v_len(v_sub(p, ctr)) for p in ring) / max(1, len(ring))
    h = dome_height if dome_height is not None else max(0.35, 0.98 * r_mean)

    # Pre-decompose each rim point into radial component (in plane perp to n0) + axial offset
    rad_vecs: List[Vec3] = []
    z_offs: List[float] = []
    for p in ring:
        rel = v_sub(p, ctr)
        z_p = v_dot(rel, n0)
        rad_vecs.append(v_sub(rel, v_scale(n0, z_p)))
        z_offs.append(z_p)

    verts: List[Vec3] = []
    ao: List[float] = []
    for ir in range(n_rings):
        u = ir / n_rings  # 0 at rim, approaching 1 at apex
        cu = math.cos(0.5 * math.pi * u)
        su = math.sin(0.5 * math.pi * u)
        for k in range(n_seg):
            p = v_add(ctr, v_add(v_scale(rad_vecs[k], cu), v_scale(n0, (1.0 - u) * z_offs[k] + h * su)))
            verts.append(p)
            ao.append(0.08 * (1.0 - su))

    apex_idx = len(verts)
    verts.append(v_add(ctr, v_scale(n0, h)))
    ao.append(0.0)

    tris: List[Tuple[int, int, int]] = []
    for ir in range(n_rings - 1):
        b0 = ir * n_seg
        b1 = (ir + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((b0 + k, b0 + kn, b1 + kn))
            tris.append((b0 + k, b1 + kn, b1 + k))
    top_base = (n_rings - 1) * n_seg
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        tris.append((top_base + k, top_base + kn, apex_idx))

    normals = _compute_smooth_normals_from_tris(verts, tris, fallback=n0)
    # Verify apex normal aligns with +n0
    if v_dot(normals[apex_idx], n0) < 0.0:
        normals = [(-n[0], -n[1], -n[2]) for n in normals]
    normals[apex_idx] = n0
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_cone_mesh(
    entity_id: str,
    apex_pos: Vec3,
    rim_pts: Sequence[Vec3],
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = False,
    transparent_shell: bool = False,
    n_rings: int = 12,
    n_seg: int = 56,
) -> SurfaceMesh:
    """Build a smooth curved conical surface from exact `rim_pts` to `apex_pos`."""
    ring = _resample_polyline(rim_pts, n_seg, closed=True)
    ctr = _centroid(ring)
    axis = v_norm(v_sub(apex_pos, ctr))
    if v_dot(_newell_normal(ring), axis) < 0.0:
        ring = list(reversed(ring))

    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []

    # Precompute smooth radial cone normal per azimuthal generator
    rim_nrms: List[Vec3] = []
    for k in range(n_seg):
        p_prev = ring[(k - 1) % n_seg]
        p_cur = ring[k]
        p_next = ring[(k + 1) % n_seg]
        tan_az = v_sub(p_next, p_prev)
        gen = v_sub(apex_pos, p_cur)
        n = v_norm(v_cross(tan_az, gen))
        if v_dot(n, v_sub(p_cur, ctr)) < 0.0:
            n = (-n[0], -n[1], -n[2])
        rim_nrms.append(n)

    for ir in range(n_rings):
        u = ir / n_rings  # 0 at rim -> (n_rings-1)/n_rings near apex
        for k in range(n_seg):
            verts.append(v_lerp(ring[k], apex_pos, u))
            normals.append(rim_nrms[k])
            ao.append(0.10 * (1.0 - u))

    apex_idx = len(verts)
    verts.append(apex_pos)
    normals.append(axis)
    ao.append(0.0)

    tris: List[Tuple[int, int, int]] = []
    for ir in range(n_rings - 1):
        b0 = ir * n_seg
        b1 = (ir + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((b0 + k, b0 + kn, b1 + kn))
            tris.append((b0 + k, b1 + kn, b1 + k))
    top_base = (n_rings - 1) * n_seg
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        tris.append((top_base + k, top_base + kn, apex_idx))
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_coons_strip_mesh(
    entity_id: str,
    c0: Sequence[Vec3],  # bottom u: 0->1
    d1: Sequence[Vec3],  # right  v: 0->1
    c1: Sequence[Vec3],  # top    u: 0->1 (NOTE: reversed from CCW top edge!)
    d0: Sequence[Vec3],  # left   v: 0->1 (NOTE: reversed from CCW left edge!)
    *,
    outward_hint: Optional[Vec3] = None,
    puff_height: float = 0.0,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = False,
    transparent_shell: bool = False,
    nu: int = 16,
    nv: int = 16,
) -> SurfaceMesh:
    """Build a smooth C^1 Coons-patch curved 4-sided ribbon/strip tile matching all 4 boundary curves."""
    b_bot = _resample_polyline(c0, nu + 1, closed=False)
    b_top = _resample_polyline(c1, nu + 1, closed=False)
    b_left = _resample_polyline(d0, nv + 1, closed=False)
    b_right = _resample_polyline(d1, nv + 1, closed=False)

    p00 = b_bot[0]
    p10 = b_bot[-1]
    p01 = b_top[0]
    p11 = b_top[-1]

    # Estimate patch normal for optional curvature puff
    raw_n = v_norm(v_cross(v_sub(p10, p00), v_sub(p01, p00)))
    if outward_hint is not None and v_dot(raw_n, outward_hint) < 0.0:
        raw_n = (-raw_n[0], -raw_n[1], -raw_n[2])

    verts: List[Vec3] = []
    ao: List[float] = []
    for iv in range(nv + 1):
        v = iv / nv
        for iu in range(nu + 1):
            u = iu / nu
            ru = v_lerp(b_bot[iu], b_top[iu], v)
            rv = v_lerp(b_left[iv], b_right[iv], u)
            bil = v_lerp(v_lerp(p00, p10, u), v_lerp(p01, p11, u), v)
            pos = (
                ru[0] + rv[0] - bil[0],
                ru[1] + rv[1] - bil[1],
                ru[2] + rv[2] - bil[2],
            )
            if abs(puff_height) > 1e-6:
                bump = puff_height * math.sin(math.pi * u) * math.sin(math.pi * v)
                pos = v_add(pos, v_scale(raw_n, bump))
            verts.append(pos)
            ao.append(0.08 * (1.0 - math.sin(math.pi * u) * math.sin(math.pi * v)))

    tris: List[Tuple[int, int, int]] = []
    stride = nu + 1
    for iv in range(nv):
        for iu in range(nu):
            a = iv * stride + iu
            b = a + 1
            c = a + stride + 1
            d = a + stride
            tris.append((a, b, c))
            tris.append((a, c, d))

    normals = _compute_smooth_normals_from_tris(verts, tris, fallback=raw_n)
    if outward_hint is not None:
        avg_n = _centroid(normals)
        if v_dot(avg_n, outward_hint) < 0.0:
            normals = [(-n[0], -n[1], -n[2]) for n in normals]
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_saddle_mesh(
    entity_id: str,
    edge_polylines: Sequence[Sequence[Vec3]],
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    transparent_shell: bool = False,
) -> SurfaceMesh:
    """Build a smooth hyperbolic saddle (k=4) or monkey-saddle (k>=5) curved 2-cell."""
    k = len(edge_polylines)
    if k == 4:
        c0 = edge_polylines[0]
        d1 = edge_polylines[1]
        c1 = list(reversed(edge_polylines[2]))
        d0 = list(reversed(edge_polylines[3]))
        return _build_coons_strip_mesh(
            entity_id,
            c0,
            d1,
            c1,
            d0,
            role=role,
            tags=tags,
            label_latex=label_latex,
            container_id=container_id,
            two_sided=True,
            transparent_shell=transparent_shell,
            nu=20,
            nv=20,
        )

    # k >= 5: polar harmonic surface interpolating the alternating skew boundary (e.g. monkey saddle for k=6!)
    ring_raw: List[Vec3] = []
    for pl in edge_polylines:
        ring_raw.extend(pl[:-1] if len(pl) > 1 else pl)
    n_seg = max(60, k * 12)
    ring = _resample_polyline(ring_raw, n_seg, closed=True)
    ctr = _centroid(ring)
    n0 = _newell_normal(ring)
    nr = 16
    verts: List[Vec3] = [ctr]
    ao: List[float] = [0.22]
    for ir in range(1, nr + 1):
        r_f = ir / nr
        # Quadratic harmonic profile r^2 for axial z so curvature is genuine negative Gaussian curvature!
        z_f = r_f * r_f
        for p in ring:
            rel = v_sub(p, ctr)
            zp = v_dot(rel, n0)
            rad = v_sub(rel, v_scale(n0, zp))
            pos = v_add(ctr, v_add(v_scale(rad, r_f), v_scale(n0, zp * z_f)))
            verts.append(pos)
            ao.append(0.22 * (1.0 - r_f) ** 1.4)

    tris: List[Tuple[int, int, int]] = []
    for i in range(n_seg):
        tris.append((0, 1 + i, 1 + (i + 1) % n_seg))
    for ir in range(1, nr):
        b0 = 1 + (ir - 1) * n_seg
        b1 = 1 + ir * n_seg
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            tris.append((b0 + i, b1 + i, b1 + inext))
            tris.append((b0 + i, b1 + inext, b0 + inext))

    normals = _compute_smooth_normals_from_tris(verts, tris, fallback=n0)
    tris = _ensure_outward_winding(verts, normals, tris)
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=True,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_annulus_tile_mesh(
    entity_id: str,
    loop_a: Sequence[Vec3],
    loop_b: Sequence[Vec3],
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = True,
    transparent_shell: bool = False,
    n_seg: int = 64,
    nr: int = 8,
) -> SurfaceMesh:
    """Build a crisp planar annular tile bridging two closed loops `loop_a` and `loop_b`."""
    ra = _resample_polyline(loop_a, n_seg, closed=True)
    rb = _resample_polyline(loop_b, n_seg, closed=True)
    # Align loop_b direction & phase to minimize twist
    na = _newell_normal(ra)
    nb = _newell_normal(rb)
    if v_dot(na, nb) < 0.0:
        rb = list(reversed(rb))
    best_sh = min(range(n_seg), key=lambda sh: sum(v_len(v_sub(ra[i], rb[(i + sh) % n_seg])) for i in range(0, n_seg, 4)))
    rb = rb[best_sh:] + rb[:best_sh]

    verts: List[Vec3] = []
    ao: List[float] = []
    for ir in range(nr + 1):
        t = ir / nr
        for k in range(n_seg):
            verts.append(v_lerp(ra[k], rb[k], t))
            ao.append(0.06)

    tris: List[Tuple[int, int, int]] = []
    for ir in range(nr):
        b0 = ir * n_seg
        b1 = (ir + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((b0 + k, b1 + k, b1 + kn))
            tris.append((b0 + k, b1 + kn, b0 + kn))
    normals = _compute_smooth_normals_from_tris(verts, tris, fallback=na)
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=True,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_hermite_tube_mesh(
    entity_id: str,
    p0: Vec3,
    t0: Vec3,  # unit tangent INTO tube at p0
    r0: float,
    p1: Vec3,
    t1: Vec3,  # unit tangent OUT OF tube at p1 (same travel direction as t0!)
    r1: float,
    *,
    tan_scale: Optional[float] = None,
    n_u: int = 44,
    n_v: int = 36,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = False,
    transparent_shell: bool = False,
) -> SurfaceMesh:
    """Sweep a C^1 circular-cross-section tube along a cubic Hermite centerline with Bishop frame."""
    chord = v_len(v_sub(p1, p0))
    ts = tan_scale if tan_scale is not None else max(0.85, 1.15 * chord)
    m0 = v_scale(v_norm(t0), ts)
    m1 = v_scale(v_norm(t1), ts)

    centers: List[Vec3] = []
    tangents: List[Vec3] = []
    radii: List[float] = []
    for iu in range(n_u + 1):
        s = iu / n_u
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        pos = (
            h00 * p0[0] + h10 * m0[0] + h01 * p1[0] + h11 * m1[0],
            h00 * p0[1] + h10 * m0[1] + h01 * p1[1] + h11 * m1[1],
            h00 * p0[2] + h10 * m0[2] + h01 * p1[2] + h11 * m1[2],
        )
        dh00 = 6.0 * s2 - 6.0 * s
        dh10 = 3.0 * s2 - 4.0 * s + 1.0
        dh01 = -6.0 * s2 + 6.0 * s
        dh11 = 3.0 * s2 - 2.0 * s
        tan = (
            dh00 * p0[0] + dh10 * m0[0] + dh01 * p1[0] + dh11 * m1[0],
            dh00 * p0[1] + dh10 * m0[1] + dh01 * p1[1] + dh11 * m1[1],
            dh00 * p0[2] + dh10 * m0[2] + dh01 * p1[2] + dh11 * m1[2],
        )
        centers.append(pos)
        tangents.append(v_norm(tan) if v_len(tan) > 1e-8 else v_norm(t0))
        # Smoothstep radius blend
        sm = 3.0 * s2 - 2.0 * s3
        radii.append(r0 * (1.0 - sm) + r1 * sm)

    # Parallel-transport Bishop frame along centerline
    u_vec, v_vec, _ = ortho_basis(tangents[0])
    u_frames: List[Vec3] = [u_vec]
    v_frames: List[Vec3] = [v_vec]
    for iu in range(1, n_u + 1):
        ti = tangents[iu]
        up = u_frames[-1]
        proj = v_sub(up, v_scale(ti, v_dot(up, ti)))
        if v_len(proj) < 1e-6:
            proj, _, _ = ortho_basis(ti)
        ui = v_norm(proj)
        vi = v_norm(v_cross(ti, ui))
        u_frames.append(ui)
        v_frames.append(vi)

    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for iu in range(n_u + 1):
        ci = centers[iu]
        ui = u_frames[iu]
        vi = v_frames[iu]
        ri = radii[iu]
        # Estimate inner-bend AO from curvature vector
        if 0 < iu < n_u:
            curv = v_sub(tangents[iu + 1], tangents[iu - 1])
        else:
            curv = (0.0, 0.0, 0.0)
        clen = v_len(curv)
        cdir = v_scale(curv, 1.0 / clen) if clen > 1e-6 else (0.0, 0.0, 0.0)
        for j in range(n_v):
            th = 2.0 * math.pi * j / n_v
            ct, st = math.cos(th), math.sin(th)
            nrm = (ct * ui[0] + st * vi[0], ct * ui[1] + st * vi[1], ct * ui[2] + st * vi[2])
            verts.append((ci[0] + ri * nrm[0], ci[1] + ri * nrm[1], ci[2] + ri * nrm[2]))
            normals.append(nrm)
            inner = max(0.0, v_dot(nrm, cdir))
            ao.append(min(0.75, 2.2 * clen * inner))

    tris: List[Tuple[int, int, int]] = []
    for iu in range(n_u):
        b0 = iu * n_v
        b1 = (iu + 1) * n_v
        for j in range(n_v):
            jn = (j + 1) % n_v
            tris.append((b0 + j, b1 + j, b1 + jn))
            tris.append((b0 + j, b1 + jn, b0 + jn))
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_torus_arc_tube_mesh(
    entity_id: str,
    R: float,
    r: float,
    phi0: float,
    phi1: float,
    *,
    n_phi: int = 36,
    n_th: int = 36,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    transparent_shell: bool = False,
) -> SurfaceMesh:
    """Build an exact circular torus tube segment spanning phi in [phi0, phi1]."""
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    for i in range(n_phi + 1):
        phi = phi0 + (phi1 - phi0) * (i / n_phi)
        cp, sp = math.cos(phi), math.sin(phi)
        for j in range(n_th):
            th = 2.0 * math.pi * j / n_th
            ct, st = math.cos(th), math.sin(th)
            rad = R + r * ct
            verts.append((rad * cp, rad * sp, r * st))
            normals.append((ct * cp, ct * sp, st))
            inner = max(0.0, -ct)
            ao.append(min(1.0, (inner ** 1.35) * 0.90 + max(0.0, -st) * 0.10))

    tris: List[Tuple[int, int, int]] = []
    for i in range(n_phi):
        b0 = i * n_th
        b1 = (i + 1) * n_th
        for j in range(n_th):
            jn = (j + 1) % n_th
            tris.append((b0 + j, b1 + j, b1 + jn))
            tris.append((b0 + j, b1 + jn, b0 + jn))
    tris = _ensure_outward_winding(verts, normals, tris)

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
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_lofted_tube_mesh(
    entity_id: str,
    loop_a: Sequence[Vec3],
    loop_b: Sequence[Vec3],
    *,
    arch_bulge: Optional[Vec3] = None,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = False,
    transparent_shell: bool = False,
    n_seg: int = 56,
    n_len: int = 20,
) -> SurfaceMesh:
    """Build a smooth lofted curved tube connecting arbitrary closed rim polylines `loop_a` and `loop_b`."""
    ra = _resample_polyline(loop_a, n_seg, closed=True)
    rb = _resample_polyline(loop_b, n_seg, closed=True)
    na = _newell_normal(ra)
    nb = _newell_normal(rb)
    if v_dot(na, nb) < 0.0:
        rb = list(reversed(rb))
    best_sh = min(range(n_seg), key=lambda sh: sum(v_len(v_sub(ra[i], rb[(i + sh) % n_seg])) for i in range(0, n_seg, 4)))
    rb = rb[best_sh:] + rb[:best_sh]

    verts: List[Vec3] = []
    ao: List[float] = []
    for il in range(n_len + 1):
        t = il / n_len
        bulge = math.sin(math.pi * t)
        for k in range(n_seg):
            p = v_lerp(ra[k], rb[k], t)
            if arch_bulge is not None:
                p = v_add(p, v_scale(arch_bulge, bulge))
            verts.append(p)
            ao.append(0.08 * (1.0 - bulge))

    tris: List[Tuple[int, int, int]] = []
    for il in range(n_len):
        b0 = il * n_seg
        b1 = (il + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((b0 + k, b1 + k, b1 + kn))
            tris.append((b0 + k, b1 + kn, b0 + kn))
    ca, cb = _centroid(ra), _centroid(rb)
    mid = v_scale(v_add(ca, cb), 0.5)
    normals = _compute_smooth_normals_from_tris(verts, tris, fallback=(0.0, 0.0, 1.0))
    # Orient outward away from centerline
    dot_sum = sum(v_dot(normals[k], v_sub(verts[k], ca)) for k in range(n_seg))
    if dot_sum < 0.0:
        normals = [(-n[0], -n[1], -n[2]) for n in normals]
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _capsule_sdf(x: float, y: float, z: float, a: Vec3, b: Vec3, r: float) -> float:
    pax, pay, paz = x - a[0], y - a[1], z - a[2]
    bax, bay, baz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    ba2 = bax * bax + bay * bay + baz * baz
    if ba2 < 1e-12:
        return math.sqrt(pax * pax + pay * pay + paz * paz) - r
    h = (pax * bax + pay * bay + paz * baz) / ba2
    if h < 0.0:
        h = 0.0
    elif h > 1.0:
        h = 1.0
    dx = pax - bax * h
    dy = pay - bay * h
    dz = paz - baz * h
    return math.sqrt(dx * dx + dy * dy + dz * dz) - r


def _clip_tris_against_plane(
    verts: List[Vec3],
    normals: List[Vec3],
    ao: List[float],
    tris: List[Tuple[int, int, int]],
    plane_pt: Vec3,
    plane_n: Vec3,
    cuff_r: float,
) -> Tuple[List[Vec3], List[Vec3], List[float], List[Tuple[int, int, int]]]:
    """Clip triangles cleanly to (p - plane_pt) · plane_n <= 0 inside local cuff neighborhood and snap rim to exact circle."""
    n = v_norm(plane_n)
    new_v = list(verts)
    new_n = list(normals)
    new_a = list(ao)
    cache: Dict[Tuple[int, int], int] = {}

    def plane_val(p: Vec3) -> float:
        return v_dot(v_sub(p, plane_pt), n)

    def in_region(p: Vec3) -> bool:
        rel = v_sub(p, plane_pt)
        ax = v_dot(rel, n)
        if ax < -0.45:
            return False
        rad_v = v_sub(rel, v_scale(n, ax))
        return v_len(rad_v) <= cuff_r * 1.95

    def snap_rim(p: Vec3) -> Tuple[Vec3, Vec3]:
        rel = v_sub(p, plane_pt)
        rad_v = v_sub(rel, v_scale(n, v_dot(rel, n)))
        rl = v_len(rad_v)
        r_dir = v_scale(rad_v, 1.0 / rl) if rl > 1e-8 else ortho_basis(n)[0]
        return v_add(plane_pt, v_scale(r_dir, cuff_r)), r_dir

    def cut_edge(i0: int, i1: int, d0: float, d1: float) -> int:
        key = (i0, i1) if i0 < i1 else (i1, i0)
        if key in cache:
            return cache[key]
        t = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.5
        p = v_lerp(new_v[i0], new_v[i1], t)
        p_snapped, n_snapped = snap_rim(p)
        a_val = new_a[i0] * (1.0 - t) + new_a[i1] * t
        idx = len(new_v)
        new_v.append(p_snapped)
        new_n.append(n_snapped)
        new_a.append(a_val)
        cache[key] = idx
        return idx

    vals = [plane_val(v) for v in verts]
    outside = [vals[i] > 0.0 and in_region(verts[i]) for i in range(len(verts))]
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
    return new_v, new_n, new_a, out_tris


def _build_hub_sdf_mesh(
    entity_id: str,
    hub: Vec3,
    ports: Sequence[Tuple[Vec3, Vec3, float]],  # n x (port_center, outward_unit_normal, radius)
    *,
    genus: int = 0,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = False,
    transparent_shell: bool = False,
) -> SurfaceMesh:
    """Build a C^2-smooth n-cuff curved surface Sigma_{g,n} via per-arm exact-radius Bezier SDF + optional genus-g handles + exact circular cuff clipping."""
    arm_caps: List[List[Tuple[Vec3, Vec3, float]]] = []
    ext = 0.58
    blend_k = 0.40 if len(ports) <= 4 else 0.34
    r_avg = sum(r for _, _, r in ports) / max(1, len(ports))

    # Optional genus-g torus rings centered around `hub` in xy-plane!
    handle_centers: List[Vec3] = []
    tor_R = 0.66
    tor_r = max(0.28, r_avg * 0.92)
    if genus >= 1:
        spacing = 2.0 * tor_R + 0.16
        for ig in range(genus):
            ox = (ig - 0.5 * (genus - 1)) * spacing
            handle_centers.append((hub[0] + ox, hub[1], hub[2]))

    # Detect one-sided "comb" port arrangement (e.g. two n-cuff hubs glued into Sigma_{n-1}):
    # All ports share nearly the same outward direction -> route arms cleanly off a straight spine bar!
    d_first = v_norm(ports[0][1]) if ports else (0.0, 1.0, 0.0)
    is_comb_hub = (
        genus == 0
        and len(ports) >= 3
        and all(v_dot(v_norm(p_dir), d_first) > 0.85 for _, p_dir, _ in ports)
    )
    spine_cap: Optional[Tuple[Vec3, Vec3, float]] = None
    if is_comb_hub:
        # Spine axis perpendicular to d_first in xy-plane
        u_sp = v_norm((-d_first[1], d_first[0], 0.0)) if math.hypot(d_first[0], d_first[1]) > 1e-4 else ortho_basis(d_first)[0]
        # Project each port center along u_sp and place spine bar at hub depth along -d_first
        hub_depth = v_dot(hub, d_first)
        proj_s = [v_dot(v_sub(p_ctr, hub), u_sp) for p_ctr, _, _ in ports]
        s_min, s_max = min(proj_s), max(proj_s)
        # Keep spine slightly inset from extreme port x so outer arms curve smoothly into rounded corners!
        inset = min(0.32, 0.25 * (s_max - s_min))
        sp_a = v_add(hub, v_scale(u_sp, s_min + inset))
        sp_b = v_add(hub, v_scale(u_sp, s_max - inset))
        if v_len(v_sub(sp_b, sp_a)) > 1e-3:
            spine_cap = (sp_a, sp_b, r_avg * 1.02)
        for p_ctr, p_dir, p_r in ports:
            d = v_norm(p_dir)
            p_in = v_sub(p_ctr, v_scale(d, 0.28))
            p_out = v_add(p_ctr, v_scale(d, ext))
            s_i = v_dot(v_sub(p_ctr, hub), u_sp)
            is_inner = (s_min + 0.05 < s_i < s_max - 0.05)
            s_clamped = max(s_min + inset, min(s_max - inset, s_i))
            # Shift inner-column anchors slightly toward the ports so smin never bulges the outer spine wall!
            anchor = v_add(v_add(hub, v_scale(u_sp, s_clamped)), v_scale(d, 0.22 if is_inner else 0.0))
            # Corner control point at (p_ctr_u, hub_depth) makes smooth 90-deg rounded corners for outer arms
            # and dead-straight vertical columns for inner arms!
            depth_gap = v_dot(v_sub(p_in, hub), d)
            ctrl = v_sub(p_in, v_scale(d, max(0.25, 0.72 * max(0.0, depth_gap))))
            n_bez = 8
            bez_pts: List[Vec3] = []
            for ib in range(n_bez + 1):
                t = ib / n_bez
                u = 1.0 - t
                pt = (
                    u * u * anchor[0] + 2.0 * u * t * ctrl[0] + t * t * p_in[0],
                    u * u * anchor[1] + 2.0 * u * t * ctrl[1] + t * t * p_in[1],
                    u * u * anchor[2] + 2.0 * u * t * ctrl[2] + t * t * p_in[2],
                )
                bez_pts.append(pt)
            segs: List[Tuple[Vec3, Vec3, float]] = [(bez_pts[ib], bez_pts[ib + 1], p_r) for ib in range(n_bez)]
            segs.append((p_in, p_out, p_r))
            arm_caps.append(segs)
    else:
        for p_ctr, p_dir, p_r in ports:
            d = v_norm(p_dir)
            # Straight cylinder collar across the cut plane so the clipped rim has EXACT constant radius p_r
            p_in = v_sub(p_ctr, v_scale(d, 0.28))
            p_out = v_add(p_ctr, v_scale(d, ext))
            # Anchor start of arm cleanly into nearest handle wall (if genus >= 1) or hub center (if genus == 0)
            if handle_centers:
                nearest_h = min(handle_centers, key=lambda hc: v_len(v_sub(p_in, hc)))
                to_p = v_sub(p_in, nearest_h)
                rad_xy = math.hypot(to_p[0], to_p[1])
                if rad_xy > 1e-4:
                    anchor = (nearest_h[0] + tor_R * to_p[0] / rad_xy, nearest_h[1] + tor_R * to_p[1] / rad_xy, nearest_h[2])
                else:
                    anchor = nearest_h
            else:
                anchor = hub
            chord = v_sub(p_in, anchor)
            cl = v_len(chord)
            ctrl = v_sub(p_in, v_scale(d, max(0.28, 0.54 * cl)))
            n_bez = 8
            bez_pts = []
            for ib in range(n_bez + 1):
                t = ib / n_bez
                u = 1.0 - t
                pt = (
                    u * u * anchor[0] + 2.0 * u * t * ctrl[0] + t * t * p_in[0],
                    u * u * anchor[1] + 2.0 * u * t * ctrl[1] + t * t * p_in[1],
                    u * u * anchor[2] + 2.0 * u * t * ctrl[2] + t * t * p_in[2],
                )
                bez_pts.append(pt)
            segs = [(bez_pts[ib], bez_pts[ib + 1], p_r) for ib in range(n_bez)]
            segs.append((p_in, p_out, p_r))
            arm_caps.append(segs)

    # Bounding box covering arms + optional spine bar + optional genus handles + central sphere pillow
    all_caps = [seg for segs in arm_caps for seg in segs]
    if spine_cap is not None:
        all_caps.append(spine_cap)
    xs = [c[0] for a, b, _ in all_caps for c in (a, b)]
    ys = [c[1] for a, b, _ in all_caps for c in (a, b)]
    zs = [c[2] for a, b, _ in all_caps for c in (a, b)]
    for hc in handle_centers:
        xs.extend([hc[0] - tor_R - tor_r, hc[0] + tor_R + tor_r])
        ys.extend([hc[1] - tor_R - tor_r, hc[1] + tor_R + tor_r])
        zs.extend([hc[2] - tor_r, hc[2] + tor_r])
    hub_sphere_r = 0.0 if is_comb_hub else (r_avg * (1.22 if len(ports) >= 4 else (1.10 if len(ports) == 1 else 0.0)))
    if genus == 0 and hub_sphere_r > 0.0:
        xs.extend([hub[0] - hub_sphere_r, hub[0] + hub_sphere_r])
        ys.extend([hub[1] - hub_sphere_r, hub[1] + hub_sphere_r])
        zs.extend([hub[2] - hub_sphere_r, hub[2] + hub_sphere_r])
    r_max = max([r for _, _, r in all_caps] + [tor_r if handle_centers else 0.0, hub_sphere_r])
    pad = r_max + blend_k + 0.22
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    z0, z1 = min(zs) - pad, max(zs) + pad

    span = max(x1 - x0, y1 - y0, z1 - z0)
    step = max(0.088, min(0.112, span / 46.0))
    nx = max(10, int(math.ceil((x1 - x0) / step)))
    ny = max(10, int(math.ceil((y1 - y0) / step)))
    nz = max(8, int(math.ceil((z1 - z0) / step)))
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz

    def sdf(x: float, y: float, z: float) -> float:
        d_val = 1e9
        has_any = False
        if handle_centers:
            for hc in handle_centers:
                q = math.hypot(x - hc[0], y - hc[1]) - tor_R
                dt = math.hypot(q, z - hc[2]) - tor_r
                d_val = dt if not has_any else smin_cubic(d_val, dt, 0.28)
                has_any = True
        elif spine_cap is not None:
            d_val = _capsule_sdf(x, y, z, spine_cap[0], spine_cap[1], spine_cap[2])
            has_any = True
        elif hub_sphere_r > 0.0:
            d_val = math.sqrt((x - hub[0]) ** 2 + (y - hub[1]) ** 2 + (z - hub[2]) ** 2) - hub_sphere_r
            has_any = True
        k_arm = 0.28 if is_comb_hub else blend_k
        for segs in arm_caps:
            d_arm = 1e9
            for a, b, r in segs:
                di = _capsule_sdf(x, y, z, a, b, r)
                if di < d_arm:
                    d_arm = di
            d_val = d_arm if not has_any else smin_cubic(d_val, d_arm, k_arm)
            has_any = True
        return d_val

    def grad(p: Vec3) -> Vec3:
        eps = 1e-3
        gx = sdf(p[0] + eps, p[1], p[2]) - sdf(p[0] - eps, p[1], p[2])
        gy = sdf(p[0], p[1] + eps, p[2]) - sdf(p[0], p[1] - eps, p[2])
        gz = sdf(p[0], p[1], p[2] + eps) - sdf(p[0], p[1], p[2] - eps)
        return v_norm((gx, gy, gz))

    # Block-culled Dual Surface Nets (4x4x4 coarse blocks)
    bs = 4
    half_diag = 0.5 * math.sqrt((bs * dx) ** 2 + (bs * dy) ** 2 + (bs * dz) ** 2) + step * 1.4
    grid: Dict[Tuple[int, int, int], float] = {}
    for bx in range(0, nx, bs):
        cx = x0 + (bx + 0.5 * min(bs, nx - bx)) * dx
        for by in range(0, ny, bs):
            cy = y0 + (by + 0.5 * min(bs, ny - by)) * dy
            for bz in range(0, nz, bs):
                cz = z0 + (bz + 0.5 * min(bs, nz - bz)) * dz
                if abs(sdf(cx, cy, cz)) > half_diag:
                    continue
                ix_end = min(nx, bx + bs)
                iy_end = min(ny, by + bs)
                iz_end = min(nz, bz + bs)
                for ix in range(bx, ix_end + 1):
                    px = x0 + ix * dx
                    for iy in range(by, iy_end + 1):
                        py = y0 + iy * dy
                        for iz in range(bz, iz_end + 1):
                            key = (ix, iy, iz)
                            if key not in grid:
                                grid[key] = sdf(px, py, z0 + iz * dz)

    # Active cells -> 1 dual vertex per sign-changing cube
    corners_off = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    cube_edges = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    cell_vid: Dict[Tuple[int, int, int], int] = {}
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []

    visited_cells: Set[Tuple[int, int, int]] = set()
    for (ix, iy, iz) in list(grid.keys()):
        if ix >= nx or iy >= ny or iz >= nz:
            continue
        ck = (ix, iy, iz)
        if ck in visited_cells:
            continue
        visited_cells.add(ck)
        cvals: List[float] = []
        ok = True
        for ox, oy, oz in corners_off:
            v = grid.get((ix + ox, iy + oy, iz + oz))
            if v is None:
                ok = False
                break
            cvals.append(v)
        if not ok:
            continue
        neg = sum(1 for v in cvals if v < 0.0)
        if neg == 0 or neg == 8:
            continue
        sx = sy = sz = 0.0
        cnt = 0
        for a, b in cube_edges:
            va, vb = cvals[a], cvals[b]
            if (va < 0.0) != (vb < 0.0):
                t = va / (va - vb) if abs(va - vb) > 1e-12 else 0.5
                oa, ob = corners_off[a], corners_off[b]
                sx += ix + oa[0] + t * (ob[0] - oa[0])
                sy += iy + oa[1] + t * (ob[1] - oa[1])
                sz += iz + oa[2] + t * (ob[2] - oa[2])
                cnt += 1
        if cnt == 0:
            continue
        p = (x0 + (sx / cnt) * dx, y0 + (sy / cnt) * dy, z0 + (sz / cnt) * dz)
        # 2 Newton projections onto exact zero level set
        for _ in range(2):
            fv = sdf(p[0], p[1], p[2])
            if abs(fv) < 1e-5:
                break
            g = grad(p)
            p = v_sub(p, v_scale(g, fv))
        n = grad(p)
        vid = len(verts)
        cell_vid[ck] = vid
        verts.append(p)
        normals.append(n)
        # Subtle saddle AO near crotch hub
        d_hub = v_len(v_sub(p, hub))
        ao.append(max(0.0, min(0.55, 0.42 * math.exp(-d_hub * d_hub * 0.8))))

    # Emit quads for every sign-changing grid edge shared by 4 active cells
    tris: List[Tuple[int, int, int]] = []
    for (ix, iy, iz), v0 in grid.items():
        # X-edge: (ix, iy, iz) -> (ix+1, iy, iz)
        vx = grid.get((ix + 1, iy, iz))
        if vx is not None and (v0 < 0.0) != (vx < 0.0):
            c0 = cell_vid.get((ix, iy - 1, iz - 1))
            c1 = cell_vid.get((ix, iy, iz - 1))
            c2 = cell_vid.get((ix, iy, iz))
            c3 = cell_vid.get((ix, iy - 1, iz))
            if None not in (c0, c1, c2, c3):
                assert c0 is not None and c1 is not None and c2 is not None and c3 is not None
                if v0 < 0.0:
                    tris.extend([(c0, c1, c2), (c0, c2, c3)])
                else:
                    tris.extend([(c0, c2, c1), (c0, c3, c2)])
        # Y-edge: (ix, iy, iz) -> (ix, iy+1, iz)
        vy = grid.get((ix, iy + 1, iz))
        if vy is not None and (v0 < 0.0) != (vy < 0.0):
            c0 = cell_vid.get((ix - 1, iy, iz - 1))
            c1 = cell_vid.get((ix - 1, iy, iz))
            c2 = cell_vid.get((ix, iy, iz))
            c3 = cell_vid.get((ix, iy, iz - 1))
            if None not in (c0, c1, c2, c3):
                assert c0 is not None and c1 is not None and c2 is not None and c3 is not None
                if v0 < 0.0:
                    tris.extend([(c0, c1, c2), (c0, c2, c3)])
                else:
                    tris.extend([(c0, c2, c1), (c0, c3, c2)])
        # Z-edge: (ix, iy, iz) -> (ix, iy, iz+1)
        vz = grid.get((ix, iy, iz + 1))
        if vz is not None and (v0 < 0.0) != (vz < 0.0):
            c0 = cell_vid.get((ix - 1, iy - 1, iz))
            c1 = cell_vid.get((ix, iy - 1, iz))
            c2 = cell_vid.get((ix, iy, iz))
            c3 = cell_vid.get((ix - 1, iy, iz))
            if None not in (c0, c1, c2, c3):
                assert c0 is not None and c1 is not None and c2 is not None and c3 is not None
                if v0 < 0.0:
                    tris.extend([(c0, c1, c2), (c0, c2, c3)])
                else:
                    tris.extend([(c0, c2, c1), (c0, c3, c2)])

    # Clip cleanly at all n circular cuff planes and snap rims to exact circles
    for p_ctr, p_dir, p_r in ports:
        verts, normals, ao, tris = _clip_tris_against_plane(verts, normals, ao, tris, p_ctr, p_dir, p_r)

    tris = _ensure_outward_winding(verts, normals, tris)
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _bouquet_point_2d(theta: float, k: int, petal_r: float) -> Tuple[float, float]:
    """Exact embedded CCW parameterization of a k-petal bouquet meeting ONLY at (0,0).

    For k=2 this yields two exact Euclidean circles of radius petal_r tangent at (0,0).
    For k>=3 this yields k smooth strictly-convex teardrop petals (polar rose r = 2*R*cos(k*delta/2))
    tangent in pairs at the single wedge point (0,0) with ZERO pairwise crossings!
    """
    th = theta % (2.0 * math.pi)
    sector_w = 2.0 * math.pi / k
    j = min(k - 1, int(th / sector_w))
    alpha = k * th - 2.0 * math.pi * j  # in [0, 2*pi]
    phi_j = j * sector_w
    tau = 0.5 * (alpha - math.pi)       # in [-pi/2, +pi/2]
    rho = 2.0 * petal_r * math.cos(tau)
    psi = phi_j + (2.0 / k) * tau       # == th - pi/k (exact radial alignment with matched circle!)
    return (rho * math.cos(psi), rho * math.sin(psi))


def _bouquet_matched_circle_2d(theta: float, k: int, r_x: float, r_y: Optional[float] = None) -> Tuple[float, float]:
    """Phase-aligned circle/ellipse in the same frame so (1-w)*bouquet + w*circle is 100% embedded for all w in (0,1]."""
    ry = r_x if r_y is None else r_y
    ang = theta - math.pi / k
    return (r_x * math.cos(ang), ry * math.sin(ang))


def _build_wedge_cap_mesh(
    entity_id: str,
    base_pt: Vec3,
    bulge_dir: Vec3,
    k: int,
    petal_r: float,
    *,
    u_hint: Optional[Vec3] = None,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = True,
    transparent_shell: bool = False,
) -> SurfaceMesh:
    """Build a C^1-smooth curved 2-disk cap whose boundary is exactly the k-petal wedge \\bigvee_k S^1."""
    n0 = v_norm(bulge_dir)
    if u_hint is not None:
        proj = v_sub(u_hint, v_scale(n0, v_dot(u_hint, n0)))
        u_ax = v_norm(proj) if v_len(proj) > 1e-6 else ortho_basis(n0)[0]
        v_ax = v_cross(n0, u_ax)
    else:
        u_ax, v_ax, _ = ortho_basis(n0)

    n_rings = 22
    n_seg = max(72, 44 * k)
    h_dome = 1.48 * petal_r
    rx_mid = (1.65 if k == 2 else 1.52) * petal_r
    ry_mid = (0.98 if k == 2 else 1.52) * petal_r

    verts: List[Vec3] = []
    ao: List[float] = []
    for ir in range(n_rings):
        u = ir / n_rings
        cu = math.cos(0.5 * math.pi * u)
        su = math.sin(0.5 * math.pi * u)
        s_w = min(1.0, u / 0.66)
        w = s_w * s_w * (3.0 - 2.0 * s_w)
        z_h = h_dome * su
        for iseg in range(n_seg):
            th = 2.0 * math.pi * iseg / n_seg
            bx, by = _bouquet_point_2d(th, k, petal_r)
            cx, cy = _bouquet_matched_circle_2d(th, k, rx_mid, ry_mid)
            lx = cu * ((1.0 - w) * bx + w * cx)
            ly = cu * ((1.0 - w) * by + w * cy)
            p = v_add(base_pt, v_add(v_add(v_scale(u_ax, lx), v_scale(v_ax, ly)), v_scale(n0, z_h)))
            verts.append(p)
            # Subtle pinch-valley AO near u=0 at the pinch angles theta = 2*pi*j/k
            pinch_d = abs(math.sin(0.5 * k * th))
            ao.append(min(0.45, 0.36 * ((1.0 - w) ** 1.3) * ((1.0 - pinch_d) ** 2.0)))

    apex_idx = len(verts)
    verts.append(v_add(base_pt, v_scale(n0, h_dome)))
    ao.append(0.0)

    tris: List[Tuple[int, int, int]] = []
    for ir in range(n_rings - 1):
        b0 = ir * n_seg
        b1 = (ir + 1) * n_seg
        for iseg in range(n_seg):
            inext = (iseg + 1) % n_seg
            tris.append((b0 + iseg, b0 + inext, b1 + inext))
            tris.append((b0 + iseg, b1 + inext, b1 + iseg))
    top_b = (n_rings - 1) * n_seg
    for iseg in range(n_seg):
        inext = (iseg + 1) % n_seg
        tris.append((top_b + iseg, top_b + inext, apex_idx))

    normals = _compute_smooth_normals_from_tris(verts, tris, fallback=n0)
    if v_dot(normals[apex_idx], n0) < 0.0:
        normals = [(-n[0], -n[1], -n[2]) for n in normals]
    normals[apex_idx] = n0
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_homotopy_cobordism_mesh(
    entity_id: str,
    p0: Vec3,
    k0: int,  # 1 = circle, >=2 = k0-petal wedge
    r0: float,
    p1: Vec3,
    k1: int,  # 1 = circle, >=2 = k1-petal wedge
    r1: float,
    *,
    u_hint: Optional[Vec3] = None,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = True,
    transparent_shell: bool = False,
) -> SurfaceMesh:
    """Build a C^1-smooth embedded homotopy cobordism between a wedge \\bigvee_k S^1 and S^1 (or another wedge)."""
    axis = v_norm(v_sub(p1, p0))
    if u_hint is not None:
        proj = v_sub(u_hint, v_scale(axis, v_dot(u_hint, axis)))
        u_ax = v_norm(proj) if v_len(proj) > 1e-6 else ortho_basis(axis)[0]
        v_ax = v_cross(axis, u_ax)
    else:
        u_ax, v_ax, _ = ortho_basis(axis)

    k_max = max(k0, k1, 2)
    n_u = 34
    n_seg = max(84, 44 * k_max)
    verts: List[Vec3] = []
    ao: List[float] = []

    for iu in range(n_u + 1):
        t = iu / n_u
        c_t = v_lerp(p0, p1, t)
        for iseg in range(n_seg):
            th = 2.0 * math.pi * iseg / n_seg
            if k0 >= 2 and k1 == 1:
                # Wedge at t=0 -> smooth circle at t=1 (vertical tangent at BOTH ends via smoothstep!)
                w = t * t * (3.0 - 2.0 * t)
                bx, by = _bouquet_point_2d(th, k0, r0)
                cx, cy = _bouquet_matched_circle_2d(th, k0, r1)
                lx = (1.0 - w) * bx + w * cx
                ly = (1.0 - w) * by + w * cy
                pinch_d = abs(math.sin(0.5 * k0 * th))
                ao_v = min(0.45, 0.36 * ((1.0 - w) ** 1.4) * ((1.0 - pinch_d) ** 2.0))
            elif k0 == 1 and k1 >= 2:
                # Smooth circle at t=0 -> wedge at t=1 (vertical tangent at BOTH ends!)
                s = 1.0 - t
                w = s * s * (3.0 - 2.0 * s)
                bx, by = _bouquet_point_2d(th, k1, r1)
                cx, cy = _bouquet_matched_circle_2d(th, k1, r0)
                lx = (1.0 - w) * bx + w * cx
                ly = (1.0 - w) * by + w * cy
                pinch_d = abs(math.sin(0.5 * k1 * th))
                ao_v = min(0.45, 0.36 * ((1.0 - w) ** 1.4) * ((1.0 - pinch_d) ** 2.0))
            elif k0 >= 2 and k1 >= 2:
                # Wedge at t=0 -> smooth circular waist at t=0.5 -> wedge at t=1
                r_mid = 0.5 * (r0 + r1) * 1.68
                if t <= 0.5:
                    s = 2.0 * t
                    w = 1.0 - ((1.0 - s) ** 1.85)
                    bx, by = _bouquet_point_2d(th, k0, r0)
                    cx, cy = _bouquet_matched_circle_2d(th, k0, r_mid)
                    lx = (1.0 - w) * bx + w * cx
                    ly = (1.0 - w) * by + w * cy
                    pinch_d = abs(math.sin(0.5 * k0 * th))
                    ao_v = min(0.45, 0.36 * ((1.0 - w) ** 1.4) * ((1.0 - pinch_d) ** 2.0))
                else:
                    s = 2.0 * (1.0 - t)
                    w = 1.0 - ((1.0 - s) ** 1.85)
                    bx, by = _bouquet_point_2d(th, k1, r1)
                    cx, cy = _bouquet_matched_circle_2d(th, k1, r_mid)
                    lx = (1.0 - w) * bx + w * cx
                    ly = (1.0 - w) * by + w * cy
                    pinch_d = abs(math.sin(0.5 * k1 * th))
                    ao_v = min(0.45, 0.36 * ((1.0 - w) ** 1.4) * ((1.0 - pinch_d) ** 2.0))
            else:
                # Standard circle-to-circle cylinder
                rad = r0 * (1.0 - t) + r1 * t
                lx, ly = rad * math.cos(th), rad * math.sin(th)
                ao_v = 0.06
            verts.append(v_add(c_t, v_add(v_scale(u_ax, lx), v_scale(v_ax, ly))))
            ao.append(ao_v)

    tris: List[Tuple[int, int, int]] = []
    for iu in range(n_u):
        b0 = iu * n_seg
        b1 = (iu + 1) * n_seg
        for iseg in range(n_seg):
            inext = (iseg + 1) % n_seg
            tris.append((b0 + iseg, b0 + inext, b1 + inext))
            tris.append((b0 + iseg, b1 + inext, b1 + iseg))

    normals = _compute_smooth_normals_from_tris(verts, tris, fallback=u_ax)
    # Orient outward away from mid-height centerline
    mid_ring = (n_u // 2) * n_seg
    c_mid = v_lerp(p0, p1, 0.5)
    out_dot = sum(v_dot(normals[mid_ring + k], v_sub(verts[mid_ring + k], c_mid)) for k in range(n_seg))
    if out_dot < 0.0:
        normals = [(-n[0], -n[1], -n[2]) for n in normals]
    tris = _ensure_outward_winding(verts, normals, tris)

    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=False,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


def _build_perforated_plate_mesh(
    entity_id: str,
    center: Vec3,
    normal: Vec3,
    r_out: float,
    holes_2d: Sequence[Tuple[float, float, float]],  # m x (hx, hy, hr) in local (u_ax, v_ax) plane!
    *,
    u_hint: Optional[Vec3] = None,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    container_id: Optional[str] = None,
    two_sided: bool = True,
    transparent_shell: bool = False,
) -> SurfaceMesh:
    """Build an exact, zero-overlap planar disk of radius `r_out` with m >= 1 circular holes punched out."""
    n0 = v_norm(normal)
    if u_hint is not None:
        proj = v_sub(u_hint, v_scale(n0, v_dot(u_hint, n0)))
        u_ax = v_norm(proj) if v_len(proj) > 1e-6 else ortho_basis(n0)[0]
        v_ax = v_cross(n0, u_ax)
    else:
        u_ax, v_ax, _ = ortho_basis(n0)

    def to_3d(x2: float, y2: float) -> Vec3:
        return v_add(center, v_add(v_scale(u_ax, x2), v_scale(v_ax, y2)))

    m = len(holes_2d)
    if m == 1:
        hx, hy, hr = holes_2d[0]
        outer = [to_3d(r_out * math.cos(2.0 * math.pi * k / 72), r_out * math.sin(2.0 * math.pi * k / 72)) for k in range(72)]
        inner = [to_3d(hx + hr * math.cos(2.0 * math.pi * k / 72), hy + hr * math.sin(2.0 * math.pi * k / 72)) for k in range(72)]
        return _build_annulus_tile_mesh(
            entity_id, outer, inner,
            role=role, tags=tags, label_latex=label_latex,
            container_id=container_id, two_sided=two_sided, transparent_shell=transparent_shell,
        )

    # Exact convex pizza-sector ray-cast triangulation for ANY m >= 2 symmetric holes!
    verts: List[Vec3] = []
    normals: List[Vec3] = []
    ao: List[float] = []
    tris: List[Tuple[int, int, int]] = []
    nr = 6

    for j, (hx, hy, hr) in enumerate(holes_2d):
        phi_j = math.atan2(hy, hx)
        a_minus = phi_j - math.pi / m
        a_plus = phi_j + math.pi / m
        dm = (math.cos(a_minus), math.sin(a_minus))
        dp = (math.cos(a_plus), math.sin(a_plus))

        # Include exact angles to the 3 sector corners (origin, R*dm, R*dp) so corners are razor-sharp!
        base_angles = [2.0 * math.pi * k / 64 for k in range(64)]
        corner_pts = [(0.0, 0.0), (r_out * dm[0], r_out * dm[1]), (r_out * dp[0], r_out * dp[1])]
        for cx2, cy2 in corner_pts:
            base_angles.append(math.atan2(cy2 - hy, cx2 - hx) % (2.0 * math.pi))
        base_angles.sort()
        angles: List[float] = []
        for a in base_angles:
            if not angles or abs(a - angles[-1]) > 1e-4:
                angles.append(a)
        if len(angles) >= 2 and abs((angles[0] + 2.0 * math.pi) - angles[-1]) < 1e-4:
            angles.pop()

        def ray_hit_sector(dx: float, dy: float) -> float:
            best_t = 1e9
            # 1. Outer circle: (hx + t*dx)^2 + (hy + t*dy)^2 = r_out^2
            b_c = hx * dx + hy * dy
            c_c = hx * hx + hy * hy - r_out * r_out
            disc = max(0.0, b_c * b_c - c_c)
            t_circ = -b_c + math.sqrt(disc)
            if t_circ > 1e-6:
                best_t = min(best_t, t_circ)

            # 2. Sector bounding rays: (hx, hy) + t*(dx, dy) = s*(rx, ry) with s >= 0 (or any s if m==2 diameter)
            rays_to_check = [dm] if m == 2 else [dm, dp]
            for rx, ry in rays_to_check:
                det = dx * (-ry) - dy * (-rx)
                if abs(det) > 1e-9:
                    t_r = ((-hx) * (-ry) - (-hy) * (-rx)) / det
                    s_r = (dx * (-hy) - dy * (-hx)) / det
                    if t_r > 1e-6 and (m == 2 or s_r >= -1e-6):
                        best_t = min(best_t, t_r)
            return max(hr + 0.02, best_t)

        n_a = len(angles)
        v_base = len(verts)
        for ir in range(nr + 1):
            frac = ir / nr
            for psi in angles:
                dx, dy = math.cos(psi), math.sin(psi)
                t_max = ray_hit_sector(dx, dy)
                rad = hr + frac * (t_max - hr)
                verts.append(to_3d(hx + rad * dx, hy + rad * dy))
                normals.append(n0)
                ao.append(0.06)

        for ir in range(nr):
            r0_i = v_base + ir * n_a
            r1_i = v_base + (ir + 1) * n_a
            for k in range(n_a):
                kn = (k + 1) % n_a
                tris.append((r0_i + k, r1_i + k, r1_i + kn))
                tris.append((r0_i + k, r1_i + kn, r0_i + kn))

    tris = _ensure_outward_winding(verts, normals, tris)
    return SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
        label_latex=label_latex,
        two_sided=two_sided,
        skip_silhouette=True,
        container_id=container_id,
        transparent_shell=(transparent_shell or role == "shell"),
    )


# ============================================================================
# Regime 1: Seam-Port Curved Lego Engine (Circles / Loops / Bouquets + Modules)
# ============================================================================


@dataclass
class _SeamPort:
    edge_id: str
    center: Vec3
    normal: Vec3  # canonical positive axis for edge_id
    radius: float
    curve_pts: Optional[List[Vec3]] = None  # Exact custom rim curve (e.g. non-circular embedded k-petal loop!)


def _is_seam_module_complex(cx: IRCellComplex) -> bool:
    """True when all 2-cells are modular seam/bouquet tiles over closed 1-cells (S^1 or Loop)."""
    if not cx.faces:
        return False
    edges_by_id = {e.cell_id: e for e in cx.edges}
    seam_tiles = {
        "flat_disk", "dome", "cone", "annulus", "tube", "arch",
        "pants", "wedge_cap", "homotopy", "hub", "plate",
    }
    for f in cx.faces:
        if f.tile_kind not in seam_tiles:
            return False
        for cyc in f.boundaries:
            if len(cyc) == 1:
                if edges_by_id[cyc[0][0]].edge_kind not in {"circle", "loop"}:
                    return False
            elif f.tile_kind in {"wedge_cap", "homotopy"}:
                if not all(edges_by_id[eid].edge_kind == "loop" for eid, _ in cyc):
                    return False
            else:
                return False
    if any(e.edge_kind in {"edge", "arc"} for e in cx.edges):
        return False
    return True


def _solve_seam_module_complex(
    cx: IRCellComplex,
    *,
    max_dim: int,
    outer_role: str,
    outer_tags: List[str],
    outer_label: Optional[str],
) -> Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D]]:
    """Solve any orientable curved-seam / bouquet / multi-cuff building-block assembly into watertight 3D geometry."""
    edges_by_id = {e.cell_id: e for e in cx.edges}
    faces_by_id = {f.cell_id: f for f in cx.faces}
    has_solids = bool(cx.solids) and (max_dim >= 3)
    solid_face_set: Set[str] = {fid for s in cx.solids for fid in s.boundary_faces} if has_solids else set()

    # Map each seam edge -> incident (face_id, signed_orientation_in_oriented_face)
    seam_inc: Dict[str, List[Tuple[str, int]]] = {e.cell_id: [] for e in cx.edges}
    for f in cx.faces:
        for cyc in f.boundaries:
            for eid, sgn in cyc:
                seam_inc[eid].append((f.cell_id, sgn * f.orientation_sign))

    # Helper to determine effective mesh role/tags
    def _face_style(f: IRCellFace, is_open_surface: bool) -> Tuple[str, List[str], bool, bool]:
        tags = list(outer_tags) + list(f.tags)
        if f.is_interior:
            tags.append("cell_interior")
            return (f.role or "auxiliary", tags, True, True)
        if has_solids and f.cell_id in solid_face_set:
            tags.append("solid_shell")
            return (f.role or "shell", tags, is_open_surface, True)
        return (f.role or outer_role, tags, is_open_surface, False)

    meshes: List[SurfaceMesh] = []
    curves: List[Curve3D] = []
    points: List[Point3D] = []
    seam_ports: Dict[str, _SeamPort] = {}
    vertex_pos: Dict[str, Vec3] = {}
    is_open = (cx.invariants is not None and not cx.invariants.closed)

    hub_faces = [f for f in cx.faces if f.tile_kind in {"pants", "hub"}]
    plate_faces = [f for f in cx.faces if f.tile_kind == "plate"]
    wedge_cap_faces = [f for f in cx.faces if f.tile_kind == "wedge_cap"]
    homotopy_faces = [f for f in cx.faces if f.tile_kind == "homotopy"]
    tube_arch_faces = [f for f in cx.faces if f.tile_kind in {"tube", "arch"}]
    cap_faces = [f for f in cx.faces if f.tile_kind in {"dome", "flat_disk", "cone"}]
    annulus_faces = [f for f in cx.faces if f.tile_kind == "annulus"]

    # --- Subcase 1A: Pure single seam circle with caps/cones ---
    if (
        len(cx.edges) == 1
        and not hub_faces
        and not plate_faces
        and not wedge_cap_faces
        and not homotopy_faces
        and not tube_arch_faces
        and not annulus_faces
    ):
        e0 = cx.edges[0]
        R = 1.18
        seam_ports[e0.cell_id] = _SeamPort(e0.cell_id, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), R)
        rim = _circle_points((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), R, n=72)
        if e0.src is not None:
            vertex_pos[e0.src] = rim[0]

        non_int = [f for f in cx.faces if not f.is_interior]
        used_dirs: List[float] = []
        for f in cx.faces:
            role_f, tags_f, two_s, trans = _face_style(f, is_open)
            eff_sgn = f.boundaries[0][0][1] * f.orientation_sign
            if f.is_interior:
                meshes.append(_build_planar_tile_mesh(
                    f.cell_id, rim, outward_hint=(0.0, 0.0, 1.0),
                    role=role_f, tags=tags_f, label_latex=f.label_latex,
                    container_id=cx.id, is_interior=True,
                ))
                continue
            dir_z = 1.0 if eff_sgn >= 0 else -1.0
            if dir_z in used_dirs and len(non_int) == 2:
                dir_z = -dir_z
            used_dirs.append(dir_z)
            bdir = (0.0, 0.0, dir_z)
            if f.tile_kind == "dome":
                meshes.append(_build_dome_mesh(
                    f.cell_id, rim, bdir, dome_height=R,
                    role=role_f, tags=tags_f, label_latex=f.label_latex,
                    container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                ))
            elif f.tile_kind == "flat_disk":
                meshes.append(_build_planar_tile_mesh(
                    f.cell_id, rim, outward_hint=bdir,
                    role=role_f, tags=tags_f, label_latex=f.label_latex,
                    container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                ))
            elif f.tile_kind == "cone" and f.apex is not None:
                ap = (0.0, 0.0, dir_z * 1.85 * R)
                vertex_pos[f.apex] = ap
                meshes.append(_build_cone_mesh(
                    f.cell_id, ap, rim,
                    role=role_f, tags=tags_f, label_latex=f.label_latex,
                    container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                ))

    # --- Subcase 1A-bis: Pure WedgeCap(s) on a bouquet \bigvee_k S^1 (+ optional petal caps!) ---
    elif (
        wedge_cap_faces
        and not hub_faces
        and not plate_faces
        and not homotopy_faces
        and not tube_arch_faces
        and not annulus_faces
    ):
        _solve_wedge_cap_complex(
            cx, wedge_cap_faces, cap_faces, edges_by_id, seam_ports, vertex_pos,
            meshes, _face_style, is_open,
        )

    # --- Subcase 1B: Ring of 1 or more Tubes/Arches forming a Torus (+ optional interior meridian disks!) ---
    elif (
        not hub_faces
        and not plate_faces
        and not wedge_cap_faces
        and not homotopy_faces
        and not annulus_faces
        and tube_arch_faces
        and all(f.is_interior or f.tile_kind == "flat_disk" for f in cap_faces)
        and all(
            sum(1 for fid, _ in seam_inc[e.cell_id] if faces_by_id[fid].tile_kind in {"tube", "arch"}) == 2
            for e in cx.edges
        )
    ):
        ordered_tubes: List[IRCellFace] = [tube_arch_faces[0]]
        ordered_seams: List[str] = [tube_arch_faces[0].boundaries[0][0][0]]
        visited_t = {tube_arch_faces[0].cell_id}
        cur_seam = tube_arch_faces[0].boundaries[1][0][0]
        while len(ordered_tubes) < len(tube_arch_faces):
            ordered_seams.append(cur_seam)
            nxt_f = None
            for fid, _ in seam_inc[cur_seam]:
                if fid not in visited_t and faces_by_id[fid].tile_kind in {"tube", "arch"}:
                    nxt_f = faces_by_id[fid]
                    break
            if nxt_f is None:
                break
            visited_t.add(nxt_f.cell_id)
            ordered_tubes.append(nxt_f)
            e_a, e_b = nxt_f.boundaries[0][0][0], nxt_f.boundaries[1][0][0]
            cur_seam = e_b if e_a == cur_seam else e_a

        k_t = len(ordered_tubes)
        R_tor = 1.48
        r_tor = 0.56
        for idx_s, eid in enumerate(ordered_seams):
            phi = 2.0 * math.pi * idx_s / k_t
            cp, sp = math.cos(phi), math.sin(phi)
            ctr = (R_tor * cp, R_tor * sp, 0.0)
            nrm = (-sp, cp, 0.0)
            seam_ports[eid] = _SeamPort(eid, ctr, nrm, r_tor)
            if edges_by_id[eid].src is not None:
                vertex_pos[edges_by_id[eid].src] = ((R_tor + r_tor) * cp, (R_tor + r_tor) * sp, 0.0)

        for idx_t, tf in enumerate(ordered_tubes):
            phi0 = 2.0 * math.pi * idx_t / k_t
            phi1 = 2.0 * math.pi * (idx_t + 1) / k_t
            role_f, tags_f, _, trans = _face_style(tf, False)
            meshes.append(_build_torus_arc_tube_mesh(
                tf.cell_id, R_tor, r_tor, phi0, phi1,
                n_phi=max(24, 72 // k_t), n_th=36,
                role=role_f, tags=tags_f, label_latex=tf.label_latex,
                container_id=cx.id, transparent_shell=trans,
            ))

        for df in cap_faces:
            eid = df.boundaries[0][0][0]
            sp_port = seam_ports[eid]
            rim = _circle_points(sp_port.center, sp_port.normal, sp_port.radius * 0.992, n=56)
            role_f, tags_f, _, _ = _face_style(df, True)
            meshes.append(_build_planar_tile_mesh(
                df.cell_id, rim, outward_hint=sp_port.normal,
                role=role_f, tags=tags_f + (["cell_interior"] if "cell_interior" not in tags_f else []),
                label_latex=df.label_latex, container_id=cx.id, is_interior=True,
            ))

    # --- Subcase 1C: Planar Perforated Plate assemblies (\Plate + Arches / Tubes / Domes / Cones / Homotopies) ---
    elif plate_faces and not hub_faces:
        _solve_plate_seam_graph(
            cx, plate_faces, seam_inc, seam_ports, vertex_pos,
            meshes, _face_style, is_open,
        )

    # --- Subcase 1D: Curved Hub / Pants assemblies (\Pants, \Hub[genus=g] + Arches / Tubes / Caps / Homotopies) ---
    elif hub_faces:
        _solve_hub_seam_graph(
            cx, hub_faces, seam_inc, seam_ports, vertex_pos,
            meshes, _face_style, is_open,
        )

    # --- Subcase 1E: Chains / Trees with Homotopies, Tubes, Arches, Annuli, Caps, and Hourglass Cones ---
    else:
        _solve_chain_seam_graph(
            cx, seam_inc, seam_ports, vertex_pos,
            meshes, _face_style, is_open,
        )

    # --- Emit 1-Skeleton Seam Circles & 0-Skeleton Vertices ---
    out_meshes = meshes if max_dim >= 2 else []

    if max_dim >= 1:
        for e in cx.edges:
            if e.cell_id not in seam_ports:
                continue
            sp = seam_ports[e.cell_id]
            inc_faces = [faces_by_id[fid] for fid, _ in seam_inc.get(e.cell_id, ())]
            has_plate = any(inf.tile_kind == "plate" for inf in inc_faces)
            if sp.curve_pts is not None:
                c_pts = list(sp.curve_pts)
                c_nrms = [v_norm(v_sub(p, sp.center)) for p in c_pts]
            else:
                # Nudge plate-plane seam circles slightly above the plate surface to avoid planar z-fighting!
                c_ctr = v_add(sp.center, v_scale(sp.normal, 0.008)) if has_plate else sp.center
                c_rad = sp.radius if has_plate else (sp.radius * 1.004)
                start_d = v_sub(vertex_pos[e.src], sp.center) if (e.src is not None and e.src in vertex_pos) else None
                c_pts = _circle_points(c_ctr, sp.normal, c_rad, n=80, start_dir=start_d)
                c_nrms = [v_norm(v_sub(p, c_ctr)) for p in c_pts]
            host_id = None
            for inf in inc_faces:
                if not inf.is_interior:
                    host_id = inf.cell_id
                    break
            # Flat rims, plate hole seams, open cone rims & bouquet loops use exact z-buffer occlusion
            # rather than radial cylinder backface culling!
            use_exact_zbuf = has_plate or (sp.curve_pts is not None) or (
                bool(inc_faces)
                and all(
                    inf.tile_kind in {"annulus", "flat_disk", "plate", "wedge_cap", "homotopy", "cone"}
                    for inf in inc_faces
                )
            )
            c_tags = list(e.tags) + (["cell_seam"] if max_dim >= 2 else ["attached_arc"])
            sel_path = ("Submanifold", "Curve") if max_dim >= 2 else ("SpatialGraph", "Edge")
            curves.append(
                Curve3D(
                    entity_id=e.cell_id,
                    points=c_pts,
                    closed=True,
                    selector_path=sel_path,
                    role=e.role or ("primary" if max_dim < 2 else "auxiliary"),
                    tags=c_tags,
                    label_latex=e.label_latex,
                    host_surface_id=None if use_exact_zbuf else (host_id if max_dim >= 2 else None),
                    surface_normals=None if use_exact_zbuf else (c_nrms if max_dim >= 2 else None),
                )
            )

    for v in cx.vertices:
        if v.cell_id not in vertex_pos:
            continue
        if v.implicit and not v.label_latex:
            continue
        p_tags = list(v.tags) + ["cell_vertex"]
        points.append(
            Point3D(
                entity_id=v.cell_id,
                pos=vertex_pos[v.cell_id],
                selector_path=("Submanifold", "Vertex"),
                role=v.role or "primary",
                tags=p_tags,
                label_latex=v.label_latex,
            )
        )

    return out_meshes, curves, points


def _register_bouquet_petal_ports(
    cyc: Sequence[Tuple[str, int]],
    base_pt: Vec3,
    normal: Vec3,
    petal_r: float,
    edges_by_id: Dict[str, IRCellEdge],
    seam_ports: Dict[str, _SeamPort],
    vertex_pos: Dict[str, Vec3],
    u_hint: Optional[Vec3] = None,
) -> Tuple[Vec3, Vec3, Vec3]:
    """Place k non-overlapping embedded petal curves meeting ONLY at `base_pt` and record exact _SeamPort for each petal."""
    n0 = v_norm(normal)
    if u_hint is not None:
        proj = v_sub(u_hint, v_scale(n0, v_dot(u_hint, n0)))
        u_ax = v_norm(proj) if v_len(proj) > 1e-6 else ortho_basis(n0)[0]
        v_ax = v_cross(n0, u_ax)
    else:
        u_ax, v_ax, _ = ortho_basis(n0)
    k = len(cyc)
    n_seg_petal = 64
    for j, (eid, _) in enumerate(cyc):
        phi_j = 2.0 * math.pi * j / k
        dir_j = v_add(v_scale(u_ax, math.cos(phi_j)), v_scale(v_ax, math.sin(phi_j)))
        ctr_j = v_add(base_pt, v_scale(dir_j, petal_r))
        p_pts: List[Vec3] = []
        for s_idx in range(n_seg_petal):
            th = (2.0 * math.pi * (j + s_idx / n_seg_petal)) / k
            bx, by = _bouquet_point_2d(th, k, petal_r)
            p_pts.append(v_add(base_pt, v_add(v_scale(u_ax, bx), v_scale(v_ax, by))))
        seam_ports[eid] = _SeamPort(eid, ctr_j, n0, petal_r, curve_pts=p_pts)
        ed = edges_by_id[eid]
        if ed.src is not None:
            vertex_pos[ed.src] = base_pt
    return u_ax, v_ax, n0


def _solve_wedge_cap_complex(
    cx: IRCellComplex,
    wedge_cap_faces: Sequence[IRCellFace],
    cap_faces: Sequence[IRCellFace],
    edges_by_id: Dict[str, IRCellEdge],
    seam_ports: Dict[str, _SeamPort],
    vertex_pos: Dict[str, Vec3],
    meshes: List[SurfaceMesh],
    face_style_fn: Callable[[IRCellFace, bool], Tuple[str, List[str], bool, bool]],
    is_open: bool,
) -> None:
    """Realize 1 or 2 curved \\WedgeCap tiles spanning \\bigvee_k S^1 (+ optional caps on individual petals)."""
    w0 = wedge_cap_faces[0]
    cyc0 = w0.boundaries[0]
    k = len(cyc0)
    petal_r = 0.72 if k == 2 else 0.62
    u_hint = (1.0, 0.0, 0.0)
    _register_bouquet_petal_ports(cyc0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), petal_r, edges_by_id, seam_ports, vertex_pos, u_hint=u_hint)

    for idx_w, wf in enumerate(wedge_cap_faces):
        role_f, tags_f, two_s, trans = face_style_fn(wf, is_open)
        dir_z = 1.0 if idx_w % 2 == 0 else -1.0
        meshes.append(_build_wedge_cap_mesh(
            wf.cell_id, (0.0, 0.0, 0.0), (0.0, 0.0, dir_z), len(wf.boundaries[0]), petal_r,
            u_hint=u_hint, role=role_f, tags=tags_f, label_latex=wf.label_latex,
            container_id=cx.id, two_sided=two_s, transparent_shell=trans,
        ))

    # Optional individual petal caps (\FlatDisk, \Dome, \Cone) attached to one lobe of the figure-8!
    for cf in cap_faces:
        eid = cf.boundaries[0][0][0]
        if eid not in seam_ports:
            continue
        sp = seam_ports[eid]
        role_f, tags_f, two_s, trans = face_style_fn(cf, is_open)
        rim = _circle_points(sp.center, sp.normal, sp.radius, n=56)
        out_dir = (0.0, 0.0, -1.0)
        if cf.tile_kind == "flat_disk":
            meshes.append(_build_planar_tile_mesh(
                cf.cell_id, rim, outward_hint=out_dir,
                role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=True, transparent_shell=trans, is_interior=cf.is_interior,
            ))
        elif cf.tile_kind == "dome":
            meshes.append(_build_dome_mesh(
                cf.cell_id, rim, out_dir, dome_height=sp.radius * 0.92,
                role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        elif cf.tile_kind == "cone" and cf.apex is not None:
            ap = v_add(sp.center, v_scale(out_dir, sp.radius * 1.8))
            vertex_pos[cf.apex] = ap
            meshes.append(_build_cone_mesh(
                cf.cell_id, ap, rim,
                role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))


def _solve_plate_seam_graph(
    cx: IRCellComplex,
    plate_faces: Sequence[IRCellFace],
    seam_inc: Dict[str, List[Tuple[str, int]]],
    seam_ports: Dict[str, _SeamPort],
    vertex_pos: Dict[str, Vec3],
    meshes: List[SurfaceMesh],
    face_style_fn: Callable[[IRCellFace, bool], Tuple[str, List[str], bool, bool]],
    is_open: bool,
) -> None:
    """Realize planar perforated \\Plate(c_0, c_1, ..., c_m) + attached Arches, Tubes, Domes, Cones, Homotopies!"""
    edges_by_id = {e.cell_id: e for e in cx.edges}
    p0 = plate_faces[0]
    outer_eid = p0.boundaries[0][0][0]
    hole_eids = [cyc[0][0] for cyc in p0.boundaries[1:]]
    m = len(hole_eids)

    r_out = 1.92 if m <= 3 else (2.10 if m <= 5 else 2.25)
    if m == 1:
        r_ring = 0.0
        r_hole = 0.72
    elif m == 2:
        r_ring = 0.88
        r_hole = 0.42
    else:
        r_ring = 1.05 if m <= 4 else 1.22
        chord = 2.0 * r_ring * math.sin(math.pi / m)
        r_hole = max(0.24, min(0.38, 0.34 * chord, 0.42 * (r_out - r_ring)))

    seam_ports[outer_eid] = _SeamPort(outer_eid, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), r_out)
    holes_2d: List[Tuple[float, float, float]] = []
    phase = math.pi / 4.0 if m == 4 else 0.0
    for j, heid in enumerate(hole_eids):
        phi = phase + 2.0 * math.pi * j / m
        hx = r_ring * math.cos(phi)
        hy = r_ring * math.sin(phi)
        holes_2d.append((hx, hy, r_hole))
        seam_ports[heid] = _SeamPort(heid, (hx, hy, 0.0), (0.0, 0.0, 1.0), r_hole)

    role_p, tags_p, _, trans_p = face_style_fn(p0, is_open)
    meshes.append(_build_perforated_plate_mesh(
        p0.cell_id, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), r_out, holes_2d,
        u_hint=(1.0, 0.0, 0.0), role=role_p, tags=tags_p, label_latex=p0.label_latex,
        container_id=cx.id, two_sided=True, transparent_shell=trans_p,
    ))

    # Multi-step BFS leg-grower rising cleanly off the plate holes (supports arbitrary chains: Tube->Homotopy->WedgeCap, Annulus, Arch, etc.!)
    pending_conns = [f for f in cx.faces if f.cell_id != p0.cell_id and f.tile_kind in {"arch", "tube", "annulus", "homotopy"}]
    wedge_ports: Dict[Tuple[str, ...], Tuple[Vec3, Vec3, float, Vec3]] = {}
    placed_fids: Set[str] = {p0.cell_id}
    progress = True
    while progress:
        progress = False
        for f in pending_conns:
            if f.cell_id in placed_fids:
                continue
            role_f, tags_f, two_s, trans = face_style_fn(f, is_open)
            if f.tile_kind in {"arch", "tube"}:
                ea, eb = f.boundaries[0][0][0], f.boundaries[1][0][0]
                if ea in seam_ports and eb in seam_ports:
                    pa, pb = seam_ports[ea], seam_ports[eb]
                    chord = v_len(v_sub(pb.center, pa.center))
                    meshes.append(_build_hermite_tube_mesh(
                        f.cell_id, pa.center, (0.0, 0.0, 1.0), pa.radius, pb.center, (0.0, 0.0, -1.0), pb.radius,
                        tan_scale=max(1.85, 2.05 * chord), n_u=52,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_fids.add(f.cell_id)
                    progress = True
                elif ea in seam_ports or eb in seam_ports:
                    known, unk = (ea, eb) if ea in seam_ports else (eb, ea)
                    pk = seam_ports[known]
                    step_z = 1.05 if f.tile_kind == "tube" else 1.25
                    p_top = v_add(pk.center, (0.0, 0.0, step_z))
                    seam_ports[unk] = _SeamPort(unk, p_top, (0.0, 0.0, 1.0), pk.radius)
                    meshes.append(_build_hermite_tube_mesh(
                        f.cell_id, pk.center, (0.0, 0.0, 1.0), pk.radius, p_top, (0.0, 0.0, 1.0), pk.radius,
                        tan_scale=step_z, role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_fids.add(f.cell_id)
                    progress = True
            elif f.tile_kind == "annulus":
                ea, eb = f.boundaries[0][0][0], f.boundaries[1][0][0]
                if ea in seam_ports or eb in seam_ports:
                    known, unk = (ea, eb) if ea in seam_ports else (eb, ea)
                    pk = seam_ports[known]
                    new_r = pk.radius * 1.55 if known != outer_eid else pk.radius * 1.32
                    seam_ports[unk] = _SeamPort(unk, pk.center, pk.normal, new_r)
                    la = _circle_points(pk.center, pk.normal, pk.radius, n=64)
                    lb = _circle_points(pk.center, pk.normal, new_r, n=64)
                    meshes.append(_build_annulus_tile_mesh(
                        f.cell_id, lb, la, role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=True, transparent_shell=trans,
                    ))
                    placed_fids.add(f.cell_id)
                    progress = True
            elif f.tile_kind == "homotopy":
                c0, c1 = f.boundaries[0], f.boundaries[1]
                if len(c0) == 1 and c0[0][0] in seam_ports:
                    pk = seam_ports[c0[0][0]]
                    p_top = v_add(pk.center, (0.0, 0.0, 1.15))
                    k_w = len(c1)
                    pr = pk.radius * (0.78 if k_w == 2 else 0.85)
                    _register_bouquet_petal_ports(c1, p_top, (0.0, 0.0, 1.0), pr, edges_by_id, seam_ports, vertex_pos, u_hint=(1.0, 0.0, 0.0))
                    wedge_ports[tuple(sorted(eid for eid, _ in c1))] = (p_top, (0.0, 0.0, 1.0), pr, (1.0, 0.0, 0.0))
                    meshes.append(_build_homotopy_cobordism_mesh(
                        f.cell_id, pk.center, 1, pk.radius, p_top, k_w, pr,
                        u_hint=(1.0, 0.0, 0.0), role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_fids.add(f.cell_id)
                    progress = True
                elif len(c1) == 1 and c1[0][0] in seam_ports:
                    pk = seam_ports[c1[0][0]]
                    p_top = v_add(pk.center, (0.0, 0.0, 1.15))
                    k_w = len(c0)
                    pr = pk.radius * (0.78 if k_w == 2 else 0.85)
                    _register_bouquet_petal_ports(c0, p_top, (0.0, 0.0, 1.0), pr, edges_by_id, seam_ports, vertex_pos, u_hint=(1.0, 0.0, 0.0))
                    wedge_ports[tuple(sorted(eid for eid, _ in c0))] = (p_top, (0.0, 0.0, 1.0), pr, (1.0, 0.0, 0.0))
                    meshes.append(_build_homotopy_cobordism_mesh(
                        f.cell_id, pk.center, 1, pk.radius, p_top, k_w, pr,
                        u_hint=(1.0, 0.0, 0.0), role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_fids.add(f.cell_id)
                    progress = True

    # Build caps (\Dome, \FlatDisk, \Cone, \WedgeCap) attached to any plate port or tower top
    for f in cx.faces:
        if f.tile_kind == "wedge_cap":
            wk = tuple(sorted(eid for eid, _ in f.boundaries[0]))
            if wk in wedge_ports:
                w_ctr, w_nrm, w_pr, w_u = wedge_ports[wk]
                role_f, tags_f, two_s, trans = face_style_fn(f, is_open)
                meshes.append(_build_wedge_cap_mesh(
                    f.cell_id, w_ctr, w_nrm, len(f.boundaries[0]), w_pr,
                    u_hint=w_u, role=role_f, tags=tags_f, label_latex=f.label_latex,
                    container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                ))
            continue
        if f.tile_kind not in {"dome", "flat_disk", "cone"}:
            continue
        eid = f.boundaries[0][0][0]
        if eid not in seam_ports:
            continue
        sp = seam_ports[eid]
        role_f, tags_f, two_s, trans = face_style_fn(f, is_open)
        rim = _circle_points(sp.center, sp.normal, sp.radius, n=56)
        out_dir = (0.0, 0.0, -1.0) if eid == outer_eid else (0.0, 0.0, 1.0)
        if f.tile_kind == "dome":
            meshes.append(_build_dome_mesh(
                f.cell_id, rim, out_dir, dome_height=sp.radius * (0.62 if eid == outer_eid else 1.05),
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        elif f.tile_kind == "flat_disk":
            meshes.append(_build_planar_tile_mesh(
                f.cell_id, rim, outward_hint=out_dir,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans, is_interior=f.is_interior,
            ))
        elif f.tile_kind == "cone" and f.apex is not None:
            ap = v_add(sp.center, v_scale(out_dir, sp.radius * 2.35))
            vertex_pos[f.apex] = ap
            meshes.append(_build_cone_mesh(
                f.cell_id, ap, rim,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))

    for eid, sp in seam_ports.items():
        ed = edges_by_id[eid]
        if ed.src is not None and ed.src not in vertex_pos:
            u_b, _, _ = ortho_basis(sp.normal)
            vertex_pos[ed.src] = v_add(sp.center, v_scale(u_b, sp.radius))


def _solve_chain_seam_graph(
    cx: IRCellComplex,
    seam_inc: Dict[str, List[Tuple[str, int]]],
    seam_ports: Dict[str, _SeamPort],
    vertex_pos: Dict[str, Vec3],
    meshes: List[SurfaceMesh],
    face_style_fn: Callable[[IRCellFace, bool], Tuple[str, List[str], bool, bool]],
    is_open: bool,
) -> None:
    """Layout any acyclic chain/tree of Homotopies, Tubes, Arches, Annuli, Domes, Cones, FlatDisks, & Hourglasses."""
    edges_by_id = {e.cell_id: e for e in cx.edges}
    faces_by_id = {f.cell_id: f for f in cx.faces}

    # Special clean case: Double-Cone Hourglass (two \Cones sharing an apex vertex v, zero connectors!)
    connectors = [f for f in cx.faces if f.tile_kind in {"tube", "arch", "annulus", "homotopy"}]
    cone_faces = [f for f in cx.faces if f.tile_kind == "cone"]
    if not connectors and len(cone_faces) == 2 and cone_faces[0].apex is not None and cone_faces[0].apex == cone_faces[1].apex:
        ap_id = cone_faces[0].apex
        vertex_pos[ap_id] = (0.0, 0.0, 0.0)
        R_c = 1.05
        h_c = 1.48
        for idx_c, cf in enumerate(cone_faces):
            eid = cf.boundaries[0][0][0]
            dir_z = 1.0 if idx_c == 0 else -1.0
            ctr = (0.0, 0.0, dir_z * h_c)
            seam_ports[eid] = _SeamPort(eid, ctr, (0.0, 0.0, dir_z), R_c)
            rim = _circle_points(ctr, (0.0, 0.0, dir_z), R_c, n=64)
            role_f, tags_f, two_s, trans = face_style_fn(cf, is_open)
            meshes.append(_build_cone_mesh(
                cf.cell_id, (0.0, 0.0, 0.0), rim,
                role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        for f in cx.faces:
            if f.tile_kind in {"dome", "flat_disk"}:
                eid = f.boundaries[0][0][0]
                if eid in seam_ports:
                    sp = seam_ports[eid]
                    rim = _circle_points(sp.center, sp.normal, sp.radius, n=64)
                    role_f, tags_f, two_s, trans = face_style_fn(f, is_open)
                    if f.tile_kind == "dome":
                        meshes.append(_build_dome_mesh(f.cell_id, rim, sp.normal, dome_height=sp.radius * 0.9, role=role_f, tags=tags_f, label_latex=f.label_latex, container_id=cx.id, two_sided=two_s, transparent_shell=trans))
                    else:
                        meshes.append(_build_planar_tile_mesh(f.cell_id, rim, outward_hint=sp.normal, role=role_f, tags=tags_f, label_latex=f.label_latex, container_id=cx.id, two_sided=two_s, transparent_shell=trans, is_interior=f.is_interior))
        return

    # Represent each logical boundary end as a key: single edge_id OR sorted tuple of edge_ids (for a wedge bouquet!)
    def _cyc_key(cyc: Sequence[Tuple[str, int]]) -> Tuple[str, ...]:
        return tuple(sorted(eid for eid, _ in cyc))

    key_to_cyc: Dict[Tuple[str, ...], List[Tuple[str, int]]] = {}
    node_adj: Dict[Tuple[str, ...], List[Tuple[Tuple[str, ...], IRCellFace]]] = {}
    for cf in connectors:
        ka = _cyc_key(cf.boundaries[0])
        kb = _cyc_key(cf.boundaries[1])
        key_to_cyc.setdefault(ka, list(cf.boundaries[0]))
        key_to_cyc.setdefault(kb, list(cf.boundaries[1]))
        node_adj.setdefault(ka, []).append((kb, cf))
        node_adj.setdefault(kb, []).append((ka, cf))

    if not node_adj:
        return

    has_vertical = any(f.tile_kind in {"annulus", "homotopy"} for f in connectors)
    axis_dir: Vec3 = (0.0, 0.0, 1.0) if has_vertical else (1.0, 0.0, 0.0)
    u_hint: Vec3 = (1.0, 0.0, 0.0) if has_vertical else (0.0, 1.0, 0.0)

    # Prefer starting from a wedge endpoint (so wedge sits cleanly at bottom of a vertical homotopy!) or degree-1 endpoint
    wedge_starts = [k for k in node_adj if len(k) >= 2 and len(node_adj[k]) <= 1]
    deg1_starts = [k for k in node_adj if len(node_adj[k]) <= 1]
    start_node = wedge_starts[0] if wedge_starts else (deg1_starts[0] if deg1_starts else next(iter(node_adj)))

    r_base = 0.72 if not any(f.tile_kind == "annulus" for f in connectors) else 1.28
    node_pos: Dict[Tuple[str, ...], float] = {start_node: 0.0}
    node_rad: Dict[Tuple[str, ...], float] = {start_node: (0.64 if len(start_node) >= 2 else r_base)}
    visited_n: Set[Tuple[str, ...]] = {start_node}
    placed_conns: List[Tuple[Tuple[str, ...], Tuple[str, ...], IRCellFace]] = []
    q = deque([start_node])

    while q:
        u = q.popleft()
        for w, cf in node_adj[u]:
            if w in visited_n:
                continue
            visited_n.add(w)
            if cf.tile_kind == "annulus":
                node_pos[w] = node_pos[u]
                node_rad[w] = node_rad[u] * 0.54 if node_rad[u] > 0.9 else node_rad[u] * 1.65
            elif cf.tile_kind == "homotopy":
                node_pos[w] = node_pos[u] + 1.88
                if len(u) >= 2 and len(w) == 1:
                    node_rad[w] = node_rad[u] * 1.38
                elif len(u) == 1 and len(w) >= 2:
                    node_rad[w] = node_rad[u] / 1.38
                else:
                    node_rad[w] = node_rad[u]
            else:
                step_l = 1.48 if cf.tile_kind == "tube" else 1.85
                node_pos[w] = node_pos[u] + step_l
                node_rad[w] = node_rad[u]
            placed_conns.append((u, w, cf))
            q.append(w)

    mid_s = 0.5 * (min(node_pos.values()) + max(node_pos.values()))
    for k in node_pos:
        node_pos[k] -= mid_s

    node_centers: Dict[Tuple[str, ...], Vec3] = {}
    for nk, s_val in node_pos.items():
        ctr = v_scale(axis_dir, s_val)
        node_centers[nk] = ctr
        if len(nk) == 1:
            eid = nk[0]
            seam_ports[eid] = _SeamPort(eid, ctr, axis_dir, node_rad[nk])
            if edges_by_id[eid].src is not None:
                u_b, _, _ = ortho_basis(axis_dir)
                vertex_pos[edges_by_id[eid].src] = v_add(ctr, v_scale(u_b, node_rad[nk]))
        else:
            _register_bouquet_petal_ports(key_to_cyc[nk], ctr, axis_dir, node_rad[nk], edges_by_id, seam_ports, vertex_pos, u_hint=u_hint)

    # Emit connectors
    for u, w, cf in placed_conns:
        cu, cw = node_centers[u], node_centers[w]
        ru, rw = node_rad[u], node_rad[w]
        role_f, tags_f, two_s, trans = face_style_fn(cf, is_open)
        if cf.tile_kind == "annulus":
            la = _circle_points(cu, axis_dir, ru, n=64)
            lb = _circle_points(cw, axis_dir, rw, n=64)
            meshes.append(_build_annulus_tile_mesh(
                cf.cell_id, la, lb, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=True, transparent_shell=trans,
            ))
        elif cf.tile_kind == "homotopy":
            meshes.append(_build_homotopy_cobordism_mesh(
                cf.cell_id, cu, len(u), ru, cw, len(w), rw,
                u_hint=u_hint, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        elif cf.tile_kind == "arch":
            u_b, _, _ = ortho_basis(axis_dir)
            t0 = v_norm(v_add(axis_dir, v_scale(u_b, 0.85)))
            t1 = v_norm(v_add(axis_dir, v_scale(u_b, -0.85)))
            meshes.append(_build_hermite_tube_mesh(
                cf.cell_id, cu, t0, ru, cw, t1, rw,
                tan_scale=1.95, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        else:
            meshes.append(_build_hermite_tube_mesh(
                cf.cell_id, cu, axis_dir, ru, cw, axis_dir, rw,
                tan_scale=max(0.6, v_len(v_sub(cw, cu))),
                role=role_f, tags=tags_f, label_latex=cf.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))

    # Emit caps (Dome, FlatDisk, Cone, WedgeCap) & interior septa
    for f in cx.faces:
        if f.tile_kind not in {"dome", "flat_disk", "cone", "wedge_cap"}:
            continue
        role_f, tags_f, two_s, trans = face_style_fn(f, is_open)
        if f.tile_kind == "wedge_cap":
            nk = _cyc_key(f.boundaries[0])
            if nk not in node_centers:
                continue
            ctr = node_centers[nk]
            nbrs = [w for w, _ in node_adj.get(nk, ())]
            away = v_sub(ctr, node_centers[nbrs[0]]) if nbrs else axis_dir
            out_dir = v_norm(away) if v_len(away) > 1e-4 else axis_dir
            meshes.append(_build_wedge_cap_mesh(
                f.cell_id, ctr, out_dir, len(f.boundaries[0]), node_rad[nk],
                u_hint=u_hint, role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
            continue

        eid = f.boundaries[0][0][0]
        if eid not in seam_ports:
            continue
        sp = seam_ports[eid]
        rim = _circle_points(sp.center, sp.normal, sp.radius, n=64)
        if f.is_interior:
            meshes.append(_build_planar_tile_mesh(
                f.cell_id, rim, outward_hint=sp.normal,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, is_interior=True,
            ))
            continue

        # Find parent node in node_adj (either single circle (eid,) or a wedge node containing eid)
        parent_nk = next((nk for nk in node_centers if eid in nk), None)
        nbrs = [w for w, _ in node_adj.get(parent_nk, ())] if parent_nk is not None else []
        if parent_nk is not None and nbrs:
            away = v_sub(node_centers[parent_nk], node_centers[nbrs[0]])
            out_dir = v_norm(away) if v_len(away) > 1e-4 else axis_dir
        else:
            out_dir = axis_dir

        if f.tile_kind == "dome":
            meshes.append(_build_dome_mesh(
                f.cell_id, rim, out_dir, dome_height=sp.radius * 0.96,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        elif f.tile_kind == "flat_disk":
            meshes.append(_build_planar_tile_mesh(
                f.cell_id, rim, outward_hint=out_dir,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        elif f.tile_kind == "cone" and f.apex is not None:
            ap = v_add(sp.center, v_scale(out_dir, sp.radius * 1.95))
            vertex_pos[f.apex] = ap
            meshes.append(_build_cone_mesh(
                f.cell_id, ap, rim,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))


def _solve_hub_seam_graph(
    cx: IRCellComplex,
    hub_faces: Sequence[IRCellFace],
    seam_inc: Dict[str, List[Tuple[str, int]]],
    seam_ports: Dict[str, _SeamPort],
    vertex_pos: Dict[str, Vec3],
    meshes: List[SurfaceMesh],
    face_style_fn: Callable[[IRCellFace, bool], Tuple[str, List[str], bool, bool]],
    is_open: bool,
) -> None:
    """General 3D layout & watertight SDF/Hermite synthesis for any Pants / n-cuff Hub[genus=g] seam graph!"""
    edges_by_id = {e.cell_id: e for e in cx.edges}
    hub_ids = [p.cell_id for p in hub_faces]
    hub_set = set(hub_ids)
    max_cuffs = max(len(h.boundaries) for h in hub_faces)
    r_cuff = 0.34 if max_cuffs <= 4 else max(0.24, 0.34 - 0.025 * (max_cuffs - 4))

    conn_faces = [f for f in cx.faces if f.tile_kind in {"tube", "arch"}]
    hom_faces = [f for f in cx.faces if f.tile_kind == "homotopy"]
    p_ports: Dict[str, Dict[str, Tuple[Vec3, Vec3, float]]] = {pid: {} for pid in hub_ids}
    p_hubs: Dict[str, Vec3] = {}

    n_p = len(hub_faces)
    if n_p == 1:
        p0 = hub_faces[0]
        p_hubs[p0.cell_id] = (0.0, 0.0, 0.0)
        c_eids = [cyc[0][0] for cyc in p0.boundaries]
        n_c = len(c_eids)
        # Detect all disjoint pairs of cuffs on p0 joined by an Arch/Tube!
        arch_pairs: List[Tuple[str, str]] = []
        used_in_arch: Set[str] = set()
        for cf in conn_faces:
            ea, eb = cf.boundaries[0][0][0], cf.boundaries[1][0][0]
            if ea in c_eids and eb in c_eids and ea != eb and ea not in used_in_arch and eb not in used_in_arch:
                arch_pairs.append((ea, eb))
                used_in_arch.add(ea)
                used_in_arch.add(eb)
        rem_cuffs = [e for e in c_eids if e not in used_in_arch]
        g_ext = 0.72 * p0.genus  # Extra x-reach when hub itself has genus >= 1 handles

        if n_c == 3 and len(arch_pairs) == 1 and p0.genus == 0:
            ea, eb = arch_pairs[0]
            ec = rem_cuffs[0]
            p_ports[p0.cell_id][ec] = ((-1.05, 0.0, 0.0), (-1.0, 0.0, 0.0), r_cuff)
            p_ports[p0.cell_id][ea] = ((0.96, 0.78, 0.0), (1.0, 0.0, 0.0), r_cuff)
            p_ports[p0.cell_id][eb] = ((0.96, -0.78, 0.0), (1.0, 0.0, 0.0), r_cuff)
            seam_ports[ec] = _SeamPort(ec, (-1.05, 0.0, 0.0), (-1.0, 0.0, 0.0), r_cuff)
            seam_ports[ea] = _SeamPort(ea, (0.96, 0.78, 0.0), (1.0, 0.0, 0.0), r_cuff)
            seam_ports[eb] = _SeamPort(eb, (0.96, -0.78, 0.0), (1.0, 0.0, 0.0), r_cuff)
        elif arch_pairs:
            # Place each arched pair symmetrically as parallel outward ports along sectors, and remaining cuffs cleanly between!
            n_slots = len(arch_pairs) + len(rem_cuffs)
            arm_r = max(1.08, 0.96 + g_ext)
            slot_idx = 0
            for ea, eb in arch_pairs:
                ang = 2.0 * math.pi * slot_idx / n_slots
                d = (math.cos(ang), math.sin(ang), 0.0)
                perp = (-d[1], d[0], 0.0)
                pa_pt = v_add(v_scale(d, arm_r), v_scale(perp, 0.72))
                pb_pt = v_add(v_scale(d, arm_r), v_scale(perp, -0.72))
                p_ports[p0.cell_id][ea] = (pa_pt, d, r_cuff)
                p_ports[p0.cell_id][eb] = (pb_pt, d, r_cuff)
                seam_ports[ea] = _SeamPort(ea, pa_pt, d, r_cuff)
                seam_ports[eb] = _SeamPort(eb, pb_pt, d, r_cuff)
                slot_idx += 1
            for ec in rem_cuffs:
                ang = 2.0 * math.pi * slot_idx / n_slots
                d = (math.cos(ang), math.sin(ang), 0.0)
                pt = v_scale(d, arm_r + 0.14)
                p_ports[p0.cell_id][ec] = (pt, d, r_cuff)
                seam_ports[ec] = _SeamPort(ec, pt, d, r_cuff)
                slot_idx += 1
        else:
            # Pure radial star of n cuffs (works for n=1, 2, 3, 4, 5, 6, ... and any genus >= 0!)
            if n_c == 3 and p0.genus == 0:
                angs = [math.pi, math.radians(60.0), math.radians(-60.0)]
            else:
                phase = math.pi / n_c if (n_c % 2 == 0) else (0.5 * math.pi if n_c == 5 else 0.0)
                angs = [phase + 2.0 * math.pi * i / n_c for i in range(n_c)]
            base_r = max(1.18, 0.95 + 0.10 * n_c)
            for eid, ang in zip(c_eids, angs):
                d = (math.cos(ang), math.sin(ang), 0.0)
                # Stretch slightly in x if genus >= 1 horizontal handlebody
                rx = base_r + g_ext
                ry = base_r + (0.28 if p0.genus >= 1 else 0.0)
                pt = (rx * d[0], ry * d[1], 0.0)
                p_ports[p0.cell_id][eid] = (pt, d, r_cuff)
                seam_ports[eid] = _SeamPort(eid, pt, d, r_cuff)

    elif n_p == 2:
        p0, p1 = hub_faces[0], hub_faces[1]
        s0 = [cyc[0][0] for cyc in p0.boundaries]
        s1 = [cyc[0][0] for cyc in p1.boundaries]
        shared = [e for e in s0 if e in s1]
        n_sh = len(shared)
        if n_sh >= 3 and n_sh == len(s0) == len(s1):
            # Two n-cuff hubs glued along all n seam circles -> genus-(n-1) closed surface Sigma_{n-1}!
            y_hub = 1.05 + 0.12 * max(0, n_sh - 3)
            p_hubs[p0.cell_id] = (0.0, y_hub, 0.0)
            p_hubs[p1.cell_id] = (0.0, -y_hub, 0.0)
            dx_s = 1.42 if n_sh <= 3 else max(1.08, 1.38 - 0.08 * (n_sh - 3))
            for idx_s, eid in enumerate(shared):
                xv = (idx_s - 0.5 * (n_sh - 1)) * dx_s
                pt = (xv, 0.0, 0.0)
                p_ports[p0.cell_id][eid] = (pt, (0.0, -1.0, 0.0), r_cuff)
                p_ports[p1.cell_id][eid] = (pt, (0.0, 1.0, 0.0), r_cuff)
                seam_ports[eid] = _SeamPort(eid, pt, (0.0, 1.0, 0.0), r_cuff)
        elif n_sh >= 2:
            # 2 hubs sharing n_sh circles, with remaining open/capped cuffs on left & right!
            p_hubs[p0.cell_id] = (-1.22, 0.0, 0.0)
            p_hubs[p1.cell_id] = (1.22, 0.0, 0.0)
            dy_s = 1.65 / max(1, n_sh - 1) if n_sh <= 3 else 1.12
            for idx_s, eid in enumerate(shared):
                yv = (0.5 * (n_sh - 1) - idx_s) * dy_s
                pt = (0.0, yv, 0.0)
                p_ports[p0.cell_id][eid] = (pt, (1.0, 0.0, 0.0), r_cuff)
                p_ports[p1.cell_id][eid] = (pt, (-1.0, 0.0, 0.0), r_cuff)
                seam_ports[eid] = _SeamPort(eid, pt, (1.0, 0.0, 0.0), r_cuff)
            for p_cur, s_cur, side_x in ((p0, s0, -1.0), (p1, s1, 1.0)):
                rem = [e for e in s_cur if e not in shared]
                base_a = math.pi if side_x < 0 else 0.0
                for idx_r, eid in enumerate(rem):
                    ang = base_a + (idx_r - 0.5 * (len(rem) - 1)) * math.radians(52.0)
                    d = (math.cos(ang), math.sin(ang), 0.0)
                    pt = (p_hubs[p_cur.cell_id][0] + 1.15 * d[0], 1.15 * d[1], 0.0)
                    p_ports[p_cur.cell_id][eid] = (pt, d, r_cuff)
                    seam_ports[eid] = _SeamPort(eid, pt, d, r_cuff)
        elif n_sh == 1:
            waist = shared[0]
            p_hubs[p0.cell_id] = (-1.15, 0.0, 0.0)
            p_hubs[p1.cell_id] = (1.15, 0.0, 0.0)
            p_ports[p0.cell_id][waist] = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), r_cuff)
            p_ports[p1.cell_id][waist] = ((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), r_cuff)
            seam_ports[waist] = _SeamPort(waist, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), r_cuff)
            for p_cur, s_cur, base_a in ((p0, s0, math.pi), (p1, s1, 0.0)):
                rem = [e for e in s_cur if e != waist]
                spread = math.radians(52.0) if len(rem) <= 2 else math.radians(42.0)
                for idx_r, eid in enumerate(rem):
                    ang = base_a + (idx_r - 0.5 * (len(rem) - 1)) * spread
                    d = (math.cos(ang), math.sin(ang), 0.0)
                    pt = (p_hubs[p_cur.cell_id][0] + 1.18 * d[0], 1.18 * d[1], 0.0)
                    p_ports[p_cur.cell_id][eid] = (pt, d, r_cuff)
                    seam_ports[eid] = _SeamPort(eid, pt, d, r_cuff)
        else:
            p_hubs[p0.cell_id] = (-1.65, 0.0, 0.0)
            p_hubs[p1.cell_id] = (1.65, 0.0, 0.0)
            for p_cur, s_cur, base_a in ((p0, s0, 0.0), (p1, s1, math.pi)):
                for idx_e, eid in enumerate(s_cur):
                    ang = base_a + (idx_e - 0.5 * (len(s_cur) - 1)) * math.radians(52.0)
                    d = (math.cos(ang), math.sin(ang), 0.0)
                    pt = (p_hubs[p_cur.cell_id][0] + 1.08 * d[0], 1.08 * d[1], 0.0)
                    p_ports[p_cur.cell_id][eid] = (pt, d, r_cuff)
                    seam_ports[eid] = _SeamPort(eid, pt, d, r_cuff)
    else:
        # Multi-hub (n_p >= 3) general layout: detect direct seams + tube/arch bridges between hubs!
        hub_by_id = {h.cell_id: h for h in hub_faces}
        cuff_to_hub: Dict[str, str] = {}
        for h in hub_faces:
            for cyc in h.boundaries:
                cuff_to_hub[cyc[0][0]] = h.cell_id

        pair_seams: Dict[Tuple[str, str], List[str]] = {}
        hub_nbrs: Dict[str, Set[str]] = {hid: set() for hid in hub_ids}
        for eid, incs in seam_inc.items():
            p_incs = [fid for fid, _ in incs if fid in hub_set]
            if len(p_incs) == 2 and p_incs[0] != p_incs[1]:
                pair = (p_incs[0], p_incs[1]) if p_incs[0] < p_incs[1] else (p_incs[1], p_incs[0])
                pair_seams.setdefault(pair, []).append(eid)
                hub_nbrs[p_incs[0]].add(p_incs[1])
                hub_nbrs[p_incs[1]].add(p_incs[0])

        # Also detect tube/arch bridges between cuffs of two distinct hubs OR self-arch pairs on one hub!
        bridge_cuff_target: Dict[Tuple[str, str], str] = {}  # (hub_id, cuff_eid) -> target_hub_id
        self_arch_pairs: Dict[str, List[Tuple[str, str]]] = {hid: [] for hid in hub_ids}
        sat_bridge_adj: Dict[str, Set[str]] = {hid: set() for hid in hub_ids}
        for cf in conn_faces:
            ea, eb = cf.boundaries[0][0][0], cf.boundaries[1][0][0]
            ha, hb = cuff_to_hub.get(ea), cuff_to_hub.get(eb)
            if ha is not None and hb is not None:
                if ha == hb and ea != eb:
                    self_arch_pairs[ha].append((ea, eb))
                elif ha != hb:
                    bridge_cuff_target[(ha, ea)] = hb
                    bridge_cuff_target[(hb, eb)] = ha
                    sat_bridge_adj[ha].add(hb)
                    sat_bridge_adj[hb].add(ha)

        # Check for Star-Central topology: one central hub directly glued to all (n_p - 1) satellite hubs!
        star_centers = [hid for hid in hub_ids if len(hub_nbrs[hid]) == n_p - 1]
        if len(star_centers) == 1:
            c_id = star_centers[0]
            c_hub = hub_by_id[c_id]
            sats = [hid for hid in hub_ids if hid != c_id]
            # Order satellites cleanly around the perimeter if they bridge each other!
            if any(sat_bridge_adj[s] & set(sats) for s in sats):
                ordered_sats: List[str] = [sats[0]]
                rem_s = set(sats[1:])
                while rem_s:
                    cur = ordered_sats[-1]
                    nxt = next((nb for nb in sats if nb in rem_s and nb in sat_bridge_adj[cur]), None)
                    if nxt is None:
                        nxt = next(s for s in sats if s in rem_s)
                    ordered_sats.append(nxt)
                    rem_s.remove(nxt)
                sats = ordered_sats

            p_hubs[c_id] = (0.0, 0.0, 0.0)
            m_sat = len(sats)
            r_mid = (1.50 if c_hub.genus >= 1 else 1.24) + 0.08 * max(0, m_sat - 4)
            r_sat = r_mid + 0.98
            phase_s = math.pi / m_sat if (m_sat % 2 == 0 and m_sat == 4) else 0.0
            for idx_s, sid in enumerate(sats):
                ang = phase_s + 2.0 * math.pi * idx_s / m_sat
                d_s = (math.cos(ang), math.sin(ang), 0.0)
                p_hubs[sid] = (r_sat * d_s[0], r_sat * d_s[1], 0.0)
                pair = (c_id, sid) if c_id < sid else (sid, c_id)
                sh_eids = pair_seams.get(pair, [])
                perp_s = (-d_s[1], d_s[0], 0.0)
                for im, eid in enumerate(sh_eids):
                    off = (im - 0.5 * (len(sh_eids) - 1)) * 0.78
                    pt = v_add(v_scale(d_s, r_mid), v_scale(perp_s, off))
                    p_ports[c_id][eid] = (pt, d_s, r_cuff)
                    p_ports[sid][eid] = (pt, (-d_s[0], -d_s[1], 0.0), r_cuff)
                    seam_ports[eid] = _SeamPort(eid, pt, d_s, r_cuff)
        else:
            ring_r = max(1.65, 1.38 / max(0.3, math.sin(math.pi / n_p)))
            for idx_p, pf in enumerate(hub_faces):
                ang = 2.0 * math.pi * idx_p / n_p
                p_hubs[pf.cell_id] = (ring_r * math.cos(ang), ring_r * math.sin(ang), 0.0)
            for (pa, pb), eids in pair_seams.items():
                ha, hb = p_hubs[pa], p_hubs[pb]
                dir_ab = v_norm(v_sub(hb, ha))
                perp = (-dir_ab[1], dir_ab[0], 0.0)
                mid = v_scale(v_add(ha, hb), 0.5)
                m = len(eids)
                for idx_m, eid in enumerate(eids):
                    off = (idx_m - 0.5 * (m - 1)) * 0.95
                    pt = v_add(mid, v_scale(perp, off))
                    p_ports[pa][eid] = (pt, dir_ab, r_cuff)
                    p_ports[pb][eid] = (pt, (-dir_ab[0], -dir_ab[1], -dir_ab[2]), r_cuff)
                    seam_ports[eid] = _SeamPort(eid, pt, dir_ab, r_cuff)

        # Place remaining cuffs on every hub (respecting neighbor bridges, self-arch pairs, and outward fan!)
        for pf in hub_faces:
            hid = pf.cell_id
            h = p_hubs[hid]
            out_base = v_norm(h) if v_len(h) > 1e-4 else (1.0, 0.0, 0.0)
            perp_out = (-out_base[1], out_base[0], 0.0)
            rem = [cyc[0][0] for cyc in pf.boundaries if cyc[0][0] not in p_ports[hid]]
            if not rem:
                continue

            # 1. Cuffs bridged to another hub via \Arch/\Tube -> orient smoothly along tangent-bowed chord!
            used_rem: Set[str] = set()
            for eid in rem:
                if (hid, eid) in bridge_cuff_target:
                    t_hid = bridge_cuff_target[(hid, eid)]
                    dir_to = v_norm(v_sub(p_hubs[t_hid], h))
                    d_bow = v_norm(v_add(dir_to, v_scale(out_base, 0.36)))
                    pt = v_add(h, v_scale(d_bow, 0.92))
                    p_ports[hid][eid] = (pt, d_bow, r_cuff)
                    seam_ports[eid] = _SeamPort(eid, pt, d_bow, r_cuff)
                    used_rem.add(eid)

            # 2. Self-arch pairs on this hub -> parallel ports straddling outward_base!
            for ea, eb in self_arch_pairs.get(hid, ()):
                if ea in rem and eb in rem and ea not in used_rem and eb not in used_rem:
                    pa_pt = v_add(v_add(h, v_scale(out_base, 0.96)), v_scale(perp_out, 0.66))
                    pb_pt = v_add(v_add(h, v_scale(out_base, 0.96)), v_scale(perp_out, -0.66))
                    p_ports[hid][ea] = (pa_pt, out_base, r_cuff)
                    p_ports[hid][eb] = (pb_pt, out_base, r_cuff)
                    seam_ports[ea] = _SeamPort(ea, pa_pt, out_base, r_cuff)
                    seam_ports[eb] = _SeamPort(eb, pb_pt, out_base, r_cuff)
                    used_rem.update((ea, eb))

            # 3. Remaining free cuffs -> fan cleanly outward around out_base!
            free_rem = [eid for eid in rem if eid not in used_rem]
            if free_rem:
                base_ang = math.atan2(out_base[1], out_base[0])
                arm_reach = 1.08 + 0.35 * pf.genus
                for idx_r, eid in enumerate(free_rem):
                    ang = base_ang + (idx_r - 0.5 * (len(free_rem) - 1)) * math.radians(58.0)
                    d = (math.cos(ang), math.sin(ang), 0.0)
                    pt = v_add(h, v_scale(d, arm_reach))
                    p_ports[hid][eid] = (pt, d, r_cuff)
                    seam_ports[eid] = _SeamPort(eid, pt, d, r_cuff)

    # Record loop base vertices on seam ports
    for eid, sp in seam_ports.items():
        ed = edges_by_id[eid]
        if ed.src is not None:
            u_b, _, _ = ortho_basis(sp.normal)
            vertex_pos[ed.src] = v_add(sp.center, v_scale(u_b, sp.radius))

    # Build Pants / Hub SDF meshes
    for pf in hub_faces:
        role_f, tags_f, two_s, trans = face_style_fn(pf, is_open)
        ports_list = [p_ports[pf.cell_id][cyc[0][0]] for cyc in pf.boundaries]
        meshes.append(_build_hub_sdf_mesh(
            pf.cell_id, p_hubs[pf.cell_id], ports_list,
            genus=pf.genus, role=role_f, tags=tags_f, label_latex=pf.label_latex,
            container_id=cx.id, two_sided=two_s, transparent_shell=trans,
        ))

    # Multi-step BFS leg-grower & bridge-builder off all hub cuffs (supports arbitrary chains!)
    pending_conns = [f for f in cx.faces if f.tile_kind in {"tube", "arch", "annulus", "homotopy"}]
    wedge_ports: Dict[Tuple[str, ...], Tuple[Vec3, Vec3, float, Vec3]] = {}
    placed_conns: Set[str] = set()
    progress = True
    while progress:
        progress = False
        for cf in pending_conns:
            if cf.cell_id in placed_conns:
                continue
            role_f, tags_f, two_s, trans = face_style_fn(cf, is_open)
            if cf.tile_kind in {"tube", "arch"}:
                ea, eb = cf.boundaries[0][0][0], cf.boundaries[1][0][0]
                if ea in seam_ports and eb in seam_ports:
                    pa, pb = seam_ports[ea], seam_ports[eb]
                    t0 = pa.normal
                    t1 = (-pb.normal[0], -pb.normal[1], -pb.normal[2])
                    chord = v_len(v_sub(pb.center, pa.center))
                    same_side = v_dot(pa.normal, pb.normal) > 0.5
                    # Same-side self-arch loops need wide tangent handle; perimeter hub-to-hub bridges use ~1.18*chord!
                    tan_s = (2.15 * chord) if same_side else max(0.85, 1.18 * chord)
                    meshes.append(_build_hermite_tube_mesh(
                        cf.cell_id, pa.center, t0, pa.radius, pb.center, t1, pb.radius,
                        tan_scale=tan_s, n_u=52, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_conns.add(cf.cell_id)
                    progress = True
                elif ea in seam_ports or eb in seam_ports:
                    known, unk = (ea, eb) if ea in seam_ports else (eb, ea)
                    pk = seam_ports[known]
                    p_end = v_add(pk.center, v_scale(pk.normal, 1.12))
                    seam_ports[unk] = _SeamPort(unk, p_end, pk.normal, pk.radius)
                    meshes.append(_build_hermite_tube_mesh(
                        cf.cell_id, pk.center, pk.normal, pk.radius, p_end, pk.normal, pk.radius,
                        tan_scale=1.12, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_conns.add(cf.cell_id)
                    progress = True
            elif cf.tile_kind == "annulus":
                ea, eb = cf.boundaries[0][0][0], cf.boundaries[1][0][0]
                if ea in seam_ports or eb in seam_ports:
                    known, unk = (ea, eb) if ea in seam_ports else (eb, ea)
                    pk = seam_ports[known]
                    new_r = pk.radius * 1.78
                    seam_ports[unk] = _SeamPort(unk, pk.center, pk.normal, new_r)
                    la = _circle_points(pk.center, pk.normal, pk.radius, n=64)
                    lb = _circle_points(pk.center, pk.normal, new_r, n=64)
                    meshes.append(_build_annulus_tile_mesh(
                        cf.cell_id, lb, la, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                        container_id=cx.id, two_sided=True, transparent_shell=trans,
                    ))
                    placed_conns.add(cf.cell_id)
                    progress = True
            elif cf.tile_kind == "homotopy":
                c0, c1 = cf.boundaries[0], cf.boundaries[1]
                if len(c0) == 1 and c0[0][0] in seam_ports:
                    pk = seam_ports[c0[0][0]]
                    p_end = v_add(pk.center, v_scale(pk.normal, 1.52))
                    pr = pk.radius * (0.90 if len(c1) == 2 else 1.12)
                    u_fan = v_norm((-pk.normal[1], pk.normal[0], 0.0)) if math.hypot(pk.normal[0], pk.normal[1]) > 1e-4 else (1.0, 0.0, 0.0)
                    _register_bouquet_petal_ports(c1, p_end, pk.normal, pr, edges_by_id, seam_ports, vertex_pos, u_hint=u_fan)
                    wedge_ports[tuple(sorted(eid for eid, _ in c1))] = (p_end, pk.normal, pr, u_fan)
                    meshes.append(_build_homotopy_cobordism_mesh(
                        cf.cell_id, pk.center, 1, pk.radius, p_end, len(c1), pr,
                        u_hint=u_fan, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_conns.add(cf.cell_id)
                    progress = True
                elif len(c1) == 1 and c1[0][0] in seam_ports:
                    pk = seam_ports[c1[0][0]]
                    p_end = v_add(pk.center, v_scale(pk.normal, 1.52))
                    pr = pk.radius * (0.90 if len(c0) == 2 else 1.12)
                    u_fan = v_norm((-pk.normal[1], pk.normal[0], 0.0)) if math.hypot(pk.normal[0], pk.normal[1]) > 1e-4 else (1.0, 0.0, 0.0)
                    _register_bouquet_petal_ports(c0, p_end, pk.normal, pr, edges_by_id, seam_ports, vertex_pos, u_hint=u_fan)
                    wedge_ports[tuple(sorted(eid for eid, _ in c0))] = (p_end, pk.normal, pr, u_fan)
                    meshes.append(_build_homotopy_cobordism_mesh(
                        cf.cell_id, pk.center, 1, pk.radius, p_end, len(c0), pr,
                        u_hint=u_fan, role=role_f, tags=tags_f, label_latex=cf.label_latex,
                        container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                    ))
                    placed_conns.add(cf.cell_id)
                    progress = True

    # Build attached Caps (Domes, FlatDisks, Cones, WedgeCaps) on hub/homotopy cuffs
    for f in cx.faces:
        if f.tile_kind == "wedge_cap":
            wk = tuple(sorted(eid for eid, _ in f.boundaries[0]))
            if wk in wedge_ports:
                w_ctr, w_nrm, w_pr, w_u = wedge_ports[wk]
                role_f, tags_f, two_s, trans = face_style_fn(f, is_open)
                meshes.append(_build_wedge_cap_mesh(
                    f.cell_id, w_ctr, w_nrm, len(f.boundaries[0]), w_pr,
                    u_hint=w_u, role=role_f, tags=tags_f, label_latex=f.label_latex,
                    container_id=cx.id, two_sided=two_s, transparent_shell=trans,
                ))
            continue
        if f.tile_kind not in {"dome", "flat_disk", "cone"}:
            continue
        eid = f.boundaries[0][0][0]
        if eid not in seam_ports:
            continue
        sp = seam_ports[eid]
        role_f, tags_f, two_s, trans = face_style_fn(f, is_open)
        rim = _circle_points(sp.center, sp.normal, sp.radius, n=56)
        if f.is_interior:
            meshes.append(_build_planar_tile_mesh(
                f.cell_id, rim, outward_hint=sp.normal,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, is_interior=True,
            ))
        elif f.tile_kind == "dome":
            meshes.append(_build_dome_mesh(
                f.cell_id, rim, sp.normal, dome_height=sp.radius * 1.15,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        elif f.tile_kind == "flat_disk":
            meshes.append(_build_planar_tile_mesh(
                f.cell_id, rim, outward_hint=sp.normal,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))
        elif f.tile_kind == "cone" and f.apex is not None:
            ap = v_add(sp.center, v_scale(sp.normal, sp.radius * 2.1))
            vertex_pos[f.apex] = ap
            meshes.append(_build_cone_mesh(
                f.cell_id, ap, rim,
                role=role_f, tags=tags_f, label_latex=f.label_latex,
                container_id=cx.id, two_sided=two_s, transparent_shell=trans,
            ))


# ============================================================================
# Regime 2: Fundamental-Polygon Self-Glued Orientable Surface Complex
# ============================================================================


def _solve_self_glued_surface_complex(
    cx: IRCellComplex,
    *,
    max_dim: int,
    outer_role: str,
    outer_tags: List[str],
    outer_label: Optional[str],
) -> Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D]]:
    """Realize an orientable self-glued CW surface (e.g. 1-quad Torus or 4g-gon Sigma_g) in R^3."""
    inv = cx.invariants
    chi = inv.euler_char if inv else 0
    has_solids = bool(cx.solids) and (max_dim >= 3)
    # Surface chi = 2 - 2g (excluding solid interior)
    surf_chi = chi + sum(1 - s.boundary_genus for s in cx.solids)
    genus = max(0, (2 - surf_chi) // 2)

    meshes: List[SurfaceMesh] = []
    curves: List[Curve3D] = []
    points: List[Point3D] = []

    f0 = cx.faces[0]
    role_f = f0.role or ("shell" if has_solids else outer_role)
    tags_f = list(outer_tags) + list(f0.tags) + (["solid_shell"] if has_solids else [])

    if genus == 1:
        R_t, r_t = 1.48, 0.60
        if max_dim >= 2:
            m = build_oriented_torus_mesh(
                f0.cell_id, (0.0, 0.0, 0.0), R_t, r_t,
                role=role_f, tags=tags_f, container_id=cx.id,
            )
            m.label_latex = f0.label_latex or outer_label
            meshes.append(m)
        # Basepoint at outer equator (R_t + r_t, 0, 0)
        base_pt = (R_t + r_t, 0.0, 0.0)
        if max_dim >= 1:
            for idx_e, e in enumerate(cx.edges):
                if idx_e % 2 == 0:
                    # Outer longitude passing through base_pt
                    pts = [((R_t + r_t * 1.005) * math.cos(2.0 * math.pi * k / 120), (R_t + r_t * 1.005) * math.sin(2.0 * math.pi * k / 120), 0.0) for k in range(120)]
                    nrms = [(math.cos(2.0 * math.pi * k / 120), math.sin(2.0 * math.pi * k / 120), 0.0) for k in range(120)]
                else:
                    # Meridian loop passing through base_pt at phi=0
                    pts = [(R_t + r_t * 1.005 * math.cos(2.0 * math.pi * k / 96), 0.0, r_t * 1.005 * math.sin(2.0 * math.pi * k / 96)) for k in range(96)]
                    nrms = [(math.cos(2.0 * math.pi * k / 96), 0.0, math.sin(2.0 * math.pi * k / 96)) for k in range(96)]
                curves.append(
                    Curve3D(
                        entity_id=e.cell_id,
                        points=pts,
                        closed=True,
                        selector_path=("Submanifold", "Curve") if max_dim >= 2 else ("SpatialGraph", "Edge"),
                        role=e.role or "emphasis",
                        tags=list(e.tags) + ["cell_edge"],
                        label_latex=e.label_latex,
                        host_surface_id=f0.cell_id if max_dim >= 2 else None,
                        surface_normals=nrms if max_dim >= 2 else None,
                    )
                )
        for v in cx.vertices:
            points.append(
                Point3D(
                    entity_id=v.cell_id,
                    pos=base_pt,
                    selector_path=("Submanifold", "Vertex"),
                    role=v.role or "primary",
                    tags=list(v.tags) + ["cell_vertex"],
                    label_latex=v.label_latex,
                    host_surface_id=f0.cell_id if max_dim >= 2 else None,
                    surface_normal=(1.0, 0.0, 0.0),
                )
            )
    elif genus == 0:
        R_s = 1.18
        if max_dim >= 2:
            m = build_sphere_mesh_at(f0.cell_id, (0.0, 0.0, 0.0), R_s, role=role_f, tags=tags_f, container_id=cx.id)
            m.label_latex = f0.label_latex or outer_label
            meshes.append(m)
        base_pt = (R_s, 0.0, 0.0)
        if max_dim >= 1:
            for idx_e, e in enumerate(cx.edges):
                ang = math.pi * idx_e / max(1, len(cx.edges))
                ca, sa = math.cos(ang), math.sin(ang)
                pts = [(R_s * math.cos(2.0 * math.pi * k / 96), R_s * math.sin(2.0 * math.pi * k / 96) * ca, R_s * math.sin(2.0 * math.pi * k / 96) * sa) for k in range(96)]
                nrms = [v_norm(p) for p in pts]
                curves.append(Curve3D(entity_id=e.cell_id, points=pts, closed=True, selector_path=("Submanifold", "Curve") if max_dim >= 2 else ("SpatialGraph", "Edge"), role=e.role or "emphasis", tags=list(e.tags) + ["cell_edge"], label_latex=e.label_latex, host_surface_id=f0.cell_id if max_dim >= 2 else None, surface_normals=nrms if max_dim >= 2 else None))
        for v in cx.vertices:
            points.append(Point3D(entity_id=v.cell_id, pos=base_pt, selector_path=("Submanifold", "Vertex"), role=v.role or "primary", tags=list(v.tags) + ["cell_vertex"], label_latex=v.label_latex))
    else:
        # Higher genus g >= 2: reuse GenusSurfaceField via lazy import (no cycle)
        from .geometry import GenusSurfaceField, build_genus_surface_mesh

        fld = GenusSurfaceField(genus, 0)
        if max_dim >= 2:
            m, _ = build_genus_surface_mesh(f0.cell_id, fld, role=role_f, tags=tags_f)
            m.container_id = cx.id
            m.label_latex = f0.label_latex or outer_label
            meshes.append(m)
        base_pt = (fld.centers_2d[0][0] - fld.R - fld.r, fld.centers_2d[0][1], 0.0)
        for v in cx.vertices:
            points.append(Point3D(entity_id=v.cell_id, pos=base_pt, selector_path=("Submanifold", "Vertex"), role=v.role or "primary", tags=list(v.tags) + ["cell_vertex"], label_latex=v.label_latex))

    return meshes, curves, points


# ============================================================================
# Regime 3: Parallel-Arc Globe / Digon Sphere / Lune Sphere Engine
# ============================================================================


def _is_two_vertex_globe(cx: IRCellComplex) -> bool:
    if len(cx.vertices) != 2 or len(cx.edges) < 2:
        return False
    return all(e.edge_kind in {"edge", "arc"} for e in cx.edges)


def _solve_two_vertex_globe(
    cx: IRCellComplex,
    *,
    max_dim: int,
    outer_role: str,
    outer_tags: List[str],
    outer_label: Optional[str],
) -> Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D]]:
    """Realize 2-vertex multi-arc spheres: 2-arc equator + 2 domes (+ optional disk), or k-lune beach-ball spheres!"""
    v0, v1 = cx.vertices[0], cx.vertices[1]
    R = 1.20
    has_solids = bool(cx.solids) and (max_dim >= 3)
    solid_face_set = {fid for s in cx.solids for fid in s.boundary_faces} if has_solids else set()
    is_open = (cx.invariants is not None and not cx.invariants.closed)

    has_domes = any(f.tile_kind in {"dome", "flat_disk"} for f in cx.faces) and len(cx.edges) == 2
    meshes: List[SurfaceMesh] = []
    curves: List[Curve3D] = []
    points: List[Point3D] = []

    edge_polylines: Dict[str, List[Vec3]] = {}
    if has_domes:
        # 2 vertices on equator (-R,0,0) and (+R,0,0); 2 arcs form upper & lower semicircles of xy-equator!
        vpos = {v0.cell_id: (-R, 0.0, 0.0), v1.cell_id: (R, 0.0, 0.0)}
        for idx_e, e in enumerate(cx.edges):
            sgn = 1.0 if idx_e == 0 else -1.0
            n_s = 36
            pts: List[Vec3] = []
            for k in range(n_s + 1):
                th = math.pi * (1.0 - k / n_s) if e.src == v0.cell_id else math.pi * (k / n_s)
                pts.append((R * math.cos(th), sgn * R * math.sin(th), 0.0))
            edge_polylines[e.cell_id] = pts

        rim_eq = _circle_points((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), R, n=72)
        used_z: List[float] = []
        for f in cx.faces:
            tags_f = list(outer_tags) + list(f.tags)
            if f.is_interior:
                if max_dim >= 2:
                    meshes.append(_build_planar_tile_mesh(
                        f.cell_id, rim_eq, outward_hint=(0.0, 0.0, 1.0),
                        role=f.role or "auxiliary", tags=tags_f + ["cell_interior"],
                        label_latex=f.label_latex, container_id=cx.id, is_interior=True,
                    ))
                continue
            trans = has_solids and (f.cell_id in solid_face_set)
            role_f = f.role or ("shell" if trans else outer_role)
            if trans:
                tags_f.append("solid_shell")
            # Determine bulge sign (+z or -z)
            dir_z = 1.0 if not used_z else -used_z[-1]
            used_z.append(dir_z)
            if max_dim >= 2:
                if f.tile_kind == "dome":
                    meshes.append(_build_dome_mesh(
                        f.cell_id, rim_eq, (0.0, 0.0, dir_z), dome_height=R,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=is_open, transparent_shell=trans,
                    ))
                else:
                    meshes.append(_build_planar_tile_mesh(
                        f.cell_id, rim_eq, outward_hint=(0.0, 0.0, dir_z),
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=is_open, transparent_shell=trans,
                    ))
    else:
        # k meridian arcs between North Pole (0,0,+R) and South Pole (0,0,-R) -> spherical lunes!
        vpos = {v0.cell_id: (0.0, 0.0, R), v1.cell_id: (0.0, 0.0, -R)}
        k_e = len(cx.edges)
        edge_phi: Dict[str, float] = {}
        for idx_e, e in enumerate(cx.edges):
            phi = 2.0 * math.pi * idx_e / k_e
            edge_phi[e.cell_id] = phi
            n_s = 32
            pts = []
            for k in range(n_s + 1):
                t = k / n_s
                lat = 0.5 * math.pi * (1.0 - 2.0 * t) if e.src == v0.cell_id else 0.5 * math.pi * (-1.0 + 2.0 * t)
                pts.append((R * math.cos(lat) * math.cos(phi), R * math.cos(lat) * math.sin(phi), R * math.sin(lat)))
            edge_polylines[e.cell_id] = pts

        if max_dim >= 2:
            for f in cx.faces:
                cyc = f.boundaries[0]
                if len(cyc) != 2:
                    continue
                e_a, e_b = cyc[0][0], cyc[1][0]
                phi_a, phi_b = edge_phi[e_a], edge_phi[e_b]
                dphi = (phi_b - phi_a) % (2.0 * math.pi)
                if dphi > math.pi:
                    phi_a, phi_b = phi_b, phi_a
                    dphi = (phi_b - phi_a) % (2.0 * math.pi)
                # Build exact spherical lune patch between phi_a and phi_a + dphi!
                nu_l, nv_l = 16, 28
                l_verts: List[Vec3] = []
                l_nrms: List[Vec3] = []
                l_ao: List[float] = []
                for iv in range(nv_l + 1):
                    lat = -0.5 * math.pi + math.pi * (iv / nv_l)
                    cl, sl = math.cos(lat), math.sin(lat)
                    for iu in range(nu_l + 1):
                        ph = phi_a + dphi * (iu / nu_l)
                        nrm = (cl * math.cos(ph), cl * math.sin(ph), sl)
                        l_verts.append((R * nrm[0], R * nrm[1], R * nrm[2]))
                        l_nrms.append(nrm)
                        l_ao.append(0.05)
                l_tris: List[Tuple[int, int, int]] = []
                st = nu_l + 1
                for iv in range(nv_l):
                    for iu in range(nu_l):
                        a = iv * st + iu
                        b = a + 1
                        c = a + st + 1
                        d = a + st
                        if iv > 0:
                            l_tris.append((a, b, c))
                        if iv < nv_l - 1:
                            l_tris.append((a, c, d))
                l_tris = _ensure_outward_winding(l_verts, l_nrms, l_tris)
                trans = has_solids and (f.cell_id in solid_face_set)
                tags_f = list(outer_tags) + list(f.tags) + (["solid_shell"] if trans else [])
                meshes.append(
                    SurfaceMesh(
                        entity_id=f.cell_id,
                        verts=l_verts,
                        normals=l_nrms,
                        tris=l_tris,
                        ao=l_ao,
                        role=f.role or ("shell" if trans else outer_role),
                        tags=tags_f,
                        label_latex=f.label_latex,
                        two_sided=is_open,
                        skip_silhouette=False,
                        container_id=cx.id,
                        transparent_shell=(trans or f.role == "shell"),
                    )
                )

    if max_dim >= 1:
        for e in cx.edges:
            pts = edge_polylines[e.cell_id]
            nrms = [v_norm(p) for p in pts] if max_dim >= 2 and cx.faces else None
            curves.append(
                Curve3D(
                    entity_id=e.cell_id,
                    points=[v_scale(p, 1.004) for p in pts] if max_dim >= 2 and cx.faces else pts,
                    closed=False,
                    selector_path=("Submanifold", "Curve") if (max_dim >= 2 and cx.faces) else ("SpatialGraph", "Edge"),
                    role=e.role or "primary",
                    tags=list(e.tags) + ["cell_edge"],
                    label_latex=e.label_latex,
                    surface_normals=nrms,
                )
            )
    for v in cx.vertices:
        points.append(
            Point3D(
                entity_id=v.cell_id,
                pos=vpos[v.cell_id],
                selector_path=("Submanifold", "Vertex"),
                role=v.role or "primary",
                tags=list(v.tags) + ["cell_vertex"],
                label_latex=v.label_latex,
            )
        )
    return meshes, curves, points


# ============================================================================
# Regime 4: General 0-1-2-3 Polyhedral & Mixed Planar/Curved Complex Solver
# ============================================================================


def _face_vertex_ring(face: IRCellFace, edges_by_id: Dict[str, IRCellEdge], cyc_idx: int = 0) -> List[str]:
    ring: List[str] = []
    for eid, sgn in face.boundaries[cyc_idx]:
        ed = edges_by_id[eid]
        u = ed.src if sgn >= 0 else ed.dst
        if u is not None:
            ring.append(u)
    return ring


def _try_structured_polyhedral_layout(
    cx: IRCellComplex,
    edges_by_id: Dict[str, IRCellEdge],
) -> Optional[Dict[str, Vec3]]:
    """Detect clean structural 3D layouts purely from combinatorial topology (zero case names!):
      - Single k-gon face (flat polygon or alternating hyperbolic saddle / monkey saddle)
      - Pyramid / Cone over a k-cycle (including tetrahedron, square pyramid, cone over polygon)
      - Bipyramid / Octahedron / Two Glued Tetrahedra (2 apices over shared equatorial k-cycle)
      - Stacked Prism / Tower / Box-with-Roof (L >= 2 aligned k-cycles + optional roof/base apices)
      - Open k-page book sharing one spine edge (3 or 4 faces hinged on one edge)
    """
    v_ids = [v.cell_id for v in cx.vertices]
    nv = len(v_ids)
    if nv == 0:
        return {}

    # Build simple 1-skeleton adjacency
    adj: Dict[str, Set[str]] = {vid: set() for vid in v_ids}
    for e in cx.edges:
        if e.src and e.dst and e.src != e.dst:
            adj[e.src].add(e.dst)
            adj[e.dst].add(e.src)

    # 1. Single 2-cell (single polygon, flat disk, dome, or saddle over k vertices)
    if len(cx.faces) == 1 and cx.faces[0].topology == "disk":
        f0 = cx.faces[0]
        ring = _face_vertex_ring(f0, edges_by_id, 0)
        if len(ring) == nv and nv >= 3:
            R = 1.35
            pos: Dict[str, Vec3] = {}
            is_saddle = (f0.tile_kind == "saddle")
            for idx, vid in enumerate(ring):
                ang = 2.0 * math.pi * idx / nv + (math.pi / 4.0 if nv == 4 else 0.0)
                if is_saddle:
                    z = (0.58 if idx % 2 == 0 else -0.58) if (nv % 2 == 0) else 0.50 * math.cos(2.0 * ang)
                else:
                    z = 0.0
                pos[vid] = (R * math.cos(ang), R * math.sin(ang), z)
            return pos

    # 2. Single-Cone or Double-Cone / Pyramid / Bipyramid / Octahedron / Two Glued Tetrahedra!
    # Check if removing 1 or 2 vertices leaves a single simple k-cycle (k >= 3) where every removed vertex
    # connects to ALL k vertices of the cycle (either via triangle edges OR via a \Cone(apex, rim))!
    cone_apices: Dict[str, Set[str]] = {}
    for f in cx.faces:
        if f.tile_kind == "cone" and f.apex is not None:
            cone_apices.setdefault(f.apex, set()).update(_face_vertex_ring(f, edges_by_id, 0))

    def _effective_nbrs(vid: str) -> Set[str]:
        return adj[vid] | cone_apices.get(vid, set())

    # Try 2 apices first (Bipyramid / Octahedron / 2 Glued Tetrahedra / Double Cone)
    if nv >= 5:
        for i in range(nv):
            a1 = v_ids[i]
            for j in range(i + 1, nv):
                a2 = v_ids[j]
                if a2 in adj[a1]:
                    continue  # Opposite poles are not directly joined
                rem = [v for v in v_ids if v not in (a1, a2)]
                k_r = len(rem)
                if k_r < 3:
                    continue
                rem_set = set(rem)
                if not (_effective_nbrs(a1) >= rem_set and _effective_nbrs(a2) >= rem_set):
                    continue
                # Verify rem induces a single k-cycle in 1-skeleton!
                if all(len(adj[u] & rem_set) == 2 for u in rem):
                    order = _walk_simple_cycle(rem, adj, rem_set)
                    if order is not None:
                        R = 1.32
                        h = 1.38 if k_r <= 4 else 1.28
                        pos = {a1: (0.0, 0.0, h), a2: (0.0, 0.0, -h)}
                        for idx, vid in enumerate(order):
                            ang = 2.0 * math.pi * idx / k_r + math.pi / k_r
                            pos[vid] = (R * math.cos(ang), R * math.sin(ang), 0.0)
                        return pos

    # Try 1 apex (Tetrahedron, Square Pyramid, Pentagonal Pyramid, Cone over k-gon)
    if nv >= 4:
        for a1 in v_ids:
            rem = [v for v in v_ids if v != a1]
            k_r = len(rem)
            rem_set = set(rem)
            if not (_effective_nbrs(a1) >= rem_set):
                continue
            if all(len(adj[u] & rem_set) == 2 for u in rem):
                order = _walk_simple_cycle(rem, adj, rem_set)
                if order is not None:
                    R = 1.32
                    # Regular tetrahedron height: base circumradius R -> side sqrt(3)*R -> height sqrt(2)*R
                    h = R * math.sqrt(2.0) if k_r == 3 else R * 1.35
                    z_base = -0.35 * h
                    pos = {a1: (0.0, 0.0, z_base + h)}
                    for idx, vid in enumerate(order):
                        ang = 2.0 * math.pi * idx / k_r + (math.pi / 4.0 if k_r == 4 else 0.0)
                        pos[vid] = (R * math.cos(ang), R * math.sin(ang), z_base)
                    return pos

    # 3. Stacked Prism / Cube / Two Glued Cubes / Curved-Strip Cylinder / Cube + Pyramid Roof!
    # Look for a base k-cycle (from any face of length k >= 3 or 4-sided rings) that lifts cleanly into L >= 2 parallel layers!
    candidate_cycles: List[List[str]] = []
    seen_csets: Set[frozenset[str]] = set()
    for f in cx.faces:
        if f.topology == "disk":
            ring = _face_vertex_ring(f, edges_by_id, 0)
            if len(ring) >= 3 and len(set(ring)) == len(ring):
                fs = frozenset(ring)
                if fs not in seen_csets:
                    seen_csets.add(fs)
                    candidate_cycles.append(ring)
    # Also find pure 1-skeleton chordless cycles if open cylinder (no top/bottom caps!)
    if len(candidate_cycles) == 0 or all(len(c) == 4 for c in candidate_cycles):
        for start_v in v_ids:
            # Find cycles of length >= 3 perpendicular to quads
            pass
    # Sort candidate cycles: prefer non-4-gons first (e.g., triangular/pentagonal prism base), then boundary-connected 4-gons
    candidate_cycles.sort(key=lambda c: (0 if len(c) != 4 else 1, -len(c)))

    for base_ring in candidate_cycles:
        k = len(base_ring)
        layers = _extract_stacked_prism_layers(base_ring, adj, v_ids, cone_apices)
        if layers is not None:
            layer_rings, top_apex, bot_apex = layers
            n_L = len(layer_rings)
            R = 1.18 if k <= 4 else (1.05 / max(0.35, math.sin(math.pi / k)))
            side_len = 2.0 * R * math.sin(math.pi / k)
            h_step = side_len if k <= 4 else side_len * 1.15
            z_mid = 0.5 * (n_L - 1) * h_step
            pos = {}
            phase = math.pi / 4.0 if k == 4 else (math.pi / 6.0 if k == 3 else 0.0)
            for l_idx, ring in enumerate(layer_rings):
                z_l = l_idx * h_step - z_mid
                for idx, vid in enumerate(ring):
                    ang = 2.0 * math.pi * idx / k + phase
                    pos[vid] = (R * math.cos(ang), R * math.sin(ang), z_l)
            if top_apex is not None:
                pos[top_apex] = (0.0, 0.0, (n_L - 1) * h_step - z_mid + 0.95 * side_len)
            if bot_apex is not None:
                pos[bot_apex] = (0.0, 0.0, -z_mid - 0.95 * side_len)
            return pos

    # 3b. Open Cylindrical Strip Ring (e.g. k >= 3 Quads/Strips forming an open barrel with NO top/bottom caps)
    if cx.faces and all(f.tile_kind in {"quad", "strip"} for f in cx.faces) and nv == 2 * len(cx.faces) and len(cx.faces) >= 3:
        k = len(cx.faces)
        # Try bipartitioning into top/bottom rings along the k shared vertical rung edges
        e_deg: Dict[str, int] = {e.cell_id: 0 for e in cx.edges}
        for f in cx.faces:
            for eid, _ in f.boundaries[0]:
                e_deg[eid] = e_deg.get(eid, 0) + 1
        rungs = [edges_by_id[eid] for eid, d in e_deg.items() if d == 2]
        if len(rungs) == k:
            # Order rungs around the cyclic faces
            f_adj_r: Dict[str, List[Tuple[str, IRCellEdge]]] = {f.cell_id: [] for f in cx.faces}
            rung_faces: Dict[str, List[str]] = {}
            for f in cx.faces:
                for eid, _ in f.boundaries[0]:
                    if e_deg[eid] == 2:
                        rung_faces.setdefault(eid, []).append(f.cell_id)
            for eid, flist in rung_faces.items():
                if len(flist) == 2:
                    f_adj_r[flist[0]].append((flist[1], edges_by_id[eid]))
                    f_adj_r[flist[1]].append((flist[0], edges_by_id[eid]))
            # Walk cycle of faces
            f_order = [cx.faces[0].cell_id]
            r_order: List[IRCellEdge] = []
            seen_fo = {f_order[0]}
            while len(f_order) < k:
                moved = False
                for nf, re_ed in f_adj_r[f_order[-1]]:
                    if nf not in seen_fo:
                        seen_fo.add(nf)
                        f_order.append(nf)
                        r_order.append(re_ed)
                        moved = True
                        break
                if not moved:
                    break
            # Closing rung between last and first face
            for nf, re_ed in f_adj_r[f_order[-1]]:
                if nf == f_order[0] and re_ed not in r_order:
                    r_order.append(re_ed)
                    break
            if len(r_order) == k:
                # Consistently orient rungs bottom -> top via connecting boundary edges
                bot_v: List[str] = [r_order[0].src or ""]
                top_v: List[str] = [r_order[0].dst or ""]
                ok_rings = True
                for idx_r in range(1, k):
                    u, w = r_order[idx_r].src, r_order[idx_r].dst
                    if u is None or w is None:
                        ok_rings = False
                        break
                    if u in adj[bot_v[-1]] and w in adj[top_v[-1]]:
                        bot_v.append(u)
                        top_v.append(w)
                    elif w in adj[bot_v[-1]] and u in adj[top_v[-1]]:
                        bot_v.append(w)
                        top_v.append(u)
                    else:
                        ok_rings = False
                        break
                if ok_rings and len(set(bot_v) | set(top_v)) == nv:
                    R = 1.25
                    h_half = 0.85
                    pos = {}
                    for idx in range(k):
                        ang = 2.0 * math.pi * idx / k
                        pos[bot_v[idx]] = (R * math.cos(ang), R * math.sin(ang), -h_half)
                        pos[top_v[idx]] = (R * math.cos(ang), R * math.sin(ang), h_half)
                    return pos

    # 4. Open Book of m >= 2 Quads/Strips/Tris sharing ONE central spine edge!
    if 2 <= len(cx.faces) <= 4 and not cx.solids:
        e_inc_f: Dict[str, List[IRCellFace]] = {}
        for f in cx.faces:
            for eid, _ in f.boundaries[0]:
                e_inc_f.setdefault(eid, []).append(f)
        spine_eids = [eid for eid, flist in e_inc_f.items() if len(flist) == len(cx.faces)]
        if len(spine_eids) == 1 and all(len(flist) == 1 for eid, flist in e_inc_f.items() if eid != spine_eids[0]):
            sp_e = edges_by_id[spine_eids[0]]
            if sp_e.src and sp_e.dst:
                m_p = len(cx.faces)
                pos = {sp_e.src: (0.0, 0.0, -0.95), sp_e.dst: (0.0, 0.0, 0.95)}
                for idx_f, f in enumerate(cx.faces):
                    ang = (2.0 * math.pi * idx_f / m_p) if m_p >= 3 else (math.radians(-50.0) if idx_f == 0 else math.radians(50.0))
                    ring = _face_vertex_ring(f, edges_by_id, 0)
                    others = [v for v in ring if v not in (sp_e.src, sp_e.dst)]
                    if len(others) == 1:
                        pos[others[0]] = (1.55 * math.cos(ang), 1.55 * math.sin(ang), 0.0)
                    elif len(others) == 2:
                        # Match which outer vertex connects to src (-z) vs dst (+z)
                        o0, o1 = others[0], others[1]
                        if o0 in adj[sp_e.src]:
                            pos[o0] = (1.45 * math.cos(ang), 1.45 * math.sin(ang), -0.95)
                            pos[o1] = (1.45 * math.cos(ang), 1.45 * math.sin(ang), 0.95)
                        else:
                            pos[o1] = (1.45 * math.cos(ang), 1.45 * math.sin(ang), -0.95)
                            pos[o0] = (1.45 * math.cos(ang), 1.45 * math.sin(ang), 0.95)
                if len(pos) == nv:
                    return pos

    # 4b. Coaxial Polygon-to-Polygon Tube / Annulus (two disjoint k-cycles linked only by a \Tube, \Arch, or \Annulus)
    ann_faces = [f for f in cx.faces if f.topology == "annulus"]
    if ann_faces and len(ann_faces) == 1:
        af = ann_faces[0]
        r0 = _face_vertex_ring(af, edges_by_id, 0)
        r1 = _face_vertex_ring(af, edges_by_id, 1)
        if r0 and r1 and set(r0).isdisjoint(set(r1)) and len(set(r0) | set(r1)) == nv:
            pos = {}
            if af.tile_kind == "annulus":
                # Concentric flat rings in z = 0
                R_out, R_in = 1.48, 0.72
                for idx, vid in enumerate(r0):
                    ang = 2.0 * math.pi * idx / len(r0) + math.pi / 4.0
                    pos[vid] = (R_out * math.cos(ang), R_out * math.sin(ang), 0.0)
                for idx, vid in enumerate(r1):
                    ang = 2.0 * math.pi * idx / len(r1) + math.pi / 4.0
                    pos[vid] = (R_in * math.cos(ang), R_in * math.sin(ang), 0.0)
            else:
                # Coaxial stacked rims along z-axis
                R_a, R_b = 1.15, 1.15
                for idx, vid in enumerate(r0):
                    ang = 2.0 * math.pi * idx / len(r0) + math.pi / 4.0
                    pos[vid] = (R_a * math.cos(ang), R_a * math.sin(ang), -0.82)
                for idx, vid in enumerate(r1):
                    ang = 2.0 * math.pi * idx / len(r1) + math.pi / 4.0
                    pos[vid] = (R_b * math.cos(ang), R_b * math.sin(ang), 0.82)
            return pos

    return None


def _walk_simple_cycle(nodes: Sequence[str], adj: Dict[str, Set[str]], allowed: Set[str]) -> Optional[List[str]]:
    order = [nodes[0]]
    seen = {nodes[0]}
    while len(order) < len(nodes):
        nxts = [w for w in adj[order[-1]] if w in allowed and w not in seen]
        if not nxts:
            return None
        order.append(nxts[0])
        seen.add(nxts[0])
    if order[0] not in adj[order[-1]]:
        return None
    return order


def _extract_stacked_prism_layers(
    base_ring: List[str],
    adj: Dict[str, Set[str]],
    all_vids: Sequence[str],
    cone_apices: Dict[str, Set[str]],
) -> Optional[Tuple[List[List[str]], Optional[str], Optional[str]]]:
    """Check if vertices decompose cleanly into L >= 2 parallel k-cycles (+ optional top/bottom apices)."""
    k = len(base_ring)
    all_set = set(all_vids)
    used: Set[str] = set(base_ring)
    layers: List[List[str]] = [list(base_ring)]

    def step_layer(cur_ring: List[str], used_set: Set[str]) -> Optional[List[str]]:
        nxt_ring: List[str] = []
        nxt_set: Set[str] = set()
        for u in cur_ring:
            cands = [w for w in adj[u] if w not in used_set]
            # Filter out potential roof apex that connects to ALL of cur_ring
            non_apex = [w for w in cands if not (adj[w] >= set(cur_ring))]
            if len(non_apex) != 1:
                return None
            w = non_apex[0]
            if w in nxt_set:
                return None
            nxt_ring.append(w)
            nxt_set.add(w)
        # Verify nxt_ring is itself a k-cycle aligned with cur_ring
        for i in range(k):
            if nxt_ring[(i + 1) % k] not in adj[nxt_ring[i]]:
                return None
        return nxt_ring

    # Grow forward from base_ring
    while True:
        nxt = step_layer(layers[-1], used)
        if nxt is None:
            break
        layers.append(nxt)
        used.update(nxt)

    # Also grow backward from base_ring (in case base_ring was the middle shared floor of 2 glued cubes!)
    while True:
        prv = step_layer(layers[0], used)
        if prv is None:
            break
        layers.insert(0, prv)
        used.update(prv)

    if len(layers) < 2:
        return None

    leftover = [v for v in all_vids if v not in used]
    if len(leftover) > 2:
        return None

    top_apex: Optional[str] = None
    bot_apex: Optional[str] = None
    top_set = set(layers[-1])
    bot_set = set(layers[0])
    for v in leftover:
        vnbrs = adj[v] | cone_apices.get(v, set())
        if vnbrs >= top_set and top_apex is None:
            top_apex = v
        elif vnbrs >= bot_set and bot_apex is None:
            bot_apex = v
        else:
            return None

    return layers, top_apex, bot_apex


def _layout_general_complex_3d(
    cx: IRCellComplex,
    edges_by_id: Dict[str, IRCellEdge],
) -> Dict[str, Vec3]:
    """General Kamada-Kawai 3D stress + face-regularity + planarity + volume-inflation vertex solver."""
    v_ids = [v.cell_id for v in cx.vertices]
    nv = len(v_ids)
    if nv == 0:
        return {}
    if nv == 1:
        return {v_ids[0]: (0.0, 0.0, 0.0)}
    if nv == 2:
        return {v_ids[0]: (-1.0, 0.0, 0.0), v_ids[1]: (1.0, 0.0, 0.0)}

    v_to_idx = {vid: i for i, vid in enumerate(v_ids)}
    adj: List[List[int]] = [[] for _ in range(nv)]
    for e in cx.edges:
        if e.src and e.dst and e.src != e.dst:
            iu, iv = v_to_idx[e.src], v_to_idx[e.dst]
            if iv not in adj[iu]:
                adj[iu].append(iv)
                adj[iv].append(iu)

    # All-pairs shortest-path graph distance
    dist = [[nv] * nv for _ in range(nv)]
    for s in range(nv):
        dist[s][s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = dist[s][u] + 1
            for w in adj[u]:
                if dist[s][w] > du:
                    dist[s][w] = du
                    q.append(w)

    # Extract face vertex rings for diagonal regularity & planarity forces
    face_rings: List[Tuple[List[int], str]] = []
    for f in cx.faces:
        if f.topology == "disk":
            ring_ids = _face_vertex_ring(f, edges_by_id, 0)
            r_idx = [v_to_idx[r] for r in ring_ids if r in v_to_idx]
            if len(r_idx) >= 3:
                face_rings.append((r_idx, f.tile_kind))

    # Determine whether this complex wants a true 3D embedding or clean 2D planar sheet
    has_3d = bool(cx.solids) or (cx.invariants is not None and cx.invariants.closed and len(cx.faces) >= 4)
    if not has_3d:
        max_deg = max((len(a) for a in adj), default=0)
        e_simple = sum(len(a) for a in adj) // 2
        has_3d = (max_deg >= 3 and e_simple >= nv + 1 and len(cx.faces) >= 3) or any(f.tile_kind in {"saddle", "dome", "cone"} for f in cx.faces)

    L0 = 1.45
    golden = math.pi * (3.0 - math.sqrt(5.0))
    pts: List[List[float]] = []
    for i in range(nv):
        if has_3d:
            y = 1.0 - (2.0 * i + 1.0) / nv
            r_xy = math.sqrt(max(0.0, 1.0 - y * y))
            th = golden * i
            rad = L0 * 0.95
            pts.append([rad * r_xy * math.cos(th), rad * r_xy * math.sin(th), rad * y])
        else:
            ang = 2.0 * math.pi * i / nv
            rad = L0 * 0.85 / max(0.35, math.sin(math.pi / nv))
            pts.append([rad * math.cos(ang), rad * math.sin(ang), 0.0])

    # Precompute target face-diagonal distances (keeps quads square & hexagons regular!)
    diag_springs: List[Tuple[int, int, float]] = []
    for r_idx, tkind in face_rings:
        k = len(r_idx)
        if k >= 4:
            for a in range(k):
                for b in range(a + 2, k):
                    if a == 0 and b == k - 1:
                        continue
                    step_d = min(b - a, k - (b - a))
                    target_d = L0 * math.sin(math.pi * step_d / k) / math.sin(math.pi / k)
                    diag_springs.append((r_idx[a], r_idx[b], target_d))

    vel = [[0.0, 0.0, 0.0] for _ in range(nv)]
    n_iter = 320
    for it in range(n_iter):
        lr = 0.045 * (1.0 - 0.65 * (it / n_iter))
        forces = [[0.0, 0.0, 0.0] for _ in range(nv)]

        # 1. Kamada-Kawai pairwise graph-distance stress
        for i in range(nv):
            xi, yi, zi = pts[i]
            for j in range(i + 1, nv):
                dij = dist[i][j]
                if dij >= nv:
                    # Disconnected component mild repulsion
                    dx, dy, dz = pts[j][0] - xi, pts[j][1] - yi, pts[j][2] - zi
                    d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-4
                    if d < 2.2 * L0:
                        f = -1.5 * (2.2 * L0 - d) / d
                        forces[i][0] += f * dx
                        forces[i][1] += f * dy
                        forces[i][2] += f * dz
                        forces[j][0] -= f * dx
                        forces[j][1] -= f * dy
                        forces[j][2] -= f * dz
                    continue
                target = L0 * (dij ** 0.88)
                w = 2.4 if dij == 1 else (0.95 / (dij * dij))
                dx, dy, dz = pts[j][0] - xi, pts[j][1] - yi, pts[j][2] - zi
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d < 1e-6:
                    dx, dy, dz, d = 1e-3, 1e-4 * (i + 1), 1e-4 * (j + 1), 1e-3
                f = w * (d - target) / d
                forces[i][0] += f * dx
                forces[i][1] += f * dy
                forces[i][2] += f * dz
                forces[j][0] -= f * dx
                forces[j][1] -= f * dy
                forces[j][2] -= f * dz

        # 2. Face-diagonal regularity springs
        for ia, ib, td in diag_springs:
            dx = pts[ib][0] - pts[ia][0]
            dy = pts[ib][1] - pts[ia][1]
            dz = pts[ib][2] - pts[ia][2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
            f = 1.6 * (d - td) / d
            forces[ia][0] += f * dx
            forces[ia][1] += f * dy
            forces[ia][2] += f * dz
            forces[ib][0] -= f * dx
            forces[ib][1] -= f * dy
            forces[ib][2] -= f * dz

        # 3. Gentle planarity restoration for planar k-gons (k >= 4)
        for r_idx, tkind in face_rings:
            if tkind in {"quad", "face", "flat_disk"} and len(r_idx) >= 4:
                f_pts = [(pts[i][0], pts[i][1], pts[i][2]) for i in r_idx]
                fc = _centroid(f_pts)
                fn = _newell_normal(f_pts)
                for idx_v, fp in zip(r_idx, f_pts):
                    off = v_dot(v_sub(fp, fc), fn)
                    forces[idx_v][0] -= 1.2 * off * fn[0]
                    forces[idx_v][1] -= 1.2 * off * fn[1]
                    forces[idx_v][2] -= 1.2 * off * fn[2]

        if not has_3d:
            for i in range(nv):
                forces[i][2] -= 3.0 * pts[i][2]

        for i in range(nv):
            for k_c in range(3):
                vel[i][k_c] = 0.74 * vel[i][k_c] + lr * forces[i][k_c]
                pts[i][k_c] += vel[i][k_c]

        # Re-center
        mx = sum(p[0] for p in pts) / nv
        my = sum(p[1] for p in pts) / nv
        mz = sum(p[2] for p in pts) / nv
        for i in range(nv):
            pts[i][0] -= mx
            pts[i][1] -= my
            pts[i][2] -= mz

    return {v_ids[i]: (pts[i][0], pts[i][1], pts[i][2]) for i in range(nv)}


def _solve_general_polyhedral_complex(
    cx: IRCellComplex,
    *,
    max_dim: int,
    outer_role: str,
    outer_tags: List[str],
    outer_label: Optional[str],
) -> Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D]]:
    """Solve any 0/1/2/3-skeleton polyhedral / mixed planar+curved cell complex."""
    edges_by_id = {e.cell_id: e for e in cx.edges}
    faces_by_id = {f.cell_id: f for f in cx.faces}
    has_solids = bool(cx.solids) and (max_dim >= 3)
    solid_face_set = {fid for s in cx.solids for fid in s.boundary_faces} if has_solids else set()
    is_open = (cx.invariants is not None and not cx.invariants.closed)

    # 1. Solve 0-skeleton vertex coordinates in R^3
    vpos = _try_structured_polyhedral_layout(cx, edges_by_id)
    if vpos is None:
        vpos = _layout_general_complex_3d(cx, edges_by_id)
    cx_centroid = _centroid(list(vpos.values())) if vpos else (0.0, 0.0, 0.0)

    # 2. Synthesize 1-skeleton edge polylines (straight Edge, curved Arc, Loop, S^1)
    # Group parallel edges between same unordered vertex pair so parallel arcs fan cleanly!
    pair_groups: Dict[Tuple[str, str], List[IRCellEdge]] = {}
    loop_groups: Dict[str, List[IRCellEdge]] = {}
    for e in cx.edges:
        if e.edge_kind in {"edge", "arc"} and e.src and e.dst:
            key = (e.src, e.dst) if e.src < e.dst else (e.dst, e.src)
            pair_groups.setdefault(key, []).append(e)
        elif e.edge_kind == "loop" and e.src:
            loop_groups.setdefault(e.src, []).append(e)

    # Check if an edge borders a curved Strip in a cylindrical barrel (bow arcs gently outward!)
    strip_edges: Set[str] = set()
    for f in cx.faces:
        if f.tile_kind == "strip":
            for cyc in f.boundaries:
                for eid, _ in cyc:
                    strip_edges.add(eid)

    edge_polylines: Dict[str, List[Vec3]] = {}
    for (u_id, w_id), elist in pair_groups.items():
        m = len(elist)
        for idx_p, e in enumerate(elist):
            pu = vpos[e.src or u_id]
            pw = vpos[e.dst or w_id]
            chord = v_sub(pw, pu)
            L = max(1e-4, v_len(chord))
            mid = v_scale(v_add(pu, pw), 0.5)
            needs_bow = (e.edge_kind == "arc") or (m > 1)
            if not needs_bow:
                # Straight edge subdivided cleanly for crisp HLR occlusion
                edge_polylines[e.cell_id] = [v_lerp(pu, pw, k / 16.0) for k in range(17)]
            else:
                out_dir = v_sub(mid, cx_centroid)
                # Remove component parallel to chord
                t_dir = v_scale(chord, 1.0 / L)
                perp_out = v_sub(out_dir, v_scale(t_dir, v_dot(out_dir, t_dir)))
                if v_len(perp_out) < 1e-4:
                    perp_out, _, _ = ortho_basis(t_dir)
                else:
                    perp_out = v_norm(perp_out)
                side_vec = v_norm(v_cross(t_dir, perp_out))
                if m == 1:
                    bow_dir = perp_out
                    bow_amp = 0.24 * L
                else:
                    ang = 2.0 * math.pi * idx_p / m
                    bow_dir = v_add(v_scale(perp_out, math.cos(ang)), v_scale(side_vec, math.sin(ang)))
                    bow_amp = 0.34 * L
                pts_a = [
                    v_add(v_lerp(pu, pw, k / 24.0), v_scale(bow_dir, bow_amp * math.sin(math.pi * k / 24.0)))
                    for k in range(25)
                ]
                edge_polylines[e.cell_id] = pts_a

    for vid, llist in loop_groups.items():
        pv = vpos[vid]
        out_base = v_norm(v_sub(pv, cx_centroid)) if v_len(v_sub(pv, cx_centroid)) > 1e-4 else (1.0, 0.0, 0.0)
        u_o, v_o, _ = ortho_basis(out_base)
        r_loop = 0.65
        for idx_l, e in enumerate(llist):
            ang = 2.0 * math.pi * idx_l / max(1, len(llist))
            ldir = v_add(v_scale(out_base, math.cos(ang)), v_scale(u_o, math.sin(ang))) if len(llist) > 1 else out_base
            l_ctr = v_add(pv, v_scale(ldir, r_loop))
            l_nrm = v_o if abs(v_dot(ldir, v_o)) < 0.85 else ortho_basis(ldir)[0]
            edge_polylines[e.cell_id] = _circle_points(l_ctr, l_nrm, r_loop, n=56, start_dir=v_sub(pv, l_ctr))

    # Any free S^1 circles in a mixed complex (e.g. \Tube(polygon_rim, S^1))
    for e in cx.edges:
        if e.edge_kind == "circle" and e.cell_id not in edge_polylines:
            # Place above top of current vertices
            z_top = max((p[2] for p in vpos.values()), default=0.0) + 1.4
            edge_polylines[e.cell_id] = _circle_points((0.0, 0.0, z_top), (0.0, 0.0, 1.0), 0.78, n=56)

    def _oriented_cycle_polyline(cyc: Sequence[Tuple[str, int]]) -> Tuple[List[Vec3], List[List[Vec3]]]:
        """Return (concatenated closed polyline, per-edge oriented polylines)."""
        per_edge: List[List[Vec3]] = []
        full: List[Vec3] = []
        for eid, sgn in cyc:
            pl = list(edge_polylines[eid])
            if sgn < 0:
                pl.reverse()
            per_edge.append(pl)
            if len(cyc) == 1:
                full.extend(pl)
            else:
                full.extend(pl[:-1] if len(pl) > 1 else pl)
        return full, per_edge

    # 3. Synthesize 2-skeleton building-block meshes!
    meshes: List[SurfaceMesh] = []
    if max_dim >= 2:
        for f in cx.faces:
            is_int = f.is_interior
            trans = is_int or (has_solids and (f.cell_id in solid_face_set))
            tags_f = list(outer_tags) + list(f.tags)
            if is_int:
                tags_f.append("cell_interior")
                role_f = f.role or "auxiliary"
            elif trans:
                tags_f.append("solid_shell")
                role_f = f.role or "shell"
            else:
                role_f = f.role or outer_role

            if f.topology == "disk":
                rim_full, per_e = _oriented_cycle_polyline(f.boundaries[0])
                fc = _centroid(rim_full)
                out_hint = v_sub(fc, cx_centroid)
                if v_len(out_hint) < 1e-4:
                    out_hint = _newell_normal(rim_full)
                    if f.orientation_sign < 0:
                        out_hint = (-out_hint[0], -out_hint[1], -out_hint[2])
                else:
                    out_hint = v_norm(out_hint)

                if f.tile_kind in {"tri", "quad", "face", "flat_disk"}:
                    meshes.append(_build_planar_tile_mesh(
                        f.cell_id, rim_full, outward_hint=out_hint,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=(is_open or is_int),
                        transparent_shell=trans, is_interior=is_int,
                    ))
                elif f.tile_kind == "dome":
                    meshes.append(_build_dome_mesh(
                        f.cell_id, rim_full, out_hint,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=is_open, transparent_shell=trans,
                    ))
                elif f.tile_kind == "strip" and len(per_e) == 4:
                    # Slight smooth outward curvature puff when Strip wraps a cylindrical/curved shell
                    r_mean = v_len(v_sub(fc, cx_centroid))
                    puff = 0.14 if (r_mean > 0.35 and not is_int) else 0.0
                    meshes.append(_build_coons_strip_mesh(
                        f.cell_id, per_e[0], per_e[1], list(reversed(per_e[2])), list(reversed(per_e[3])),
                        outward_hint=out_hint, puff_height=puff,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=is_open, transparent_shell=trans,
                    ))
                elif f.tile_kind == "saddle":
                    meshes.append(_build_saddle_mesh(
                        f.cell_id, per_e,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, transparent_shell=trans,
                    ))
            elif f.topology == "cone" and f.apex is not None:
                rim_full, _ = _oriented_cycle_polyline(f.boundaries[0])
                meshes.append(_build_cone_mesh(
                    f.cell_id, vpos[f.apex], rim_full,
                    role=role_f, tags=tags_f, label_latex=f.label_latex,
                    container_id=cx.id, two_sided=is_open, transparent_shell=trans,
                ))
            elif f.topology == "annulus":
                la, _ = _oriented_cycle_polyline(f.boundaries[0])
                lb, _ = _oriented_cycle_polyline(f.boundaries[1])
                if f.tile_kind == "annulus":
                    meshes.append(_build_annulus_tile_mesh(
                        f.cell_id, la, lb,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=True, transparent_shell=trans,
                    ))
                else:
                    bulge = None
                    if f.tile_kind == "arch":
                        ca, cb = _centroid(la), _centroid(lb)
                        mid = v_scale(v_add(ca, cb), 0.5)
                        out_b = v_sub(mid, cx_centroid)
                        bulge = v_scale(v_norm(out_b) if v_len(out_b) > 1e-4 else (0.0, 0.0, 1.0), 0.95)
                    meshes.append(_build_lofted_tube_mesh(
                        f.cell_id, la, lb, arch_bulge=bulge,
                        role=role_f, tags=tags_f, label_latex=f.label_latex,
                        container_id=cx.id, two_sided=is_open, transparent_shell=trans,
                    ))

        # Verify closed exterior shell has strictly positive signed volume (outward normals!)
        ext_meshes = [m for m in meshes if "cell_interior" not in m.tags]
        if cx.invariants and cx.invariants.closed and ext_meshes:
            if _signed_volume_of_meshes(ext_meshes) < 0.0:
                meshes = [
                    _flip_mesh_orientation(m) if "cell_interior" not in m.tags else m
                    for m in meshes
                ]

    # 4. Emit 1-skeleton curves & 0-skeleton vertices!
    # Map edge -> incident non-interior faces to compute subtle outward lift & normal for crisp HLR
    edge_inc_faces: Dict[str, List[str]] = {e.cell_id: [] for e in cx.edges}
    for f in cx.faces:
        for cyc in f.boundaries:
            for eid, _ in cyc:
                edge_inc_faces[eid].append(f.cell_id)

    curves: List[Curve3D] = []
    if max_dim >= 1:
        has_2d = (max_dim >= 2 and bool(meshes))
        for e in cx.edges:
            pl = edge_polylines[e.cell_id]
            is_dangling = (not has_2d) or (len(edge_inc_faces.get(e.cell_id, ())) == 0)
            if is_dangling:
                curves.append(
                    Curve3D(
                        entity_id=e.cell_id,
                        points=pl,
                        closed=(e.edge_kind in {"loop", "circle"}),
                        selector_path=("SpatialGraph", "Edge"),
                        role=e.role or "primary",
                        tags=list(e.tags) + ["cell_edge"],
                        label_latex=e.label_latex,
                    )
                )
            else:
                # Subtle radial lift away from centroid so edges sit cleanly on polyhedral creases with exact HLR
                lifted: List[Vec3] = []
                for p in pl:
                    d_out = v_sub(p, cx_centroid)
                    l_d = v_len(d_out)
                    if l_d > 1e-4:
                        lifted.append(v_add(p, v_scale(d_out, 0.008 / l_d)))
                    else:
                        lifted.append(p)
                curves.append(
                    Curve3D(
                        entity_id=e.cell_id,
                        points=lifted,
                        closed=(e.edge_kind in {"loop", "circle"}),
                        selector_path=("Submanifold", "Curve"),
                        role=e.role or "primary",
                        tags=list(e.tags) + ["cell_edge"],
                        label_latex=e.label_latex,
                        host_surface_id=None,  # Let exact triangle z-buffer handle multi-face crease HLR!
                        surface_normals=None,
                    )
                )

    points: List[Point3D] = []
    for v in cx.vertices:
        if v.cell_id not in vpos:
            continue
        p = vpos[v.cell_id]
        d_out = v_sub(p, cx_centroid)
        l_d = v_len(d_out)
        p_lifted = v_add(p, v_scale(d_out, 0.012 / l_d)) if (max_dim >= 2 and meshes and l_d > 1e-4) else p
        points.append(
            Point3D(
                entity_id=v.cell_id,
                pos=p_lifted,
                selector_path=("Submanifold", "Vertex"),
                role=v.role or "primary",
                tags=list(v.tags) + ["cell_vertex"],
                label_latex=v.label_latex,
            )
        )

    return meshes, curves, points


# ============================================================================
# Main Entry Point: Realize IRCellComplex -> Stage 2 Scene Primitives
# ============================================================================


def solve_cell_complex(
    cx: IRCellComplex,
    *,
    max_dim: int = 3,
    outer_role: str = "primary",
    outer_tags: Optional[List[str]] = None,
    outer_label: Optional[str] = None,
) -> Tuple[List[SurfaceMesh], List[Curve3D], List[Point3D]]:
    """Realize any Zero-3D IRCellComplex (or its k-skeleton) into exact 3D meshes, curves, and points."""
    tags_base = list(outer_tags or [])

    # Dispatch cleanly across the 4 structural regimes (100% topological, zero case names!)
    if any(f.is_self_glued for f in cx.faces) and all(
        f.tile_kind not in {"tube", "arch"} for f in cx.faces
    ):
        return _solve_self_glued_surface_complex(
            cx, max_dim=max_dim, outer_role=outer_role, outer_tags=tags_base, outer_label=outer_label
        )

    if _is_seam_module_complex(cx):
        return _solve_seam_module_complex(
            cx, max_dim=max_dim, outer_role=outer_role, outer_tags=tags_base, outer_label=outer_label
        )

    if _is_two_vertex_globe(cx):
        return _solve_two_vertex_globe(
            cx, max_dim=max_dim, outer_role=outer_role, outer_tags=tags_base, outer_label=outer_label
        )

    return _solve_general_polyhedral_complex(
        cx, max_dim=max_dim, outer_role=outer_role, outer_tags=tags_base, outer_label=outer_label
    )
