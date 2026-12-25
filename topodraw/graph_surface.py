"""Route A — General Graph-to-Surface Handlebody & Covering Space Engine.

Transforms ANY finite connected multigraph G = (V, E) (HandleGraphSpec) into a
watertight, C^2-smooth, orientable 3D surface Sigma_g = partial N(G) of exact
genus g = |E| - |V| + 1, together with exact meridian loops around any edge e in E.

Zero case-specific templates:
  - 3D spectral / stress-minimized graph layout (cycles, trees, K_4 tetrahedra,
    Q_3 cubes, irregular Schreier covering graphs, bouquets with self-loops)
  - Exact smooth-union SDF of edge capsules, parallel-edge arcs, and self-loop handles
  - Block-accelerated Dual Surface Nets isosurface extraction
  - Exact ray-marched normal-plane meridian extraction around arbitrary edges
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .ir import HandleGraphSpec
from .scene_types import (
    Curve3D,
    SurfaceMesh,
    Vec3,
    ortho_basis,
    smin_cubic,
    v_add,
    v_cross,
    v_dot,
    v_len,
    v_norm,
    v_scale,
    v_sub,
)


@dataclass
class _CapsulePrim:
    a: Vec3
    b: Vec3
    r: float
    edge_idx: int
    bb_min: Vec3
    bb_max: Vec3


@dataclass
class _LoopTorusPrim:
    center: Vec3
    u: Vec3  # along arm axis
    v: Vec3  # perpendicular in plane
    n: Vec3  # normal to loop plane
    R: float
    r: float
    sx: float
    sy: float
    edge_idx: int
    bb_min: Vec3
    bb_max: Vec3


def _capsule_sdf(x: float, y: float, z: float, ax: float, ay: float, az: float, bx: float, by: float, bz: float, r: float) -> float:
    pax, pay, paz = x - ax, y - ay, z - az
    bax, bay, baz = bx - ax, by - ay, bz - az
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


def _all_pairs_bfs(nv: int, adj: List[List[int]]) -> List[List[int]]:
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
    return dist


def _layout_vertices_3d(gspec: HandleGraphSpec, edge_len: float) -> List[Vec3]:
    """Deterministic 3D layout for any connected finite graph (Kamada-Kawai stress minimization)."""
    nv = gspec.num_vertices
    if nv <= 1:
        return [(0.0, 0.0, 0.0)]

    adj_set: List[set[int]] = [set() for _ in range(nv)]
    for u, v in gspec.edges:
        if u != v:
            adj_set[u].add(v)
            adj_set[v].add(u)
    adj = [sorted(s) for s in adj_set]
    degs = [len(a) for a in adj]

    if nv == 2:
        return [(-0.5 * edge_len, 0.0, 0.0), (0.5 * edge_len, 0.0, 0.0)]

    # Pure simple cycle (e.g. any cyclic covering graph or C_n) -> exact planar symmetric polygon
    if all(d == 2 for d in degs):
        order = [0]
        seen = {0}
        while len(order) < nv:
            nxts = [w for w in adj[order[-1]] if w not in seen]
            if not nxts:
                break
            order.append(nxts[0])
            seen.add(nxts[0])
        if len(order) == nv:
            ring_r = edge_len / (2.0 * math.sin(math.pi / nv))
            coords: List[Vec3] = [(0.0, 0.0, 0.0)] * nv
            for idx, vid in enumerate(order):
                # Start at top (+y, pi/2) going CCW
                ang = 0.5 * math.pi + 2.0 * math.pi * idx / nv
                coords[vid] = (ring_r * math.cos(ang), ring_r * math.sin(ang), 0.0)
            return coords

    # General graph: Kamada-Kawai 3D stress minimization from deterministic non-degenerate 3D seed
    dist_mat = _all_pairs_bfs(nv, adj)
    max_deg = max(degs, default=0)
    num_simple_edges = sum(degs) // 2
    # Graphs with degree >= 3 and cyclomatic edges >= 3 (like K_4, Q_3, prisms, Petersen) naturally live in 3D
    prefer_3d = (max_deg >= 3 and num_simple_edges >= nv + 1)

    golden = math.pi * (3.0 - math.sqrt(5.0))
    pts: List[List[float]] = []
    for i in range(nv):
        if prefer_3d:
            y = 1.0 - (2.0 * i + 1.0) / nv
            r_xy = math.sqrt(max(0.0, 1.0 - y * y))
            th = golden * i
            rad = edge_len * 0.9
            pts.append([rad * r_xy * math.cos(th), rad * r_xy * math.sin(th), rad * y])
        else:
            ang = 2.0 * math.pi * i / nv
            rad = edge_len * 0.75 / max(0.35, math.sin(math.pi / nv))
            pts.append([rad * math.cos(ang), rad * math.sin(ang), 0.02 * math.sin(2.0 * ang)])

    vel = [[0.0, 0.0, 0.0] for _ in range(nv)]
    n_iter = 320
    for it in range(n_iter):
        lr = 0.055 * (1.0 - 0.65 * (it / n_iter))
        forces = [[0.0, 0.0, 0.0] for _ in range(nv)]
        for i in range(nv):
            xi, yi, zi = pts[i]
            for j in range(i + 1, nv):
                dij = dist_mat[i][j]
                if dij >= nv:
                    continue
                target = edge_len * (dij ** 0.85)
                w = 1.0 / (dij * dij)
                dx = pts[j][0] - xi
                dy = pts[j][1] - yi
                dz = pts[j][2] - zi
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

        if not prefer_3d:
            for i in range(nv):
                forces[i][2] -= 1.5 * pts[i][2]

        for i in range(nv):
            for k in range(3):
                vel[i][k] = 0.74 * vel[i][k] + lr * forces[i][k]
                pts[i][k] += vel[i][k]

        # Re-center centroid to origin
        mx = sum(p[0] for p in pts) / nv
        my = sum(p[1] for p in pts) / nv
        mz = sum(p[2] for p in pts) / nv
        for i in range(nv):
            pts[i][0] -= mx
            pts[i][1] -= my
            pts[i][2] -= mz

    # Normalize median simple-edge length to `edge_len` for uniform tube proportion
    lens = []
    for u, v in gspec.edges:
        if u != v:
            lens.append(v_len(v_sub((pts[u][0], pts[u][1], pts[u][2]), (pts[v][0], pts[v][1], pts[v][2]))))
    if lens:
        lens.sort()
        med = lens[len(lens) // 2]
        if med > 1e-4:
            sc = edge_len / med
            for i in range(nv):
                pts[i][0] *= sc
                pts[i][1] *= sc
                pts[i][2] *= sc

    return [(p[0], p[1], p[2]) for p in pts]


class HandleGraphField:
    """C^2-smooth signed distance field for the thickening partial N(G) of ANY multigraph G."""

    def __init__(self, gspec: HandleGraphSpec) -> None:
        self.gspec = gspec
        nv = gspec.num_vertices
        has_loops = any(u == v for u, v in gspec.edges)
        self.tube_r = 0.28 if (not has_loops and len(gspec.edges) >= 6) else (0.34 if len(gspec.edges) <= 12 else 0.30)
        self.blend_k = 0.24 if (not has_loops and len(gspec.edges) >= 6) else (0.30 if len(gspec.edges) <= 12 else 0.26)

        # Count self-loops per vertex to size edge spacing cleanly so loops never collide
        loop_edges_at: Dict[int, List[int]] = {v: [] for v in range(nv)}
        simple_pairs: Dict[Tuple[int, int], List[int]] = {}
        for ei, (u, v) in enumerate(gspec.edges):
            if u == v:
                loop_edges_at[u].append(ei)
            else:
                pair = (u, v) if u < v else (v, u)
                simple_pairs.setdefault(pair, []).append(ei)

        max_loops = max((len(lst) for lst in loop_edges_at.values()), default=0)
        if nv >= 3 and all(len({(v if u == x else u) for u, v in gspec.edges if (u == x or v == x) and u != v}) == 2 for x in range(nv)):
            # Pure cycle with optional radial self-loops: ensure enough angular clearance between neighboring arms
            edge_len = 2.05 if max_loops == 0 else max(1.95, 2.25)
        else:
            edge_len = 2.60 if max_loops == 0 else 2.55

        self.vertex_pos: List[Vec3] = _layout_vertices_3d(gspec, edge_len)
        self.capsules: List[_CapsulePrim] = []
        self.loop_tori: List[_LoopTorusPrim] = []
        self.edge_mid_tan: Dict[int, Tuple[Vec3, Vec3]] = {}

        # 1. Build non-loop edge capsules (or fanned multi-edge spline capsules for parallel edges)
        for (u, v), e_indices in simple_pairs.items():
            pu = self.vertex_pos[u]
            pv = self.vertex_pos[v]
            m = len(e_indices)
            if m == 1:
                ei = e_indices[0]
                self._add_capsule(pu, pv, self.tube_r, ei)
                mid = v_scale(v_add(pu, pv), 0.5)
                tan = v_norm(v_sub(pv, pu))
                self.edge_mid_tan[ei] = (mid, tan)
            else:
                # Parallel edges: bow symmetrically into distinct curved multi-segment tubes
                chord = v_sub(pv, pu)
                L = max(0.5, v_len(chord))
                t_dir = v_scale(chord, 1.0 / L)
                u_o, v_o, _ = ortho_basis(t_dir)
                bow_r = max(0.75, 0.36 * L)
                n_seg = 6
                for idx_p, ei in enumerate(e_indices):
                    ang = 2.0 * math.pi * idx_p / m
                    b_dir = v_add(v_scale(u_o, math.cos(ang)), v_scale(v_o, math.sin(ang)))
                    arc_pts: List[Vec3] = []
                    for s_i in range(n_seg + 1):
                        t = s_i / n_seg
                        base = v_add(v_scale(pu, 1.0 - t), v_scale(pv, t))
                        off = v_scale(b_dir, bow_r * math.sin(math.pi * t))
                        arc_pts.append(v_add(base, off))
                    for s_i in range(n_seg):
                        self._add_capsule(arc_pts[s_i], arc_pts[s_i + 1], self.tube_r * 0.92, ei)
                    mid = arc_pts[n_seg // 2]
                    tan = v_norm(v_sub(arc_pts[n_seg // 2 + 1], arc_pts[n_seg // 2 - 1]))
                    self.edge_mid_tan[ei] = (mid, tan)

        # 2. Build self-loop handles smoothly chained outward along each vertex's outward ray
        r_loop_maj = 0.62
        r_loop_min = self.tube_r
        sx_arm, sy_arm = 1.10, 0.88
        arm_step = 2.0 * r_loop_maj * sx_arm + 0.04

        for v in range(nv):
            loops = loop_edges_at[v]
            if not loops:
                continue
            pv = self.vertex_pos[v]
            if nv == 1:
                # Single-vertex bouquet: chain loops cleanly along x-axis (classic genus-g chain!)
                k_l = len(loops)
                for idx_l, ei in enumerate(loops):
                    ox = (idx_l - 0.5 * (k_l - 1)) * (2.0 * r_loop_maj * sx_arm + 0.12)
                    ctr = (ox, 0.0, 0.0)
                    self._add_loop_torus(ctr, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), r_loop_maj, r_loop_min, sx_arm, sy_arm, ei)
                    # Outer apex meridian on loop
                    self.edge_mid_tan[ei] = ((ox, r_loop_maj * sy_arm, 0.0), (1.0, 0.0, 0.0))
            else:
                # Outward ray away from centroid of vertex positions (or neighbors)
                out_dir = v_norm(pv) if v_len(pv) > 1e-4 else (1.0, 0.0, 0.0)
                # Keep plane normal aligned with +z for planar graphs
                plane_n = (0.0, 0.0, 1.0) if abs(out_dir[2]) < 0.7 else ortho_basis(out_dir)[1]
                perp = v_norm(v_cross(plane_n, out_dir))
                plane_n = v_norm(v_cross(out_dir, perp))
                first_offset = r_loop_maj * sx_arm + 0.22
                for idx_l, ei in enumerate(loops):
                    dist_out = first_offset + idx_l * arm_step
                    ctr = v_add(pv, v_scale(out_dir, dist_out))
                    self._add_loop_torus(ctr, out_dir, perp, plane_n, r_loop_maj, r_loop_min, sx_arm, sy_arm, ei)
                    outer_pt = v_add(ctr, v_scale(out_dir, r_loop_maj * sx_arm))
                    self.edge_mid_tan[ei] = (outer_pt, perp)

        # Compute global bounding box
        all_mins: List[Vec3] = []
        all_maxs: List[Vec3] = []
        for cp in self.capsules:
            all_mins.append(cp.bb_min)
            all_maxs.append(cp.bb_max)
        for lt in self.loop_tori:
            all_mins.append(lt.bb_min)
            all_maxs.append(lt.bb_max)
        if not all_mins:
            self.bb_min = (-1.0, -1.0, -1.0)
            self.bb_max = (1.0, 1.0, 1.0)
        else:
            pad = self.blend_k + 0.24
            self.bb_min = (
                min(m[0] for m in all_mins) - pad,
                min(m[1] for m in all_mins) - pad,
                min(m[2] for m in all_mins) - pad,
            )
            self.bb_max = (
                max(m[0] for m in all_maxs) + pad,
                max(m[1] for m in all_maxs) + pad,
                max(m[2] for m in all_maxs) + pad,
            )

    def _add_capsule(self, a: Vec3, b: Vec3, r: float, edge_idx: int) -> None:
        pad = r + self.blend_k
        bb_min = (min(a[0], b[0]) - pad, min(a[1], b[1]) - pad, min(a[2], b[2]) - pad)
        bb_max = (max(a[0], b[0]) + pad, max(a[1], b[1]) + pad, max(a[2], b[2]) + pad)
        self.capsules.append(_CapsulePrim(a=a, b=b, r=r, edge_idx=edge_idx, bb_min=bb_min, bb_max=bb_max))

    def _add_loop_torus(self, ctr: Vec3, u: Vec3, v: Vec3, n: Vec3, R: float, r: float, sx: float, sy: float, edge_idx: int) -> None:
        ext = R * max(sx, sy) + r + self.blend_k
        bb_min = (ctr[0] - ext, ctr[1] - ext, ctr[2] - ext)
        bb_max = (ctr[0] + ext, ctr[1] + ext, ctr[2] + ext)
        self.loop_tori.append(_LoopTorusPrim(center=ctr, u=u, v=v, n=n, R=R, r=r, sx=sx, sy=sy, edge_idx=edge_idx, bb_min=bb_min, bb_max=bb_max))

    def sdf(self, x: float, y: float, z: float) -> float:
        d = 1e6
        k = self.blend_k
        for cp in self.capsules:
            if d < 1e5:
                lim = d + k
                if (
                    x < cp.bb_min[0] - lim or x > cp.bb_max[0] + lim
                    or y < cp.bb_min[1] - lim or y > cp.bb_max[1] + lim
                    or z < cp.bb_min[2] - lim or z > cp.bb_max[2] + lim
                ):
                    continue
            di = _capsule_sdf(x, y, z, cp.a[0], cp.a[1], cp.a[2], cp.b[0], cp.b[1], cp.b[2], cp.r)
            d = smin_cubic(d, di, k) if d < 1e5 else di

        for lt in self.loop_tori:
            if d < 1e5:
                lim = d + k
                if (
                    x < lt.bb_min[0] - lim or x > lt.bb_max[0] + lim
                    or y < lt.bb_min[1] - lim or y > lt.bb_max[1] + lim
                    or z < lt.bb_min[2] - lim or z > lt.bb_max[2] + lim
                ):
                    continue
            dx = x - lt.center[0]
            dy = y - lt.center[1]
            dz = z - lt.center[2]
            lu = (dx * lt.u[0] + dy * lt.u[1] + dz * lt.u[2]) / lt.sx
            lv = (dx * lt.v[0] + dy * lt.v[1] + dz * lt.v[2]) / lt.sy
            ln = dx * lt.n[0] + dy * lt.n[1] + dz * lt.n[2]
            q = math.hypot(lu, lv) - lt.R
            di = math.hypot(q, ln) - lt.r
            d = smin_cubic(d, di, k) if d < 1e5 else di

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
        # Estimate interior hole cavity occlusion by sampling SDF slightly outward along normal
        n = self.normal(p)
        probe = v_add(p, v_scale(n, 0.36))
        d_out = self.sdf(probe[0], probe[1], probe[2])
        # On convex exterior d_out ~ 0.36; inside tight handle holes d_out << 0.36
        occ = max(0.0, min(1.0, (0.36 - d_out) / 0.34))
        return 0.72 * (occ ** 1.2)


def build_handle_graph_surface_mesh(
    entity_id: str,
    gspec: HandleGraphSpec,
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
) -> Tuple[SurfaceMesh, HandleGraphField]:
    """Extract a clean watertight C^2-normal mesh of partial N(G) via Dual Surface Nets."""
    fld = HandleGraphField(gspec)
    x_min, y_min, z_min = fld.bb_min
    x_max, y_max, z_max = fld.bb_max

    span_max = max(x_max - x_min, y_max - y_min, z_max - z_min)
    # Adaptive resolution keeping triangle count crisp (~3k–8k tris) and fast (< 0.5s) in pure Python
    step = max(0.115, min(0.155, span_max / 44.0))
    nx = max(14, int(math.ceil((x_max - x_min) / step)))
    ny = max(14, int(math.ceil((y_max - y_min) / step)))
    nz = max(10, int(math.ceil((z_max - z_min) / step)))
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny
    dz = (z_max - z_min) / nz

    bs = 4
    half_diag = 0.5 * math.sqrt((bs * dx) ** 2 + (bs * dy) ** 2 + (bs * dz) ** 2) + step * 1.6
    sdf_fn = fld.sdf

    # Sparse block-accelerated SDF grid evaluation
    val_map: Dict[Tuple[int, int, int], float] = {}
    active_cells: List[Tuple[int, int, int]] = []

    for bx in range(0, nx, bs):
        bx_end = min(nx, bx + bs)
        cx_b = x_min + 0.5 * (bx + bx_end) * dx
        for by in range(0, ny, bs):
            by_end = min(ny, by + bs)
            cy_b = y_min + 0.5 * (by + by_end) * dy
            for bz in range(0, nz, bs):
                bz_end = min(nz, bz + bs)
                cz_b = z_min + 0.5 * (bz + bz_end) * dz
                if abs(sdf_fn(cx_b, cy_b, cz_b)) > half_diag:
                    continue
                for ix in range(bx, bx_end + 1):
                    px = x_min + ix * dx
                    for iy in range(by, by_end + 1):
                        py = y_min + iy * dy
                        for iz in range(bz, bz_end + 1):
                            key = (ix, iy, iz)
                            if key not in val_map:
                                val_map[key] = sdf_fn(px, py, z_min + iz * dz)
                for ix in range(bx, bx_end):
                    for iy in range(by, by_end):
                        for iz in range(bz, bz_end):
                            active_cells.append((ix, iy, iz))

    cell_to_vid: Dict[Tuple[int, int, int], int] = {}
    verts: List[Vec3] = []
    edge_offsets = (
        ((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1)),
    )

    for ix, iy, iz in active_cells:
        sx = sy = sz = 0.0
        cnt = 0
        for (ox0, oy0, oz0), (ox1, oy1, oz1) in edge_offsets:
            v0 = val_map[(ix + ox0, iy + oy0, iz + oz0)]
            v1 = val_map[(ix + ox1, iy + oy1, iz + oz1)]
            if (v0 < 0.0) != (v1 < 0.0):
                t = v0 / (v0 - v1)
                sx += x_min + (ix + ox0 + t * (ox1 - ox0)) * dx
                sy += y_min + (iy + oy0 + t * (oy1 - oy0)) * dy
                sz += z_min + (iz + oz0 + t * (oz1 - oz0)) * dz
                cnt += 1
        if cnt > 0:
            inv_c = 1.0 / cnt
            p_raw = (sx * inv_c, sy * inv_c, sz * inv_c)
            p_proj = fld.project(p_raw, steps=4)
            cell_to_vid[(ix, iy, iz)] = len(verts)
            verts.append(p_proj)

    tris: List[Tuple[int, int, int]] = []

    def add_quad(c0: Tuple[int, int, int], c1: Tuple[int, int, int], c2: Tuple[int, int, int], c3: Tuple[int, int, int], flip: bool) -> None:
        v0 = cell_to_vid.get(c0)
        v1 = cell_to_vid.get(c1)
        v2 = cell_to_vid.get(c2)
        v3 = cell_to_vid.get(c3)
        if v0 is None or v1 is None or v2 is None or v3 is None:
            return
        if flip:
            tris.append((v0, v2, v1))
            tris.append((v0, v3, v2))
        else:
            tris.append((v0, v1, v2))
            tris.append((v0, v2, v3))

    for (ix, iy, iz), val0 in val_map.items():
        if ix < nx and (ix + 1, iy, iz) in val_map:
            val1 = val_map[(ix + 1, iy, iz)]
            if (val0 < 0.0) != (val1 < 0.0) and iy > 0 and iz > 0:
                add_quad((ix, iy - 1, iz - 1), (ix, iy, iz - 1), (ix, iy, iz), (ix, iy - 1, iz), flip=(val0 < 0.0))
        if iy < ny and (ix, iy + 1, iz) in val_map:
            val1 = val_map[(ix, iy + 1, iz)]
            if (val0 < 0.0) != (val1 < 0.0) and ix > 0 and iz > 0:
                add_quad((ix - 1, iy, iz - 1), (ix - 1, iy, iz), (ix, iy, iz), (ix, iy, iz - 1), flip=(val0 < 0.0))
        if iz < nz and (ix, iy, iz + 1) in val_map:
            val1 = val_map[(ix, iy, iz + 1)]
            if (val0 < 0.0) != (val1 < 0.0) and ix > 0 and iy > 0:
                add_quad((ix - 1, iy - 1, iz), (ix, iy - 1, iz), (ix, iy, iz), (ix - 1, iy, iz), flip=(val0 < 0.0))

    # Gentle Tangential Laplacian smoothing + exact SDF projection
    adj_v: List[List[int]] = [[] for _ in range(len(verts))]
    for a, b, c in tris:
        adj_v[a].append(b); adj_v[a].append(c)
        adj_v[b].append(c); adj_v[b].append(a)
        adj_v[c].append(a); adj_v[c].append(b)
    for _ in range(2):
        nxt_v: List[Vec3] = []
        for idx, p in enumerate(verts):
            nbs = adj_v[idx]
            if not nbs:
                nxt_v.append(p)
                continue
            inv_n = 1.0 / len(nbs)
            ax = sum(verts[j][0] for j in nbs) * inv_n
            ay = sum(verts[j][1] for j in nbs) * inv_n
            az = sum(verts[j][2] for j in nbs) * inv_n
            q = (p[0] + 0.36 * (ax - p[0]), p[1] + 0.36 * (ay - p[1]), p[2] + 0.36 * (az - p[2]))
            nxt_v.append(fld.project(q, steps=3))
        verts = nxt_v

    normals = [fld.normal(p) for p in verts]
    ao = [fld.ao_at(p) for p in verts]

    # Ensure strictly outward triangle winding matching SDF normals
    fixed_tris: List[Tuple[int, int, int]] = []
    for a, b, c in tris:
        fn = v_cross(v_sub(verts[b], verts[a]), v_sub(verts[c], verts[a]))
        if v_dot(fn, normals[a]) < 0.0:
            fixed_tris.append((a, c, b))
        else:
            fixed_tris.append((a, b, c))

    mesh = SurfaceMesh(
        entity_id=entity_id,
        verts=verts,
        normals=normals,
        tris=fixed_tris,
        ao=ao,
        role=role,
        tags=list(tags or []),
    )
    return mesh, fld


def extract_edge_meridian_loops(
    entity_id: str,
    fld: HandleGraphField,
    edge_indices: Sequence[int],
    *,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
    host_surface_id: Optional[str] = None,
) -> List[Curve3D]:
    """Algorithmically extract exact surface-hugging meridian circles around any edge(s) of G."""
    out: List[Curve3D] = []
    n_s = 72
    for idx_k, ei in enumerate(edge_indices):
        if ei not in fld.edge_mid_tan:
            continue
        mid, tan = fld.edge_mid_tan[ei]
        u, v, _ = ortho_basis(tan)
        pts: List[Vec3] = []
        nrms: List[Vec3] = []
        for s_i in range(n_s):
            th = 2.0 * math.pi * s_i / n_s
            ray = v_add(v_scale(u, math.cos(th)), v_scale(v, math.sin(th)))
            # Bracket zero crossing along ray starting from tube interior `mid`
            lo, hi = 0.02, fld.tube_r * 1.45
            while fld.sdf(mid[0] + hi * ray[0], mid[1] + hi * ray[1], mid[2] + hi * ray[2]) < 0.0 and hi < 1.5:
                hi *= 1.35
            for _ in range(18):
                rm = 0.5 * (lo + hi)
                pm = v_add(mid, v_scale(ray, rm))
                if fld.sdf(pm[0], pm[1], pm[2]) < 0.0:
                    lo = rm
                else:
                    hi = rm
            p_hit = v_add(mid, v_scale(ray, 0.5 * (lo + hi)))
            pts.append(p_hit)
            nrms.append(fld.normal(p_hit))

        lbl = label_latex if (len(edge_indices) == 1) else (f"$C_{{{idx_k + 1}}}$" if label_latex is None and len(edge_indices) > 1 and "cover_lift" in (tags or ()) else (label_latex if idx_k == 0 else None))
        out.append(
            Curve3D(
                entity_id=f"{entity_id}_e{ei}",
                points=pts,
                closed=True,
                selector_path=("Submanifold", "Curve"),
                role=role,
                tags=list(tags or []),
                label_latex=lbl,
                host_surface_id=host_surface_id,
                surface_normals=nrms,
            )
        )
    return out
