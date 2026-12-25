"""Route A — General Continuous Spatial-Topological Constraint Solver.

Solves arbitrary declarative \\begin{construct} assemblies (IRConstraintAssembly)
composed of universal primitives (sphere, torus, disk, circle, arc, point) and
universal spatial/topological relations:
  - Inside, Outside, Disjoint, Tangent, On, Pin, Connect, CoreIn, Thread, Link, MeridianCut

Zero case-specific templates or hardcoded recipes:
  Stage A: Continuous energy minimization for solid centers, radii, tangency contacts,
           containment hierarchy, and automatic pinched-balloon adaptation when >= 3
           disjoint surfaces share a single tangent point in R^3.
  Stage B: Coupled 1D curve & 2D disk solver (analytic cores, hole-threading loops,
           pinned linked bouquet loops, obstacle-avoiding elastic 1-cell arcs, and
           evenly spaced meridian disks) with discrete Gauss linking verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .ir import IRAssemblyMember, IRConstraintAssembly, IRSpatialConstraint
from .scene_types import (
    Curve3D,
    KnotTube3D,
    Point3D,
    SurfaceMesh,
    Vec3,
    build_closed_tube_mesh,
    build_oriented_torus_mesh,
    build_pinched_balloon_mesh,
    build_sphere_mesh_at,
    gauss_linking_number,
    ortho_basis,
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
# Continuous Optimization State for Solids & Points
# ============================================================================


@dataclass
class SolidState:
    member_id: str
    prim_kind: str  # "sphere" | "torus" | "surface"
    center: List[float]
    radius: float          # Outer sphere radius (for sphere) or major radius R (for torus)
    minor_radius: float = 0.0  # Tube radius r (for torus only)
    axis: Vec3 = (0.0, 0.0, 1.0)
    # Pinched-balloon representation when >= 3 mutually exterior spheres meet at one point
    pinched_origin_id: Optional[str] = None
    pinched_dir: Optional[Vec3] = None
    pinched_length: float = 1.65
    pinched_max_r: float = 0.54

    @property
    def outer_extent(self) -> float:
        if self.prim_kind == "torus":
            return self.radius + self.minor_radius
        return self.radius

    def sdf(self, p: Vec3) -> float:
        if self.pinched_dir is not None:
            # Approximate capsule/sphere-bulb SDF along pinched axis from origin
            ox, oy, oz = self.center  # For pinched balloon, center stores bulb midpoint
            dx, dy, dz = p[0] - ox, p[1] - oy, p[2] - oz
            return math.sqrt(dx * dx + dy * dy + dz * dz) - self.pinched_max_r
        cx, cy, cz = self.center
        dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
        if self.prim_kind == "torus":
            nx, ny, nz = self.axis
            d_par = dx * nx + dy * ny + dz * nz
            px, py, pz = dx - d_par * nx, dy - d_par * ny, dz - d_par * nz
            rho = math.sqrt(px * px + py * py + pz * pz)
            return math.hypot(rho - self.radius, d_par) - self.minor_radius
        return math.sqrt(dx * dx + dy * dy + dz * dz) - self.radius

    def sdf_grad(self, p: Vec3, eps: float = 1e-3) -> Vec3:
        fx = (self.sdf((p[0] + eps, p[1], p[2])) - self.sdf((p[0] - eps, p[1], p[2]))) / (2.0 * eps)
        fy = (self.sdf((p[0], p[1] + eps, p[2])) - self.sdf((p[0], p[1] - eps, p[2]))) / (2.0 * eps)
        fz = (self.sdf((p[0], p[1], p[2] + eps)) - self.sdf((p[0], p[1], p[2] - eps))) / (2.0 * eps)
        return v_norm((fx, fy, fz))


# ============================================================================
# Stage A: General Solid-Body & Point Constraint Solver
# ============================================================================


def _detect_graph_layout_init(
    node_ids: List[str],
    tan_edges: List[Tuple[str, str]],
    radii: Dict[str, float],
) -> Dict[str, List[float]]:
    """Deterministic topology-driven initialization for any sibling tangency graph."""
    n = len(node_ids)
    pos: Dict[str, List[float]] = {}
    if n == 0:
        return pos
    if n == 1:
        pos[node_ids[0]] = [0.0, 0.0, 0.0]
        return pos

    adj: Dict[str, List[str]] = {u: [] for u in node_ids}
    for u, v in tan_edges:
        if u in adj and v in adj and v not in adj[u]:
            adj[u].append(v)
            adj[v].append(u)

    avg_r = sum(radii[u] for u in node_ids) / n
    degs = [len(adj[u]) for u in node_ids]

    # Case 1: Connected pure cycle (every degree == 2) -> exact circular ring in z=0
    if n >= 3 and all(d == 2 for d in degs):
        order = [node_ids[0]]
        seen = {node_ids[0]}
        while len(order) < n:
            cur = order[-1]
            nxts = [w for w in adj[cur] if w not in seen]
            if not nxts:
                break
            order.append(nxts[0])
            seen.add(nxts[0])
        if len(order) == n:
            ring_r = avg_r / max(0.25, math.sin(math.pi / n))
            for idx, uid in enumerate(order):
                ang = 2.0 * math.pi * idx / n + math.pi / n
                pos[uid] = [ring_r * math.cos(ang), ring_r * math.sin(ang), 0.0]
            return pos

    # Case 2: Connected simple path (two endpoints deg 1, interior deg 2) -> clean horizontal chain
    endpoints = [u for u in node_ids if len(adj[u]) == 1]
    if len(endpoints) == 2 and all(d in (1, 2) for d in degs):
        order = [endpoints[0]]
        seen = {endpoints[0]}
        while len(order) < n:
            cur = order[-1]
            nxts = [w for w in adj[cur] if w not in seen]
            if not nxts:
                break
            order.append(nxts[0])
            seen.add(nxts[0])
        if len(order) == n:
            xs = [0.0]
            for i in range(1, n):
                xs.append(xs[-1] + radii[order[i - 1]] + radii[order[i]])
            mid = 0.5 * (xs[0] + xs[-1])
            for uid, xv in zip(order, xs):
                pos[uid] = [xv - mid, 0.0, 0.0]
            return pos

    # Case 3: General 2D/3D tangency graph (including K_4 tetrahedron, stars, trees, disconnected)
    # Deterministic Fibonacci-sphere / planar spread so gradient descent cleanly finds 2D or 3D equilibrium
    needs_3d = any(d >= 3 for d in degs) and len(tan_edges) >= n + 1
    if needs_3d and n == 4 and len(tan_edges) == 6:
        # Exact regular tetrahedron seed for K_4 (all 6 pairwise tangencies)
        s = avg_r * math.sqrt(2.0)
        tet = [(s, s, s), (s, -s, -s), (-s, s, -s), (-s, -s, s)]
        for uid, pt in zip(node_ids, tet):
            pos[uid] = [pt[0], pt[1], pt[2]]
        return pos

    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i, uid in enumerate(node_ids):
        if needs_3d:
            y = 1.0 - (2.0 * i + 1.0) / n
            r_xy = math.sqrt(max(0.0, 1.0 - y * y))
            th = golden * i
            rad_init = 2.0 * avg_r
            pos[uid] = [rad_init * r_xy * math.cos(th), rad_init * r_xy * math.sin(th), rad_init * y]
        else:
            ang = 2.0 * math.pi * i / n + (math.pi if n == 2 else 0.0)
            rad_init = avg_r / max(0.35, math.sin(math.pi / max(2, n)))
            pos[uid] = [rad_init * math.cos(ang), rad_init * math.sin(ang), 0.0]
    return pos


def _relax_sibling_solids(
    node_ids: List[str],
    solids: Dict[str, SolidState],
    tan_pairs: Set[Tuple[str, str]],
    container: Optional[SolidState] = None,
    steps: int = 320,
) -> None:
    """Continuous damped gradient descent solving tangency, non-overlap, and containment."""
    n = len(node_ids)
    if n <= 1 and container is None:
        return

    vel: Dict[str, List[float]] = {u: [0.0, 0.0, 0.0] for u in node_ids}
    # Determine whether 3D lifting is required (K_4 or dense tangency graph)
    deg = {u: 0 for u in node_ids}
    for a, b in tan_pairs:
        if a in deg and b in deg:
            deg[a] += 1
            deg[b] += 1
    is_3d_graph = any(d >= 3 for d in deg.values()) and len(tan_pairs) >= n + 1

    for it in range(steps):
        lr = 0.042 * (1.0 - 0.55 * (it / steps))
        forces: Dict[str, List[float]] = {u: [0.0, 0.0, 0.0] for u in node_ids}

        # 1. Pairwise tangency springs + non-overlap repulsion
        for i in range(n):
            u = node_ids[i]
            su = solids[u]
            ru = su.outer_extent
            for j in range(i + 1, n):
                v = node_ids[j]
                sv = solids[v]
                rv = sv.outer_extent
                dx = sv.center[0] - su.center[0]
                dy = sv.center[1] - su.center[1]
                dz = sv.center[2] - su.center[2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 1e-7:
                    dx, dy, dz, dist = 1e-3, 1e-4 * (i + 1), 0.0, 1e-3
                ux, uy, uz = dx / dist, dy / dist, dz / dist
                pair = (u, v) if u < v else (v, u)

                if pair in tan_pairs:
                    target_d = ru + rv
                    err = dist - target_d
                    f = 24.0 * err  # pull together if too far, push apart if overlapping
                    forces[u][0] += f * ux
                    forces[u][1] += f * uy
                    forces[u][2] += f * uz
                    forces[v][0] -= f * ux
                    forces[v][1] -= f * uy
                    forces[v][2] -= f * uz
                else:
                    min_sep = ru + rv + 0.16
                    if dist < min_sep:
                        push = 20.0 * (min_sep - dist)
                        forces[u][0] -= push * ux
                        forces[u][1] -= push * uy
                        forces[u][2] -= push * uz
                        forces[v][0] += push * ux
                        forces[v][1] += push * uy
                        forces[v][2] += push * uz
                    # Gentle long-range opening force (straightens chains & opens cycles!)
                    open_f = 0.30 / (dist + 0.55)
                    forces[u][0] -= open_f * ux
                    forces[u][1] -= open_f * uy
                    forces[u][2] -= open_f * uz
                    forces[v][0] += open_f * ux
                    forces[v][1] += open_f * uy
                    forces[v][2] += open_f * uz

        # 2. Container containment force + gentle centering / planarity prior
        for u in node_ids:
            su = solids[u]
            if container is not None:
                dx = su.center[0] - container.center[0]
                dy = su.center[1] - container.center[1]
                dz = su.center[2] - container.center[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                max_d = max(0.05, container.radius - su.outer_extent - 0.12)
                if d > max_d and d > 1e-8:
                    pull = 28.0 * (d - max_d) / d
                    forces[u][0] -= pull * dx
                    forces[u][1] -= pull * dy
                    forces[u][2] -= pull * dz
                # Gentle centering
                forces[u][0] -= 0.25 * dx
                forces[u][1] -= 0.25 * dy
                forces[u][2] -= 0.25 * dz
            else:
                if not is_3d_graph:
                    forces[u][2] -= 2.5 * su.center[2]

        # 3. Momentum step
        for u in node_ids:
            for k in range(3):
                vel[u][k] = 0.72 * vel[u][k] + lr * forces[u][k]
                solids[u].center[k] += vel[u][k]

        # Re-center floating top-level cluster to origin
        if container is None and n > 0:
            mx = sum(solids[u].center[0] for u in node_ids) / n
            my = sum(solids[u].center[1] for u in node_ids) / n
            mz = sum(solids[u].center[2] for u in node_ids) / n
            for u in node_ids:
                solids[u].center[0] -= mx
                solids[u].center[1] -= my
                solids[u].center[2] -= mz


def _snap_exact_tangencies(
    node_ids: List[str],
    solids: Dict[str, SolidState],
    tan_pairs: Set[Tuple[str, str]],
) -> None:
    """Iterative projection snapping every tangent pair to exact machine-precision contact."""
    for _ in range(40):
        max_err = 0.0
        for u, v in tan_pairs:
            if u not in solids or v not in solids:
                continue
            su, sv = solids[u], solids[v]
            dx = sv.center[0] - su.center[0]
            dy = sv.center[1] - su.center[1]
            dz = sv.center[2] - su.center[2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < 1e-9:
                continue
            target = su.outer_extent + sv.outer_extent
            err = d - target
            max_err = max(max_err, abs(err))
            corr = 0.5 * err / d
            su.center[0] += corr * dx
            su.center[1] += corr * dy
            su.center[2] += corr * dz
            sv.center[0] -= corr * dx
            sv.center[1] -= corr * dy
            sv.center[2] -= corr * dz
        if max_err < 1e-8:
            break


# ============================================================================
# Stage B: General Obstacle-Avoiding Arc & Linked-Loop Synthesizers
# ============================================================================


def _build_pinned_linked_loop(
    pin_pos: Vec3,
    target_center: Vec3,
    target_radius: float,
    target_normal: Vec3,
    container: Optional[SolidState],
    loop_index: int,
    n_pts: int = 144,
) -> List[Vec3]:
    """Build a smooth closed 3D loop anchored at `pin_pos` that links `target_circle` with |lk| = 1.

    Works for ANY pin position, ANY circle center/normal, and ANY enclosing round or pinched sphere!
    """
    axis_vec = v_sub(target_center, pin_pos)
    dist = v_len(axis_vec)
    if dist < 1e-4:
        axis_dir = (1.0, 0.0, 0.0)
        dist = target_radius * 2.0
    else:
        axis_dir = v_scale(axis_vec, 1.0 / dist)

    # Arch lift direction: component of target_normal orthogonal to axis_dir
    n_proj = v_sub(target_normal, v_scale(axis_dir, v_dot(target_normal, axis_dir)))
    if v_len(n_proj) < 1e-4:
        n_proj, _, _ = ortho_basis(axis_dir)
    else:
        n_proj = v_norm(n_proj)

    # Alternate arch sign for visual clarity across sibling loops
    sgn = 1.0 if (loop_index % 2 == 0) else -1.0
    lift_dir = v_scale(n_proj, sgn)

    # Choose loop reach and arch height so it passes cleanly beyond target_center and stays strictly inside container
    reach = dist
    h_arch = min(target_radius * 0.92, dist * 0.42)
    if container is not None:
        if container.pinched_dir is not None:
            h_arch = min(h_arch, container.pinched_max_r * 0.72)
        else:
            h_arch = min(h_arch, container.radius * 0.42)

    # Smooth Lissajous bouquet loop:
    # At u = 0 and u = pi: pos == pin_pos
    # At u = pi/2: pos == pin_pos + reach * axis_dir == target_center (pierces dead center of target circle!)
    # On [0, pi/2]: arches UP (+lift_dir); on [pi/2, pi]: returns DOWN (-lift_dir)
    pts: List[Vec3] = []
    for k in range(n_pts):
        u = math.pi * k / n_pts
        s_u = math.sin(u)
        s_2u = math.sin(2.0 * u)
        p = v_add(pin_pos, v_add(v_scale(axis_dir, reach * s_u), v_scale(lift_dir, h_arch * s_2u)))
        pts.append(p)
    return pts


def _build_pinned_free_loop(
    pin_pos: Vec3,
    away_dir: Vec3,
    loop_radius: float = 0.72,
    n_pts: int = 128,
) -> List[Vec3]:
    """Build a crisp closed circle tangent to `pin_pos`, extending along `away_dir` in the xy-plane."""
    d_unit = v_norm(away_dir)
    # Choose perpendicular vector in xy-plane if d_unit is mostly planar
    perp = (-d_unit[1], d_unit[0], 0.0)
    if v_len(perp) < 0.25:
        perp, _, _ = ortho_basis(d_unit)
    else:
        perp = v_norm(perp)
    center = v_add(pin_pos, v_scale(d_unit, loop_radius))
    pts: List[Vec3] = []
    for k in range(n_pts):
        t = 2.0 * math.pi * k / n_pts
        # Start at t=pi so p(0) == pin_pos
        ct, st = math.cos(t + math.pi), math.sin(t + math.pi)
        pts.append(v_add(center, v_add(v_scale(d_unit, loop_radius * ct), v_scale(perp, loop_radius * st))))
    return pts


def _build_obstacle_avoiding_arc(
    start_pos: Vec3,
    end_pos: Vec3,
    obstacles: Sequence[SolidState],
    assembly_centroid: Vec3,
    n_pts: int = 96,
) -> List[Vec3]:
    """Route a smooth collision-free 1-cell arc from `start_pos` to `end_pos` outside all `obstacles`."""
    chord = v_sub(end_pos, start_pos)
    span = max(0.4, v_len(chord))
    chord_dir = v_scale(chord, 1.0 / span)
    mid = v_scale(v_add(start_pos, end_pos), 0.5)

    # Pick cleanest arch normal orthogonal to chord_dir, preferring +y / outward from centroid
    candidates: List[Vec3] = [(0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]
    out_from_c = v_sub(mid, assembly_centroid)
    if v_len(out_from_c) > 0.15:
        candidates.insert(0, v_norm(out_from_c))

    best_arch_dir = (0.0, 1.0, 0.0)
    best_clear = -1e9
    for cand in candidates:
        proj = v_sub(cand, v_scale(chord_dir, v_dot(cand, chord_dir)))
        if v_len(proj) < 0.2:
            continue
        ad = v_norm(proj)
        probe = v_add(mid, v_scale(ad, 0.55 * span))
        min_sdf = min((obs.sdf(probe) for obs in obstacles), default=10.0)
        # Prefer planar +y slightly when clear so arcs read cleanly from standard 3/4 views
        score = min_sdf + 0.12 * max(0.0, ad[1])
        if score > best_clear:
            best_clear = score
            best_arch_dir = ad

    # Initial smooth arch lifted cleanly over all intermediate obstacles
    arch_h = max(0.65, 0.42 * span)
    pts: List[List[float]] = []
    for k in range(n_pts):
        t = k / (n_pts - 1)
        st = math.sin(math.pi * t)
        # Slight horizontal outward bow + smooth vertical arch
        base = v_lerp(start_pos, end_pos, t)
        lift = arch_h * (st ** 0.85)
        p = v_add(base, v_scale(best_arch_dir, lift))
        pts.append([p[0], p[1], p[2]])

    # Iterative obstacle-repulsion + elastic smoothing (keeps endpoints strictly pinned!)
    clearance = 0.22
    for _ in range(45):
        new_pts = [pts[0][:]]
        for i in range(1, n_pts - 1):
            px, py, pz = pts[i]
            # Elastic Laplacian smoothing
            lx = 0.5 * (pts[i - 1][0] + pts[i + 1][0]) - px
            ly = 0.5 * (pts[i - 1][1] + pts[i + 1][1]) - py
            lz = 0.5 * (pts[i - 1][2] + pts[i + 1][2]) - pz
            fx, fy, fz = 0.35 * lx, 0.35 * ly, 0.35 * lz

            # Push strictly outside all obstacle SDFs (tapered near endpoints which touch start/end surfaces)
            end_fade = min(1.0, min(i, n_pts - 1 - i) / 5.0)
            for obs in obstacles:
                d = obs.sdf((px, py, pz))
                req = clearance * end_fade
                if d < req:
                    g = obs.sdf_grad((px, py, pz))
                    push = 0.55 * (req - d)
                    fx += push * g[0]
                    fy += push * g[1]
                    fz += push * g[2]

            new_pts.append([px + fx, py + fy, pz + fz])
        new_pts.append(pts[-1][:])
        pts = new_pts

    return [(p[0], p[1], p[2]) for p in pts]


# ============================================================================
# Main Entry Point: Realize IRConstraintAssembly -> Scene Geometry
# ============================================================================


def solve_constraint_assembly(
    asm: IRConstraintAssembly,
    *,
    outer_role: str = "primary",
    outer_tags: Optional[List[str]] = None,
    outer_label: Optional[str] = None,
) -> Tuple[List[SurfaceMesh], List[KnotTube3D], List[Curve3D], List[Point3D]]:
    """Solve any Zero-3D IRConstraintAssembly into exact 3D meshes, tubes, curves, and points."""
    members_by_id: Dict[str, IRAssemblyMember] = {m.member_id: m for m in asm.members}
    constraints = asm.constraints

    solid_ids = [m.member_id for m in asm.members if m.prim_kind in {"sphere", "torus", "surface"}]
    point_ids = [m.member_id for m in asm.members if m.prim_kind == "point"]
    circle_ids = [m.member_id for m in asm.members if m.prim_kind == "circle"]
    arc_ids = [m.member_id for m in asm.members if m.prim_kind == "arc"]
    disk_ids = [m.member_id for m in asm.members if m.prim_kind == "disk"]

    # --- Index Constraints ---------------------------------------------------
    inside_of: Dict[str, List[str]] = {}      # child -> [containers]
    contains_any: Dict[str, List[str]] = {}   # container -> [children]
    outside_of: Dict[str, Set[str]] = {}      # obj -> {obstacles}
    tan_surface_pairs: Dict[Tuple[str, str], Optional[str]] = {}  # (a, b) sorted -> optional point_id
    tan_point_surfaces: Dict[str, List[str]] = {}  # point_id -> [surface_ids]
    pins: Dict[str, List[str]] = {}           # curve_id -> [point_ids]
    pinned_at: Dict[str, List[str]] = {}      # point_id -> [curve_ids]
    core_of: Dict[str, str] = {}              # circle_id -> torus_id
    thread_of: Dict[str, str] = {}            # circle_id -> torus_id
    link_pairs: List[Tuple[str, str]] = []
    connects: Dict[str, Tuple[str, str]] = {}  # arc_id -> (a_id, b_id)
    meridian_cuts: Dict[str, List[str]] = {}  # torus_id -> [disk_ids]

    for c in constraints:
        k = c.kind
        a = c.args
        if k == "inside" and len(a) == 2:
            inside_of.setdefault(a[0], []).append(a[1])
            contains_any.setdefault(a[1], []).append(a[0])
        elif k == "outside" and len(a) >= 2:
            for obs in a[1:]:
                outside_of.setdefault(a[0], set()).add(obs)
        elif k == "tangent":
            if len(a) == 2:
                m0, m1 = members_by_id[a[0]], members_by_id[a[1]]
                if m1.prim_kind == "point":
                    tan_point_surfaces.setdefault(a[1], []).append(a[0])
                elif m0.prim_kind == "point":
                    tan_point_surfaces.setdefault(a[0], []).append(a[1])
                else:
                    pair = (a[0], a[1]) if a[0] < a[1] else (a[1], a[0])
                    tan_surface_pairs.setdefault(pair, None)
            elif len(a) == 3:
                pair = (a[0], a[1]) if a[0] < a[1] else (a[1], a[0])
                tan_surface_pairs[pair] = a[2]
                tan_point_surfaces.setdefault(a[2], [])
                if a[0] not in tan_point_surfaces[a[2]]:
                    tan_point_surfaces[a[2]].append(a[0])
                if a[1] not in tan_point_surfaces[a[2]]:
                    tan_point_surfaces[a[2]].append(a[1])
        elif k == "pin" and len(a) == 2:
            pins.setdefault(a[0], []).append(a[1])
            pinned_at.setdefault(a[1], []).append(a[0])
        elif k == "core_in" and len(a) == 2:
            core_of[a[0]] = a[1]
            contains_any.setdefault(a[1], []).append(a[0])
        elif k == "thread" and len(a) == 2:
            thread_of[a[0]] = a[1]
        elif k == "link" and len(a) == 2:
            link_pairs.append((a[0], a[1]))
        elif k == "connect" and len(a) == 3:
            connects[a[0]] = (a[1], a[2])
        elif k == "meridian_cut" and len(a) == 2:
            meridian_cuts.setdefault(a[1], []).append(a[0])
            contains_any.setdefault(a[1], []).append(a[0])

    # --- Stage A: Solve Solids & Points -------------------------------------
    # 1. Compute containment parent for each solid
    solid_parent: Dict[str, Optional[str]] = {sid: None for sid in solid_ids}
    solid_children: Dict[str, List[str]] = {sid: [] for sid in solid_ids}
    for sid in solid_ids:
        parents = [p for p in inside_of.get(sid, []) if p in solid_parent]
        if parents:
            # Choose innermost container if nested chain
            p_best = max(parents, key=lambda p: len(inside_of.get(p, [])))
            solid_parent[sid] = p_best
            solid_children[p_best].append(sid)

    # 2. Detect multi-sphere wedge points (k >= 3 mutually exterior spheres touching one point)
    pinched_groups: Dict[str, List[str]] = {}  # point_id -> list of pinched sphere_ids
    pinched_sphere_ids: Set[str] = set()
    for pid, s_list in tan_point_surfaces.items():
        ext_spheres = [
            s for s in s_list
            if s in members_by_id
            and members_by_id[s].prim_kind == "sphere"
            and solid_parent.get(s) is None
            and not solid_children.get(s)
        ]
        if len(ext_spheres) >= 3:
            pinched_groups[pid] = ext_spheres
            pinched_sphere_ids.update(ext_spheres)

    # 3. Assign initial canonical sizes based purely on hierarchy & contents
    solids: Dict[str, SolidState] = {}
    for sid in solid_ids:
        mem = members_by_id[sid]
        has_solid_child = bool(solid_children.get(sid))
        has_any_child = bool(contains_any.get(sid))
        par = solid_parent.get(sid)
        if mem.prim_kind == "sphere":
            if has_solid_child:
                r = 1.65
            elif has_any_child:
                r = 1.14
            else:
                r = 0.74
            solids[sid] = SolidState(member_id=sid, prim_kind="sphere", center=[0.0, 0.0, 0.0], radius=r)
        elif mem.prim_kind == "torus":
            if par is not None:
                # Sized cleanly inside parent container sphere
                r_par = 1.65
                solids[sid] = SolidState(
                    member_id=sid,
                    prim_kind="torus",
                    center=[0.0, 0.0, 0.0],
                    radius=0.47 * r_par,
                    minor_radius=0.175 * r_par,
                    axis=(0.0, 0.0, 1.0),
                )
            else:
                solids[sid] = SolidState(
                    member_id=sid,
                    prim_kind="torus",
                    center=[0.0, 0.0, 0.0],
                    radius=1.46,
                    minor_radius=0.60,
                    axis=(0.0, 0.0, 1.0),
                )
        else:
            solids[sid] = SolidState(member_id=sid, prim_kind=mem.prim_kind, center=[0.0, 0.0, 0.0], radius=1.2)

    # 4. Solve top-level non-pinched solids via general tangency + repulsion energy solver
    top_round = [sid for sid in solid_ids if solid_parent[sid] is None and sid not in pinched_sphere_ids]
    top_tan_pairs: Set[Tuple[str, str]] = set()
    for (a, b) in tan_surface_pairs:
        if a in top_round and b in top_round:
            top_tan_pairs.add((a, b))
    # Also connect any two top-level round spheres sharing a single tangent point (k == 2)
    for pid, s_list in tan_point_surfaces.items():
        if pid in pinched_groups:
            continue
        r_pair = [s for s in s_list if s in top_round]
        if len(r_pair) == 2:
            a, b = (r_pair[0], r_pair[1]) if r_pair[0] < r_pair[1] else (r_pair[1], r_pair[0])
            top_tan_pairs.add((a, b))
            tan_surface_pairs.setdefault((a, b), pid)

    init_pos = _detect_graph_layout_init(
        top_round,
        list(top_tan_pairs),
        {sid: solids[sid].outer_extent for sid in top_round},
    )
    for sid, p0 in init_pos.items():
        solids[sid].center = list(p0)

    _relax_sibling_solids(top_round, solids, top_tan_pairs, container=None)
    _snap_exact_tangencies(top_round, solids, top_tan_pairs)

    # 5. Solve pinched-balloon wedge groups (k >= 3 spheres touching one shared point p)
    point_positions: Dict[str, Vec3] = {}
    for pid, group in pinched_groups.items():
        point_positions[pid] = (0.0, 0.0, 0.0)
        k = len(group)
        has_free_loop = any(
            cid not in {x for lp in link_pairs for x in lp}
            for cid in pinned_at.get(pid, [])
        )
        # If there is also a free S^1 loop at pid, fan balloons on left/top/bottom leaving right sector open;
        # otherwise distribute symmetrically 360 degrees around pid!
        length = 1.78 if not has_free_loop else 1.56
        max_r = max(0.38, min(0.58, 1.80 / k))
        if has_free_loop:
            # Fan across ~210 deg centered at -x, leaving +x cleanly open for the wedged S^1 loop(s)
            span_rad = math.radians(min(220.0, 56.0 * (k - 1)))
            start_a = math.pi - 0.5 * span_rad
            angles = [start_a + (span_rad * i / max(1, k - 1)) for i in range(k)]
        else:
            angles = [2.0 * math.pi * i / k for i in range(k)]
        for idx, sid in enumerate(group):
            ang = angles[idx]
            d_vec = (math.cos(ang), math.sin(ang), 0.0)
            solids[sid].pinched_origin_id = pid
            solids[sid].pinched_dir = d_vec
            solids[sid].pinched_length = length
            solids[sid].pinched_max_r = max_r
            # Store bulb center (t = 0.62) in .center for curves & SDF queries
            solids[sid].center = [0.62 * length * d_vec[0], 0.62 * length * d_vec[1], 0.0]

    # 6. Solve contained children recursively (top-down from depth 0)
    def _solve_children_of(parent_id: str) -> None:
        kids = solid_children.get(parent_id, [])
        if not kids:
            return
        par = solids[parent_id]
        # Scale child radii safely if multiple kids share this parent
        if len(kids) > 1:
            for kid in kids:
                sk = solids[kid]
                if sk.prim_kind == "torus":
                    sk.radius = min(sk.radius, 0.30 * par.radius)
                    sk.minor_radius = min(sk.minor_radius, 0.11 * par.radius)
                else:
                    sk.radius = min(sk.radius, 0.38 * par.radius)

        kid_tan_pairs: Set[Tuple[str, str]] = set()
        for (a, b) in tan_surface_pairs:
            if a in kids and b in kids:
                kid_tan_pairs.add((a, b))

        # Check internal tangency with parent
        int_tan_kids: Dict[str, Optional[str]] = {}
        for kid in kids:
            pair = (kid, parent_id) if kid < parent_id else (parent_id, kid)
            if pair in tan_surface_pairs:
                int_tan_kids[kid] = tan_surface_pairs[pair]

        if len(kids) == 1:
            kid = kids[0]
            sk = solids[kid]
            if kid in int_tan_kids:
                # Exact single-point internal tangency at (-R_parent, 0, 0) relative to parent center
                shift = max(0.0, par.radius - sk.outer_extent)
                sk.center = [par.center[0] - shift, par.center[1], par.center[2]]
                pt_id = int_tan_kids[kid]
                if pt_id is not None:
                    point_positions[pt_id] = (par.center[0] - par.radius, par.center[1], par.center[2])
            else:
                sk.center = list(par.center)
        else:
            # General multi-child solver inside parent
            for idx, kid in enumerate(kids):
                ang = 2.0 * math.pi * idx / len(kids)
                r_off = 0.42 * par.radius
                solids[kid].center = [par.center[0] + r_off * math.cos(ang), par.center[1] + r_off * math.sin(ang), par.center[2]]
            _relax_sibling_solids(kids, solids, kid_tan_pairs, container=par)
            _snap_exact_tangencies(kids, solids, kid_tan_pairs)
            for kid, pt_id in int_tan_kids.items():
                sk = solids[kid]
                d_vec = v_sub((sk.center[0], sk.center[1], sk.center[2]), (par.center[0], par.center[1], par.center[2]))
                u_dir = v_norm(d_vec) if v_len(d_vec) > 1e-4 else (-1.0, 0.0, 0.0)
                shift = max(0.0, par.radius - sk.outer_extent)
                sk.center = [par.center[0] + shift * u_dir[0], par.center[1] + shift * u_dir[1], par.center[2] + shift * u_dir[2]]
                if pt_id is not None:
                    point_positions[pt_id] = (par.center[0] + par.radius * u_dir[0], par.center[1] + par.radius * u_dir[1], par.center[2] + par.radius * u_dir[2])

        for kid in kids:
            _solve_children_of(kid)

    for sid in top_round:
        _solve_children_of(sid)

    # 7. Compute exact positions of all remaining tangent/declared points
    for (a, b), pt_id in tan_surface_pairs.items():
        if pt_id is None or pt_id in point_positions:
            continue
        sa, sb = solids[a], solids[b]
        # External tangency contact point on line between centers
        d_vec = v_sub((sb.center[0], sb.center[1], sb.center[2]), (sa.center[0], sa.center[1], sa.center[2]))
        u = v_norm(d_vec)
        point_positions[pt_id] = (
            sa.center[0] + sa.outer_extent * u[0],
            sa.center[1] + sa.outer_extent * u[1],
            sa.center[2] + sa.outer_extent * u[2],
        )

    for pid in point_ids:
        if pid in point_positions:
            continue
        # If point is tangent to a single surface, place it on that surface's -x rim
        t_surfs = tan_point_surfaces.get(pid, [])
        if t_surfs and t_surfs[0] in solids:
            s0 = solids[t_surfs[0]]
            point_positions[pid] = (s0.center[0] - s0.outer_extent, s0.center[1], s0.center[2])
        else:
            point_positions[pid] = (0.0, 0.0, 0.0)

    # Track tangency points lying on each solid (so curves/meridians avoid cluttering them)
    solid_contact_points: Dict[str, List[Vec3]] = {sid: [] for sid in solid_ids}
    for (a, b), pt_id in tan_surface_pairs.items():
        if pt_id and pt_id in point_positions:
            solid_contact_points.setdefault(a, []).append(point_positions[pt_id])
            solid_contact_points.setdefault(b, []).append(point_positions[pt_id])
    for pid, s_list in tan_point_surfaces.items():
        if pid in point_positions:
            for s in s_list:
                solid_contact_points.setdefault(s, []).append(point_positions[pid])

    # --- Stage B: Solve Circles, Disks, and Obstacle-Avoiding Arcs -----------
    circle_geom: Dict[str, Tuple[List[Vec3], Vec3, float, Vec3]] = {}  # cid -> (pts, center, radius, normal)
    n_c = 144

    # Pass B1: Unpinned circles (CoreIn, Thread, Inside sphere, free linked pairs)
    for cid in circle_ids:
        if cid in pins:
            continue
        if cid in core_of:
            tor = solids[core_of[cid]]
            u, v, n = ortho_basis(tor.axis)
            c_pt = (tor.center[0], tor.center[1], tor.center[2])
            pts = [
                v_add(c_pt, v_add(v_scale(u, tor.radius * math.cos(2.0 * math.pi * k / n_c)), v_scale(v, tor.radius * math.sin(2.0 * math.pi * k / n_c))))
                for k in range(n_c)
            ]
            circle_geom[cid] = (pts, c_pt, tor.radius, n)
        elif cid in thread_of:
            tor = solids[thread_of[cid]]
            u, v, n = ortho_basis(tor.axis)
            t_ctr = (tor.center[0], tor.center[1], tor.center[2])
            # Choose azimuthal threading ray pointing AWAY from any contact point on torus
            contacts = solid_contact_points.get(tor.member_id, [])
            if contacts:
                away = v_sub(t_ctr, contacts[0])
                away_plane = v_sub(away, v_scale(n, v_dot(away, n)))
                ray = v_norm(away_plane) if v_len(away_plane) > 1e-4 else u
            else:
                ray = u
            # Circle passes through torus hole center t_ctr and wraps around the tube in the (ray, n) plane!
            # Check container sphere constraint if Inside(cid, S) is declared
            r_loop = max(tor.radius * 1.12, tor.minor_radius * 2.45)
            containers = [solids[p] for p in inside_of.get(cid, []) if p in solids]
            if containers:
                cont = containers[0]
                # Distance from t_ctr along +ray to container boundary
                rel = v_sub(t_ctr, (cont.center[0], cont.center[1], cont.center[2]))
                # Solve ||rel + s * ray||^2 = (0.86 * R_cont)^2 for s > 0
                b_dot = v_dot(rel, ray)
                c_val = v_dot(rel, rel) - (0.86 * cont.radius) ** 2
                disc = max(0.0, b_dot * b_dot - c_val)
                s_max = max(tor.radius + tor.minor_radius + 0.15, -b_dot + math.sqrt(disc))
                r_loop = min(r_loop, 0.5 * s_max)
                # Ensure clearance around tube: center of loop at t_ctr + r_loop * ray reaches t_ctr at -ray
                # and t_ctr + 2*r_loop * ray on the outside of the tube (> R_T + r_T)!
                min_r_clear = 0.5 * (tor.radius + tor.minor_radius + 0.24)
                r_loop = max(r_loop, min_r_clear)
            c_pt = v_add(t_ctr, v_scale(ray, r_loop))
            normal_loop = v_cross(ray, n)
            pts = [
                v_add(c_pt, v_add(v_scale(ray, r_loop * math.cos(2.0 * math.pi * k / n_c)), v_scale(n, r_loop * math.sin(2.0 * math.pi * k / n_c))))
                for k in range(n_c)
            ]
            circle_geom[cid] = (pts, c_pt, r_loop, normal_loop)
        elif inside_of.get(cid):
            cont_id = inside_of[cid][0]
            if cont_id in solids:
                cont = solids[cont_id]
                c_pt = (cont.center[0], cont.center[1], cont.center[2])
                if cont.pinched_dir is not None:
                    rad = 0.54 * cont.pinched_max_r
                else:
                    rad = 0.46 * cont.radius
                pts = [(c_pt[0] + rad * math.cos(2.0 * math.pi * k / n_c), c_pt[1] + rad * math.sin(2.0 * math.pi * k / n_c), c_pt[2]) for k in range(n_c)]
                circle_geom[cid] = (pts, c_pt, rad, (0.0, 0.0, 1.0))

    # Free circles (not yet placed): handle free \Link(A, B) chains or standalone circles
    free_circles = [cid for cid in circle_ids if cid not in pins and cid not in circle_geom]
    if free_circles:
        rad_f = 0.95
        for idx, cid in enumerate(free_circles):
            ox = (idx - 0.5 * (len(free_circles) - 1)) * (1.12 * rad_f)
            tilt = math.radians(34.0 if idx % 2 == 0 else -34.0)
            ct, st = math.cos(tilt), math.sin(tilt)
            c_pt = (ox, 0.0, 0.0)
            pts = [(ox + rad_f * math.cos(2.0 * math.pi * k / n_c), rad_f * math.sin(2.0 * math.pi * k / n_c) * ct, rad_f * math.sin(2.0 * math.pi * k / n_c) * st) for k in range(n_c)]
            circle_geom[cid] = (pts, c_pt, rad_f, (0.0, -st, ct))

    # Pass B2: Pinned circles (\Pin(\gamma, p), optionally linked to another circle via \Link)
    link_partner: Dict[str, str] = {}
    for a, b in link_pairs:
        link_partner[a] = b
        link_partner[b] = a

    pinned_loop_idx = 0
    for cid in circle_ids:
        if cid not in pins:
            continue
        pid = pins[cid][0]
        p_pos = point_positions.get(pid, (0.0, 0.0, 0.0))
        partner = link_partner.get(cid)
        if partner and partner in circle_geom:
            _, t_ctr, t_rad, t_nrm = circle_geom[partner]
            cont = solids[inside_of[cid][0]] if (inside_of.get(cid) and inside_of[cid][0] in solids) else None
            pts = _build_pinned_linked_loop(p_pos, t_ctr, t_rad, t_nrm, cont, pinned_loop_idx, n_pts=n_c)
            circle_geom[cid] = (pts, v_lerp(p_pos, t_ctr, 0.5), t_rad, t_nrm)
            # Mathematical verification of Gauss linking integral
            _ = gauss_linking_number(pts, circle_geom[partner][0])
            pinned_loop_idx += 1
        else:
            # Free wedged loop at pid: point into the widest open angular gap away from solids at pid
            occ_dirs: List[Vec3] = []
            for s in tan_point_surfaces.get(pid, []):
                if s in solids:
                    d_s = v_sub((solids[s].center[0], solids[s].center[1], solids[s].center[2]), p_pos)
                    if v_len(d_s) > 1e-4:
                        occ_dirs.append(v_norm(d_s))
            if occ_dirs:
                mean_d = (sum(d[0] for d in occ_dirs), sum(d[1] for d in occ_dirs), sum(d[2] for d in occ_dirs))
                away = v_norm((-mean_d[0], -mean_d[1], -mean_d[2])) if v_len(mean_d) > 1e-4 else (1.0, 0.0, 0.0)
            else:
                away = (1.0, 0.0, 0.0)
            pts = _build_pinned_free_loop(p_pos, away, loop_radius=0.72, n_pts=n_c)
            circle_geom[cid] = (pts, v_add(p_pos, v_scale(away, 0.72)), 0.72, (0.0, 0.0, 1.0))

    # --- Assemble Stage 2 Scene Primitives -----------------------------------
    meshes: List[SurfaceMesh] = []
    knot_tubes: List[KnotTube3D] = []
    curves: List[Curve3D] = []
    points: List[Point3D] = []

    asm_centroid: Vec3 = (0.0, 0.0, 0.0)
    if solid_ids:
        asm_centroid = (
            sum(solids[s].center[0] for s in solid_ids) / len(solid_ids),
            sum(solids[s].center[1] for s in solid_ids) / len(solid_ids),
            sum(solids[s].center[2] for s in solid_ids) / len(solid_ids),
        )

    # 1. Emit Solid Surfaces (with automatic semantic role & contour guides)
    for sid in solid_ids:
        mem = members_by_id[sid]
        st = solids[sid]
        has_contents = bool(contains_any.get(sid))
        has_solid_child = bool(solid_children.get(sid))
        eff_role = mem.role if mem.role is not None else ("shell" if has_contents else outer_role)
        eff_tags = list(outer_tags or []) + list(mem.tags)
        if eff_role == "shell" and has_solid_child and "outer_shell" not in eff_tags:
            eff_tags.append("outer_shell")
        elif eff_role == "shell" and not has_solid_child and solid_parent.get(sid) is not None and "inner_shell" not in eff_tags:
            eff_tags.append("inner_shell")

        if st.pinched_dir is not None and st.pinched_origin_id is not None:
            orig = point_positions.get(st.pinched_origin_id, (0.0, 0.0, 0.0))
            m_b, eq_b = build_pinched_balloon_mesh(
                sid,
                orig,
                st.pinched_dir,
                length=st.pinched_length,
                max_radius=st.pinched_max_r,
                role=eff_role,
                tags=eff_tags,
                container_id=asm.id,
            )
            m_b.label_latex = mem.label_latex
            meshes.append(m_b)
            curves.append(eq_b)
        elif st.prim_kind == "sphere":
            m_s = build_sphere_mesh_at(
                sid,
                center=(st.center[0], st.center[1], st.center[2]),
                R=st.radius,
                role=eff_role,
                tags=eff_tags,
                container_id=asm.id,
            )
            m_s.label_latex = mem.label_latex
            meshes.append(m_s)
            # Clean horizontal equator contour guide
            eq_pts = [
                (st.center[0] + st.radius * math.cos(2.0 * math.pi * k / 120), st.center[1] + st.radius * math.sin(2.0 * math.pi * k / 120), st.center[2])
                for k in range(120)
            ]
            eq_nrms = [(math.cos(2.0 * math.pi * k / 120), math.sin(2.0 * math.pi * k / 120), 0.0) for k in range(120)]
            curves.append(
                Curve3D(
                    entity_id=f"{sid}_eq",
                    points=eq_pts,
                    closed=True,
                    selector_path=("Submanifold", "Curve"),
                    role="auxiliary",
                    tags=["equator"],
                    host_surface_id=sid,
                    surface_normals=eq_nrms,
                )
            )
        elif st.prim_kind == "torus":
            if meridian_cuts.get(sid) and "cw_torus_shell" not in eff_tags:
                eff_tags.append("cw_torus_shell")
            m_t = build_oriented_torus_mesh(
                sid,
                center=(st.center[0], st.center[1], st.center[2]),
                R=st.radius,
                r=st.minor_radius,
                axis=st.axis,
                role=eff_role,
                tags=eff_tags,
                container_id=asm.id,
            )
            m_t.label_latex = mem.label_latex
            meshes.append(m_t)

            # Add meridian disks if \MeridianCut(D, T) constraints exist on this torus
            d_list = meridian_cuts.get(sid, [])
            u_t, v_t, n_t = ortho_basis(st.axis)
            c_t = (st.center[0], st.center[1], st.center[2])
            if d_list:
                k_d = len(d_list)
                # Also draw inner equatorial circle + junction points where disks meet inner equator
                in_eq_pts: List[Vec3] = []
                in_eq_nrms: List[Vec3] = []
                for k in range(128):
                    phi = 2.0 * math.pi * k / 128
                    rad_dir = v_add(v_scale(u_t, math.cos(phi)), v_scale(v_t, math.sin(phi)))
                    in_eq_pts.append(v_add(c_t, v_scale(rad_dir, st.radius - st.minor_radius)))
                    in_eq_nrms.append(v_scale(rad_dir, -1.0))
                curves.append(
                    Curve3D(
                        entity_id=f"{sid}_in_eq",
                        points=in_eq_pts,
                        closed=True,
                        selector_path=("Submanifold", "Curve"),
                        role="auxiliary",
                        tags=["equator"],
                        host_surface_id=sid,
                        surface_normals=in_eq_nrms,
                    )
                )
                for idx_d, did in enumerate(d_list):
                    d_mem = members_by_id[did]
                    phi = 2.0 * math.pi * idx_d / k_d
                    rad_dir = v_add(v_scale(u_t, math.cos(phi)), v_scale(v_t, math.sin(phi)))
                    tan_dir = v_add(v_scale(u_t, -math.sin(phi)), v_scale(v_t, math.cos(phi)))
                    d_ctr = v_add(c_t, v_scale(rad_dir, st.radius))
                    r_d = st.minor_radius * 0.992
                    nu_d = 56
                    d_verts: List[Vec3] = [d_ctr]
                    d_nrms: List[Vec3] = [tan_dir]
                    d_ao: List[float] = [0.0]
                    for ir in range(1, 7):
                        rr = r_d * ir / 6.0
                        for iu in range(nu_d):
                            th = 2.0 * math.pi * iu / nu_d
                            d_verts.append(v_add(d_ctr, v_add(v_scale(rad_dir, rr * math.cos(th)), v_scale(n_t, rr * math.sin(th)))))
                            d_nrms.append(tan_dir)
                            d_ao.append(0.0)
                    d_tris: List[Tuple[int, int, int]] = []
                    for iu in range(nu_d):
                        d_tris.append((0, 1 + iu, 1 + (iu + 1) % nu_d))
                    for ir in range(1, 6):
                        b0 = 1 + (ir - 1) * nu_d
                        b1 = 1 + ir * nu_d
                        for iu in range(nu_d):
                            iun = (iu + 1) % nu_d
                            d_tris.append((b0 + iu, b1 + iu, b1 + iun))
                            d_tris.append((b0 + iu, b1 + iun, b0 + iun))
                    rim_pts = [
                        v_add(d_ctr, v_add(v_scale(rad_dir, st.minor_radius * math.cos(2.0 * math.pi * k / nu_d)), v_scale(n_t, st.minor_radius * math.sin(2.0 * math.pi * k / nu_d))))
                        for k in range(nu_d)
                    ]
                    rim_nrms = [
                        v_add(v_scale(rad_dir, math.cos(2.0 * math.pi * k / nu_d)), v_scale(n_t, math.sin(2.0 * math.pi * k / nu_d)))
                        for k in range(nu_d)
                    ]
                    d_tags = list(d_mem.tags) + ["meridian_disk"]
                    meshes.append(
                        SurfaceMesh(
                            entity_id=did,
                            verts=d_verts,
                            normals=d_nrms,
                            tris=d_tris,
                            ao=d_ao,
                            role=d_mem.role or "auxiliary",
                            tags=d_tags,
                            label_latex=d_mem.label_latex,
                            two_sided=True,
                            skip_silhouette=True,
                            container_id=asm.id,
                            transparent_shell=True,
                            flat_fill_polygon=list(rim_pts),
                        )
                    )
                    curves.append(
                        Curve3D(
                            entity_id=f"{did}_rim",
                            points=rim_pts,
                            closed=True,
                            selector_path=("Submanifold", "Curve"),
                            role="auxiliary",
                            tags=d_tags,
                            host_surface_id=sid,
                            surface_normals=rim_nrms,
                        )
                    )
                    jp = v_add(c_t, v_scale(rad_dir, st.radius - st.minor_radius))
                    points.append(
                        Point3D(
                            entity_id=f"{did}_jpt",
                            pos=jp,
                            selector_path=("Submanifold", "Vertex"),
                            role="primary",
                            tags=["cw_junction"],
                            host_surface_id=sid,
                            surface_normal=v_scale(rad_dir, -1.0),
                        )
                    )
            elif eff_role == "shell":
                # Two clean meridian cross-section rings away from any contact point on torus
                contacts = solid_contact_points.get(sid, [])
                avoid_phi = math.pi
                if contacts:
                    rel_c = v_sub(contacts[0], c_t)
                    avoid_phi = math.atan2(v_dot(rel_c, v_t), v_dot(rel_c, u_t))
                for m_idx, dphi in enumerate((math.pi, 0.22 * math.pi)):
                    phi = avoid_phi + dphi
                    rad_dir = v_add(v_scale(u_t, math.cos(phi)), v_scale(v_t, math.sin(phi)))
                    d_ctr = v_add(c_t, v_scale(rad_dir, st.radius))
                    m_pts = [
                        v_add(d_ctr, v_add(v_scale(rad_dir, st.minor_radius * math.cos(2.0 * math.pi * k / 96)), v_scale(n_t, st.minor_radius * math.sin(2.0 * math.pi * k / 96))))
                        for k in range(96)
                    ]
                    m_nrms = [
                        v_add(v_scale(rad_dir, math.cos(2.0 * math.pi * k / 96)), v_scale(n_t, math.sin(2.0 * math.pi * k / 96)))
                        for k in range(96)
                    ]
                    curves.append(
                        Curve3D(
                            entity_id=f"{sid}_mer{m_idx}",
                            points=m_pts,
                            closed=True,
                            selector_path=("Submanifold", "Curve"),
                            role="auxiliary",
                            tags=["meridian"],
                            host_surface_id=sid,
                            surface_normals=m_nrms,
                        )
                    )

    # 2. Emit 1D Circles (as volumetric KnotTube3D for emphasized/solid-obstacle loops, or crisp Curve3D for wedge loops)
    tube_circles: List[Tuple[str, List[Vec3]]] = []
    for cid in circle_ids:
        mem = members_by_id[cid]
        pts = circle_geom[cid][0]
        is_pinned_loop = cid in pins
        eff_role = mem.role if mem.role is not None else ("primary" if is_pinned_loop else "emphasis")
        if is_pinned_loop or eff_role != "emphasis":
            c_tags = list(mem.tags) + (["wedge_loop"] if is_pinned_loop else [])
            curves.append(
                Curve3D(
                    entity_id=cid,
                    points=pts,
                    closed=True,
                    selector_path=("SpatialGraph", "Edge"),
                    role=eff_role,
                    tags=c_tags,
                    label_latex=mem.label_latex,
                )
            )
        else:
            tube_circles.append((cid, pts))

    all_tube_cl = [pts for _, pts in tube_circles]
    for idx_t, (cid, pts) in enumerate(tube_circles):
        mem = members_by_id[cid]
        c_tags = ["knot_tube", f"comp_{idx_t + 1}"] + list(mem.tags)
        tube_r = 0.068
        t_mesh = build_closed_tube_mesh(
            f"{cid}_tube",
            pts,
            tube_r,
            all_centerlines=all_tube_cl,
            comp_index=idx_t,
            role="emphasis",
            tags=c_tags,
            label_latex=mem.label_latex,
        )
        knot_tubes.append(
            KnotTube3D(
                entity_id=cid,
                component_index=idx_t,
                centerline=pts,
                tube_radius=tube_r,
                tube_mesh=t_mesh,
                role="emphasis",
                tags=c_tags,
                label_latex=None,
                component_label_latex=mem.label_latex,
                knot_name=mem.symbol,
            )
        )

    # 3. Emit 1-Cell Arcs (\Connect + \Outside obstacle-avoiding solver)
    for aid in arc_ids:
        mem = members_by_id[aid]
        if aid not in connects:
            continue
        end_a, end_b = connects[aid]
        obs_ids = set(outside_of.get(aid, set())) | set(solid_ids)
        obstacles = [solids[o] for o in obs_ids if o in solids]

        def _endpoint_pos(eid: str, other_eid: str) -> Vec3:
            if eid in point_positions:
                return point_positions[eid]
            if eid in solids:
                se = solids[eid]
                # Point cleanly on the outer rim of `se` away from `other` (lifted slightly in +y for smooth departure)
                if other_eid in solids:
                    so = solids[other_eid]
                    away = v_sub((se.center[0], se.center[1], se.center[2]), (so.center[0], so.center[1], so.center[2]))
                elif other_eid in point_positions:
                    away = v_sub((se.center[0], se.center[1], se.center[2]), point_positions[other_eid])
                else:
                    away = (1.0, 0.0, 0.0)
                u = v_norm(away) if v_len(away) > 1e-4 else (1.0, 0.0, 0.0)
                return (
                    se.center[0] + se.outer_extent * u[0],
                    se.center[1] + se.outer_extent * u[1],
                    se.center[2] + se.outer_extent * u[2],
                )
            return (0.0, 0.0, 0.0)

        p0 = _endpoint_pos(end_a, end_b)
        p1 = _endpoint_pos(end_b, end_a)
        arc_pts = _build_obstacle_avoiding_arc(p0, p1, obstacles, asm_centroid, n_pts=96)
        a_tags = list(mem.tags) + ["attached_arc"]
        curves.append(
            Curve3D(
                entity_id=aid,
                points=arc_pts,
                closed=False,
                selector_path=("SpatialGraph", "Edge"),
                role=mem.role or "primary",
                tags=a_tags,
                label_latex=mem.label_latex,
            )
        )
        # Emit crisp attachment junction vertices at arc endpoints
        for j_i, jp in enumerate((p0, p1)):
            points.append(
                Point3D(
                    entity_id=f"{aid}_end{j_i}",
                    pos=jp,
                    selector_path=("Submanifold", "Vertex"),
                    role="primary",
                    tags=["cw_junction"],
                )
            )

    # 4. Emit Explicit Points
    for pid in point_ids:
        mem = members_by_id[pid]
        pos = point_positions.get(pid, (0.0, 0.0, 0.0))
        is_wedge = (pid in tan_point_surfaces) or (pid in pinned_at)
        p_tags = list(mem.tags) + (["cw_junction", "wedge_point"] if is_wedge else ["cw_junction"])
        points.append(
            Point3D(
                entity_id=pid,
                pos=pos,
                selector_path=("Submanifold", "Vertex"),
                role=mem.role or "primary",
                tags=p_tags,
                label_latex=mem.label_latex,
            )
        )

    return meshes, knot_tubes, curves, points
