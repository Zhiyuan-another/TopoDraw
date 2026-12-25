"""Stage 2: General Geometric Realization Engine for TopoDraw v2.0 (Route A).

Zero case-specific templates or knot/link catalogs. Combines 6 orthogonal general engines:
  1. Analytic surfaces & C^2 SDF genus-g handlebodies with Dehn twist / geodesic curves
  2. General Graph-to-Surface Handlebody & Covering Space Engine (graph_surface.py)
  3. Declarative Spatial-Topological Constraint Solver (constraint_solver.py)
  4. CW-Like Cellular Building-Block Realization Engine (cell_solver.py)
  5. General 3D Torus Knots/Links & Arbitrary Artin Braid Closures + Möller SelfInt
  6. Geometry-Driven Auto-Camera Energy Optimizer
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .cell_solver import solve_cell_complex
from .constraint_solver import solve_constraint_assembly
from .graph_surface import (
    HandleGraphField,
    build_handle_graph_surface_mesh,
    extract_edge_meridian_loops,
)
from .ir import (
    HandleGraphSpec,
    IRBraid,
    IRCellComplex,
    IRConstraintAssembly,
    IRCurveOnSurface,
    IRKnotLink,
    IRPanel,
    IRPanelItem,
    IRPlanarDiagram,
    IRProgram,
    IRRealization,
    IRSkeletonView,
    IRSpatialGraph,
    IRSubSkeleton,
    IRSurface,
    IRTriangulation,
)
from .mesh_ops import extract_mesh_self_intersections
from .scene_types import (
    BraidDiagram2D,
    Curve3D,
    FacePatch3D,
    FundamentalPolygon2D,
    KnotTube3D,
    PanelScene,
    PlanarCrossing2D,
    PlanarDiagram2D,
    Point3D,
    PolygonEdge2D,
    SurfaceMesh,
    Vec2,
    Vec3,
    build_closed_tube_mesh,
    build_sphere_mesh_at,
    v_add,
    v_cross,
    v_dot,
    v_len,
    v_lerp,
    v_norm,
    v_scale,
    v_sub,
)

TORUS_R = 1.48
TORUS_r = 0.62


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

# ============================================================================
# 4C. General 3D Artin Braid Closure & Composite Knot Engine (Zero Catalogs!)
# ============================================================================


def _smoothstep5(u: float) -> float:
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def _relax_3d_link_curves(
    curves: List[List[Vec3]],
    min_clearance: float = 0.28,
    iterations: int = 12,
) -> List[List[Vec3]]:
    """Gentle 3D curve fairness + short-range ropelength repulsion preserving isotopy class."""
    cur = [[list(p) for p in c] for c in curves]
    c_clear2 = min_clearance * min_clearance
    for _ in range(iterations):
        nxt: List[List[List[float]]] = []
        for ci, pts in enumerate(cur):
            n = len(pts)
            out_c: List[List[float]] = []
            for i in range(n):
                px, py, pz = pts[i]
                pm = pts[(i - 1) % n]
                pp = pts[(i + 1) % n]
                fx = 0.24 * (0.5 * (pm[0] + pp[0]) - px)
                fy = 0.24 * (0.5 * (pm[1] + pp[1]) - py)
                fz = 0.14 * (0.5 * (pm[2] + pp[2]) - pz)

                for cj, other in enumerate(cur):
                    m = len(other)
                    step = max(1, m // 80)
                    for j in range(0, m, step):
                        if ci == cj:
                            gap = min((i - j) % n, (j - i) % n)
                            if gap < max(6, n // 14):
                                continue
                        dx = px - other[j][0]
                        dy = py - other[j][1]
                        dz = pz - other[j][2]
                        d2 = dx * dx + dy * dy + dz * dz
                        if 1e-8 < d2 < c_clear2:
                            d = math.sqrt(d2)
                            push = 0.18 * (min_clearance - d) / d
                            fx += push * dx
                            fy += push * dy
                            fz += push * dz
                out_c.append([px + fx, py + fy, pz + fz])
            nxt.append(out_c)
        cur = nxt
    return [[(p[0], p[1], p[2]) for p in c] for c in cur]


def _braid_closure_curves_3d(
    strands: int,
    word: Sequence[Tuple[int, int]],
    *,
    mirror: bool = False,
) -> Tuple[List[List[Vec3]], float]:
    """Synthesize exact 3D space curves for the Alexander closure of ANY Artin braid word in B_n.

    Sweeps the `strands` concentric tracks around theta in [0, 2*pi), smoothly swapping
    adjacent radial tracks at each generator sigma_i^{+/-1} with C^2 over/under z-elevation,
    then traces the exact induced permutation cycles into distinct closed link components.
    """
    n_str = max(2, strands)
    m = len(word)
    z_mul = -1.0 if mirror else 1.0

    r_center = 1.16
    dr = min(0.42, 0.88 / max(1, n_str - 1))
    slot_radii = [r_center + (s - 0.5 * (n_str - 1)) * dr for s in range(n_str)]
    z_amp = min(0.28, 0.72 * dr)
    tube_r = max(0.085, min(0.135, 0.34 * dr))

    if m == 0:
        n_s = 128
        curves = [
            [(slot_radii[s] * math.cos(2.0 * math.pi * k / n_s), slot_radii[s] * math.sin(2.0 * math.pi * k / n_s), 0.0) for k in range(n_s)]
            for s in range(n_str)
        ]
        return curves, tube_r

    pts_per_sector = max(14, min(28, 180 // max(1, m)))
    d_theta = 2.0 * math.pi / m
    sector_tracks: List[Dict[int, Tuple[int, List[Vec3]]]] = []

    for k, (gen, sgn) in enumerate(word):
        i0 = gen - 1
        i1 = gen
        th0 = k * d_theta
        tracks_k: Dict[int, Tuple[int, List[Vec3]]] = {}
        for s in range(n_str):
            if s == i0:
                dst = i1
                r_a, r_b = slot_radii[i0], slot_radii[i1]
                z_s = z_mul * float(sgn) * z_amp
            elif s == i1:
                dst = i0
                r_a, r_b = slot_radii[i1], slot_radii[i0]
                z_s = -z_mul * float(sgn) * z_amp
            else:
                dst = s
                r_a = r_b = slot_radii[s]
                z_s = 0.0
            seg: List[Vec3] = []
            for j in range(pts_per_sector):
                u = j / pts_per_sector
                th = th0 + u * d_theta
                f = _smoothstep5(u)
                rad = r_a + (r_b - r_a) * f
                su = math.sin(math.pi * u)
                zv = z_s * su * su
                seg.append((rad * math.cos(th), rad * math.sin(th), zv))
            tracks_k[s] = (dst, seg)
        sector_tracks.append(tracks_k)

    visited_starts: set[int] = set()
    components: List[List[Vec3]] = []
    for start_slot in range(n_str):
        if start_slot in visited_starts:
            continue
        comp_pts: List[Vec3] = []
        cur_slot = start_slot
        while True:
            visited_starts.add(cur_slot)
            for k in range(m):
                nxt_slot, seg = sector_tracks[k][cur_slot]
                comp_pts.extend(seg)
                cur_slot = nxt_slot
            if cur_slot == start_slot:
                break
        components.append(comp_pts)

    relaxed = _relax_3d_link_curves(components, min_clearance=max(0.24, 2.4 * tube_r), iterations=10)
    return relaxed, tube_r


def _summand_curve_3d(sm: Dict[str, Any]) -> Tuple[List[Vec3], float]:
    """Synthesize a single 1-component knot summand from general torus or braid parameters."""
    fam = str(sm.get("family", ""))
    mir = bool(sm.get("mirror", False))
    if fam == "torus_knot" and sm.get("torus_pq"):
        p, q = int(sm["torus_pq"][0]), int(sm["torus_pq"][1])
        return _torus_knot_curves_3d(p, -q if mir else q, R=1.12, r=0.45, n_samp=164)[0], 0.13
    if fam == "braid_closure" and sm.get("braid_word"):
        strands = int(sm.get("braid_strands", 2))
        word = [(int(g), int(s)) for g, s in sm["braid_word"]]
        curves, rad = _braid_closure_curves_3d(strands, word, mirror=mir)
        return curves[0], rad
    return _torus_knot_curves_3d(2, -3 if mir else 3, R=1.12, r=0.45, n_samp=164)[0], 0.13


def _build_composite_knot_3d(summands: Sequence[Dict[str, Any]]) -> Tuple[List[Vec3], float]:
    """Construct a general smooth 3D connected sum K_1 # K_2 # ... of arbitrary 1-component knots."""
    if not summands:
        return _torus_knot_curves_3d(2, 3, R=1.15, r=0.46, n_samp=168)[0], 0.13
    if len(summands) == 1:
        return _summand_curve_3d(summands[0])

    n_sum = len(summands)
    raw_curves: List[List[Vec3]] = []
    for idx, sm in enumerate(summands):
        c_pts, _ = _summand_curve_3d(sm)
        ox = (idx - 0.5 * (n_sum - 1)) * 2.75
        sc = 0.78
        if idx % 2 == 1:
            raw_curves.append([(-p[0] * sc + ox, p[1] * sc, -p[2] * sc) for p in c_pts])
        else:
            raw_curves.append([(p[0] * sc + ox, p[1] * sc, p[2] * sc) for p in c_pts])

    def hermite_bridge(p0: Vec3, t0: Vec3, p1: Vec3, t1: Vec3, n_b: int = 16) -> List[Vec3]:
        pts_b: List[Vec3] = []
        for k in range(1, n_b):
            s = k / n_b
            s2, s3 = s * s, s * s * s
            h00 = 2 * s3 - 3 * s2 + 1
            h10 = s3 - 2 * s2 + s
            h01 = -2 * s3 + 3 * s2
            h11 = s3 - s2
            pts_b.append((
                h00 * p0[0] + h10 * t0[0] + h01 * p1[0] + h11 * t1[0],
                h00 * p0[1] + h10 * t0[1] + h01 * p1[1] + h11 * t1[1],
                h00 * p0[2] + h10 * t0[2] + h01 * p1[2] + h11 * t1[2],
            ))
        return pts_b

    acc = raw_curves[0]
    for nxt in raw_curves[1:]:
        i1 = max(range(len(acc)), key=lambda i: acc[i][0])
        i2 = min(range(len(nxt)), key=lambda i: nxt[i][0])
        cut = max(3, len(acc) // 36)
        cut2 = max(3, len(nxt) // 36)
        arc1 = [acc[(i1 + cut + k) % len(acc)] for k in range(len(acc) - 2 * cut)]
        arc2 = [nxt[(i2 + cut2 + k) % len(nxt)] for k in range(len(nxt) - 2 * cut2)]
        if (arc1[-1][1] - arc1[0][1]) * (arc2[0][1] - arc2[-1][1]) < 0.0:
            arc2.reverse()
        t1_end = v_scale(v_norm(v_sub(arc1[-1], arc1[-2])), 0.42)
        t2_beg = v_scale(v_norm(v_sub(arc2[1], arc2[0])), 0.42)
        t2_end = v_scale(v_norm(v_sub(arc2[-1], arc2[-2])), 0.42)
        t1_beg = v_scale(v_norm(v_sub(arc1[1], arc1[0])), 0.42)
        acc = arc1 + hermite_bridge(arc1[-1], t1_end, arc2[0], t2_beg) + arc2 + hermite_bridge(arc2[-1], t2_end, arc1[0], t1_beg)

    relaxed = _relax_3d_link_curves([acc], min_clearance=0.25, iterations=8)[0]
    return relaxed, 0.118


def build_knot_link_centerlines(ent: IRKnotLink) -> Tuple[List[List[Vec3]], float]:
    """Synthesize general 3D space curves & optimal tube radius from a Zero-3D IRKnotLink."""
    if ent.family in {"torus_knot", "torus_link"} and ent.torus_pq is not None:
        p, q = ent.torus_pq
        n_s = 160 + 24 * (abs(p) + abs(q))
        rad = 0.14 if max(abs(p), abs(q)) <= 3 else (0.125 if max(abs(p), abs(q)) <= 5 else 0.10)
        return _torus_knot_curves_3d(p, q, R=1.18, r=0.46, n_samp=n_s), rad

    if ent.family == "braid_closure":
        word = [(bc.generator, bc.sign) for bc in ent.braid_word]
        return _braid_closure_curves_3d(ent.braid_strands or 2, word, mirror=ent.mirror)

    if ent.family == "composite_knot":
        pts, rad = _build_composite_knot_3d(ent.summands)
        return [pts], rad

    return _torus_knot_curves_3d(2, 3, R=1.15, r=0.46, n_samp=168), 0.135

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

# ============================================================================
# 5. 2D Realizations: General Planar Projections & Fundamental Polygons
# ============================================================================


def build_planar_diagram_2d(
    pd: IRPlanarDiagram,
    role: str = "primary",
    tags: Optional[List[str]] = None,
    label_latex: Optional[str] = None,
) -> PlanarDiagram2D:
    """Project any general 3D knot/link/braid onto xy and extract exact over/under crossings."""
    spec = pd.diagram_spec
    fam = str(spec.get("family", ""))
    mir = bool(spec.get("mirror", False))

    if fam in {"torus_knot", "torus_link"} and spec.get("torus_pq"):
        p, q = int(spec["torus_pq"][0]), int(spec["torus_pq"][1])
        curves = _torus_knot_curves_3d(p, q, R=1.18, r=0.46, n_samp=196)
        return _extract_planar_diagram_from_3d(pd.id, curves, role=role, tags=tags, label_latex=label_latex, crossing_number_override=pd.crossing_number)

    if fam == "braid_closure" and spec.get("braid_word"):
        strands = int(spec.get("braid_strands", 2))
        word = [(int(g), int(s)) for g, s in spec["braid_word"]]
        curves, _ = _braid_closure_curves_3d(strands, word, mirror=mir)
        return _extract_planar_diagram_from_3d(pd.id, curves, role=role, tags=tags, label_latex=label_latex)

    if fam == "composite_knot" and spec.get("summands"):
        pts, _ = _build_composite_knot_3d(spec["summands"])
        return _extract_planar_diagram_from_3d(pd.id, [pts], role=role, tags=tags, label_latex=label_latex)

    n_s = 128
    strands = [[(1.15 * math.cos(2.0 * math.pi * k / n_s), 1.15 * math.sin(2.0 * math.pi * k / n_s)) for k in range(n_s)]]
    return PlanarDiagram2D(entity_id=pd.id, strands=strands, crossings=[], role=role, tags=list(tags or []), label_latex=label_latex, crossing_number=0)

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
# 6. Panel Scene Orchestrator & Geometry-Driven Auto-Camera Optimizer
# ============================================================================


def realize_panel_scene(ir: IRProgram, panel: IRPanel) -> PanelScene:
    """Convert one IRPanel into a complete geometric PanelScene ready for Stage 3 HLR."""
    items = panel.items
    if not items:
        return PanelScene(mode="3d")

    entities = ir.entities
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
                    )
                )
        return PanelScene(mode="braid", braids=braids, focus_ids=list(panel.focus_entities))

    if all(k == "PlanarDiagram" for k in kinds):
        pds = [
            build_planar_diagram_2d(entities[it.entity], role=it.role, tags=it.tags, label_latex=it.label_latex)
            for it in items
        ]
        return PanelScene(mode="planar_diagram", planar_diagrams=pds, focus_ids=list(panel.focus_entities))

    if all(
        entities[it.entity].kind == "Surface" and entities[it.entity].repr_format == "SignHalfEdgeMesh"
        for it in items
        if it.entity in entities
    ):
        polys = [
            build_fundamental_polygon_2d(entities[it.entity], role=it.role, tags=it.tags, label_latex=it.label_latex)
            for it in items
        ]
        return PanelScene(mode="fundamental_polygon", polygons=polys, focus_ids=list(panel.focus_entities))

    scene = PanelScene(mode="3d", focus_ids=list(panel.focus_entities))

    surface_meshes: Dict[str, SurfaceMesh] = {}
    genus_fields: Dict[str, GenusSurfaceField] = {}
    handle_graph_fields: Dict[str, HandleGraphField] = {}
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
                mesh.transparent_shell = (role == "shell" or "shell" in tags)
                scene.meshes.append(mesh)
            return mesh

        ent = entities[eid]
        mesh: Optional[SurfaceMesh] = None

        if isinstance(ent, IRSurface):
            inv = ent.invariants
            if ent.repr_format == "HandleGraph" and isinstance(ent.repr_data, HandleGraphSpec):
                mesh, hfld = build_handle_graph_surface_mesh(eid, ent.repr_data, role=role, tags=tags)
                handle_graph_fields[eid] = hfld
            elif inv.orientable:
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
            elif tpl == "sphere_standard":
                mesh = build_sphere_mesh(eid, role=role, tags=tags)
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
                        mesh = build_torus_mesh(eid, role=role, tags=tags)
                    else:
                        mesh = build_sphere_mesh(eid, role=role, tags=tags)

        if mesh is not None:
            mesh.label_latex = label
            if role == "shell" or "shell" in tags:
                mesh.transparent_shell = True
            surface_meshes[eid] = mesh
            if add_to_scene:
                scene.meshes.append(mesh)
        return mesh

    # Pass 1: realize surfaces, realizations, and constraint assemblies
    for it in items:
        ent = entities.get(it.entity)
        if isinstance(ent, (IRSurface, IRRealization)):
            ensure_surface_or_realization(it.entity, it.role, it.tags, it.label_latex, add_to_scene=True)
        elif isinstance(ent, IRConstraintAssembly):
            a_meshes, a_tubes, a_curves, a_pts = solve_constraint_assembly(
                ent, outer_role=it.role, outer_tags=list(it.tags), outer_label=it.label_latex
            )
            scene.meshes.extend(a_meshes)
            scene.knot_tubes.extend(a_tubes)
            scene.curves.extend(a_curves)
            scene.points.extend(a_pts)
        elif isinstance(ent, IRCellComplex):
            c_meshes, c_curves, c_pts = solve_cell_complex(
                ent, max_dim=3, outer_role=it.role, outer_tags=list(it.tags), outer_label=it.label_latex
            )
            scene.meshes.extend(c_meshes)
            scene.curves.extend(c_curves)
            scene.points.extend(c_pts)
        elif isinstance(ent, IRSkeletonView):
            src_cx = entities.get(ent.source_complex)
            if isinstance(src_cx, IRCellComplex):
                c_meshes, c_curves, c_pts = solve_cell_complex(
                    src_cx, max_dim=ent.max_dim, outer_role=it.role, outer_tags=list(it.tags), outer_label=it.label_latex
                )
                scene.meshes.extend(c_meshes)
                scene.curves.extend(c_curves)
                scene.points.extend(c_pts)

    # Pass 2: curves, knots/links, triangulations, skeletons, and mesh self-intersections
    for it in items:
        ent = entities.get(it.entity)
        if ent is None or isinstance(ent, (IRSurface, IRRealization, IRConstraintAssembly, IRCellComplex, IRSkeletonView)):
            continue

        if isinstance(ent, IRKnotLink):
            centerlines, tube_r = build_knot_link_centerlines(ent)
            for ci, cl in enumerate(centerlines):
                comp_tags = list(it.tags) + ["knot_tube", f"comp_{ci + 1}"]
                t_mesh = build_closed_tube_mesh(
                    f"{ent.id}_c{ci}",
                    cl,
                    tube_r,
                    all_centerlines=centerlines,
                    comp_index=ci,
                    role=it.role,
                    tags=comp_tags,
                    label_latex=it.label_latex if ci == 0 else None,
                )
                scene.knot_tubes.append(
                    KnotTube3D(
                        entity_id=ent.id,
                        component_index=ci,
                        centerline=cl,
                        tube_radius=tube_r,
                        tube_mesh=t_mesh,
                        role=it.role,
                        tags=comp_tags,
                        label_latex=it.label_latex if ci == 0 else None,
                        component_label_latex=it.component_labels.get(ci + 1),
                        knot_name=ent.name,
                    )
                )

        elif isinstance(ent, IRCurveOnSurface):
            host_id = ent.host_surface
            host_mesh = ensure_surface_or_realization(host_id, "context", [], None, add_to_scene=False)
            if ent.curve_kind == "edge_loop" and host_id in handle_graph_fields:
                scene.curves.extend(
                    extract_edge_meridian_loops(
                        ent.id,
                        handle_graph_fields[host_id],
                        ent.edge_indices,
                        role=it.role,
                        tags=list(it.tags),
                        label_latex=it.label_latex,
                        host_surface_id=host_id,
                    )
                )
            elif host_id in genus_fields:
                scene.curves.append(
                    synthesize_curve_on_genus_surface(
                        ent,
                        genus_fields[host_id],
                        host_mesh.cuff_loops if host_mesh else {},
                        role=it.role,
                        tags=list(it.tags),
                        label_latex=it.label_latex,
                    )
                )
            elif ent.slope is not None:
                p_s, q_s = ent.slope
                n_s = max(180, 32 * (abs(p_s) + abs(q_s)))
                pts_t: List[Vec3] = []
                nrms_t: List[Vec3] = []
                for k in range(n_s):
                    t = 2.0 * math.pi * k / n_s
                    pos, nrm = torus_point_normal(q_s * t, p_s * t, TORUS_R, TORUS_r)
                    pts_t.append(pos)
                    nrms_t.append(nrm)
                scene.curves.append(
                    Curve3D(
                        entity_id=ent.id,
                        points=pts_t,
                        closed=True,
                        selector_path=("Submanifold", "Curve"),
                        role=it.role,
                        tags=list(it.tags),
                        label_latex=it.label_latex,
                        host_surface_id=host_id,
                        surface_normals=nrms_t,
                    )
                )
            else:
                n_s = 128
                pts_c: List[Vec3] = []
                nrms_c: List[Vec3] = []
                for k in range(n_s):
                    t = 2.0 * math.pi * k / n_s
                    if ent.curve_kind == "meridian":
                        pos, nrm = torus_point_normal(t, 0.0, TORUS_R, TORUS_r)
                    else:
                        pos, nrm = torus_point_normal(0.0, t, TORUS_R, TORUS_r)
                    pts_c.append(pos)
                    nrms_c.append(nrm)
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
                        surface_normals=nrms_c,
                    )
                )

        elif isinstance(ent, IRSubSkeleton):
            src = entities.get(ent.source_entity)
            if isinstance(src, IRTriangulation):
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
                                host_surface_id=src.host_surface,
                                surface_normal=nrm,
                            )
                        )
                elif ent.skeleton_dim == 1:
                    for idx_e, (pts_e, nrms_e) in enumerate(edges_tn):
                        scene.curves.append(
                            Curve3D(
                                entity_id=f"{ent.id}_e{idx_e}",
                                points=pts_e,
                                closed=False,
                                selector_path=("Submanifold", "Edge"),
                                role=it.role,
                                tags=list(it.tags),
                                label_latex=it.label_latex if idx_e == 0 else None,
                                host_surface_id=src.host_surface,
                                surface_normals=nrms_e,
                            )
                        )
                elif ent.skeleton_dim == 2:
                    fpatch.role = it.role
                    fpatch.tags = list(it.tags)
                    scene.face_patches.append(fpatch)

        elif isinstance(ent, IRTriangulation):
            if ent.id not in tri_cache:
                tri_cache[ent.id] = build_torus_triangulation_geometry(ent)
            verts_tn, edges_tn, _ = tri_cache[ent.id]
            for idx_e, (pts_e, nrms_e) in enumerate(edges_tn):
                scene.curves.append(
                    Curve3D(
                        entity_id=f"{ent.id}_e{idx_e}",
                        points=pts_e,
                        closed=False,
                        selector_path=("Submanifold", "Edge"),
                        role=it.role,
                        tags=list(it.tags),
                        host_surface_id=ent.host_surface,
                        surface_normals=nrms_e,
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
                    cs, ps = extract_self_intersections_from_mesh(host_mesh, ent.id, it.role, list(it.tags), it.label_latex)
                    scene.curves.extend(cs)
                    scene.points.extend(ps)

    if len(scene.meshes) >= 2:
        group_order: List[str] = []
        mesh_group: List[str] = []
        for m in scene.meshes:
            gk = m.container_id if m.container_id else m.entity_id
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

    scene.default_azimuth_deg, scene.default_elevation_deg = _optimize_camera_from_geometry(scene)
    return scene


def _optimize_camera_from_geometry(scene: PanelScene) -> Tuple[float, float]:
    """Geometry-driven Auto-Camera Energy Optimizer operating solely on 3D PanelScene geometry."""
    sample_pts: List[Vec3] = []
    centroids: List[Vec3] = []

    for m in scene.meshes:
        if not m.verts:
            continue
        step = max(1, len(m.verts) // 40)
        sub = m.verts[::step]
        sample_pts.extend(sub)
        n_sub = len(sub)
        centroids.append((sum(p[0] for p in sub) / n_sub, sum(p[1] for p in sub) / n_sub, sum(p[2] for p in sub) / n_sub))

    for kt in scene.knot_tubes:
        if not kt.centerline:
            continue
        step = max(1, len(kt.centerline) // 36)
        sample_pts.extend(kt.centerline[::step])

    for cv in scene.curves:
        if not cv.points:
            continue
        step = max(1, len(cv.points) // 24)
        sample_pts.extend(cv.points[::step])

    key_pts: List[Vec3] = [pt.pos for pt in scene.points]
    sample_pts.extend(key_pts)

    if not sample_pts:
        return (-20.0, 32.0)

    xs = [p[0] for p in sample_pts]
    ys = [p[1] for p in sample_pts]
    zs = [p[2] for p in sample_pts]
    span_x = max(1e-3, max(xs) - min(xs))
    span_y = max(1e-3, max(ys) - min(ys))
    span_z = max(1e-3, max(zs) - min(zs))
    span_xy = max(span_x, span_y)
    diag = max(1e-3, math.sqrt(span_x * span_x + span_y * span_y + span_z * span_z))

    z_ratio = min(1.0, span_z / span_xy)
    is_pure_knot = (len(scene.meshes) == 0 and len(scene.knot_tubes) > 0)

    if is_pure_knot:
        target_el = 68.0
        cand_azs = (-14.0, -6.0, 0.0, 8.0)
        cand_els = (56.0, 64.0, 72.0)
    else:
        target_el = 26.0 + 34.0 * max(0.0, min(1.0, (0.58 - z_ratio) / 0.42))
        cand_azs = (-32.0, -22.0, -12.0, 0.0, 12.0, 22.0)
        cand_els = (22.0, 28.0, 34.0, 42.0, 52.0, 60.0)

    def cam_basis(az_deg: float, el_deg: float) -> Tuple[Vec3, Vec3]:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        vx = math.sin(az) * math.cos(el)
        vy = -math.cos(az) * math.cos(el)
        vz = math.sin(el)
        view = v_norm((vx, vy, vz))
        world_up = (0.0, 0.0, 1.0)
        right = v_norm(v_cross(world_up, view))
        up = v_cross(view, right)
        return right, up

    best_score = -1e18
    best_cam = (-18.0, round(target_el, 1))

    anchors: List[Vec3] = []
    for p in centroids + key_pts:
        if all(v_len(v_sub(p, q)) > 0.25 for q in anchors):
            anchors.append(p)

    for az in cand_azs:
        for el in cand_els:
            right, up = cam_basis(az, el)
            us = [v_dot(p, right) for p in sample_pts]
            vs = [v_dot(p, up) for p in sample_pts]
            su = max(us) - min(us)
            sv = max(vs) - min(vs)
            area_score = math.sqrt(max(0.0, su * sv)) / diag

            sep_score = 0.0
            if len(anchors) >= 2:
                proj_a = [(v_dot(a, right), v_dot(a, up)) for a in anchors]
                min_d = 1e9
                for i in range(len(proj_a)):
                    for j in range(i + 1, len(proj_a)):
                        d2d = math.hypot(proj_a[i][0] - proj_a[j][0], proj_a[i][1] - proj_a[j][1])
                        if d2d < min_d:
                            min_d = d2d
                sep_score = min(0.45, min_d / diag)

            el_pen = -0.00055 * ((el - target_el) ** 2)
            # For 1D horizontal chains (span_x >> span_y & span_z), prefer head-on azimuth (az ~ 0);
            # otherwise mild 3/4 azimuth (~ -14 deg) for 3D depth separation.
            is_horiz_chain = (span_x > 2.2 * max(span_y, span_z))
            az_target = 0.0 if is_horiz_chain else -14.0
            az_pen = -0.00018 * ((az - az_target) ** 2)

            score = 1.60 * area_score + 0.90 * sep_score + el_pen + az_pen
            if score > best_score:
                best_score = score
                best_cam = (az, el)

    return best_cam
