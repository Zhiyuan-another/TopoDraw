"""Stage 3: 2.5D HLR Visibility, Smooth Shading & Publication Vector Renderer.

Consumes Stage 2 `PanelScene` geometry and `StyleEngine` visual rules to produce:
  - Standalone publication-grade SVG (pure vector for `hatcher_bw`, hybrid crisp
    vector + silky-smooth per-pixel Phong/AO/X-ray shading for `modern_shaded`
    and `immersion_xray`)
  - Native LaTeX TikZ vector output (with real Computer Modern math labels)
  - Direct PDF & high-DPI PNG compilation via TeX Live (`pdflatex` + `pdftoppm`)
"""

from __future__ import annotations

import base64
import html
import math
import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .geometry import (
    BraidDiagram2D,
    Curve3D,
    FacePatch3D,
    FundamentalPolygon2D,
    KnotTube3D,
    PanelScene,
    PlanarDiagram2D,
    Point3D,
    SurfaceMesh,
    Vec2,
    Vec3,
    realize_panel_scene,
    v_cross,
    v_dot,
    v_lerp,
    v_norm,
    v_sub,
)
from .ir import IRFigure, IRPanel, IRProgram
from .lowering import compile_source
from .style_engine import (
    StyleEngine,
    build_style_registry,
    parse_hex_color,
    rgb_to_hex,
)
from .tex_svg import CompiledTexGlyphs, compile_latex_snippets, tex_svg_available


# ============================================================================
# Pure-Python Lossless RGBA PNG Encoder (Zero External Dependencies)
# ============================================================================


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_rgba_png(width: int, height: int, rgba: bytearray) -> bytes:
    """Encode a flat RGBA bytearray (width * height * 4) into a lossless PNG."""
    stride = width * 4
    raw = bytearray((stride + 1) * height)
    dst = 0
    src = 0
    for _ in range(height):
        raw[dst] = 0  # Filter type 0 (None)
        raw[dst + 1 : dst + 1 + stride] = rgba[src : src + stride]
        dst += stride + 1
        src += stride
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


# ============================================================================
# 2D Vector Drawing Primitives (Backend-Agnostic for SVG & TikZ)
# ============================================================================


@dataclass
class DrawPolyline:
    points: List[Vec2]
    closed: bool
    stroke: str
    stroke_width: float
    dash_array: Optional[List[float]] = None
    line_cap: str = "round"
    line_join: str = "round"
    opacity: float = 1.0
    fill: str = "none"
    z_order: float = 0.0


@dataclass
class DrawCircle:
    cx: float
    cy: float
    radius: float
    fill: str
    halo_color: Optional[str] = None
    halo_width: float = 0.0
    z_order: float = 50.0


@dataclass
class DrawLabel:
    x: float
    y: float
    latex: str
    font_size: float
    color: str
    halo_color: str = "#FFFFFF"
    halo_width: float = 2.2
    anchor: str = "middle"


@dataclass
class DrawRasterLayer:
    x: float
    y: float
    width: float
    height: float
    png_bytes: bytes


@dataclass
class DrawArrow:
    x0: float
    y0: float
    x1: float
    y1: float
    stroke: str = "#000000"
    stroke_width: float = 2.0
    head_len: float = 11.5
    head_half_w: float = 4.2
    label_latex: Optional[str] = None
    label_x: float = 0.0
    label_y: float = 0.0
    label_font_size: float = 13.5
    label_color: str = "#000000"


@dataclass
class RenderedPanel:
    x: float
    y: float
    width: float
    height: float
    background: str
    title_latex: Optional[str]
    caption_latex: Optional[str] = None
    raster_layers: List[DrawRasterLayer] = field(default_factory=list)
    polylines: List[DrawPolyline] = field(default_factory=list)
    circles: List[DrawCircle] = field(default_factory=list)
    labels: List[DrawLabel] = field(default_factory=list)


@dataclass
class RenderedFigure:
    width: float
    height: float
    background: str
    panels: List[RenderedPanel] = field(default_factory=list)
    arrows: List[DrawArrow] = field(default_factory=list)
    show_frames: bool = True


# ============================================================================
# Camera & Viewport Fitting
# ============================================================================


class Camera3D:
    """Orthographic / Perspective camera looking at scene center with +z up."""

    def __init__(
        self,
        center: Vec3,
        azimuth_deg: float,
        elevation_deg: float,
        projection: str = "orthographic",
        fov_dist: float = 9.5,
    ) -> None:
        self.center = center
        self.projection = projection
        self.fov_dist = fov_dist

        az = math.radians(azimuth_deg)
        el = math.radians(elevation_deg)
        # Camera view direction (from center toward eye)
        ce, se = math.cos(el), math.sin(el)
        ca, sa = math.cos(az), math.sin(az)
        # Eye direction in world coords: az=0 looks from -y toward +y, tilted up by el
        self.view_dir = (ce * sa, -ce * ca, se)
        up_world = (0.0, 0.0, 1.0)
        if abs(v_dot(self.view_dir, up_world)) > 0.995:
            up_world = (0.0, 1.0, 0.0)
        self.right = v_norm(v_cross(up_world, self.view_dir))
        self.up = v_norm(v_cross(self.view_dir, self.right))

        # Viewport mapping (set by fit_viewport)
        self.scale = 100.0
        self.cx = 0.0
        self.cy = 0.0
        self.vx_mid = 0.0
        self.vy_mid = 0.0

    def to_cam(self, p: Vec3) -> Vec3:
        dx = p[0] - self.center[0]
        dy = p[1] - self.center[1]
        dz = p[2] - self.center[2]
        rx, ry, rz = self.right
        ux, uy, uz = self.up
        vx, vy, vz = self.view_dir
        return (
            dx * rx + dy * ry + dz * rz,
            dx * ux + dy * uy + dz * uz,
            dx * vx + dy * vy + dz * vz,  # larger z = closer to camera!
        )

    def normal_to_cam(self, n: Vec3) -> Vec3:
        rx, ry, rz = self.right
        ux, uy, uz = self.up
        vx, vy, vz = self.view_dir
        return (
            n[0] * rx + n[1] * ry + n[2] * rz,
            n[0] * ux + n[1] * uy + n[2] * uz,
            n[0] * vx + n[1] * vy + n[2] * vz,
        )

    def project_raw(self, p: Vec3) -> Vec3:
        cx, cy, cz = self.to_cam(p)
        if self.projection == "perspective":
            denom = max(1.0, self.fov_dist - cz)
            f = self.fov_dist / denom
            return (cx * f, cy * f, cz)
        return (cx, cy, cz)

    def fit_viewport(self, points: Sequence[Vec3], vp_x: float, vp_y: float, vp_w: float, vp_h: float, pad: float) -> None:
        if not points:
            self.cx = vp_x + 0.5 * vp_w
            self.cy = vp_y + 0.5 * vp_h
            return
        xs: List[float] = []
        ys: List[float] = []
        for p in points:
            px, py, _ = self.project_raw(p)
            xs.append(px)
            ys.append(py)
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(1e-4, max_x - min_x)
        span_y = max(1e-4, max_y - min_y)
        avail_w = max(40.0, vp_w - 2.0 * pad)
        avail_h = max(40.0, vp_h - 2.0 * pad)
        self.scale = min(avail_w / span_x, avail_h / span_y)
        self.vx_mid = 0.5 * (min_x + max_x)
        self.vy_mid = 0.5 * (min_y + max_y)
        self.cx = vp_x + 0.5 * vp_w
        self.cy = vp_y + 0.5 * vp_h

    def project(self, p: Vec3) -> Vec3:
        px, py, pz = self.project_raw(p)
        sx = self.cx + (px - self.vx_mid) * self.scale
        sy = self.cy - (py - self.vy_mid) * self.scale
        return (sx, sy, pz)


# ============================================================================
# Exact 2D Spatial-Grid Triangle HLR Occlusion Engine
# ============================================================================


class OcclusionBuffer:
    """Fast exact screen-space triangle depth tester using a uniform 2D grid."""

    def __init__(self, x0: float, y0: float, width: float, height: float, grid_n: int = 44) -> None:
        self.x0 = x0
        self.y0 = y0
        self.inv_cw = grid_n / max(1.0, width)
        self.inv_ch = grid_n / max(1.0, height)
        self.grid_n = grid_n
        self.buckets: List[List[int]] = [[] for _ in range(grid_n * grid_n)]
        # Stored as flat tuples for blazingly fast pure-Python lookup:
        # (x0, y0, z0, x1, y1, z1, x2, y2, z2, minx, maxx, miny, maxy, inv_denom, mesh_idx)
        self.tris: List[Tuple[float, ...]] = []

    def add_mesh(self, proj_verts: Sequence[Vec3], tris: Sequence[Tuple[int, int, int]], mesh_idx: int) -> None:
        gn = self.grid_n
        x0_b, y0_b = self.x0, self.y0
        icw, ich = self.inv_cw, self.inv_ch
        buckets = self.buckets
        store = self.tris

        for i0, i1, i2 in tris:
            ax, ay, az = proj_verts[i0]
            bx, by, bz = proj_verts[i1]
            cx, cy, cz = proj_verts[i2]
            denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(denom) < 1e-6:
                continue
            inv_d = 1.0 / denom
            minx = ax if ax < bx else bx
            if cx < minx:
                minx = cx
            maxx = ax if ax > bx else bx
            if cx > maxx:
                maxx = cx
            miny = ay if ay < by else by
            if cy < miny:
                miny = cy
            maxy = ay if ay > by else by
            if cy > maxy:
                maxy = cy

            tid = len(store)
            store.append((ax, ay, az, bx, by, bz, cx, cy, cz, minx, maxx, miny, maxy, inv_d, float(mesh_idx)))

            gx0 = max(0, min(gn - 1, int((minx - x0_b) * icw)))
            gx1 = max(0, min(gn - 1, int((maxx - x0_b) * icw)))
            gy0 = max(0, min(gn - 1, int((miny - y0_b) * ich)))
            gy1 = max(0, min(gn - 1, int((maxy - y0_b) * ich)))
            for gy in range(gy0, gy1 + 1):
                row = gy * gn
                for gx in range(gx0, gx1 + 1):
                    buckets[row + gx].append(tid)

    def is_occluded(
        self,
        sx: float,
        sy: float,
        z: float,
        bias: float = 0.03,
        exclude_meshes: Optional[set[int]] = None,
    ) -> bool:
        gx = int((sx - self.x0) * self.inv_cw)
        gy = int((sy - self.y0) * self.inv_ch)
        if gx < 0 or gx >= self.grid_n or gy < 0 or gy >= self.grid_n:
            return False
        bucket = self.buckets[gy * self.grid_n + gx]
        if not bucket:
            return False
        store = self.tris
        z_thresh = z + bias
        for tid in bucket:
            t = store[tid]
            if exclude_meshes is not None and int(t[14]) in exclude_meshes:
                continue
            if sx < t[9] or sx > t[10] or sy < t[11] or sy > t[12]:
                continue
            inv_d = t[13]
            dx = sx - t[6]
            dy = sy - t[7]
            w0 = ((t[4] - t[7]) * dx + (t[6] - t[3]) * dy) * inv_d
            if w0 < -1e-4:
                continue
            w1 = ((t[7] - t[1]) * dx + (t[0] - t[6]) * dy) * inv_d
            if w1 < -1e-4:
                continue
            w2 = 1.0 - w0 - w1
            if w2 < -1e-4:
                continue
            z_surf = w0 * t[2] + w1 * t[5] + w2 * t[8]
            if z_surf > z_thresh:
                return True
        return False

    def count_layers_in_front(self, sx: float, sy: float, z: float, bias: float = 0.05) -> int:
        """Count distinct surface depth layers strictly in front of (sx, sy, z)."""
        gx = int((sx - self.x0) * self.inv_cw)
        gy = int((sy - self.y0) * self.inv_ch)
        if gx < 0 or gx >= self.grid_n or gy < 0 or gy >= self.grid_n:
            return 0
        bucket = self.buckets[gy * self.grid_n + gx]
        if not bucket:
            return 0
        store = self.tris
        z_thresh = z + bias
        hits: List[float] = []
        for tid in bucket:
            t = store[tid]
            if sx < t[9] or sx > t[10] or sy < t[11] or sy > t[12]:
                continue
            inv_d = t[13]
            dx = sx - t[6]
            dy = sy - t[7]
            w0 = ((t[4] - t[7]) * dx + (t[6] - t[3]) * dy) * inv_d
            if w0 < -1e-4:
                continue
            w1 = ((t[7] - t[1]) * dx + (t[0] - t[6]) * dy) * inv_d
            if w1 < -1e-4:
                continue
            w2 = 1.0 - w0 - w1
            if w2 < -1e-4:
                continue
            z_surf = w0 * t[2] + w1 * t[5] + w2 * t[8]
            if z_surf > z_thresh:
                # Deduplicate adjacent triangles on the same sheet
                if not any(abs(z_surf - zh) < 0.07 for zh in hits):
                    hits.append(z_surf)
        return len(hits)


# ============================================================================
# Smooth Per-Pixel Phong + AO + Rim Shading Rasterizer (Opaque & X-Ray Glass)
# ============================================================================


def _shade_pixel(
    nx: float,
    ny: float,
    nz: float,
    ao_val: float,
    lx: float,
    ly: float,
    lz: float,
    hx: float,
    hy: float,
    hz: float,
    base_rgb: Tuple[int, int, int],
    hi_rgb: Tuple[int, int, int],
    sh_rgb: Tuple[int, int, int],
    spec_i: float,
    spec_exp: float,
    ao_strength: float,
    rim_dark: float,
    two_sided: bool,
) -> Tuple[int, int, int]:
    # Normalize interpolated camera-space normal
    nl = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nl > 1e-8:
        inv = 1.0 / nl
        nx *= inv
        ny *= inv
        nz *= inv
    if two_sided and nz < 0.0:
        nx, ny, nz = -nx, -ny, -nz

    ndotv = max(0.0, min(1.0, nz))
    ndotl = nx * lx + ny * ly + nz * lz
    # Wrapped smooth hemisphere diffuse for rich volumetric textbook look
    diff = max(0.0, min(1.0, 0.52 + 0.58 * ndotl))
    # Combine ambient occlusion & subtle Fresnel rim darkening
    ao_fac = 1.0 - ao_strength * max(0.0, min(1.0, ao_val))
    rim_fac = 1.0 - rim_dark * ((1.0 - ndotv) ** 1.8)
    tone = max(0.0, min(1.0, diff * ao_fac * rim_fac))

    # Three-stop smooth color ramp: shadow -> base -> highlight
    if tone < 0.62:
        t = tone / 0.62
        r = sh_rgb[0] + (base_rgb[0] - sh_rgb[0]) * t
        g = sh_rgb[1] + (base_rgb[1] - sh_rgb[1]) * t
        b = sh_rgb[2] + (base_rgb[2] - sh_rgb[2]) * t
    else:
        t = (tone - 0.62) / 0.38
        r = base_rgb[0] + (hi_rgb[0] - base_rgb[0]) * t * 0.72
        g = base_rgb[1] + (hi_rgb[1] - base_rgb[1]) * t * 0.72
        b = base_rgb[2] + (hi_rgb[2] - base_rgb[2]) * t * 0.72

    # Glossy Blinn-Phong specular ridge highlight
    if spec_i > 0.0 and ndotl > 0.0:
        ndoth = max(0.0, nx * hx + ny * hy + nz * hz)
        sp = spec_i * (ndoth ** spec_exp) * ao_fac
        if sp > 0.002:
            sp = min(1.0, sp)
            r = r + (hi_rgb[0] - r) * sp
            g = g + (hi_rgb[1] - g) * sp
            b = b + (hi_rgb[2] - b) * sp

    return (
        max(0, min(255, int(r + 0.5))),
        max(0, min(255, int(g + 0.5))),
        max(0, min(255, int(b + 0.5))),
    )


def _rasterize_shaded_meshes(
    meshes_data: List[Tuple[SurfaceMesh, List[Vec3], List[Vec3], Dict[str, Any]]],
    face_patches: List[Tuple[FacePatch3D, List[Vec3]]],
    vp_x: float,
    vp_y: float,
    vp_w: float,
    vp_h: float,
    supersample: float = 1.25,
) -> Optional[DrawRasterLayer]:
    """Render all `smooth_phong` (or translucent X-ray) surface meshes to a crisp RGBA PNG layer."""
    if not meshes_data:
        return None

    rw = max(120, int(round(vp_w * supersample)))
    rh = max(120, int(round(vp_h * supersample)))
    sx_scale = rw / vp_w
    sy_scale = rh / vp_h

    rgba = bytearray(rw * rh * 4)
    zbuf = [-1e9] * (rw * rh)

    # Split into opaque (depth-buffered) and translucent (back-to-front painter's glass)
    opaque_items = [m for m in meshes_data if m[3]["opacity"] >= 0.98]
    trans_items = [m for m in meshes_data if m[3]["opacity"] < 0.98]

    # 1. Opaque smooth Phong pass (fast exact z-buffer)
    for mesh, proj_v, cam_n, sh in opaque_items:
        lx, ly, lz = sh["light_dir"]
        hx, hy, hz = v_norm((lx, ly, lz + 1.0))
        base_rgb = sh["base_rgb"]
        hi_rgb = sh["hi_rgb"]
        sh_rgb = sh["sh_rgb"]
        spec_i = sh["spec_i"]
        spec_exp = sh["spec_exp"]
        ao_str = sh["ao_str"]
        rim_dark = sh["rim_dark"]
        two_sided = mesh.two_sided
        ao_list = mesh.ao

        for i0, i1, i2 in mesh.tris:
            p0, p1, p2 = proj_v[i0], proj_v[i1], proj_v[i2]
            x0, y0, z0 = (p0[0] - vp_x) * sx_scale, (p0[1] - vp_y) * sy_scale, p0[2]
            x1, y1, z1 = (p1[0] - vp_x) * sx_scale, (p1[1] - vp_y) * sy_scale, p1[2]
            x2, y2, z2 = (p2[0] - vp_x) * sx_scale, (p2[1] - vp_y) * sy_scale, p2[2]

            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-4:
                continue
            # Back-face cull for closed orientable meshes (note screen y is flipped!)
            if not two_sided and area > 0.0:
                continue

            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(rw - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(rh - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue

            inv_area = 1.0 / area
            n0, n1, n2 = cam_n[i0], cam_n[i1], cam_n[i2]
            a0, a1, a2 = ao_list[i0], ao_list[i1], ao_list[i2]

            # Edge coefficients
            e01_a, e01_b = y0 - y1, x1 - x0
            e12_a, e12_b = y1 - y2, x2 - x1
            e20_a, e20_b = y2 - y0, x0 - x2

            for py in range(miny, maxy + 1):
                fy = py + 0.5
                row_off = py * rw
                for px in range(minx, maxx + 1):
                    fx = px + 0.5
                    w0 = (e12_a * (fx - x1) + e12_b * (fy - y1)) * inv_area
                    if w0 < -1e-4:
                        continue
                    w1 = (e20_a * (fx - x2) + e20_b * (fy - y2)) * inv_area
                    if w1 < -1e-4:
                        continue
                    w2 = 1.0 - w0 - w1
                    if w2 < -1e-4:
                        continue
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    idx = row_off + px
                    if z <= zbuf[idx]:
                        continue
                    zbuf[idx] = z
                    nx = w0 * n0[0] + w1 * n1[0] + w2 * n2[0]
                    ny = w0 * n0[1] + w1 * n1[1] + w2 * n2[1]
                    nz = w0 * n0[2] + w1 * n1[2] + w2 * n2[2]
                    ao_v = w0 * a0 + w1 * a1 + w2 * a2
                    rr, gg, bb = _shade_pixel(
                        nx, ny, nz, ao_v, lx, ly, lz, hx, hy, hz,
                        base_rgb, hi_rgb, sh_rgb, spec_i, spec_exp, ao_str, rim_dark, two_sided,
                    )
                    o4 = idx * 4
                    rgba[o4] = rr
                    rgba[o4 + 1] = gg
                    rgba[o4 + 2] = bb
                    rgba[o4 + 3] = 255

    # Optional subtle checkerboard face tinting for \Faces(\mathcal{T}') (Case 6 Panel 1)
    for fpatch, fp_proj in face_patches:
        for t_idx, (i0, i1, i2) in enumerate(fpatch.tris):
            # Subtle tint on alternating faces so triangular tiling stands out cleanly
            if fpatch.face_groups[t_idx] % 2 == 0:
                continue
            p0, p1, p2 = fp_proj[i0], fp_proj[i1], fp_proj[i2]
            x0, y0, z0 = (p0[0] - vp_x) * sx_scale, (p0[1] - vp_y) * sy_scale, p0[2]
            x1, y1, z1 = (p1[0] - vp_x) * sx_scale, (p1[1] - vp_y) * sy_scale, p1[2]
            x2, y2, z2 = (p2[0] - vp_x) * sx_scale, (p2[1] - vp_y) * sy_scale, p2[2]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-4:
                continue
            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(rw - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(rh - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue
            inv_area = 1.0 / area
            e12_a, e12_b = y1 - y2, x2 - x1
            e20_a, e20_b = y2 - y0, x0 - x2
            for py in range(miny, maxy + 1):
                fy = py + 0.5
                row_off = py * rw
                for px in range(minx, maxx + 1):
                    fx = px + 0.5
                    w0 = (e12_a * (fx - x1) + e12_b * (fy - y1)) * inv_area
                    if w0 < -1e-4:
                        continue
                    w1 = (e20_a * (fx - x2) + e20_b * (fy - y2)) * inv_area
                    if w1 < -1e-4:
                        continue
                    w2 = 1.0 - w0 - w1
                    if w2 < -1e-4:
                        continue
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    idx = row_off + px
                    if abs(z - zbuf[idx]) < 0.08:
                        o4 = idx * 4
                        if rgba[o4 + 3] > 0:
                            # Subtle cool-blue tint delta
                            rgba[o4] = max(0, int(rgba[o4] * 0.90))
                            rgba[o4 + 1] = max(0, int(rgba[o4 + 1] * 0.94))
                            rgba[o4 + 2] = min(255, int(rgba[o4 + 2] * 1.02))

    # 2. Translucent X-Ray Glass pass (back-to-front sorted alpha compositing)
    if trans_items:
        tri_draw: List[Tuple[float, int, Tuple[int, int, int]]] = []
        for m_idx, (mesh, proj_v, _, _) in enumerate(trans_items):
            for tri in mesh.tris:
                z_avg = (proj_v[tri[0]][2] + proj_v[tri[1]][2] + proj_v[tri[2]][2]) / 3.0
                tri_draw.append((z_avg, m_idx, tri))
        tri_draw.sort(key=lambda item: item[0])  # back-to-front

        for _, m_idx, (i0, i1, i2) in tri_draw:
            mesh, proj_v, cam_n, sh = trans_items[m_idx]
            p0, p1, p2 = proj_v[i0], proj_v[i1], proj_v[i2]
            x0, y0, z0 = (p0[0] - vp_x) * sx_scale, (p0[1] - vp_y) * sy_scale, p0[2]
            x1, y1, z1 = (p1[0] - vp_x) * sx_scale, (p1[1] - vp_y) * sy_scale, p1[2]
            x2, y2, z2 = (p2[0] - vp_x) * sx_scale, (p2[1] - vp_y) * sy_scale, p2[2]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-4:
                continue
            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(rw - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(rh - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue
            inv_area = 1.0 / area
            n0, n1, n2 = cam_n[i0], cam_n[i1], cam_n[i2]
            a0, a1, a2 = mesh.ao[i0], mesh.ao[i1], mesh.ao[i2]
            lx, ly, lz = sh["light_dir"]
            hx, hy, hz = v_norm((lx, ly, lz + 1.0))
            base_alpha = sh["opacity"]
            e12_a, e12_b = y1 - y2, x2 - x1
            e20_a, e20_b = y2 - y0, x0 - x2

            for py in range(miny, maxy + 1):
                fy = py + 0.5
                row_off = py * rw
                for px in range(minx, maxx + 1):
                    fx = px + 0.5
                    w0 = (e12_a * (fx - x1) + e12_b * (fy - y1)) * inv_area
                    if w0 < -1e-4:
                        continue
                    w1 = (e20_a * (fx - x2) + e20_b * (fy - y2)) * inv_area
                    if w1 < -1e-4:
                        continue
                    w2 = 1.0 - w0 - w1
                    if w2 < -1e-4:
                        continue
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    idx = row_off + px
                    if z <= zbuf[idx]:
                        continue
                    nx = w0 * n0[0] + w1 * n1[0] + w2 * n2[0]
                    ny = w0 * n0[1] + w1 * n1[1] + w2 * n2[1]
                    nz = w0 * n0[2] + w1 * n1[2] + w2 * n2[2]
                    ao_v = w0 * a0 + w1 * a1 + w2 * a2
                    rr, gg, bb = _shade_pixel(
                        nx, ny, nz, ao_v, lx, ly, lz, hx, hy, hz,
                        sh["base_rgb"], sh["hi_rgb"], sh["sh_rgb"],
                        sh["spec_i"], sh["spec_exp"], sh["ao_str"], sh["rim_dark"], True,
                    )
                    # Subtle glass Fresnel opacity: more transparent face-on, richer near edges
                    nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                    ndotv = abs(nz / nl) if nl > 1e-8 else 0.5
                    src_a = max(0.08, min(0.78, base_alpha * (0.48 + 0.72 * ((1.0 - ndotv) ** 1.2))))

                    o4 = idx * 4
                    dst_a = rgba[o4 + 3] / 255.0
                    out_a = src_a + dst_a * (1.0 - src_a)
                    if out_a > 1e-6:
                        inv_oa = 1.0 / out_a
                        rgba[o4] = int((rr * src_a + rgba[o4] * dst_a * (1.0 - src_a)) * inv_oa + 0.5)
                        rgba[o4 + 1] = int((gg * src_a + rgba[o4 + 1] * dst_a * (1.0 - src_a)) * inv_oa + 0.5)
                        rgba[o4 + 2] = int((bb * src_a + rgba[o4 + 2] * dst_a * (1.0 - src_a)) * inv_oa + 0.5)
                        rgba[o4 + 3] = max(0, min(255, int(out_a * 255.0 + 0.5)))

    return DrawRasterLayer(
        x=vp_x,
        y=vp_y,
        width=vp_w,
        height=vp_h,
        png_bytes=encode_rgba_png(rw, rh, rgba),
    )


# ============================================================================
# Smooth Sub-Triangle Silhouette Contour Extraction (n · v = 0)
# ============================================================================


def _extract_smooth_silhouette_chains(
    mesh: SurfaceMesh,
    cam: Camera3D,
    cam_normals: Sequence[Vec3],
    proj_verts: Sequence[Vec3],
) -> List[List[Vec3]]:
    """Extract C^1-smooth sub-triangle zero-contours of g(p) = n(p) · v(p) = 0 and chain them."""
    # Evaluate g = n_cam · view_vec_cam at every vertex (perspective-aware!)
    g_vals: List[float] = []
    if cam.projection == "perspective":
        for v, nc in zip(mesh.verts, cam_normals):
            cx, cy, cz = cam.to_cam(v)
            # Vector from point to camera eye (0, 0, fov_dist)
            vx, vy, vz = -cx, -cy, cam.fov_dist - cz
            vl = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vl > 1e-9:
                g_vals.append((nc[0] * vx + nc[1] * vy + nc[2] * vz) / vl)
            else:
                g_vals.append(nc[2])
    else:
        g_vals = [nc[2] for nc in cam_normals]

    # Collect zero-crossing segments indexed by quantized edge endpoints so adjacent triangles join cleanly
    edge_pt_cache: Dict[Tuple[int, int], Vec3] = {}
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

    def crossing_key_pt(u: int, v: int) -> Tuple[Tuple[int, int], Vec3]:
        key = (u, v) if u < v else (v, u)
        if key not in edge_pt_cache:
            gu, gv = g_vals[u], g_vals[v]
            t = gu / (gu - gv) if abs(gu - gv) > 1e-12 else 0.5
            t = max(0.0, min(1.0, t))
            edge_pt_cache[key] = v_lerp(proj_verts[u], proj_verts[v], t)
        return key, edge_pt_cache[key]

    for i0, i1, i2 in mesh.tris:
        g0, g1, g2 = g_vals[i0], g_vals[i1], g_vals[i2]
        # Avoid degenerate zero-vertex ambiguity
        s0 = g0 >= 0.0
        s1 = g1 >= 0.0
        s2 = g2 >= 0.0
        if s0 == s1 == s2:
            continue
        cross_keys: List[Tuple[int, int]] = []
        if s0 != s1:
            cross_keys.append(crossing_key_pt(i0, i1)[0])
        if s1 != s2:
            cross_keys.append(crossing_key_pt(i1, i2)[0])
        if s2 != s0:
            cross_keys.append(crossing_key_pt(i2, i0)[0])
        if len(cross_keys) == 2:
            k0, k1 = cross_keys
            adj.setdefault(k0, []).append(k1)
            adj.setdefault(k1, []).append(k0)

    # Walk adjacency graph into smooth ordered chains
    visited_edges: set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    chains: List[List[Vec3]] = []

    def edge_norm(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    # Start from degree-1 endpoints first, then closed loops
    nodes_ordered = [n for n, nbrs in adj.items() if len(nbrs) == 1] + [n for n, nbrs in adj.items() if len(nbrs) != 1]

    for start in nodes_ordered:
        for nxt in adj[start]:
            ek = edge_norm(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain_keys = [start, nxt]
            curr = nxt
            while True:
                moved = False
                for cand in adj.get(curr, ()):
                    ek2 = edge_norm(curr, cand)
                    if ek2 not in visited_edges:
                        visited_edges.add(ek2)
                        chain_keys.append(cand)
                        curr = cand
                        moved = True
                        break
                if not moved:
                    break
            pts = [edge_pt_cache[k] for k in chain_keys]
            if len(pts) >= 3:
                chains.append(_smooth_chain_3d(pts, closed=(chain_keys[0] == chain_keys[-1])))

    return chains


def _smooth_chain_3d(pts: List[Vec3], closed: bool = False) -> List[Vec3]:
    """Single gentle Taubin-like smoothing pass to remove micro-jitter from triangle crossings."""
    n = len(pts)
    if n < 4:
        return pts
    if closed and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-4:
        ring = pts[:-1]
        nr = len(ring)
        if nr < 3:
            return pts
        out_ring: List[Vec3] = []
        for i in range(nr):
            p0 = ring[(i - 1) % nr]
            p1 = ring[i]
            p2 = ring[(i + 1) % nr]
            out_ring.append((
                0.25 * p0[0] + 0.5 * p1[0] + 0.25 * p2[0],
                0.25 * p0[1] + 0.5 * p1[1] + 0.25 * p2[1],
                0.25 * p0[2] + 0.5 * p1[2] + 0.25 * p2[2],
            ))
        out_ring.append(out_ring[0])
        return out_ring
    out: List[Vec3] = []
    for i in range(n):
        if not closed and (i == 0 or i == n - 1):
            out.append(pts[i])
            continue
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        out.append((
            0.25 * p0[0] + 0.5 * p1[0] + 0.25 * p2[0],
            0.25 * p0[1] + 0.5 * p1[1] + 0.25 * p2[1],
            0.25 * p0[2] + 0.5 * p1[2] + 0.25 * p2[2],
        ))
    return out


# ============================================================================
# Polyline Visibility Splitting & Over/Under White-Gap Detection
# ============================================================================


def _split_polyline_by_visibility(
    pts_3d: Sequence[Vec3],
    closed: bool,
    cam: Camera3D,
    occ: OcclusionBuffer,
    *,
    normals_3d: Optional[Sequence[Vec3]] = None,
    bias: float = 0.045,
    backface_cull: bool = False,
    always_visible: bool = False,
    exclude_meshes: Optional[set[int]] = None,
    cull_exclude_meshes: Optional[set[int]] = None,
) -> Tuple[List[List[Vec3]], List[List[Vec3]]]:
    """Split a 3D polyline into exact (:visible, :hidden) projected chains with binary-search transitions.

    When `cull_exclude_meshes` is provided (e.g. `transparent_meshes | {host_mesh_idx}`),
    points blocked by a DIFFERENT opaque mesh in front are culled completely (state 0)
    rather than leaking through as dashed lines.
    """
    if not pts_3d:
        return [], []
    seq = list(pts_3d)
    if closed and len(seq) >= 2:
        seq.append(seq[0])
    nseq = list(normals_3d) if normals_3d is not None else None
    if closed and nseq is not None and len(nseq) >= 2:
        nseq.append(nseq[0])

    # State: 2 = visible, 1 = self-hidden (dashed), 0 = externally occluded (culled)
    def eval_state(p3: Vec3, n3: Optional[Vec3]) -> Tuple[Vec3, int]:
        proj = cam.project(p3)
        if always_visible:
            return proj, 2
        if cull_exclude_meshes is not None:
            if occ.is_occluded(proj[0], proj[1], proj[2], bias=bias, exclude_meshes=cull_exclude_meshes):
                return proj, 0
        if backface_cull and n3 is not None:
            nc = cam.normal_to_cam(n3)
            if cam.projection == "perspective":
                cx, cy, cz = cam.to_cam(p3)
                vx, vy, vz = -cx, -cy, cam.fov_dist - cz
                if nc[0] * vx + nc[1] * vy + nc[2] * vz < -0.02:
                    return proj, 1
            else:
                if nc[2] < -0.02:
                    return proj, 1
        if occ.is_occluded(proj[0], proj[1], proj[2], bias=bias, exclude_meshes=exclude_meshes):
            return proj, 1
        return proj, 2

    projs: List[Vec3] = []
    states: List[int] = []
    for i, p3 in enumerate(seq):
        n3 = nseq[i] if nseq is not None else None
        pr, st = eval_state(p3, n3)
        projs.append(pr)
        states.append(st)

    vis_chains: List[List[Vec3]] = []
    hid_chains: List[List[Vec3]] = []
    cur_chain: List[Vec3] = [projs[0]]
    cur_st = states[0]

    for i in range(len(seq) - 1):
        if states[i + 1] == cur_st:
            cur_chain.append(projs[i + 1])
        else:
            lo, hi = 0.0, 1.0
            p_a, p_b = seq[i], seq[i + 1]
            n_a = nseq[i] if nseq is not None else None
            n_b = nseq[i + 1] if nseq is not None else None
            mid_proj = v_lerp(projs[i], projs[i + 1], 0.5)
            for _ in range(5):
                mid_t = 0.5 * (lo + hi)
                pm = v_lerp(p_a, p_b, mid_t)
                nm = v_norm(v_lerp(n_a, n_b, mid_t)) if (n_a is not None and n_b is not None) else None
                mp, ms = eval_state(pm, nm)
                mid_proj = mp
                if ms == cur_st:
                    lo = mid_t
                else:
                    hi = mid_t
            cur_chain.append(mid_proj)
            if len(cur_chain) >= 2:
                if cur_st == 2:
                    vis_chains.append(cur_chain)
                elif cur_st == 1:
                    hid_chains.append(cur_chain)
            cur_st = states[i + 1]
            cur_chain = [mid_proj, projs[i + 1]]

    if len(cur_chain) >= 2:
        if cur_st == 2:
            vis_chains.append(cur_chain)
        elif cur_st == 1:
            hid_chains.append(cur_chain)

    return vis_chains, hid_chains


def _split_projected_chain_by_occ_both_3d(
    pts_proj: Sequence[Vec3],
    occ: OcclusionBuffer,
    bias: float = 0.08,
    exclude_meshes: Optional[set[int]] = None,
) -> Tuple[List[List[Vec3]], List[List[Vec3]]]:
    """Split a projected 3D silhouette chain into (:visible frontmost, :hidden occluded) 3D fragments."""
    if len(pts_proj) < 2:
        return [], []
    flags = [not occ.is_occluded(p[0], p[1], p[2], bias=bias, exclude_meshes=exclude_meshes) for p in pts_proj]
    vis_chains: List[List[Vec3]] = []
    hid_chains: List[List[Vec3]] = []
    cur: List[Vec3] = [pts_proj[0]]
    cur_vis = flags[0]
    for i in range(1, len(pts_proj)):
        p = pts_proj[i]
        if flags[i] == cur_vis:
            cur.append(p)
        else:
            mid = v_lerp(cur[-1], p, 0.5)
            cur.append(mid)
            if len(cur) >= 2:
                (vis_chains if cur_vis else hid_chains).append(cur)
            cur_vis = flags[i]
            cur = [mid, p]
    if len(cur) >= 2:
        (vis_chains if cur_vis else hid_chains).append(cur)
    return vis_chains, hid_chains


def _split_projected_chain_by_occ_both(
    pts_proj: Sequence[Vec3],
    occ: OcclusionBuffer,
    bias: float = 0.08,
    exclude_meshes: Optional[set[int]] = None,
) -> Tuple[List[List[Vec2]], List[List[Vec2]]]:
    """Split a projected silhouette chain into (:visible frontmost, :hidden occluded) 2D fragments."""
    vis3, hid3 = _split_projected_chain_by_occ_both_3d(
        pts_proj, occ, bias=bias, exclude_meshes=exclude_meshes
    )
    return (
        [[(p[0], p[1]) for p in ch] for ch in vis3],
        [[(p[0], p[1]) for p in ch] for ch in hid3],
    )


def _optimize_camera_angles(
    center: Vec3,
    default_az: float,
    base_el: float,
    proj_mode: str,
    eff_curves: Sequence[Curve3D],
    points: Sequence[Point3D],
    focus_ids: Sequence[str],
    avoid_tangency_weight: float,
    elevation_bias: Optional[float],
) -> Tuple[float, float]:
    """Deterministic geometric energy optimizer for viewpoint selection on immersions.

    Evaluates a small symmetric candidate grid around (default_az, base_el) to maximize
    the projected 2D opening/area of SelfIntersection & Focus curves while honoring
    elevation_bias and avoiding collapsed edge-on projections.
    """
    if avoid_tangency_weight <= 0.0:
        return default_az, base_el
    # Gather priority curves (focused curves + self-intersection loci + spatial graphs)
    focus_set = set(focus_ids)
    key_curves = [
        c for c in eff_curves
        if (c.entity_id in focus_set or c.selector_path == ("SelfIntersection",) or c.selector_path[0] == "SpatialGraph")
        and len(c.points) >= 4
    ]
    if not key_curves:
        return default_az, base_el

    best_score = -1e18
    best_pair = (default_az, base_el)
    az_offsets = (-16.0, -8.0, 0.0, 8.0, 16.0)
    el_offsets = (-6.0, 0.0, 6.0)

    for daz in az_offsets:
        for delv in el_offsets:
            az = default_az + daz
            el = max(8.0, min(78.0, base_el + delv))
            cand_cam = Camera3D(center=center, azimuth_deg=az, elevation_deg=el, projection=proj_mode, fov_dist=10.5)
            # Score 1: projected 2D spread (signed loop area + bounding area) of key curves
            spread_score = 0.0
            for c in key_curves:
                step = max(1, len(c.points) // 36)
                samp = [cand_cam.project_raw(c.points[i]) for i in range(0, len(c.points), step)]
                xs = [p[0] for p in samp]
                ys = [p[1] for p in samp]
                span_x = max(xs) - min(xs)
                span_y = max(ys) - min(ys)
                # Prefer open non-collapsed projections (geometric mean of width & height)
                openness = math.sqrt(max(1e-6, span_x * span_y))
                # Slight bonus for front-facing average z of self-intersections
                z_avg = sum(p[2] for p in samp) / len(samp)
                weight = 1.6 if c.selector_path == ("SelfIntersection",) else 1.0
                spread_score += weight * (openness + 0.12 * z_avg)

            # Bonus if triple point / key vertices sit prominently in front
            for pt in points:
                _, _, pz = cand_cam.project_raw(pt.pos)
                spread_score += 0.25 * pz

            # Regularization toward canonical azimuth and stylesheet elevation_bias
            el_ref = elevation_bias if elevation_bias is not None else base_el
            reg_pen = 0.0004 * (daz * daz) + 0.0012 * ((el - el_ref) ** 2)
            score = spread_score * (0.25 + 0.05 * min(avoid_tangency_weight, 15.0)) - reg_pen
            if score > best_score:
                best_score = score
                best_pair = (az, el)

    return best_pair


def _seg_intersect_2d(
    a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2
) -> Optional[Tuple[float, float, Vec2]]:
    """Return (t_a, t_b, point) if segments a0-a1 and b0-b1 strictly intersect."""
    ax, ay = a1[0] - a0[0], a1[1] - a0[1]
    bx, by = b1[0] - b0[0], b1[1] - b0[1]
    denom = ax * by - ay * bx
    if abs(denom) < 1e-8:
        return None
    dx, dy = b0[0] - a0[0], b0[1] - a0[1]
    ta = (dx * by - dy * bx) / denom
    tb = (dx * ay - dy * ax) / denom
    if -1e-6 <= ta <= 1.0 + 1e-6 and -1e-6 <= tb <= 1.0 + 1e-6:
        ta_c = max(0.0, min(1.0, ta))
        tb_c = max(0.0, min(1.0, tb))
        return (ta_c, tb_c, (a0[0] + ta_c * ax, a0[1] + ta_c * ay))
    return None


def _extract_screen_arc(
    pts: Sequence[Vec3],
    seg_idx: int,
    t_frac: float,
    half_len_px: float,
    closed: bool = False,
) -> List[Vec2]:
    """Extract a smooth screen-space sub-polyline of arc length +-half_len_px around a crossing."""
    m = len(pts)
    if m < 2:
        return []
    p0, p1 = pts[seg_idx], pts[seg_idx + 1]
    center = (p0[0] + t_frac * (p1[0] - p0[0]), p0[1] + t_frac * (p1[1] - p0[1]))
    # Note: for closed curves split by _split_polyline_by_visibility, pts[-1] == pts[0]
    wrap = closed and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1.0
    n_unique = m - 1 if wrap else m

    back: List[Vec2] = []
    acc = 0.0
    prev = center
    idx = seg_idx
    steps = 0
    while acc < half_len_px and steps < 18:
        cur = (pts[idx][0], pts[idx][1])
        dl = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
        if acc + dl >= half_len_px and dl > 1e-6:
            f = (half_len_px - acc) / dl
            back.append((prev[0] + f * (cur[0] - prev[0]), prev[1] + f * (cur[1] - prev[1])))
            break
        back.append(cur)
        acc += dl
        prev = cur
        steps += 1
        if idx == 0:
            if wrap:
                idx = n_unique - 1
            else:
                break
        else:
            idx -= 1

    fwd: List[Vec2] = []
    acc = 0.0
    prev = center
    idx = seg_idx + 1
    steps = 0
    while acc < half_len_px and steps < 18:
        cur = (pts[idx][0], pts[idx][1])
        dl = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
        if acc + dl >= half_len_px and dl > 1e-6:
            f = (half_len_px - acc) / dl
            fwd.append((prev[0] + f * (cur[0] - prev[0]), prev[1] + f * (cur[1] - prev[1])))
            break
        fwd.append(cur)
        acc += dl
        prev = cur
        steps += 1
        if idx >= m - 1:
            if wrap:
                idx = 1
            else:
                break
        else:
            idx += 1

    return list(reversed(back)) + [center] + fwd


def _polyline_len_2d(pts: Sequence[Vec2]) -> float:
    total = 0.0
    for i in range(len(pts) - 1):
        total += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
    return total


@dataclass
class _CrossingChain:
    points: List[Vec3]
    gap_width: float
    gap_color: str
    stroke_width: float
    stroke_color: str
    dash_array: Optional[List[float]]
    base_z: float
    owner_id: str = ""
    host_id: Optional[str] = None
    is_silhouette: bool = False


def _emit_crossing_white_gaps(
    chains_3d: List[_CrossingChain],
    out_polylines: List[DrawPolyline],
    *,
    translucent_bg: bool = False,
) -> None:
    """Detect screen-space 3D curve & silhouette crossings and draw depth-sorted curved white-gap bridges."""
    chain_lens: List[int] = []
    chain_closed: List[bool] = []
    segs: List[Tuple[int, int, Vec3, Vec3, float, float, float, float]] = []
    for cid, ch in enumerate(chains_3d):
        pts = ch.points
        n_seg = max(0, len(pts) - 1)
        chain_lens.append(n_seg)
        is_cl = len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 2.0
        chain_closed.append(is_cl)
        if ch.gap_width <= 0.0:
            continue
        for si in range(n_seg):
            p0, p1 = pts[si], pts[si + 1]
            minx, maxx = (p0[0], p1[0]) if p0[0] < p1[0] else (p1[0], p0[0])
            miny, maxy = (p0[1], p1[1]) if p0[1] < p1[1] else (p1[1], p0[1])
            segs.append((cid, si, p0, p1, minx, maxx, miny, maxy))

    n = len(segs)
    if n < 2 or n > 4800:
        return

    # Each entry: (z_over_3d, over_cid, over_si, over_t, under_cid, hit_xy, sin_angle)
    raw_crossings: List[Tuple[float, int, int, float, int, Vec2, float]] = []
    for i in range(n):
        c1, s1, a0, a1, minx1, maxx1, miny1, maxy1 = segs[i]
        ch1 = chains_3d[c1]
        for j in range(i + 1, n):
            c2, s2, b0, b1, minx2, maxx2, miny2, maxy2 = segs[j]
            if c1 == c2:
                diff = abs(s1 - s2)
                if diff <= 4:
                    continue
                if chain_closed[c1] and (chain_lens[c1] - diff) <= 4:
                    continue
            if maxx1 < minx2 or maxx2 < minx1 or maxy1 < miny2 or maxy2 < miny1:
                continue
            hit = _seg_intersect_2d((a0[0], a0[1]), (a1[0], a1[1]), (b0[0], b0[1]), (b1[0], b1[1]))
            if hit is None:
                continue
            ta, tb, hit_xy = hit
            za = a0[2] + ta * (a1[2] - a0[2])
            zb = b0[2] + tb * (b1[2] - b0[2])
            dz = abs(za - zb)
            if dz < 0.045:
                continue
            ch2 = chains_3d[c2]
            # Never break tangent attachment junctions where a surface curve touches its own host silhouette
            if (
                (ch1.is_silhouette and ch2.host_id and ch2.host_id == ch1.owner_id)
                or (ch2.is_silhouette and ch1.host_id and ch1.host_id == ch2.owner_id)
            ) and dz < 0.24:
                continue
            if ch1.is_silhouette and ch2.is_silhouette and ch1.owner_id == ch2.owner_id and dz < 0.16:
                continue
            # Skip hidden-vs-silhouette junctions on the same host surface
            if ch1.host_id and ch1.host_id == ch2.host_id and ch1.owner_id == ch2.owner_id and dz < 0.16:
                continue

            u1x, u1y = a1[0] - a0[0], a1[1] - a0[1]
            u2x, u2y = b1[0] - b0[0], b1[1] - b0[1]
            l1 = math.hypot(u1x, u1y)
            l2 = math.hypot(u2x, u2y)
            sin_ang = abs(u1x * u2y - u1y * u2x) / max(1e-6, l1 * l2) if (l1 > 1e-6 and l2 > 1e-6) else 1.0

            if za > zb:
                raw_crossings.append((za, c1, s1, ta, c2, hit_xy, sin_ang))
            else:
                raw_crossings.append((zb, c2, s2, tb, c1, hit_xy, sin_ang))

    # Deduplicate micro-duplicate intersections between the same pair of chains
    dedup: List[Tuple[float, int, int, float, int, Vec2, float]] = []
    for item in raw_crossings:
        _, oc, _, _, uc, hxy, _ = item
        pair = (oc, uc) if oc < uc else (uc, oc)
        dup = False
        for prev in dedup:
            _, poc, _, _, puc, phxy, _ = prev
            ppair = (poc, puc) if poc < puc else (puc, poc)
            if pair == ppair and math.hypot(hxy[0] - phxy[0], hxy[1] - phxy[1]) < 4.5:
                dup = True
                break
        if not dup:
            dedup.append(item)

    # Sort crossings strictly back-to-front by over-strand 3D camera depth
    dedup.sort(key=lambda item: item[0])

    # Emit crisp curved halo gap + curved over-strand redraw at each crossing
    for rank, (_, over_cid, over_si, over_t, under_cid, _, sin_ang) in enumerate(dedup):
        over_ch = chains_3d[over_cid]
        under_ch = chains_3d[under_cid]
        pts_chain = over_ch.points
        is_cl = chain_closed[over_cid]
        under_is_hid = under_ch.base_z < 15.0
        over_is_hid = over_ch.base_z < 15.0

        gw = over_ch.gap_width if over_ch.gap_width > 0.0 else under_ch.gap_width
        gc = over_ch.gap_color or under_ch.gap_color
        sw = over_ch.stroke_width
        sc = over_ch.stroke_color
        sd = over_ch.dash_array if over_is_hid else None

        eff_gw = gw * (0.68 if (under_is_hid and translucent_bg) else (0.76 if translucent_bg else 1.0))
        under_span = 0.5 * under_ch.stroke_width / max(0.52, sin_ang) + 1.8
        half_len = min(13.5, max(4.8, eff_gw * 0.95, under_span))
        gap_arc = _extract_screen_arc(pts_chain, over_si, over_t, half_len, closed=is_cl)
        over_arc = _extract_screen_arc(pts_chain, over_si, over_t, half_len + 2.4, closed=is_cl)

        gap_op = 0.85 if (under_is_hid and translucent_bg) else (0.90 if translucent_bg else 1.0)
        gap_col = "#F2F7FD" if (translucent_bg and gc.upper() == "#FFFFFF") else gc

        if under_is_hid and not over_is_hid:
            # Foreground strand crossing over a background dashed curve:
            # cut strictly right above the hidden dashed layer (z=10) so foreground lines are never notched!
            z_gap = 10.3 + rank * 0.002
            if len(gap_arc) >= 2:
                out_polylines.append(
                    DrawPolyline(
                        points=gap_arc,
                        closed=False,
                        stroke=gap_col,
                        stroke_width=eff_gw + sw + 1.4,
                        line_cap="butt",
                        line_join="round",
                        opacity=gap_op,
                        z_order=z_gap,
                    )
                )
            continue

        if under_is_hid and over_is_hid:
            z_gap = 10.2 + rank * 0.002
            z_ov = z_gap + 0.001
        else:
            z_gap = 35.0 + rank * 0.01
            z_ov = z_gap + 0.004

        if len(gap_arc) >= 2:
            out_polylines.append(
                DrawPolyline(
                    points=gap_arc,
                    closed=False,
                    stroke=gap_col,
                    stroke_width=eff_gw + sw + 1.4,
                    line_cap="butt",
                    line_join="round",
                    opacity=gap_op,
                    z_order=z_gap,
                )
            )
        if len(over_arc) >= 2:
            out_polylines.append(
                DrawPolyline(
                    points=over_arc,
                    closed=False,
                    stroke=sc,
                    stroke_width=sw,
                    dash_array=sd,
                    line_cap="round",
                    line_join="round",
                    z_order=z_ov,
                )
            )


# ============================================================================
# Smart Label Placement
# ============================================================================


def _pick_label_position(
    chains: List[List[Vec2]],
    center_xy: Vec2,
    placed: List[Vec2],
    vp_bounds: Tuple[float, float, float, float],
    offset_px: float = 15.0,
    prefer_radial_outer: bool = False,
) -> Optional[Vec2]:
    """Pick the clearest uncrowded point along visible curve chains for a math label."""
    candidates: List[Tuple[float, Vec2]] = []
    min_x, min_y, max_x, max_y = vp_bounds
    cx, cy = center_xy

    if prefer_radial_outer:
        # Place label cleanly outside the curve's outermost radial point (ideal for covering valley curves & right cuffs!)
        best_pt: Optional[Vec2] = None
        best_r = -1.0
        for ch in chains:
            for p in ch:
                rr = math.hypot(p[0] - cx, p[1] - cy)
                if rr > best_r:
                    best_r = rr
                    best_pt = p
        if best_pt is not None and best_r > 1e-4:
            rx = (best_pt[0] - cx) / best_r
            ry = (best_pt[1] - cy) / best_r
            cand = (best_pt[0] + rx * max(20.0, offset_px), best_pt[1] + ry * max(20.0, offset_px))
            cand = (
                max(min_x + 16.0, min(max_x - 16.0, cand[0])),
                max(min_y + 14.0, min(max_y - 14.0, cand[1])),
            )
            if all(math.hypot(cand[0] - q[0], cand[1] - q[1]) >= 22.0 for q in placed):
                return cand

    for ch in chains:
        n = len(ch)
        if n < 2:
            continue
        # Sample up to 6 points along each visible chain
        step = max(1, n // 6)
        for idx in range(step // 2, n - 1, step):
            p = ch[idx]
            p_prev = ch[max(0, idx - 1)]
            p_next = ch[min(n - 1, idx + 1)]
            tx, ty = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
            tl = math.hypot(tx, ty)
            if tl < 1e-6:
                continue
            # Outward normal pointing away from panel centroid
            nx, ny = -ty / tl, tx / tl
            if nx * (p[0] - cx) + ny * (p[1] - cy) < 0.0:
                nx, ny = -nx, -ny
            cand = (p[0] + nx * offset_px, p[1] + ny * offset_px)
            # Keep safely inside panel frame with comfortable margin for math labels
            if not (min_x + 22 <= cand[0] <= max_x - 22 and min_y + 16 <= cand[1] <= max_y - 16):
                continue
            # Prefer points farther from existing labels and slightly outward from center
            min_d = min((math.hypot(cand[0] - q[0], cand[1] - q[1]) for q in placed), default=120.0)
            out_score = math.hypot(cand[0] - cx, cand[1] - cy) * 0.25
            score = min(min_d, 90.0) + out_score
            candidates.append((score, cand))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


# ============================================================================
# 3D Panel Rendering Pipeline
# ============================================================================


def _render_3d_panel(
    scene: PanelScene,
    style: StyleEngine,
    panel: IRPanel,
    px: float,
    py: float,
    pw: float,
    ph: float,
) -> RenderedPanel:
    canvas_p = style.query(("Canvas",))
    cam_p = style.query(("Camera",))
    lbl_p = style.query(("Label",))

    bg = canvas_p.get_color("background", "#FFFFFF")
    pad = canvas_p.get_px("padding", 10.0) + 14.0
    title_h = 30.0 if panel.title_latex else 6.0
    caption_h = 30.0 if panel.caption_latex else 0.0
    vp_x = px + 8.0
    vp_y = py + title_h
    vp_w = pw - 16.0
    vp_h = max(40.0, ph - title_h - caption_h - 10.0)

    rpanel = RenderedPanel(
        x=px,
        y=py,
        width=pw,
        height=ph,
        background=bg,
        title_latex=panel.title_latex,
        caption_latex=panel.caption_latex,
    )

    # Resolve 1D knot/link tubes according to active stylesheet:
    #   - Volumetric shaded style (modern_shaded / knot_tube): smooth 3D Phong tube meshes + silhouettes
    #   - Flat line-art style (hatcher_bw): pure vector 2.5D HLR strands with curved white-gap crossings
    eff_meshes: List[SurfaceMesh] = list(scene.meshes)
    eff_curves: List[Curve3D] = list(scene.curves)
    bottom_knot_labels: List[str] = []
    comp_tube_labels: List[KnotTube3D] = []

    for kt in scene.knot_tubes:
        kt_sh = style.query(("Surface", "Shading"), role=kt.role, tags=kt.tags)
        if kt_sh.get_str("model", "flat") != "flat":
            eff_meshes.append(kt.tube_mesh)
        else:
            eff_curves.append(
                Curve3D(
                    entity_id=kt.entity_id,
                    points=kt.centerline,
                    closed=True,
                    selector_path=("SpatialGraph", "Edge"),
                    role=kt.role,
                    tags=list(kt.tags),
                    label_latex=None,
                )
            )
        if kt.component_label_latex:
            comp_tube_labels.append(kt)
        if kt.label_latex:
            bottom_knot_labels.append(kt.label_latex)

    # Reserve clean bottom margin for knot caption if present
    if bottom_knot_labels:
        vp_h = max(60.0, vp_h - 22.0)

    # Gather all 3D points to determine scene centroid & bounding box
    all_pts: List[Vec3] = []
    for m in eff_meshes:
        all_pts.extend(m.verts)
    for c in eff_curves:
        all_pts.extend(c.points)
    for pt in scene.points:
        all_pts.append(pt.pos)
    if not all_pts:
        return rpanel

    cx = 0.5 * (min(p[0] for p in all_pts) + max(p[0] for p in all_pts))
    cy = 0.5 * (min(p[1] for p in all_pts) + max(p[1] for p in all_pts))
    cz = 0.5 * (min(p[2] for p in all_pts) + max(p[2] for p in all_pts))

    proj_mode = cam_p.get_str("projection", "orthographic")
    # Blend stylesheet elevation_bias with canonical topology viewpoint
    el_deg = scene.default_elevation_deg
    style_el_opt: Optional[float] = None
    if cam_p.first("elevation_bias") is not None:
        style_el = cam_p.get_deg("elevation_bias", el_deg)
        style_el_opt = style_el
        # Keep multi-genus handles, Boy's surface, & knots tilted cleanly to reveal topology
        if el_deg >= 42.0:
            el_deg = max(el_deg, style_el)
        elif scene.default_elevation_deg < 22.0:
            # Upright classic glass Klein bottle & wedge bouquets look best near 14-22 deg
            el_deg = min(22.0, style_el)
        elif scene.default_azimuth_deg == 0.0:
            # Preserve clean front-on Hatcher elevation for nested shells, tangent spheres & CW disks
            el_deg = min(el_deg, style_el)
        else:
            el_deg = style_el

    az_deg = scene.default_azimuth_deg
    if any(m.is_immersion for m in eff_meshes):
        az_deg, el_deg = _optimize_camera_angles(
            center=(cx, cy, cz),
            default_az=az_deg,
            base_el=el_deg,
            proj_mode=proj_mode,
            eff_curves=eff_curves,
            points=scene.points,
            focus_ids=scene.focus_ids,
            avoid_tangency_weight=cam_p.get_float("avoid_tangency_weight", 6.0),
            elevation_bias=style_el_opt if el_deg < 38.0 else el_deg,
        )

    cam = Camera3D(
        center=(cx, cy, cz),
        azimuth_deg=az_deg,
        elevation_deg=el_deg,
        projection=proj_mode,
        fov_dist=10.5,
    )
    cam.fit_viewport(all_pts, vp_x, vp_y, vp_w, vp_h, pad=pad)

    # Project meshes & ALWAYS populate exact Multi-Layer HLR occlusion buffer (even for X-ray/translucent shells!)
    occ = OcclusionBuffer(vp_x - 20.0, vp_y - 20.0, vp_w + 40.0, vp_h + 40.0, grid_n=44)
    proj_meshes: List[Tuple[SurfaceMesh, List[Vec3], List[Vec3]]] = []
    shaded_meshes: List[Tuple[SurfaceMesh, List[Vec3], List[Vec3], Dict[str, Any]]] = []
    mesh_id_to_idx: Dict[str, int] = {}
    transparent_mesh_indices: set[int] = set()
    any_xray = False

    for m_idx, mesh in enumerate(eff_meshes):
        pv = [cam.project(v) for v in mesh.verts]
        cn = [cam.normal_to_cam(n) for n in mesh.normals]
        proj_meshes.append((mesh, pv, cn))
        mesh_id_to_idx[mesh.entity_id] = m_idx
        occ.add_mesh(pv, mesh.tris, m_idx)

        sh_p = style.query(("Surface", "Shading"), role=mesh.role, tags=mesh.tags)
        sh_model = sh_p.get_str("model", "flat")
        opacity = sh_p.get_float("opacity", 1.0)
        occ_mode = sh_p.get_str("occlusion", "opaque").lower()
        if mesh.transparent_shell or occ_mode == "transparent":
            transparent_mesh_indices.add(m_idx)
        if opacity < 0.85:
            any_xray = True

        if sh_model != "flat" and opacity > 0.01:
            base_rgb = sh_p.get_rgb("base_color", "#B7D2F0")
            hi_rgb = sh_p.get_rgb("highlight_color", "#F4F9FF")
            sh_rgb = sh_p.get_rgb("shadow_color", "#3E6FAE")
            shaded_meshes.append((
                mesh,
                pv,
                cn,
                {
                    "base_rgb": base_rgb,
                    "hi_rgb": hi_rgb,
                    "sh_rgb": sh_rgb,
                    "spec_i": sh_p.get_float("specular_intensity", 0.38),
                    "spec_exp": sh_p.get_float("specular_exponent", 18.0),
                    "ao_str": sh_p.get_float("ambient_occlusion", 0.45),
                    "rim_dark": sh_p.get_float("rim_darkening", 0.25),
                    "light_dir": sh_p.get_vec3("light_dir", (-0.35, 0.55, 0.76)),
                    "opacity": opacity,
                },
            ))
        elif sh_model == "flat" and mesh.flat_fill_polygon is not None and opacity > 0.01:
            # Pure vector flat-filled interior disk (e.g. Hatcher B/W gray meridian disks)
            proj_poly = [cam.project(v) for v in mesh.flat_fill_polygon]
            rpanel.polylines.append(
                DrawPolyline(
                    points=[(p[0], p[1]) for p in proj_poly],
                    closed=True,
                    stroke="none",
                    stroke_width=0.0,
                    fill=sh_p.get_color("base_color", "#D4D4D4"),
                    opacity=opacity,
                    z_order=5.0,
                )
            )

    # Project optional face patches
    proj_patches = [(fp, [cam.project(v) for v in fp.verts]) for fp in scene.face_patches]

    # --- Layer 1: Smooth Phong / X-Ray Surface Shading Raster ----------------
    if shaded_meshes:
        ss = 1.75 if any(m.is_immersion for m, _, _, _ in shaded_meshes) else 1.35
        raster = _rasterize_shaded_meshes(shaded_meshes, proj_patches, vp_x, vp_y, vp_w, vp_h, supersample=ss)
        if raster is not None:
            rpanel.raster_layers.append(raster)

    # --- Layer 1.5: Sparse Depth-Cued Isoparametric Guide Ribs (Immersions) --
    sil_exclude: Optional[set[int]] = transparent_mesh_indices if transparent_mesh_indices else None
    crossing_for_gaps: List[_CrossingChain] = []

    for mesh, _, _ in proj_meshes:
        if not (mesh.is_immersion and mesh.guide_curves):
            continue
        g_vis_p = style.query(("Surface", "Guide"), role=mesh.role, tags=mesh.tags, states=("visible",))
        g_hid_p = style.query(("Surface", "Guide"), role=mesh.role, tags=mesh.tags, states=("hidden",))
        if g_vis_p.is_hidden() and g_hid_p.is_hidden():
            continue
        for g_pts, g_closed in mesh.guide_curves:
            gv_c, gh_c = _split_polyline_by_visibility(
                g_pts, g_closed, cam, occ, bias=0.085, exclude_meshes=sil_exclude
            )
            if not g_hid_p.is_hidden() and g_hid_p.first("stroke") is not None:
                for ch in gh_c:
                    rpanel.polylines.append(
                        DrawPolyline(
                            points=[(p[0], p[1]) for p in ch],
                            closed=False,
                            stroke=g_hid_p.get_color("stroke", "#9BB0C9"),
                            stroke_width=g_hid_p.get_px("stroke_width", 0.42),
                            dash_array=g_hid_p.get_dash_px(),
                            opacity=g_hid_p.get_float("opacity", 0.20),
                            z_order=6.0,
                        )
                    )
            if not g_vis_p.is_hidden() and g_vis_p.first("stroke") is not None:
                for ch in gv_c:
                    rpanel.polylines.append(
                        DrawPolyline(
                            points=[(p[0], p[1]) for p in ch],
                            closed=False,
                            stroke=g_vis_p.get_color("stroke", "#6B89AC"),
                            stroke_width=g_vis_p.get_px("stroke_width", 0.55),
                            dash_array=g_vis_p.get_dash_px(),
                            opacity=g_vis_p.get_float("opacity", 0.42),
                            z_order=8.0,
                        )
                    )

    # --- Layer 2: Multi-Layer HLR Silhouettes & Open Manifold Boundaries -----
    for mesh, pv, cn in proj_meshes:
        if not mesh.skip_silhouette:
            sil_vis_p = style.query(("Silhouette",), role=mesh.role, tags=mesh.tags, states=("visible",))
            sil_hid_p = style.query(("Silhouette",), role=mesh.role, tags=mesh.tags, states=("hidden",))
            sil_und_p = style.query(("Silhouette",), role=mesh.role, tags=mesh.tags, states=("under",))
            sil_gap_w = sil_und_p.get_px("gap_width", 0.0) if sil_und_p.first("gap_width") is not None else 0.0
            sil_gap_c = sil_und_p.get_color("gap_color", bg)
            if not (sil_vis_p.is_hidden() and sil_hid_p.is_hidden()):
                sil_chains_3d = _extract_smooth_silhouette_chains(mesh, cam, cn, pv)
                sil_bias = 0.24 if "knot_tube" in mesh.tags else (0.14 if mesh.is_immersion else 0.22)
                min_sil_px = 7.5 if mesh.is_immersion else 0.0
                for ch3 in sil_chains_3d:
                    vis_parts_3d, hid_parts_3d = _split_projected_chain_by_occ_both_3d(
                        ch3, occ, bias=sil_bias, exclude_meshes=sil_exclude
                    )
                    if not sil_hid_p.is_hidden() and sil_hid_p.first("stroke") is not None:
                        h_str = sil_hid_p.get_color("stroke", "#94A8C0")
                        h_w = sil_hid_p.get_px("stroke_width", 0.72)
                        h_dash = sil_hid_p.get_dash_px()
                        for pts3 in hid_parts_3d:
                            pts2 = [(p[0], p[1]) for p in pts3]
                            if len(pts2) >= 2 and _polyline_len_2d(pts2) >= min_sil_px:
                                rpanel.polylines.append(
                                    DrawPolyline(
                                        points=pts2,
                                        closed=False,
                                        stroke=h_str,
                                        stroke_width=h_w,
                                        dash_array=h_dash,
                                        line_cap="round",
                                        line_join="round",
                                        opacity=0.80,
                                        z_order=11.0,
                                    )
                                )
                    if not sil_vis_p.is_hidden():
                        v_str = sil_vis_p.get_color("stroke", "#000000")
                        v_w = sil_vis_p.get_px("stroke_width", 1.4)
                        v_join = sil_vis_p.get_str("line_join", "round")
                        v_cap = sil_vis_p.get_str("line_cap", "round")
                        for pts3 in vis_parts_3d:
                            pts2 = [(p[0], p[1]) for p in pts3]
                            if len(pts2) >= 2 and _polyline_len_2d(pts2) >= min_sil_px:
                                rpanel.polylines.append(
                                    DrawPolyline(
                                        points=pts2,
                                        closed=False,
                                        stroke=v_str,
                                        stroke_width=v_w,
                                        line_cap=v_cap,
                                        line_join=v_join,
                                        opacity=1.0,
                                        z_order=20.0,
                                    )
                                )
                                if sil_gap_w > 0.0:
                                    crossing_for_gaps.append(
                                        _CrossingChain(
                                            points=pts3,
                                            gap_width=sil_gap_w,
                                            gap_color=sil_gap_c,
                                            stroke_width=v_w,
                                            stroke_color=v_str,
                                            dash_array=None,
                                            base_z=20.0,
                                            owner_id=mesh.entity_id,
                                            host_id=mesh.entity_id,
                                            is_silhouette=True,
                                        )
                                    )

        # Open boundary loops \partial M (e.g. flared cuffs of Sigma_{2,1}, Sigma_{3,2})
        for bloop in mesh.boundary_loops:
            b_vis_p = style.query(("Boundary",), role=mesh.role, tags=mesh.tags, states=("visible",))
            b_hid_p = style.query(("Boundary",), role=mesh.role, tags=mesh.tags, states=("hidden",))
            vis_c, hid_c = _split_polyline_by_visibility(
                bloop, True, cam, occ, bias=0.05, exclude_meshes=sil_exclude
            )
            if not b_hid_p.is_hidden():
                for ch in hid_c:
                    rpanel.polylines.append(
                        DrawPolyline(
                            points=[(p[0], p[1]) for p in ch],
                            closed=False,
                            stroke=b_hid_p.get_color("stroke", "#444444"),
                            stroke_width=b_hid_p.get_px("stroke_width", 0.85),
                            dash_array=b_hid_p.get_dash_px(),
                            z_order=12.0,
                        )
                    )
            if not b_vis_p.is_hidden():
                for ch in vis_c:
                    rpanel.polylines.append(
                        DrawPolyline(
                            points=[(p[0], p[1]) for p in ch],
                            closed=False,
                            stroke=b_vis_p.get_color("stroke", "#000000"),
                            stroke_width=b_vis_p.get_px("stroke_width", 1.35),
                            z_order=22.0,
                        )
                    )

    # --- Layer 3: Submanifold Curves, Triangulation Edges, Self-Intersections & Spines ---
    placed_labels: List[Vec2] = []
    vp_center = (vp_x + 0.5 * vp_w, vp_y + 0.5 * vp_h)
    vp_bounds = (vp_x, vp_y, vp_x + vp_w, vp_y + vp_h)
    is_mono_panel = _is_monochrome_style(style)

    for curve in eff_curves:
        vis_p = style.query(curve.selector_path, role=curve.role, tags=curve.tags, states=("visible",))
        hid_p = style.query(curve.selector_path, role=curve.role, tags=curve.tags, states=("hidden",))
        und_p = style.query(curve.selector_path, role=curve.role, tags=curve.tags, states=("under",))

        is_self_int = curve.selector_path == ("SelfIntersection",)
        is_spatial = curve.selector_path[0] == "SpatialGraph"
        use_backface = (curve.surface_normals is not None) and (not is_self_int) and (not is_spatial)

        # Transparent shells do NOT hide curves inside/behind them, while curves attached
        # to a transparent shell still self-occlude cleanly against their own host surface!
        # Conversely, in multi-opaque-mesh scenes (e.g. tangent sphere rings), curves hidden
        # behind a DIFFERENT opaque mesh are culled rather than bleeding through as dashed lines.
        curve_exclude: Optional[set[int]] = None
        cull_exclude: Optional[set[int]] = None
        host_idx = mesh_id_to_idx.get(curve.host_surface_id) if curve.host_surface_id else None
        is_cell_line = ("cell_edge" in curve.tags) or ("cell_seam" in curve.tags)
        if transparent_mesh_indices and not is_cell_line:
            if host_idx is not None and host_idx in transparent_mesh_indices:
                rem = transparent_mesh_indices - {host_idx}
                curve_exclude = rem if rem else None
            else:
                curve_exclude = transparent_mesh_indices
        elif transparent_mesh_indices and is_cell_line:
            # Let translucent solid_shell exterior faces occlude back cell edges so they render dashed!
            non_shell_trans = {
                idx for idx in transparent_mesh_indices
                if "solid_shell" not in eff_meshes[idx].tags
            }
            curve_exclude = non_shell_trans if non_shell_trans else None

        opaque_indices = {i for i in range(len(eff_meshes)) if i not in transparent_mesh_indices}
        if host_idx is not None and host_idx in opaque_indices and len(opaque_indices) >= 2:
            cull_exclude = transparent_mesh_indices | {host_idx}

        # ALWAYS run real exact Multi-Layer HLR so both opaque B/W and translucent X-ray
        # display strict front-solid / back-dashed spatial depth cues!
        curve_bias = 0.065 if is_self_int else (0.045 if is_spatial else 0.055)
        vis_chains, hid_chains = _split_polyline_by_visibility(
            curve.points,
            curve.closed,
            cam,
            occ,
            normals_3d=curve.surface_normals,
            bias=curve_bias,
            backface_cull=use_backface,
            exclude_meshes=curve_exclude,
            cull_exclude_meshes=cull_exclude,
        )

        gap_w = und_p.get_px("gap_width", 0.0) if und_p.first("gap_width") is not None else 0.0
        gap_c = und_p.get_color("gap_color", bg)

        # Hidden segments (dashed back-side lines; spatial graphs & shell curves participate in 3D crossing white-gaps!)
        if not hid_p.is_hidden():
            h_stroke = hid_p.get_color("stroke", "#555555")
            h_w = hid_p.get_px("stroke_width", 0.85)
            h_dash = hid_p.get_dash_px()
            for ch in hid_chains:
                rpanel.polylines.append(
                    DrawPolyline(
                        points=[(p[0], p[1]) for p in ch],
                        closed=False,
                        stroke=h_stroke,
                        stroke_width=h_w,
                        dash_array=h_dash,
                        line_cap=hid_p.get_str("line_cap", "round"),
                        z_order=10.0,
                    )
                )
                if gap_w > 0.0 and (is_spatial or (bool(transparent_mesh_indices) and curve.host_surface_id is not None)):
                    crossing_for_gaps.append(
                        _CrossingChain(
                            points=ch,
                            gap_width=gap_w,
                            gap_color=gap_c,
                            stroke_width=h_w,
                            stroke_color=h_stroke,
                            dash_array=h_dash,
                            base_z=10.0,
                            owner_id=curve.entity_id,
                            host_id=curve.host_surface_id,
                            is_silhouette=False,
                        )
                    )

        # Visible segments
        v_stroke = vis_p.get_color("stroke", "#000000")
        if not vis_p.is_hidden():
            v_w = vis_p.get_px("stroke_width", 1.3)
            v_dash = vis_p.get_dash_px()
            v_cap = vis_p.get_str("line_cap", "round")
            z_ord = 30.0 if curve.role == "emphasis" else (28.0 if is_spatial or is_self_int else 25.0)

            for ch in vis_chains:
                rpanel.polylines.append(
                    DrawPolyline(
                        points=[(p[0], p[1]) for p in ch],
                        closed=False,
                        stroke=v_stroke,
                        stroke_width=v_w,
                        dash_array=v_dash,
                        line_cap=v_cap,
                        z_order=z_ord,
                    )
                )
                if gap_w > 0.0 and curve.selector_path != ("Submanifold", "Edge"):
                    crossing_for_gaps.append(
                        _CrossingChain(
                            points=ch,
                            gap_width=gap_w,
                            gap_color=gap_c,
                            stroke_width=v_w,
                            stroke_color=v_stroke,
                            dash_array=v_dash,
                            base_z=z_ord,
                            owner_id=curve.entity_id,
                            host_id=curve.host_surface_id,
                            is_silhouette=False,
                        )
                    )

        # Place annotation label if requested (match component stroke color in color styles)
        if curve.label_latex:
            lbl_chains = [[(p[0], p[1]) for p in ch] for ch in (vis_chains or hid_chains)]
            prefer_outer = ("cover_lift" in curve.tags) or ("outer_label" in curve.tags) or ("knot_tube" in curve.tags)
            lpos = _pick_label_position(
                lbl_chains,
                vp_center,
                placed_labels,
                vp_bounds,
                offset_px=34.0 if "cover_lift" in curve.tags else (24.0 if ("outer_label" in curve.tags) else (18.0 if "knot_tube" in curve.tags else 15.0)),
                prefer_radial_outer=prefer_outer,
            )
            if lpos is not None:
                placed_labels.append(lpos)
                use_curve_col = (not is_mono_panel) and (is_spatial or is_self_int)
                l_col = v_stroke if use_curve_col else lbl_p.get_color("color", "#000000")
                rpanel.labels.append(
                    DrawLabel(
                        x=lpos[0],
                        y=lpos[1],
                        latex=curve.label_latex,
                        font_size=lbl_p.get_px("font_size", 10.0),
                        color=l_col,
                        halo_color=lbl_p.get_color("halo_color", "#FFFFFF"),
                        halo_width=lbl_p.get_px("halo_width", 1.8),
                    )
                )

    # Emit crisp HLR white-gap crossing bridges across visible & spatial hidden strands
    _emit_crossing_white_gaps(crossing_for_gaps, rpanel.polylines, translucent_bg=bool(shaded_meshes))

    # --- Layer 4: Foreground Vertices & Triple Points (with Crisp White Halos) ---
    for pt in scene.points:
        vis_p = style.query(pt.selector_path, role=pt.role, tags=pt.tags, states=("visible",))
        hid_p = style.query(pt.selector_path, role=pt.role, tags=pt.tags, states=("hidden",))
        proj = cam.project(pt.pos)

        is_vis = True
        pt_host_idx = mesh_id_to_idx.get(pt.host_surface_id) if pt.host_surface_id else None
        pt_on_trans = (pt_host_idx is not None and pt_host_idx in transparent_mesh_indices)
        if not any_xray and not pt_on_trans:
            clamp = vis_p.get_str("silhouette_clamp", "")
            if pt.surface_normal is not None:
                nc = cam.normal_to_cam(pt.surface_normal)
                if cam.projection == "perspective":
                    cx_p, cy_p, cz_p = cam.to_cam(pt.pos)
                    ndv = nc[0] * (-cx_p) + nc[1] * (-cy_p) + nc[2] * (cam.fov_dist - cz_p)
                else:
                    ndv = nc[2]
                thresh = -0.14 if clamp == "keep_visible" else -0.02
                if ndv < thresh:
                    is_vis = False
            if is_vis and occ.is_occluded(
                proj[0],
                proj[1],
                proj[2],
                bias=0.14 if clamp == "keep_visible" else 0.05,
                exclude_meshes=sil_exclude,
            ):
                is_vis = False

        active_p = vis_p if is_vis else hid_p
        if active_p.is_hidden():
            continue
        rpanel.circles.append(
            DrawCircle(
                cx=proj[0],
                cy=proj[1],
                radius=active_p.get_px("radius", 2.4),
                fill=active_p.get_color("fill", "#000000"),
                halo_color=active_p.get_color("halo_color", "#FFFFFF"),
                halo_width=active_p.get_px("halo_width", 1.2),
                z_order=50.0,
            )
        )
        if pt.label_latex and is_vis:
            min_xb, min_yb, max_xb, max_yb = vp_bounds
            if pt.surface_normal is not None:
                p_out = cam.project((
                    pt.pos[0] + 0.25 * pt.surface_normal[0],
                    pt.pos[1] + 0.25 * pt.surface_normal[1],
                    pt.pos[2] + 0.25 * pt.surface_normal[2],
                ))
                dx_o, dy_o = p_out[0] - proj[0], p_out[1] - proj[1]
                dl_o = math.hypot(dx_o, dy_o)
                if dl_o > 1e-4:
                    lx_p = proj[0] + 15.0 * (dx_o / dl_o)
                    ly_p = proj[1] + 15.0 * (dy_o / dl_o)
                else:
                    lx_p, ly_p = proj[0] - 15.0, proj[1] + 12.0
            else:
                cand_offs = [(0.0, 23.0), (0.0, -23.0), (-16.0, 16.0), (16.0, 16.0)]
                best_p = (proj[0], proj[1] + 23.0)
                best_d = -1.0
                for ox, oy in cand_offs:
                    cx_c = max(min_xb + 14.0, min(max_xb - 14.0, proj[0] + ox))
                    cy_c = max(min_yb + 14.0, min(max_yb - 14.0, proj[1] + oy))
                    md = min((math.hypot(cx_c - q[0], cy_c - q[1]) for q in placed_labels), default=999.0)
                    if md > best_d:
                        best_d = md
                        best_p = (cx_c, cy_c)
                lx_p, ly_p = best_p
            lx_p = max(min_xb + 14.0, min(max_xb - 14.0, lx_p))
            ly_p = max(min_yb + 14.0, min(max_yb - 14.0, ly_p))
            placed_labels.append((lx_p, ly_p))
            rpanel.labels.append(
                DrawLabel(
                    x=lx_p,
                    y=ly_p,
                    latex=pt.label_latex,
                    font_size=lbl_p.get_px("font_size", 10.0),
                    color=lbl_p.get_color("color", "#000000"),
                    halo_color=lbl_p.get_color("halo_color", "#FFFFFF"),
                    halo_width=lbl_p.get_px("halo_width", 1.8),
                )
            )

    # In-scene component labels for 1D knot/link components (unified across shaded & monochrome presets)
    for kt in comp_tube_labels:
        if not kt.component_label_latex:
            continue
        proj_c = [(p[0], p[1]) for p in (cam.project(v) for v in kt.centerline)]
        lpos = _pick_label_position(
            [proj_c],
            vp_center,
            placed_labels,
            vp_bounds,
            offset_px=20.0,
            prefer_radial_outer=True,
        )
        if lpos is not None:
            placed_labels.append(lpos)
            edge_p = style.query(("SpatialGraph", "Edge"), role=kt.role, tags=kt.tags, states=("visible",))
            l_col = lbl_p.get_color("color", "#000000") if is_mono_panel else edge_p.get_color("stroke", "#1B56A8")
            rpanel.labels.append(
                DrawLabel(
                    x=lpos[0],
                    y=lpos[1],
                    latex=kt.component_label_latex,
                    font_size=lbl_p.get_px("font_size", 10.0),
                    color=l_col,
                    halo_color=lbl_p.get_color("halo_color", "#FFFFFF"),
                    halo_width=lbl_p.get_px("halo_width", 2.0),
                )
            )

    # Place clean centered bottom captions for 3D knot/link annotations
    if bottom_knot_labels:
        rpanel.labels.append(
            DrawLabel(
                x=px + 0.5 * pw,
                y=py + ph - 16.0,
                latex="  ".join(bottom_knot_labels),
                font_size=lbl_p.get_px("font_size", 10.0),
                color=lbl_p.get_color("color", "#000000"),
                halo_color=lbl_p.get_color("halo_color", "#FFFFFF"),
                halo_width=lbl_p.get_px("halo_width", 1.8),
            )
        )

    # Sort polylines by z_order for exact painter layering
    rpanel.polylines.sort(key=lambda pl: pl.z_order)
    return rpanel


# ============================================================================
# 2D Panel Renderers: Planar Diagrams & Fundamental Polygons
# ============================================================================


def _render_planar_diagram_panel(
    scene: PanelScene,
    style: StyleEngine,
    panel: IRPanel,
    px: float,
    py: float,
    pw: float,
    ph: float,
) -> RenderedPanel:
    canvas_p = style.query(("Canvas",))
    lbl_p = style.query(("Label",))
    bg = canvas_p.get_color("background", "#FFFFFF")
    title_h = 30.0 if panel.title_latex else 6.0

    rpanel = RenderedPanel(x=px, y=py, width=pw, height=ph, background=bg, title_latex=panel.title_latex)
    pds = scene.planar_diagrams
    if not pds:
        return rpanel

    n_p = len(pds)
    slot_w = pw / n_p

    for idx, pd in enumerate(pds):
        sx0 = px + idx * slot_w
        strand_base_p = style.query(("PlanarDiagram", "Strand"), role=pd.role, tags=pd.tags)
        under_p = style.query(("PlanarDiagram", "Strand"), role=pd.role, tags=pd.tags, states=("under",))

        default_stroke = strand_base_p.get_color("stroke", "#000000")
        sw = strand_base_p.get_px("stroke_width", 1.8)
        gap_w = under_p.get_px("gap_width", 4.5)
        gap_c = under_p.get_color("gap_color", bg)

        all_pts = [p for s in pd.strands for p in s]
        if not all_pts:
            continue
        min_x, max_x = min(p[0] for p in all_pts), max(p[0] for p in all_pts)
        min_y, max_y = min(p[1] for p in all_pts), max(p[1] for p in all_pts)
        pad_x = 38.0 if n_p == 1 else 22.0
        pad_top = 34.0
        pad_bot = 42.0 if pd.label_latex else 28.0
        scale = min(
            (slot_w - 2.0 * pad_x) / max(1e-4, max_x - min_x),
            (ph - title_h - pad_top - pad_bot) / max(1e-4, max_y - min_y),
        )
        cx = sx0 + 0.5 * slot_w
        cy = py + title_h + pad_top + 0.5 * (ph - title_h - pad_top - pad_bot)
        mx = 0.5 * (min_x + max_x)
        my = 0.5 * (min_y + max_y)

        def to_px(pt: Vec2) -> Vec2:
            return (cx + (pt[0] - mx) * scale, cy - (pt[1] - my) * scale)

        def comp_stroke(c_idx: int) -> str:
            cp = style.query(("PlanarDiagram", "Strand"), role=pd.role, tags=list(pd.tags) + [f"comp_{c_idx + 1}"])
            return cp.get_color("stroke", default_stroke)

        for s_i, s in enumerate(pd.strands):
            c_idx = pd.strand_components[s_i] if (pd.strand_components and s_i < len(pd.strand_components)) else s_i
            rpanel.polylines.append(
                DrawPolyline(
                    points=[to_px(p) for p in s],
                    closed=True,
                    stroke=comp_stroke(c_idx),
                    stroke_width=sw,
                    z_order=10.0,
                )
            )

        # Crisp curved over/under white-gap crossing bridges
        for cr in pd.crossings:
            st_col = comp_stroke(cr.over_component)
            if cr.over_arc and len(cr.over_arc) >= 3:
                arc_px = [to_px(p) for p in cr.over_arc]
                # Trim inner portion slightly for white mask so it doesn't clip far corners
                inner_px = arc_px[1:-1] if len(arc_px) >= 5 else arc_px
                rpanel.polylines.append(
                    DrawPolyline(
                        points=inner_px,
                        closed=False,
                        stroke=gap_c,
                        stroke_width=gap_w + sw + 2.2,
                        line_cap="butt",
                        line_join="round",
                        z_order=20.0,
                    )
                )
                rpanel.polylines.append(
                    DrawPolyline(
                        points=arc_px,
                        closed=False,
                        stroke=st_col,
                        stroke_width=sw,
                        line_cap="round",
                        line_join="round",
                        z_order=25.0,
                    )
                )
            else:
                cpx, cpy = to_px(cr.pos)
                ox, oy = cr.over_dir[0], -cr.over_dir[1]
                ol = math.hypot(ox, oy)
                if ol < 1e-6:
                    continue
                ox /= ol
                oy /= ol
                hl = max(6.5, gap_w * 1.35)
                rpanel.polylines.append(
                    DrawPolyline(
                        points=[(cpx - ox * hl, cpy - oy * hl), (cpx + ox * hl, cpy + oy * hl)],
                        closed=False,
                        stroke=gap_c,
                        stroke_width=gap_w + sw + 2.0,
                        line_cap="butt",
                        z_order=20.0,
                    )
                )
                rpanel.polylines.append(
                    DrawPolyline(
                        points=[(cpx - ox * (hl + 2.5), cpy - oy * (hl + 2.5)), (cpx + ox * (hl + 2.5), cpy + oy * (hl + 2.5))],
                        closed=False,
                        stroke=st_col,
                        stroke_width=sw,
                        line_cap="round",
                        z_order=25.0,
                    )
                )

        # Optional per-component annotations (e.g., C_ext / C_in binding Panel 2 -> Panel 3)
        for pos2, clbl, c_idx in pd.component_labels:
            lx, ly = to_px(pos2)
            lx = max(sx0 + 24.0, min(sx0 + slot_w - 24.0, lx))
            ly = max(py + title_h + 14.0, min(py + ph - 32.0, ly))
            rpanel.labels.append(
                DrawLabel(
                    x=lx,
                    y=ly,
                    latex=clbl,
                    font_size=lbl_p.get_px("font_size", 10.0),
                    color=comp_stroke(c_idx),
                    halo_color=lbl_p.get_color("halo_color", "#FFFFFF"),
                    halo_width=lbl_p.get_px("halo_width", 1.8),
                )
            )

        if pd.label_latex:
            rpanel.labels.append(
                DrawLabel(
                    x=cx,
                    y=py + ph - 18.0,
                    latex=f"{pd.label_latex}  ($c = {pd.crossing_number}$)",
                    font_size=lbl_p.get_px("font_size", 10.0),
                    color=lbl_p.get_color("color", "#000000"),
                    halo_color=lbl_p.get_color("halo_color", "#FFFFFF"),
                    halo_width=lbl_p.get_px("halo_width", 1.8),
                )
            )

    rpanel.polylines.sort(key=lambda pl: pl.z_order)
    return rpanel


def _render_braid_panel(
    scene: PanelScene,
    style: StyleEngine,
    panel: IRPanel,
    px: float,
    py: float,
    pw: float,
    ph: float,
) -> RenderedPanel:
    """Render open Artin braids beta in B_n and Alexander braid closures in crisp vector SVG/TikZ."""
    canvas_p = style.query(("Canvas",))
    lbl_p = style.query(("Label",))
    bg = canvas_p.get_color("background", "#FFFFFF")
    title_h = 30.0 if panel.title_latex else 6.0

    rpanel = RenderedPanel(x=px, y=py, width=pw, height=ph, background=bg, title_latex=panel.title_latex)
    braids = scene.braids
    if not braids:
        return rpanel

    n_b = len(braids)
    slot_w = pw / n_b

    for idx, br in enumerate(braids):
        sx0 = px + idx * slot_w
        strand_p = style.query(("PlanarDiagram", "Strand"), role=br.role, tags=br.tags)
        under_p = style.query(("PlanarDiagram", "Strand"), role=br.role, tags=br.tags, states=("under",))
        base_stroke = strand_p.get_color("stroke", "#000000")
        sw = strand_p.get_px("stroke_width", 1.85)
        gap_w = under_p.get_px("gap_width", 5.0)
        gap_c = under_p.get_color("gap_color", bg)

        n_strands = max(2, br.strands)
        n_rows = max(1, len(br.word))

        # For closed braid closures, map each strand to its cycle (link component) so colors match seamlessly!
        strand_comp_id = list(range(n_strands))
        if br.closed_closure:
            cols_sim = list(range(n_strands))
            for gen, _ in br.word:
                cols_sim[gen - 1], cols_sim[gen] = cols_sim[gen], cols_sim[gen - 1]
            perm = [0] * n_strands
            for bot_c, st_id in enumerate(cols_sim):
                perm[st_id] = bot_c
            comp_map: Dict[int, int] = {}
            c_cnt = 0
            for st_i in range(n_strands):
                if st_i not in comp_map:
                    cur = st_i
                    while cur not in comp_map:
                        comp_map[cur] = c_cnt
                        cur = perm[cur]
                    c_cnt += 1
            strand_comp_id = [comp_map[i] for i in range(n_strands)]

        def s_color(strand_id: int) -> str:
            cid = strand_comp_id[strand_id] if br.closed_closure else strand_id
            sp = style.query(("PlanarDiagram", "Strand"), role=br.role, tags=list(br.tags) + [f"comp_{cid + 1}"])
            return sp.get_color("stroke", base_stroke)

        # Layout box inside slot
        top_y = py + title_h + (36.0 if not br.closed_closure else 46.0)
        bot_y = py + ph - (52.0 if br.label_latex else 30.0) - (12.0 if br.closed_closure else 0.0)
        row_h = (bot_y - top_y) / n_rows

        if br.closed_closure:
            # Place braid block on left half, concentric closing arcs on right half
            col_step = min(46.0, (slot_w * 0.34) / max(1, n_strands - 1))
            braid_w = col_step * (n_strands - 1)
            loop_step = min(28.0, (slot_w * 0.32) / n_strands)
            total_w = braid_w + loop_step * n_strands + 22.0
            left_x = sx0 + 0.5 * (slot_w - total_w) + 12.0
        else:
            col_step = min(64.0, (slot_w * 0.52) / max(1, n_strands - 1))
            braid_w = col_step * (n_strands - 1)
            left_x = sx0 + 0.5 * (slot_w - braid_w) + 12.0

        xs = [left_x + k * col_step for k in range(n_strands)]

        # Track strand identity (0..n-1) at each column to keep strand colors continuous
        col_strand = list(range(n_strands))

        # Draw each crossing row with smooth cosine S-curves and crisp white-gap crossings
        n_samp = 24
        for r_idx, (gen, sgn) in enumerate(br.word):
            y0 = top_y + r_idx * row_h
            y1 = y0 + row_h
            c0 = gen - 1
            c1 = gen

            # Subtle horizontal row guide & Artin generator annotation on open braid
            if not br.closed_closure:
                rpanel.polylines.append(
                    DrawPolyline(
                        points=[(xs[0] - 18.0, y0), (xs[-1] + 18.0, y0)],
                        closed=False,
                        stroke="#CBD5E1",
                        stroke_width=0.75,
                        dash_array=[3.0, 3.0],
                        z_order=2.0,
                    )
                )
                gen_lbl = f"$\\sigma_{{{gen}}}$" if sgn > 0 else f"$\\sigma_{{{gen}}}^{{-1}}$"
                rpanel.labels.append(
                    DrawLabel(
                        x=xs[0] - 32.0,
                        y=0.5 * (y0 + y1),
                        latex=gen_lbl,
                        font_size=10.5,
                        color=lbl_p.get_color("color", "#0F172A"),
                        halo_color=bg,
                        halo_width=1.6,
                    )
                )

            # Vertical non-crossing strands
            for col in range(n_strands):
                if col not in (c0, c1):
                    rpanel.polylines.append(
                        DrawPolyline(
                            points=[(xs[col], y0), (xs[col], y1)],
                            closed=False,
                            stroke=s_color(col_strand[col]),
                            stroke_width=sw,
                            z_order=10.0,
                        )
                    )

            # Two crossing S-curve strands: left-to-right (c0->c1) and right-to-left (c1->c0)
            x_l, x_r = xs[c0], xs[c1]
            s_lr: List[Vec2] = []
            s_rl: List[Vec2] = []
            for k in range(n_samp + 1):
                t = k / n_samp
                ease = 0.5 * (1.0 - math.cos(math.pi * t))
                yy = y0 + (y1 - y0) * t
                s_lr.append((x_l + (x_r - x_l) * ease, yy))
                s_rl.append((x_r + (x_l - x_r) * ease, yy))

            st_lr = col_strand[c0]
            st_rl = col_strand[c1]
            # Convention: sigma_i (sgn > 0) has left-to-right passing OVER; sigma_i^{-1} has right-to-left OVER
            if sgn > 0:
                under_pts, under_col = s_rl, s_color(st_rl)
                over_pts, over_col = s_lr, s_color(st_lr)
            else:
                under_pts, under_col = s_lr, s_color(st_lr)
                over_pts, over_col = s_rl, s_color(st_rl)

            rpanel.polylines.append(
                DrawPolyline(points=under_pts, closed=False, stroke=under_col, stroke_width=sw, z_order=10.0)
            )
            # Central curved white-gap mask along the over strand
            mid_start = n_samp // 2 - 4
            mid_end = n_samp // 2 + 5
            rpanel.polylines.append(
                DrawPolyline(
                    points=over_pts[mid_start:mid_end],
                    closed=False,
                    stroke=gap_c,
                    stroke_width=gap_w + sw + 2.2,
                    line_cap="butt",
                    z_order=18.0,
                )
            )
            rpanel.polylines.append(
                DrawPolyline(points=over_pts, closed=False, stroke=over_col, stroke_width=sw, z_order=22.0)
            )

            col_strand[c0], col_strand[c1] = col_strand[c1], col_strand[c0]

        if not br.closed_closure:
            # Bottom dashed guide + top & bottom boundary dots with strand indices 1..n
            rpanel.polylines.append(
                DrawPolyline(
                    points=[(xs[0] - 18.0, bot_y), (xs[-1] + 18.0, bot_y)],
                    closed=False,
                    stroke="#CBD5E1",
                    stroke_width=0.75,
                    dash_array=[3.0, 3.0],
                    z_order=2.0,
                )
            )
            for k in range(n_strands):
                rpanel.circles.append(
                    DrawCircle(cx=xs[k], cy=top_y, radius=3.2, fill=s_color(k), halo_color=bg, halo_width=1.4, z_order=40.0)
                )
                rpanel.circles.append(
                    DrawCircle(cx=xs[k], cy=bot_y, radius=3.2, fill=s_color(col_strand[k]), halo_color=bg, halo_width=1.4, z_order=40.0)
                )
                rpanel.labels.append(
                    DrawLabel(x=xs[k], y=top_y - 14.0, latex=f"${k + 1}$", font_size=9.5, color=lbl_p.get_color("color", "#334155"), halo_color=bg, halo_width=1.4)
                )
                rpanel.labels.append(
                    DrawLabel(x=xs[k], y=bot_y + 14.0, latex=f"${k + 1}$", font_size=9.5, color=lbl_p.get_color("color", "#334155"), halo_color=bg, halo_width=1.4)
                )
        else:
            # Concentric smooth Alexander closing arcs connecting bottom strand k -> top strand k around the right!
            # Innermost loop is rightmost strand (k = n-1), outermost loop is leftmost strand (k = 0).
            loop_step = min(28.0, (slot_w * 0.32) / n_strands)
            v_step = min(14.0, 26.0 / n_strands)
            for k in range(n_strands):
                rank = (n_strands - 1) - k  # 0 for rightmost (innermost), n-1 for leftmost (outermost)
                x_s = xs[k]
                x_outer = xs[-1] + 22.0 + rank * loop_step
                y_bot_arc = bot_y + 10.0 + rank * v_step
                y_top_arc = top_y - 10.0 - rank * v_step
                rad = min(14.0, 0.45 * (x_outer - x_s), 0.5 * (y_bot_arc - bot_y + 8.0))

                # Build smooth rounded C-bracket closing curve from (x_s, bot_y) -> (x_outer, y_bot_arc..y_top_arc) -> (x_s, top_y)
                def rounded_corner(p_a: Vec2, p_c: Vec2, p_b: Vec2, n_c: int = 8) -> List[Vec2]:
                    # Quadratic Bezier corner rounding
                    out_c: List[Vec2] = []
                    for i_c in range(n_c + 1):
                        t = i_c / n_c
                        u = 1.0 - t
                        out_c.append((
                            u * u * p_a[0] + 2 * u * t * p_c[0] + t * t * p_b[0],
                            u * u * p_a[1] + 2 * u * t * p_c[1] + t * t * p_b[1],
                        ))
                    return out_c

                arc_pts: List[Vec2] = [(x_s, bot_y)]
                arc_pts.extend(rounded_corner((x_s, y_bot_arc - rad), (x_s, y_bot_arc), (x_s + rad, y_bot_arc)))
                arc_pts.extend(rounded_corner((x_outer - rad, y_bot_arc), (x_outer, y_bot_arc), (x_outer, y_bot_arc - rad)))
                arc_pts.extend(rounded_corner((x_outer, y_top_arc + rad), (x_outer, y_top_arc), (x_outer - rad, y_top_arc)))
                arc_pts.extend(rounded_corner((x_s + rad, y_top_arc), (x_s, y_top_arc), (x_s, y_top_arc + rad)))
                arc_pts.append((x_s, top_y))

                # Match the exact component color of strand k seamlessly!
                c_col = s_color(k)
                rpanel.polylines.append(
                    DrawPolyline(
                        points=arc_pts,
                        closed=False,
                        stroke=c_col,
                        stroke_width=sw,
                        z_order=12.0,
                    )
                )

        if br.label_latex:
            w_str = f"+{br.writhe}" if br.writhe > 0 else str(br.writhe)
            if br.closed_closure:
                cap = f"{br.label_latex}  ($c = {len(br.word)}$, $w = {w_str}$)"
            else:
                cap = f"{br.label_latex}  ($w = {w_str}$)"
            rpanel.labels.append(
                DrawLabel(
                    x=sx0 + 0.5 * slot_w,
                    y=py + ph - 14.0,
                    latex=cap,
                    font_size=lbl_p.get_px("font_size", 10.0),
                    color=lbl_p.get_color("color", "#000000"),
                    halo_color=bg,
                    halo_width=lbl_p.get_px("halo_width", 1.8),
                )
            )

    rpanel.polylines.sort(key=lambda pl: pl.z_order)
    return rpanel


def _is_monochrome_style(style: StyleEngine) -> bool:
    """Return True when the active stylesheet defines purely grayscale/B&W rules."""
    samples = [
        style.query(("Surface", "Shading")).get_color("base_color", "#FFFFFF"),
        style.query(("Surface", "Shading"), role="context").get_color("base_color", "#FFFFFF"),
        style.query(("Submanifold", "Curve"), states=("visible",)).get_color("stroke", "#000000"),
        style.query(("SelfIntersection",), tags=["self_int"], states=("visible",)).get_color("stroke", "#000000"),
        style.query(("SpatialGraph", "Edge"), tags=["complement_spine"], states=("visible",)).get_color("stroke", "#000000"),
    ]
    for hx in samples:
        r, g, b = parse_hex_color(hx)
        if max(r, g, b) - min(r, g, b) > 14:
            return False
    return True


def _render_fundamental_polygon_panel(
    scene: PanelScene,
    style: StyleEngine,
    panel: IRPanel,
    px: float,
    py: float,
    pw: float,
    ph: float,
) -> RenderedPanel:
    canvas_p = style.query(("Canvas",))
    lbl_p = style.query(("Label",))
    vtx_p = style.query(("Submanifold", "Vertex"))
    bg = canvas_p.get_color("background", "#FFFFFF")
    title_h = 30.0 if panel.title_latex else 6.0

    rpanel = RenderedPanel(x=px, y=py, width=pw, height=ph, background=bg, title_latex=panel.title_latex)
    polys = scene.polygons
    if not polys:
        return rpanel

    is_mono = _is_monochrome_style(style)
    bw_stroke = style.query(("Boundary",), states=("visible",)).get_color("stroke", "#000000")
    bw_fill = style.query(("Surface", "Shading")).get_color("base_color", "#FFFFFF")
    color_palette = ["#CC4425", "#1B56A8", "#1F7A52", "#6C4BA6", "#B86B19", "#1B7A8C"]
    n_p = len(polys)
    slot_w = pw / n_p

    for idx, poly in enumerate(polys):
        scx = px + (idx + 0.5) * slot_w
        scy = py + title_h + 0.46 * (ph - title_h)
        rad = min(slot_w * 0.34, (ph - title_h) * 0.33)

        pts_px = [(scx + v[0] * (rad / 1.15), scy - v[1] * (rad / 1.15)) for v in poly.vertices]

        # Polygon interior fill strictly governed by active stylesheet (harmonized with modern_shaded sky-blue)
        poly_fill = bw_fill if is_mono else ("#EBF3FC" if poly.orientable else "#F6EEF0")
        rpanel.polylines.append(
            DrawPolyline(
                points=pts_px,
                closed=True,
                stroke="none",
                stroke_width=0.0,
                fill=poly_fill,
                z_order=1.0,
            )
        )

        # Draw each directed edge with style-faithful color, orientation chevrons, and outward label
        for ei, e in enumerate(poly.edges):
            p0 = pts_px[ei]
            p1 = pts_px[(ei + 1) % len(pts_px)]
            if is_mono:
                col = "#555555" if e.is_boundary else bw_stroke
            else:
                col = "#475569" if e.is_boundary else color_palette[e.pair_index % len(color_palette)]
            rpanel.polylines.append(
                DrawPolyline(
                    points=[p0, p1],
                    closed=False,
                    stroke=col,
                    stroke_width=1.8 if is_mono else 2.1,
                    dash_array=[5.0, 3.0] if e.orientation_flip else None,
                    z_order=10.0,
                )
            )

            # Midpoint arrow direction according to edge sign
            mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            dx, dy = (p1[0] - p0[0]) * e.sign, (p1[1] - p0[1]) * e.sign
            dl = math.hypot(dx, dy)
            if dl > 1e-6:
                ux, uy = dx / dl, dy / dl
                nx, ny = -uy, ux
                # Distinct chevron count per pair (1..4) makes edge pairings 100% unambiguous even in pure B/W!
                n_chev = (e.pair_index % 4) + 1
                for ci in range(n_chev):
                    shift = (ci - 0.5 * (n_chev - 1)) * 4.8
                    tip = (mx + ux * (shift + 4.0), my + uy * (shift + 4.0))
                    w1 = (mx + ux * (shift - 2.4) + nx * 4.0, my + uy * (shift - 2.4) + ny * 4.0)
                    w2 = (mx + ux * (shift - 2.4) - nx * 4.0, my + uy * (shift - 2.4) - ny * 4.0)
                    rpanel.polylines.append(
                        DrawPolyline(
                            points=[w1, tip, w2],
                            closed=False,
                            stroke=col,
                            stroke_width=1.65 if is_mono else 1.8,
                            z_order=15.0,
                        )
                    )

                # Outward normal pointing away from polygon center for edge label
                onx, ony = mx - scx, my - scy
                onl = math.hypot(onx, ony)
                if onl > 1e-6:
                    onx /= onl
                    ony /= onl
                elbl = e.label if e.sign > 0 else f"{e.label}^{{-1}}"
                rpanel.labels.append(
                    DrawLabel(
                        x=mx + onx * 16.0,
                        y=my + ony * 16.0,
                        latex=f"${elbl}$",
                        font_size=11.0,
                        color=col,
                        halo_color=bg,
                        halo_width=2.0,
                    )
                )

        # Vertices with white halos
        v_fill = vtx_p.get_color("fill", "#000000" if is_mono else "#0F172A")
        v_rad = vtx_p.get_px("radius", 2.4)
        for vx, vy in pts_px:
            rpanel.circles.append(
                DrawCircle(cx=vx, cy=vy, radius=v_rad, fill=v_fill, halo_color=bg, halo_width=1.4, z_order=30.0)
            )

        # Caption below polygon (pure LaTeX math for both SVG and TikZ compatibility)
        cap = poly.label_latex or (f"$\\Sigma_{{{poly.genus_or_crosscaps}}}$" if poly.orientable else f"$N_{{{poly.genus_or_crosscaps},0}}$")
        sub_txt = f"{cap}  ($\\chi = {poly.euler_char}$)"
        rpanel.labels.append(
            DrawLabel(
                x=scx,
                y=py + ph - 18.0,
                latex=sub_txt,
                font_size=lbl_p.get_px("font_size", 10.0),
                color=lbl_p.get_color("color", "#000000" if is_mono else "#0F172A"),
                halo_color=bg,
                halo_width=1.8,
            )
        )

    rpanel.polylines.sort(key=lambda pl: pl.z_order)
    return rpanel


# ============================================================================
# Figure Layout & Compilation Entry Point
# ============================================================================


def _parse_layout(layout: str, n_panels: int) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*x\s*(\d+)\s*$", layout or "")
    if m:
        rows, cols = int(m.group(1)), int(m.group(2))
        if rows * cols >= n_panels:
            return rows, cols
    return (1, max(1, n_panels))


def _estimate_scene_aspect(scene: PanelScene) -> float:
    """Estimate projected height/width ratio of a 3D scene for compact diagram row sizing."""
    pts: List[Vec3] = []
    for m in scene.meshes:
        step = max(1, len(m.verts) // 160)
        pts.extend(m.verts[::step])
    for c in scene.curves:
        pts.extend(c.points[::max(1, len(c.points) // 48)])
    if not pts:
        return 0.78
    cx = 0.5 * (min(p[0] for p in pts) + max(p[0] for p in pts))
    cy = 0.5 * (min(p[1] for p in pts) + max(p[1] for p in pts))
    cz = 0.5 * (min(p[2] for p in pts) + max(p[2] for p in pts))
    cam = Camera3D((cx, cy, cz), scene.default_azimuth_deg, scene.default_elevation_deg, projection="orthographic")
    raw = [cam.project_raw(p) for p in pts]
    w = max(1e-4, max(p[0] for p in raw) - min(p[0] for p in raw))
    h = max(1e-4, max(p[1] for p in raw) - min(p[1] for p in raw))
    return h / w


def render_ir_figure(
    ir: IRProgram,
    figure_index: int = 0,
    *,
    base_dir: Optional[Path] = None,
    style_override: Optional[str] = None,
    panel_width: float = 440.0,
    panel_height: float = 360.0,
) -> RenderedFigure:
    """Execute Stage 2 + Stage 3 for one IRFigure, producing a backend-agnostic RenderedFigure."""
    fig: IRFigure = ir.figures[figure_index]
    reg = build_style_registry(fig.style_override_path, base_dir=base_dir)
    base_preset = style_override or fig.style_preset

    n_panels = max(1, len(fig.panels))
    rows, cols = _parse_layout(fig.layout, n_panels)
    scenes = [realize_panel_scene(ir, panel) for panel in fig.panels]

    is_diagram = (not fig.show_frames) or bool(fig.arrows)
    if is_diagram and fig.arrows:
        margin = 14.0
        if cols == 1 and rows >= 2:
            # Vertical diagram (e.g. covering space p: Sigma_11 -> Sigma_3) with adaptive row heights
            col_widths = [390.0]
            gap_x = 0.0
            gap_y = 76.0
            row_heights = []
            for r in range(rows):
                sc_r = scenes[r] if r < len(scenes) else PanelScene(mode="3d")
                asp = _estimate_scene_aspect(sc_r)
                cap_extra = 28.0 if (r < len(fig.panels) and fig.panels[r].caption_latex) else 0.0
                rh = max(145.0, min(390.0, 390.0 * asp + 36.0 + cap_extra))
                row_heights.append(rh)
        elif rows == 1 and cols >= 2:
            # Horizontal sequence diagram (e.g. X -> Y <- Z -> W)
            pw_d = 248.0 if cols >= 4 else (305.0 if cols == 3 else 370.0)
            ph_d = 235.0 if cols >= 4 else (275.0 if cols == 3 else 320.0)
            col_widths = [pw_d] * cols
            row_heights = [ph_d]
            gap_x = 58.0
            gap_y = 0.0
        else:
            col_widths = [300.0] * cols
            row_heights = [270.0] * rows
            gap_x = 56.0
            gap_y = 66.0
    else:
        pw = panel_width if cols == 1 else (410.0 if cols == 2 else 360.0)
        ph = panel_height if cols == 1 else (350.0 if cols == 2 else 330.0)
        gap_x = 14.0 if n_panels > 1 else 0.0
        gap_y = 14.0 if n_panels > 1 else 0.0
        margin = 10.0
        col_widths = [pw] * cols
        row_heights = [ph] * rows

    col_xs: List[float] = []
    cur_x = margin
    for c in range(cols):
        col_xs.append(cur_x)
        cur_x += col_widths[c] + gap_x
    row_ys: List[float] = []
    cur_y = margin
    for r in range(rows):
        row_ys.append(cur_y)
        cur_y += row_heights[r] + gap_y

    fig_w = sum(col_widths) + max(0, cols - 1) * gap_x + 2.0 * margin
    fig_h = sum(row_heights) + max(0, rows - 1) * gap_y + 2.0 * margin

    base_style = reg.resolve(base_preset)
    fig_bg = base_style.query(("Canvas",)).get_color("background", "#FFFFFF")

    rfig = RenderedFigure(width=fig_w, height=fig_h, background=fig_bg, show_frames=fig.show_frames)

    for idx, panel in enumerate(fig.panels):
        r = idx // cols
        c = idx % cols
        px = col_xs[c]
        py = row_ys[r]
        pw_i = col_widths[c]
        ph_i = row_heights[r]

        if style_override:
            p_style = base_style
        elif panel.style_preset:
            p_style = reg.resolve(panel.style_preset)
        else:
            p_style = base_style

        scene = scenes[idx]
        if scene.mode == "braid":
            rp = _render_braid_panel(scene, p_style, panel, px, py, pw_i, ph_i)
        elif scene.mode == "planar_diagram":
            rp = _render_planar_diagram_panel(scene, p_style, panel, px, py, pw_i, ph_i)
        elif scene.mode == "fundamental_polygon":
            rp = _render_fundamental_polygon_panel(scene, p_style, panel, px, py, pw_i, ph_i)
        else:
            rp = _render_3d_panel(scene, p_style, panel, px, py, pw_i, ph_i)
        rfig.panels.append(rp)

    # Synthesize inter-panel diagram arrows (Capability 5)
    is_mono = _is_monochrome_style(base_style)
    ar_color = "#000000" if is_mono else "#132842"
    for arr in fig.arrows:
        if not (0 <= arr.src_panel < len(rfig.panels) and 0 <= arr.dst_panel < len(rfig.panels)):
            continue
        ps = rfig.panels[arr.src_panel]
        pd = rfig.panels[arr.dst_panel]
        sr, sc = arr.src_panel // cols, arr.src_panel % cols
        dr, dc = arr.dst_panel // cols, arr.dst_panel % cols
        cap_s = 28.0 if ps.caption_latex else 0.0
        cap_d = 28.0 if pd.caption_latex else 0.0
        scx, scy = ps.x + 0.5 * ps.width, ps.y + 0.5 * (ps.height - cap_s)
        dcx, dcy = pd.x + 0.5 * pd.width, pd.y + 0.5 * (pd.height - cap_d)

        if sr == dr:
            # Horizontal arrow (left-to-right or right-to-left)
            y_mid = 0.5 * (scy + dcy)
            if dc > sc:
                ax0, ax1 = ps.x + ps.width + 7.0, pd.x - 7.0
            else:
                ax0, ax1 = ps.x - 7.0, pd.x + pd.width + 7.0
            ay0 = ay1 = y_mid
            lx, ly = 0.5 * (ax0 + ax1), y_mid - 15.0
        elif sc == dc:
            # Vertical arrow (top-to-bottom or bottom-to-top)
            x_mid = 0.5 * (scx + dcx)
            if dr > sr:
                ay0, ay1 = ps.y + ps.height + 6.0, pd.y - 6.0
            else:
                ay0, ay1 = ps.y - 6.0, pd.y + pd.height + 6.0
            ax0 = ax1 = x_mid
            lx, ly = x_mid + 20.0, 0.5 * (ay0 + ay1)
        else:
            # General diagonal arrow
            vx, vy = dcx - scx, dcy - scy
            vl = max(1e-4, math.hypot(vx, vy))
            ux, uy = vx / vl, vy / vl
            ax0, ay0 = scx + ux * (0.45 * ps.width), scy + uy * (0.45 * ps.height)
            ax1, ay1 = dcx - ux * (0.45 * pd.width), dcy - uy * (0.45 * pd.height)
            lx, ly = 0.5 * (ax0 + ax1) - uy * 16.0, 0.5 * (ay0 + ay1) + ux * 16.0

        rfig.arrows.append(
            DrawArrow(
                x0=ax0,
                y0=ay0,
                x1=ax1,
                y1=ay1,
                stroke=ar_color,
                stroke_width=2.15,
                head_len=12.0,
                head_half_w=4.3,
                label_latex=arr.label_latex,
                label_x=lx,
                label_y=ly,
                label_font_size=14.0,
                label_color=ar_color,
            )
        )

    return rfig


# ============================================================================
# LaTeX Math String -> Publication SVG <tspan> Formatter (Pure-Python Fallback)
# ============================================================================

_LATEX_SYMBOLS: Dict[str, str] = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
    r"\epsilon": "ϵ", r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η",
    r"\theta": "θ", r"\iota": "ι", r"\kappa": "κ", r"\lambda": "λ",
    r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ", r"\pi": "π", r"\rho": "ρ",
    r"\sigma": "σ", r"\tau": "τ", r"\phi": "ϕ", r"\varphi": "φ",
    r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ",
    r"\Xi": "Ξ", r"\Pi": "Π", r"\Sigma": "Σ", r"\Phi": "Φ",
    r"\Psi": "Ψ", r"\Omega": "Ω",
    r"\partial": "∂", r"\subset": "⊂", r"\subseteq": "⊆", r"\in": "∈",
    r"\setminus": "∖", r"\times": "×", r"\circ": "∘", r"\sim": "∼",
    r"\simeq": "≃", r"\approx": "≈", r"\equiv": "≡", r"\cong": "≅",
    r"\sqcup": "⊔", r"\amalg": "⨿", r"\cup": "∪", r"\cap": "∩",
    r"\pm": "±", r"\neq": "≠", r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥",
    r"\emptyset": "∅", r"\varnothing": "∅", r"\infty": "∞",
    r"\cdot": "·", r"\cdots": "⋯", r"\ldots": "…", r"\dots": "…",
    r"\langle": "⟨", r"\rangle": "⟩", r"\oplus": "⊕", r"\otimes": "⊗",
    r"\nabla": "∇", r"\forall": "∀", r"\exists": "∃", r"\neg": "¬",
    r"\wedge": "∧", r"\vee": "∨", r"\mid": "∣", r"\parallel": "∥", r"\perp": "⊥",
    r"\coloneqq": "≔",
    r"\looparrowright": "↬", r"\looparrowleft": "↫",
    r"\hookrightarrow": "↪", r"\twoheadrightarrow": "↠",
    r"\mapsto": "↦", r"\longrightarrow": "⟶", r"\longleftarrow": "⟵",
    r"\leftrightarrow": "↔", r"\Rightarrow": "⇒", r"\Leftarrow": "⇐",
    r"\Leftrightarrow": "⇔", r"\iff": "⟺", r"\implies": "⟹",
    r"\to": "→", r"\rightarrow": "→", r"\leftarrow": "←",
    r"\#": "#", r"\&": "&", r"\conn": "#",
}

_UPRIGHT_MATH_OPS = frozenset({
    r"\det", r"\gcd", r"\sin", r"\cos", r"\tan", r"\log", r"\ln",
    r"\exp", r"\dim", r"\ker", r"\hom", r"\deg", r"\min", r"\max",
})

_BB_MAP = {"R": "ℝ", "T": "𝕋", "S": "𝕊", "D": "𝔻", "B": "𝔹", "K": "𝕂", "M": "𝕄", "I": "𝕀", "Z": "ℤ", "RP": "ℝP"}

_RM_OPEN = "\x00"
_RM_CLOSE = "\x01"
_MACRO_TOKEN_RE = re.compile(r"\\(?:[A-Za-z]+|[^A-Za-z\s])")


def _replace_latex_macros(s: str) -> str:
    s = re.sub(r"\\mathbb\{([A-Za-z]+)\}", lambda m: _BB_MAP.get(m.group(1), m.group(1)), s)
    s = re.sub(
        r"\\(?:text|mathrm|mathsf|operatorname)\{([^}]*)\}",
        lambda m: f"{_RM_OPEN}{m.group(1)}{_RM_CLOSE}",
        s,
    )
    s = re.sub(r"\\widehat\{([^}]+)\}", lambda m: m.group(1) + "\u0302", s)
    s = re.sub(r"\\(?:overline|bar)\{([^}_]+)(_\{[^}]*\}|_.)?\}", lambda m: m.group(1) + "\u0304" + (m.group(2) or ""), s)

    def _sub_macro(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok in _UPRIGHT_MATH_OPS:
            return f"{_RM_OPEN}{tok[1:]}{_RM_CLOSE}"
        return _LATEX_SYMBOLS.get(tok, tok)

    return _MACRO_TOKEN_RE.sub(_sub_macro, s)


def _format_plain_run(seg: str, in_math: bool) -> str:
    """Format a plain text/math run, preserving upright spans inside math mode."""
    out: List[str] = []
    i = 0
    n = len(seg)
    while i < n:
        if seg[i] == _RM_OPEN:
            end = seg.find(_RM_CLOSE, i + 1)
            if end < 0:
                end = n
            inner = seg[i + 1 : end]
            if in_math:
                out.append(f'<tspan font-style="normal">{html.escape(inner)}</tspan>')
            else:
                out.append(html.escape(inner))
            i = end + 1
            continue
        if seg[i] == _RM_CLOSE:
            i += 1
            continue
        j = i
        while j < n and seg[j] not in (_RM_OPEN, _RM_CLOSE):
            j += 1
        chunk = seg[i:j]
        if in_math:
            buf: List[str] = []
            for c in chunk:
                if "A" <= c <= "Z" or "a" <= c <= "z":
                    buf.append(f'<tspan font-style="italic">{html.escape(c)}</tspan>')
                else:
                    buf.append(html.escape(c))
            out.append("".join(buf))
        else:
            out.append(html.escape(chunk))
        i = j
    return "".join(out)


def _render_svg_tspans_inner(s: str, in_math: bool) -> str:
    out: List[str] = []
    i = 0
    n = len(s)

    def read_group(pos: int) -> Tuple[str, int]:
        if pos < n and s[pos] == "{":
            depth = 1
            j = pos + 1
            while j < n and depth > 0:
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                j += 1
            return s[pos + 1 : j - 1], j
        if pos < n and s[pos] == _RM_OPEN:
            end = s.find(_RM_CLOSE, pos + 1)
            if end >= 0:
                return s[pos : end + 1], end + 1
        if pos < n:
            return s[pos], pos + 1
        return "", pos

    while i < n:
        ch = s[i]
        if ch == "$":
            in_math = not in_math
            i += 1
            continue
        if ch == "_" and i + 1 < n:
            grp, i = read_group(i + 1)
            inner = _render_svg_tspans_inner(grp, in_math=in_math)
            out.append(f'<tspan baseline-shift="-24%" font-size="72%">{inner}</tspan>')
            continue
        if ch == "^" and i + 1 < n:
            grp, i = read_group(i + 1)
            inner = _render_svg_tspans_inner(grp, in_math=in_math)
            out.append(f'<tspan baseline-shift="36%" font-size="72%">{inner}</tspan>')
            continue
        j = i
        while j < n and s[j] not in "$_^":
            j += 1
        out.append(_format_plain_run(s[i:j], in_math=in_math))
        i = j

    return "".join(out)


def _latex_to_svg_tspans(raw: str) -> str:
    """Convert inline LaTeX math strings into crisp publication SVG <tspan> markup."""
    s = _replace_latex_macros(raw.strip())
    return _render_svg_tspans_inner(s, in_math=False)


# ============================================================================
# SVG Exporter
# ============================================================================


def _fmt_pts(pts: Sequence[Vec2], closed: bool) -> str:
    if not pts:
        return ""
    parts = [f"M{pts[0][0]:.2f},{pts[0][1]:.2f}"]
    for x, y in pts[1:]:
        parts.append(f"L{x:.2f},{y:.2f}")
    if closed:
        parts.append("Z")
    return "".join(parts)


def export_svg(rfig: RenderedFigure, *, use_tex: Optional[bool] = None) -> str:
    """Serialize a RenderedFigure into a standalone publication-grade SVG string.

    When TeX (`latex` + `dvisvgm`) is available (default), panel titles and math
    annotations are compiled into authentic Computer Modern / AMS vector glyphs so
    symbols such as `\\looparrowright` and all titles render identically across
    browsers and platforms. Falls back cleanly to pure-Python SVG `<tspan>` text
    when TeX is unavailable or `use_tex=False`.
    """
    should_use_tex = tex_svg_available() if use_tex is None else bool(use_tex)
    tex_map: Dict[Tuple[str, str], Optional[CompiledTexGlyphs]] = {}
    if should_use_tex:
        tex_reqs: List[Tuple[str, str]] = []
        for p in rfig.panels:
            if p.title_latex and p.title_latex.strip():
                tex_reqs.append(("title", p.title_latex.strip()))
            if p.caption_latex and p.caption_latex.strip():
                tex_reqs.append(("label", p.caption_latex.strip()))
            for lb in p.labels:
                if lb.latex and lb.latex.strip():
                    tex_reqs.append(("label", lb.latex.strip()))
        for ar in rfig.arrows:
            if ar.label_latex and ar.label_latex.strip():
                tex_reqs.append(("label", ar.label_latex.strip()))
        tex_map = compile_latex_snippets(tex_reqs)

    # Deduplicate all compiled TeX glyph outlines into shared <defs>
    shared_glyphs: Dict[str, str] = {}
    for compiled in tex_map.values():
        if compiled is not None:
            for gid, d_str in compiled.glyph_defs:
                shared_glyphs[gid] = d_str

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{rfig.width:.1f}" height="{rfig.height:.1f}" '
        f'viewBox="0 0 {rfig.width:.1f} {rfig.height:.1f}">',
        "  <defs>",
        "    <style>",
        '      .td-title { font-family: "Latin Modern Roman", "CMU Serif", "Computer Modern", "STIX Two Text", "Cambria Math", "Times New Roman", Georgia, serif; font-size: 13.5px; font-weight: 600; fill: #0F172A; }',
        '      .td-label { font-family: "Latin Modern Math", "CMU Serif", "Computer Modern", "STIX Two Math", "Cambria Math", "Segoe UI Symbol", "Times New Roman", Georgia, serif; }',
        "    </style>",
    ]
    for gid, d_str in sorted(shared_glyphs.items()):
        lines.append(f'    <path id="{gid}" d="{html.escape(d_str, quote=True)}"/>')
    lines.extend(
        [
            "  </defs>",
            f'  <rect x="0" y="0" width="{rfig.width:.1f}" height="{rfig.height:.1f}" fill="{html.escape(rfig.background)}"/>',
        ]
    )

    multi = len(rfig.panels) > 1
    for idx, p in enumerate(rfig.panels):
        clip_id = f"panel-clip-{idx}"
        lines.append(
            f'  <clipPath id="{clip_id}"><rect x="{p.x:.1f}" y="{p.y:.1f}" width="{p.width:.1f}" height="{p.height:.1f}" rx="4"/></clipPath>'
        )
        lines.append(f'  <g id="panel-{idx}">')
        # Subtle card border on multi-panel figures (omitted in frameless diagram mode)
        if multi and rfig.show_frames:
            lines.append(
                f'    <rect x="{p.x:.1f}" y="{p.y:.1f}" width="{p.width:.1f}" height="{p.height:.1f}" '
                f'rx="5" fill="{html.escape(p.background)}" stroke="#CBD5E1" stroke-width="0.9"/>'
            )
        else:
            lines.append(
                f'    <rect x="{p.x:.1f}" y="{p.y:.1f}" width="{p.width:.1f}" height="{p.height:.1f}" '
                f'fill="{html.escape(p.background)}"/>'
            )

        lines.append(f'    <g clip-path="url(#{clip_id})">')

        # 1. Smooth shading raster layers
        for rl in p.raster_layers:
            b64 = base64.b64encode(rl.png_bytes).decode("ascii")
            lines.append(
                f'      <image x="{rl.x:.2f}" y="{rl.y:.2f}" width="{rl.width:.2f}" height="{rl.height:.2f}" '
                f'preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>'
            )

        # 2. Vector polylines (silhouettes, boundaries, curves, edges, crossing gaps)
        for pl in p.polylines:
            d = _fmt_pts(pl.points, pl.closed)
            if not d:
                continue
            attrs = [f'd="{d}"', f'fill="{html.escape(pl.fill)}"']
            if pl.stroke != "none" and pl.stroke_width > 0.0:
                attrs.append(f'stroke="{html.escape(pl.stroke)}"')
                attrs.append(f'stroke-width="{pl.stroke_width:.2f}"')
                attrs.append(f'stroke-linecap="{html.escape(pl.line_cap)}"')
                attrs.append(f'stroke-linejoin="{html.escape(pl.line_join)}"')
                if pl.dash_array:
                    da = ",".join(f"{v:.2f}" for v in pl.dash_array)
                    attrs.append(f'stroke-dasharray="{da}"')
            else:
                attrs.append('stroke="none"')
            if pl.opacity < 0.995:
                attrs.append(f'opacity="{pl.opacity:.2f}"')
            lines.append(f'      <path {" ".join(attrs)}/>')

        # 3. Foreground vertices & triple points (with crisp white outer halos)
        for c in p.circles:
            if c.halo_color and c.halo_width > 0.0:
                lines.append(
                    f'      <circle cx="{c.cx:.2f}" cy="{c.cy:.2f}" r="{c.radius + c.halo_width:.2f}" '
                    f'fill="{html.escape(c.halo_color)}"/>'
                )
            lines.append(
                f'      <circle cx="{c.cx:.2f}" cy="{c.cy:.2f}" r="{c.radius:.2f}" '
                f'fill="{html.escape(c.fill)}"/>'
            )

        # 4. Crisp publication math labels with white halo
        for lb in p.labels:
            g = tex_map.get(("label", lb.latex.strip()))
            if g is not None:
                scale = lb.font_size / 10.0
                max_lw = max(40.0, p.width - 16.0)
                if lb.anchor == "middle" and g.width * scale > max_lw:
                    scale = max_lw / max(g.width, 1e-4)
                if lb.anchor == "start":
                    tx = lb.x - scale * g.min_x
                elif lb.anchor == "end":
                    tx = lb.x - scale * (g.min_x + g.width)
                else:
                    tx = lb.x - scale * (g.min_x + 0.5 * g.width)
                ty = lb.y - scale * (g.min_y + 0.5 * g.height)
                elems_str = "".join(g.elements)
                lines.append(
                    f'      <g class="td-label" aria-label="{html.escape(lb.latex, quote=True)}" '
                    f'transform="translate({tx:.2f},{ty:.2f}) scale({scale:.4f})">'
                )
                if lb.halo_color and lb.halo_width > 0.0:
                    halo_sw = (lb.halo_width * 2.0) / max(scale, 1e-4)
                    lines.append(
                        f'        <g fill="{html.escape(lb.halo_color)}" stroke="{html.escape(lb.halo_color)}" '
                        f'stroke-width="{halo_sw:.2f}" stroke-linejoin="round" stroke-linecap="round">{elems_str}</g>'
                    )
                lines.append(f'        <g fill="{html.escape(lb.color)}">{elems_str}</g>')
                lines.append("      </g>")
            else:
                content = _latex_to_svg_tspans(lb.latex)
                lines.append(
                    f'      <text class="td-label" x="{lb.x:.2f}" y="{lb.y:.2f}" text-anchor="{lb.anchor}" '
                    f'dominant-baseline="central" font-size="{lb.font_size:.1f}" fill="{html.escape(lb.color)}" '
                    f'paint-order="stroke" stroke="{html.escape(lb.halo_color)}" '
                    f'stroke-width="{lb.halo_width * 2.0:.1f}" stroke-linejoin="round">{content}</text>'
                )

        # 5. Panel title (authentic LaTeX Computer Modern Bold + Math aligned on TeX baseline)
        if p.title_latex:
            g = tex_map.get(("title", p.title_latex.strip()))
            if g is not None:
                base_scale = 1.26
                max_tw = max(40.0, p.width - 18.0)
                scale = min(base_scale, max_tw / max(g.width, 1e-4))
                tx = (p.x + 0.5 * p.width) - scale * (g.min_x + 0.5 * g.width)
                ty = p.y + 19.5
                elems_str = "".join(g.elements)
                lines.append(
                    f'      <g class="td-title" aria-label="{html.escape(p.title_latex, quote=True)}" '
                    f'transform="translate({tx:.2f},{ty:.2f}) scale({scale:.4f})" fill="#0F172A">{elems_str}</g>'
                )
            else:
                t_content = _latex_to_svg_tspans(p.title_latex)
                lines.append(
                    f'      <text class="td-title" x="{p.x + 0.5 * p.width:.2f}" y="{p.y + 18.5:.2f}" '
                    f'text-anchor="middle">{t_content}</text>'
                )

        # 6. Optional bottom object caption (e.g. X, Y, Z, W or fundamental group formulas)
        if p.caption_latex:
            g = tex_map.get(("label", p.caption_latex.strip()))
            cap_cx = p.x + 0.5 * p.width
            cap_cy = p.y + p.height - 14.0
            is_short_cap = len(p.caption_latex.strip()) <= 8
            if g is not None:
                base_sc = 1.45 if is_short_cap else 1.18
                max_cw = max(40.0, p.width - 20.0)
                scale = min(base_sc, max_cw / max(g.width, 1e-4))
                tx = cap_cx - scale * (g.min_x + 0.5 * g.width)
                ty = cap_cy - scale * (g.min_y + 0.5 * g.height)
                elems_str = "".join(g.elements)
                lines.append(
                    f'      <g class="td-label" aria-label="{html.escape(p.caption_latex, quote=True)}" '
                    f'transform="translate({tx:.2f},{ty:.2f}) scale({scale:.4f})" fill="#000000">{elems_str}</g>'
                )
            else:
                c_content = _latex_to_svg_tspans(p.caption_latex)
                fs_cap = "14.5" if is_short_cap else "11.8"
                lines.append(
                    f'      <text class="td-label" x="{cap_cx:.2f}" y="{cap_cy:.2f}" text-anchor="middle" '
                    f'dominant-baseline="central" font-size="{fs_cap}" fill="#000000">{c_content}</text>'
                )

        lines.append("    </g>")
        lines.append("  </g>")

    # Inter-panel diagram arrows (Capability 5)
    for ar in rfig.arrows:
        dx, dy = ar.x1 - ar.x0, ar.y1 - ar.y0
        L = math.hypot(dx, dy)
        if L < 4.0:
            continue
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux
        bx = ar.x1 - ux * (ar.head_len * 0.78)
        by = ar.y1 - uy * (ar.head_len * 0.78)
        lx_tip = ar.x1 - ux * ar.head_len + nx * ar.head_half_w
        ly_tip = ar.y1 - uy * ar.head_len + ny * ar.head_half_w
        rx_tip = ar.x1 - ux * ar.head_len - nx * ar.head_half_w
        ry_tip = ar.y1 - uy * ar.head_len - ny * ar.head_half_w
        lines.append(
            f'  <g class="td-arrow">'
            f'<line x1="{ar.x0:.2f}" y1="{ar.y0:.2f}" x2="{bx:.2f}" y2="{by:.2f}" '
            f'stroke="{html.escape(ar.stroke)}" stroke-width="{ar.stroke_width:.2f}" stroke-linecap="round"/>'
            f'<polygon points="{ar.x1:.2f},{ar.y1:.2f} {lx_tip:.2f},{ly_tip:.2f} {bx:.2f},{by:.2f} {rx_tip:.2f},{ry_tip:.2f}" '
            f'fill="{html.escape(ar.stroke)}"/>'
            f'</g>'
        )
        if ar.label_latex:
            g = tex_map.get(("label", ar.label_latex.strip()))
            if g is not None:
                scale = ar.label_font_size / 10.0
                tx = ar.label_x - scale * (g.min_x + 0.5 * g.width)
                ty = ar.label_y - scale * (g.min_y + 0.5 * g.height)
                elems_str = "".join(g.elements)
                lines.append(
                    f'  <g class="td-label" aria-label="{html.escape(ar.label_latex, quote=True)}" '
                    f'transform="translate({tx:.2f},{ty:.2f}) scale({scale:.4f})" fill="{html.escape(ar.label_color)}">{elems_str}</g>'
                )
            else:
                a_content = _latex_to_svg_tspans(ar.label_latex)
                lines.append(
                    f'  <text class="td-label" x="{ar.label_x:.2f}" y="{ar.label_y:.2f}" text-anchor="middle" '
                    f'dominant-baseline="central" font-size="{ar.label_font_size:.1f}" fill="{html.escape(ar.label_color)}">{a_content}</text>'
                )

    lines.append("</svg>")
    return "\n".join(lines)


# ============================================================================
# Native LaTeX TikZ Exporter (for pdflatex PDF output & topodraw.sty mode=render)
# ============================================================================


def _hex_to_tikz_color(hex_c: str) -> str:
    r, g, b = parse_hex_color(hex_c)
    return f"{{rgb,255:red,{r};green,{g};blue,{b}}}"


def export_tikz(rfig: RenderedFigure, asset_dir: Optional[Path] = None, asset_prefix: str = "td_shade") -> str:
    """Serialize a RenderedFigure into native LaTeX TikZ with authentic LaTeX math labels."""
    # Scale SVG px -> cm (roughly 32 px = 1 cm so a 440px panel ≈ 13.7cm or nicely scaled in papers)
    scale_cm = 1.0 / 34.0
    H = rfig.height

    def tx(x: float) -> float:
        return x * scale_cm

    def ty(y: float) -> float:
        return (H - y) * scale_cm

    out: List[str] = [
        "% Generated automatically by TopoDraw v2.0 (Stage 2 + Stage 3 Vector Backend)",
        r"% Requires: \usepackage{amsmath,amssymb,mathtools,tikz,graphicx}",
        r"\begin{tikzpicture}[x=1cm, y=1cm]",
    ]
    out.append(
        f"  \\fill[color={_hex_to_tikz_color(rfig.background)}] (0,0) rectangle ({tx(rfig.width):.4f},{tx(rfig.height):.4f});"
    )

    multi = len(rfig.panels) > 1
    raster_idx = 0

    for idx, p in enumerate(rfig.panels):
        x0, y0 = tx(p.x), ty(p.y + p.height)
        x1, y1 = tx(p.x + p.width), ty(p.y)
        if multi and rfig.show_frames:
            out.append(
                f"  \\draw[rounded corners=3pt, fill={_hex_to_tikz_color(p.background)}, "
                f"draw={{rgb,255:red,203;green,213;blue,225}}, line width=0.6pt] ({x0:.4f},{y0:.4f}) rectangle ({x1:.4f},{y1:.4f});"
            )
        out.append("  \\begin{scope}")
        out.append(f"    \\clip ({x0:.4f},{y0:.4f}) rectangle ({x1:.4f},{y1:.4f});")

        for rl in p.raster_layers:
            if asset_dir is not None:
                asset_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{asset_prefix}_{idx}_{raster_idx}.png"
                raster_idx += 1
                fpath = asset_dir / fname
                fpath.write_bytes(rl.png_bytes)
                cx = tx(rl.x + 0.5 * rl.width)
                cy = ty(rl.y + 0.5 * rl.height)
                w_cm = rl.width * scale_cm
                h_cm = rl.height * scale_cm
                # Use POSIX path for pdflatex
                rel_posix = fpath.as_posix()
                out.append(
                    f"    \\node[inner sep=0pt] at ({cx:.4f},{cy:.4f}) "
                    f"{{\\includegraphics[width={w_cm:.4f}cm,height={h_cm:.4f}cm]{{{rel_posix}}}}};"
                )

        for pl in p.polylines:
            if len(pl.points) < 2:
                continue
            opts: List[str] = []
            if pl.fill != "none":
                opts.append(f"fill={_hex_to_tikz_color(pl.fill)}")
            if pl.stroke != "none" and pl.stroke_width > 0.0:
                opts.append(f"draw={_hex_to_tikz_color(pl.stroke)}")
                opts.append(f"line width={pl.stroke_width * 0.75:.2f}pt")
                opts.append(f"line cap={pl.line_cap}")
                opts.append(f"line join={pl.line_join}")
                if pl.dash_array:
                    pat = " ".join(
                        f"{'on' if k % 2 == 0 else 'off'} {v * 0.75:.2f}pt"
                        for k, v in enumerate(pl.dash_array)
                    )
                    opts.append(f"dash pattern={pat}")
            else:
                opts.append("draw=none")
            if pl.opacity < 0.995:
                opts.append(f"opacity={pl.opacity:.2f}")

            cmd = "\\path"
            coords = " -- ".join(f"({tx(x):.4f},{ty(y):.4f})" for x, y in pl.points)
            if pl.closed:
                coords += " -- cycle"
            out.append(f"    {cmd}[{', '.join(opts)}] {coords};")

        for c in p.circles:
            cx, cy = tx(c.cx), ty(c.cy)
            if c.halo_color and c.halo_width > 0.0:
                hr = (c.radius + c.halo_width) * scale_cm
                out.append(f"    \\fill[color={_hex_to_tikz_color(c.halo_color)}] ({cx:.4f},{cy:.4f}) circle ({hr:.4f});")
            rr = c.radius * scale_cm
            out.append(f"    \\fill[color={_hex_to_tikz_color(c.fill)}] ({cx:.4f},{cy:.4f}) circle ({rr:.4f});")

        for lb in p.labels:
            lx, ly = tx(lb.x), ty(lb.y)
            col = _hex_to_tikz_color(lb.color)
            out.append(
                f"    \\node[fill=white, fill opacity=0.82, text opacity=1, inner sep=1.2pt, rounded corners=1.5pt, "
                f"text={col}, font=\\normalsize] at ({lx:.4f},{ly:.4f}) {{{lb.latex}}};"
            )

        if p.title_latex:
            tx_c = tx(p.x + 0.5 * p.width)
            ty_c = ty(p.y + 18.0)
            out.append(
                f"    \\node[font=\\footnotesize\\bfseries, text={{rgb,255:red,15;green,23;blue,42}}] "
                f"at ({tx_c:.4f},{ty_c:.4f}) {{{p.title_latex}}};"
            )

        if p.caption_latex:
            cx_c = tx(p.x + 0.5 * p.width)
            cy_c = ty(p.y + p.height - 14.0)
            cap_font = r"\Large" if len(p.caption_latex.strip()) <= 8 else r"\small"
            out.append(
                f"    \\node[font={cap_font}, text={{rgb,255:red,0;green,0;blue,0}}] "
                f"at ({cx_c:.4f},{cy_c:.4f}) {{{p.caption_latex}}};"
            )

        out.append("  \\end{scope}")

    # Inter-panel diagram arrows (Capability 5)
    for ar in rfig.arrows:
        dx, dy = ar.x1 - ar.x0, ar.y1 - ar.y0
        L = math.hypot(dx, dy)
        if L < 4.0:
            continue
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux
        bx = ar.x1 - ux * (ar.head_len * 0.78)
        by = ar.y1 - uy * (ar.head_len * 0.78)
        lx_tip = ar.x1 - ux * ar.head_len + nx * ar.head_half_w
        ly_tip = ar.y1 - uy * ar.head_len + ny * ar.head_half_w
        rx_tip = ar.x1 - ux * ar.head_len - nx * ar.head_half_w
        ry_tip = ar.y1 - uy * ar.head_len - ny * ar.head_half_w
        col = _hex_to_tikz_color(ar.stroke)
        out.append(
            f"  \\draw[draw={col}, line width={ar.stroke_width * 0.75:.2f}pt, line cap=round] "
            f"({tx(ar.x0):.4f},{ty(ar.y0):.4f}) -- ({tx(bx):.4f},{ty(by):.4f});"
        )
        out.append(
            f"  \\fill[fill={col}] ({tx(ar.x1):.4f},{ty(ar.y1):.4f}) -- "
            f"({tx(lx_tip):.4f},{ty(ly_tip):.4f}) -- ({tx(bx):.4f},{ty(by):.4f}) -- "
            f"({tx(rx_tip):.4f},{ty(ry_tip):.4f}) -- cycle;"
        )
        if ar.label_latex:
            lcol = _hex_to_tikz_color(ar.label_color)
            out.append(
                f"  \\node[font=\\Large, text={lcol}] at ({tx(ar.label_x):.4f},{ty(ar.label_y):.4f}) {{{ar.label_latex}}};"
            )

    out.append(r"\end{tikzpicture}")
    return "\n".join(out)


# ============================================================================
# High-Level One-Shot Compiler API: LaTeX Source -> SVG / TikZ
# ============================================================================


def render_source_to_figure(
    source: str,
    *,
    base_dir: Optional[Path] = None,
    style_override: Optional[str] = None,
    figure_index: int = 0,
    panel_width: float = 440.0,
    panel_height: float = 360.0,
) -> RenderedFigure:
    """Full end-to-end Stage 1 -> Stage 2 -> Stage 3 compilation from LaTeX source."""
    _, _, ir = compile_source(source)
    return render_ir_figure(
        ir,
        figure_index=figure_index,
        base_dir=base_dir,
        style_override=style_override,
        panel_width=panel_width,
        panel_height=panel_height,
    )


def render_source_to_svg(
    source: str,
    *,
    base_dir: Optional[Path] = None,
    style_override: Optional[str] = None,
    figure_index: int = 0,
    panel_width: float = 440.0,
    panel_height: float = 360.0,
    use_tex: Optional[bool] = None,
) -> str:
    rfig = render_source_to_figure(
        source,
        base_dir=base_dir,
        style_override=style_override,
        figure_index=figure_index,
        panel_width=panel_width,
        panel_height=panel_height,
    )
    return export_svg(rfig, use_tex=use_tex)


def render_source_to_tikz(
    source: str,
    *,
    base_dir: Optional[Path] = None,
    asset_dir: Optional[Path] = None,
    asset_prefix: str = "td_shade",
    style_override: Optional[str] = None,
    figure_index: int = 0,
) -> str:
    rfig = render_source_to_figure(
        source,
        base_dir=base_dir,
        style_override=style_override,
        figure_index=figure_index,
    )
    return export_tikz(rfig, asset_dir=asset_dir, asset_prefix=asset_prefix)
