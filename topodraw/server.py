"""Zero-dependency local Live Studio HTTP server (`topodrawc serve`).

Lets users paste or edit any TopoDraw LaTeX snippet in a browser with live
syntax highlighting, switch styles on the fly, and see both the freshly
compiled publication SVG diagram and the LaTeX `mode=source` formula
typesetting preview immediately.
"""

from __future__ import annotations

import json
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .errors import TopoDrawError
from .lowering import compile_source
from .renderer import export_svg, export_tikz, render_ir_figure
from .style_engine import BUILTIN_STYLE_PRESETS, DEFAULT_STYLE_PRESET, STYLE_PRESET_META
from .tex_svg import compile_formula_preview, formula_preview_available

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLES_DIR = _REPO_ROOT / "examples"


_EXAMPLE_META: Dict[str, str] = {
    "case1_surface_mcg": "Case 1 · Surfaces & Dehn Twists",
    "case2_torus_geodesic_lattices": "Case 2 · Torus Geodesic Lattices",
    "case3_immersions_and_polygons": "Case 3 · Immersions & Polygons",
    "case4_torus_knots_and_braids": "Case 4 · Torus Knots & Braids",
    "case5_graph_surfaces_and_covers": "Case 5 · Graph Surfaces & Covers",
    "case6_spatial_construct_retracts": "Case 6 · Link Complement Retracts",
    "case7_cw_homotopy_constructs": "Case 7 · CW Homotopy Sequence",
    "case8_unseen_generalization_scenes": "Case 8 · Unseen Generalization",
    "case9_cellular_building_blocks": "Case 9 · Cellular Building Blocks",
    "case10_curved_and_3d_assemblies": "Case 10 · Curved & 3D Cell Assemblies",
    "case11_wedge_homotopy_and_nboundary_tiles": "Case 11 · Wedge, Homotopy & n-Boundary Tiles",
    "case12_grand_modular_assemblies": "Case 12 · Grand Modular Assemblies",
}


def _format_example_label(stem: str) -> str:
    if stem in _EXAMPLE_META:
        return _EXAMPLE_META[stem]
    m = re.match(r"case(\d+)[_-]?(.*)", stem)
    if m:
        num, rest = m.group(1), m.group(2)
        title = " ".join(w.capitalize() for w in re.split(r"[_-]+", rest) if w)
        return f"Case {num} · {title}" if title else f"Case {num}"
    return stem


def _load_builtin_examples() -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if not _EXAMPLES_DIR.exists():
        return out

    def _case_sort_key(p: Path) -> Tuple[int, str]:
        m = re.match(r"case(\d+)", p.stem)
        return (int(m.group(1)) if m else 9999, p.stem)

    for p in sorted(_EXAMPLES_DIR.glob("case*.tex"), key=_case_sort_key):
        out.append(
            {
                "name": p.stem,
                "label": _format_example_label(p.stem),
                "path": p.relative_to(_REPO_ROOT).as_posix(),
                "source": p.read_text(encoding="utf-8"),
            }
        )
    return out


def _build_style_options() -> List[Dict[str, Any]]:
    opts: List[Dict[str, Any]] = []
    for preset in BUILTIN_STYLE_PRESETS:
        meta = STYLE_PRESET_META.get(preset, {})
        opts.append(
            {
                "id": preset,
                "label": meta.get("label", preset),
                "short": meta.get("short", preset),
                "desc": meta.get("desc", ""),
                "is_default": preset == DEFAULT_STYLE_PRESET,
            }
        )
    return opts


_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TopoDraw Live Studio — LaTeX 源码实时出图 &amp; 公式预览</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2064%2064'%3E%3Cdefs%3E%3ClinearGradient%20id='td-bg'%20x1='0%25'%20y1='0%25'%20x2='100%25'%20y2='100%25'%3E%3Cstop%20offset='0%25'%20stop-color='%233C83ED'/%3E%3Cstop%20offset='52%25'%20stop-color='%234A67E7'/%3E%3Cstop%20offset='100%25'%20stop-color='%234F45DA'/%3E%3C/linearGradient%3E%3Cpath%20id='td-arm'%20d='M44.09%2024.62C44.13%2019.88%2042.77%2015.52%2040.24%2012.47C37.71%209.41%2034.01%207.82%2030.31%208.47C26.64%209.13%2023.55%2011.86%2021.76%2015.63C19.96%2019.41%2019.45%2024.2%2020.33%2029.06C21.21%2033.93%2023.48%2038.76%2026.74%2042.65C28.08%2041.86%2029.41%2040.82%2030.63%2039.59C27.98%2036.45%2026.07%2032.52%2025.29%2028.63C24.5%2024.73%2024.85%2021.01%2026%2018.28C27.15%2015.52%2028.98%2013.95%2030.7%2013.46C32.39%2012.98%2034.22%2013.4%2035.86%2015.01C37.5%2016.62%2038.82%2019.44%2039.09%2023C40.82%2023.4%2042.5%2023.94%2044.09%2024.62Z'/%3E%3C/defs%3E%3Crect%20width='64'%20height='64'%20rx='18'%20fill='url(%23td-bg)'/%3E%3Cg%20fill='%23FFFFFF'%3E%3Cuse%20href='%23td-arm'/%3E%3Cuse%20href='%23td-arm'%20transform='rotate(120%2032%2033.7)'/%3E%3Cuse%20href='%23td-arm'%20transform='rotate(240%2032%2033.7)'/%3E%3C/g%3E%3C/svg%3E" />
  <script>
    (function () {
      try {
        var t = localStorage.getItem("topodraw-theme");
        if (!t) t = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", t);
      } catch (e) { document.documentElement.setAttribute("data-theme", "light"); }
    })();
  </script>
  <style>
    :root {
      --bg: #f4f6fa;
      --surface: #ffffff;
      --surface-alt: #f3f5f9;
      --surface-hover: #eef2f8;
      --border: #e3e8ef;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-2: #334155;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-soft: #eef4ff;
      --accent-text: #1e40af;
      --code-bg: #0d1424;
      --code-gutter-bg: #090f1d;
      --code-gutter-border: #1b263d;
      --code-foot-bg: #0b1120;
      --code-fg: #e2e8f0;
      --code-ln: #4b5c7a;
      --code-ln-active: #94a3b8;
      --code-active-line: rgba(56, 189, 248, 0.08);
      --code-err-line: rgba(239, 68, 68, 0.18);
      --code-err-ln: #f87171;
      --stage-bg: #eceff5;
      --stage-dot: rgba(100, 116, 139, 0.18);
      --paper: #ffffff;
      --ok-bg: #ecfdf5;
      --ok-fg: #047857;
      --ok-border: #a7f3d0;
      --err-bg: #fef2f2;
      --err-fg: #b91c1c;
      --err-border: #fecaca;
      --warn-bg: #fffbeb;
      --warn-fg: #b45309;
      --warn-border: #fde68a;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 6px 20px rgba(15, 23, 42, 0.05);
      --shadow-lg: 0 20px 50px rgba(15, 23, 42, 0.22);
      --radius: 12px;
      --header-h: 56px;
      --mono: "Cascadia Code", "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
      --editor-font: "Cascadia Code", "JetBrains Mono", Consolas, "Courier New", monospace;
      --editor-size: 13px;
      --editor-lh: 21px;
      --editor-pad-y: 12px;
      --editor-pad-x: 14px;
      color-scheme: light;
    }
    [data-theme="dark"] {
      --bg: #0a0f1c;
      --surface: #111827;
      --surface-alt: #172033;
      --surface-hover: #1c2740;
      --border: #243149;
      --border-strong: #334563;
      --text: #e6edf7;
      --text-2: #c3cede;
      --muted: #8b9ab3;
      --accent: #60a5fa;
      --accent-hover: #93c5fd;
      --accent-soft: rgba(59, 130, 246, 0.15);
      --accent-text: #93c5fd;
      --code-bg: #080d18;
      --code-gutter-bg: #060a14;
      --code-gutter-border: #162035;
      --code-foot-bg: #070b15;
      --code-fg: #e2e8f0;
      --code-ln: #3e4c66;
      --code-ln-active: #94a3b8;
      --stage-bg: #151d2e;
      --stage-dot: rgba(148, 163, 184, 0.12);
      --ok-bg: rgba(16, 185, 129, 0.13);
      --ok-fg: #6ee7b7;
      --ok-border: rgba(16, 185, 129, 0.32);
      --err-bg: rgba(239, 68, 68, 0.13);
      --err-fg: #fca5a5;
      --err-border: rgba(239, 68, 68, 0.32);
      --warn-bg: rgba(245, 158, 11, 0.13);
      --warn-fg: #fcd34d;
      --warn-border: rgba(245, 158, 11, 0.32);
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.3);
      --shadow: 0 1px 3px rgba(0, 0, 0, 0.3), 0 8px 24px rgba(0, 0, 0, 0.25);
      --shadow-lg: 0 24px 60px rgba(0, 0, 0, 0.55);
      color-scheme: dark;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    code { font-family: var(--mono); font-size: 0.92em; }
    button, select { font-family: inherit; }
    :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 10px; border: 2px solid transparent; background-clip: content-box; }
    ::-webkit-scrollbar-track { background: transparent; }
    .hidden { display: none !important; }
    .icon { width: 16px; height: 16px; flex: 0 0 auto; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }

    /* ---------- Top bar (aligned with Static Preview) ---------- */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      height: var(--header-h);
      flex: 0 0 auto;
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 0 16px;
      background: color-mix(in srgb, var(--surface) 88%, transparent);
      backdrop-filter: saturate(180%) blur(10px);
      -webkit-backdrop-filter: saturate(180%) blur(10px);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      text-decoration: none;
      color: inherit;
      min-width: 0;
      flex: 0 0 auto;
    }
    .brand-logo {
      width: 32px;
      height: 32px;
      border-radius: 9px;
      display: grid;
      place-items: center;
      box-shadow: 0 2px 10px rgba(74, 103, 231, 0.34);
      flex: 0 0 auto;
    }
    .brand-logo svg { display: block; width: 100%; height: 100%; }
    .brand-text { display: flex; flex-direction: column; min-width: 0; line-height: 1.2; }
    .brand-text strong { font-size: 15px; letter-spacing: -0.2px; }
    .brand-text span { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .ver {
      font-size: 11px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-text);
      flex: 0 0 auto;
    }
    .divider { width: 1px; height: 20px; background: var(--border); flex: 0 0 auto; }
    .topbar-spacer { flex: 1; min-width: 8px; }
    .topbar-actions { display: flex; align-items: center; gap: 6px; flex: 0 0 auto; }

    /* ---------- Example Picker (custom dropdown matching Static Preview) ---------- */
    .example-picker {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      min-width: 0;
    }
    .dropdown {
      position: relative;
      display: inline-flex;
      align-items: center;
    }
    .example-trigger {
      height: 32px;
      max-width: 280px;
      min-width: 170px;
      padding: 0 10px 0 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .example-trigger:hover { border-color: var(--border-strong); background: var(--surface-hover); }
    .example-trigger[aria-expanded="true"] { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); background: var(--surface); }
    .example-trigger .ex-label { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-align: left; }
    .example-trigger .ex-chev { width: 14px; height: 14px; color: var(--muted); flex: 0 0 auto; transition: transform 0.15s ease; }
    .example-trigger[aria-expanded="true"] .ex-chev { transform: rotate(180deg); color: var(--accent); }
    .example-menu {
      position: absolute;
      top: calc(100% + 6px);
      left: 0;
      z-index: 60;
      width: min(336px, calc(100vw - 32px));
      max-height: min(440px, calc(100vh - 80px));
      overflow-y: auto;
      padding: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: var(--shadow-lg);
    }
    .example-menu-head {
      padding: 4px 8px 6px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .example-item {
      width: 100%;
      display: grid;
      grid-template-columns: 26px minmax(0, 1fr);
      gap: 10px;
      align-items: center;
      text-align: left;
      padding: 7px 8px;
      margin-bottom: 2px;
      border: 1px solid transparent;
      border-radius: 9px;
      background: transparent;
      color: var(--text-2);
      cursor: pointer;
      transition: background 0.12s ease, border-color 0.12s ease;
    }
    .example-item:last-child { margin-bottom: 0; }
    .example-item:hover { background: var(--surface-hover); }
    .example-item .num {
      width: 26px;
      height: 26px;
      border-radius: 7px;
      display: grid;
      place-items: center;
      font-size: 11.5px;
      font-weight: 700;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .example-item .ei-title { display: block; font-size: 12.5px; font-weight: 600; color: var(--text); line-height: 1.3; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .example-item .ei-sub { display: block; font-size: 11px; font-family: var(--mono); color: var(--muted); line-height: 1.3; margin-top: 1px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .example-item.active { background: var(--accent-soft); border-color: color-mix(in srgb, var(--accent) 30%, transparent); }
    .example-item.active .num { background: var(--accent); border-color: var(--accent); color: #fff; }
    [data-theme="dark"] .example-item.active .num { color: #0b1220; }
    .example-item.active .ei-title { color: var(--accent-text); }
    .pager {
      display: inline-flex;
      align-items: center;
      gap: 1px;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1px;
      background: var(--surface-alt);
    }

    /* ---------- Buttons (Static Preview system) ---------- */
    .btn {
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-2);
      height: 32px;
      padding: 0 12px;
      border-radius: 8px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
      transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    }
    .btn:hover { border-color: var(--border-strong); background: var(--surface-hover); color: var(--text); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    [data-theme="dark"] .btn-primary { color: #0b1220; }
    .btn-primary:hover { background: var(--accent-hover); border-color: var(--accent-hover); color: #fff; }
    [data-theme="dark"] .btn-primary:hover { color: #0b1220; }
    .btn-sm { height: 26px; padding: 0 9px; font-size: 11.5px; border-radius: 6px; }
    .icon-btn {
      width: 32px;
      height: 32px;
      border-radius: 8px;
      border: 1px solid transparent;
      background: transparent;
      color: var(--muted);
      display: inline-grid;
      place-items: center;
      cursor: pointer;
      text-decoration: none;
      transition: background 0.15s ease, color 0.15s ease;
      flex: 0 0 auto;
    }
    .icon-btn:hover { background: var(--surface-hover); color: var(--text); }
    .icon-btn:disabled { opacity: 0.35; cursor: default; background: transparent; }
    .icon-btn.sm { width: 28px; height: 28px; border-radius: 7px; }
    .icon-btn.xs { width: 24px; height: 24px; border-radius: 6px; }

    /* ---------- Badges & Pills ---------- */
    .pill {
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--muted);
      font-weight: 600;
      white-space: nowrap;
    }
    .badge-ok, .badge-warn, .badge-err {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
    }
    .badge-ok { background: var(--ok-bg); color: var(--ok-fg); border: 1px solid var(--ok-border); }
    .badge-warn { background: var(--warn-bg); color: var(--warn-fg); border: 1px solid var(--warn-border); }
    .badge-err { background: var(--err-bg); color: var(--err-fg); border: 1px solid var(--err-border); }
    .kbd {
      font-family: var(--mono);
      font-size: 10.5px;
      line-height: 1;
      padding: 3px 6px;
      border-radius: 5px;
      border: 1px solid var(--border);
      border-bottom-width: 2px;
      background: var(--surface);
      color: var(--muted);
    }

    /* ---------- Main Split Workspace ---------- */
    main {
      flex: 1;
      display: grid;
      grid-template-columns: minmax(360px, 0.88fr) minmax(440px, 1.12fr);
      gap: 16px;
      padding: 16px;
      min-height: 0;
    }
    .pane {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      display: flex;
      flex-direction: column;
      overflow: hidden;
      min-height: 0;
      min-width: 0;
      box-shadow: var(--shadow);
    }
    .pane-header {
      min-height: 46px;
      padding: 7px 10px 7px 12px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex: 0 0 auto;
    }
    .pane-header .tabs { overflow-x: auto; scrollbar-width: none; }
    .pane-header .tabs::-webkit-scrollbar { display: none; }
    .tabs { display: flex; gap: 2px; align-items: center; }
    .tab {
      position: relative;
      border: none;
      background: transparent;
      color: var(--muted);
      height: 32px;
      padding: 0 11px;
      border-radius: 7px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background 0.12s ease, color 0.12s ease;
    }
    .tab:hover { color: var(--text); background: var(--surface-hover); }
    .tab.active { color: var(--accent-text); background: var(--accent-soft); }
    .tab-static { cursor: default; }
    .tab-static:hover { color: var(--accent-text); background: var(--accent-soft); }
    .tab-sub {
      font-weight: 500;
      font-size: 11px;
      color: var(--muted);
      font-family: var(--mono);
      max-width: 220px;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .pane-actions { display: flex; align-items: center; gap: 6px; flex: 0 0 auto; }
    .status-note {
      font-size: 12px;
      color: var(--muted);
      font-weight: 500;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }

    /* ---------- Syntax-Highlighted Code Editor ---------- */
    .editor-shell {
      flex: 1;
      display: flex;
      min-height: 0;
      background: var(--code-bg);
      position: relative;
      overflow: hidden;
    }
    .editor-gutter {
      width: 48px;
      flex: 0 0 48px;
      background: var(--code-gutter-bg);
      border-right: 1px solid var(--code-gutter-border);
      overflow: hidden;
      user-select: none;
      position: relative;
    }
    .editor-gutter-inner {
      padding: var(--editor-pad-y) 0;
      will-change: transform;
    }
    .gutter-ln {
      height: var(--editor-lh);
      line-height: var(--editor-lh);
      padding-right: 10px;
      text-align: right;
      font-family: var(--editor-font);
      font-size: 12px;
      color: var(--code-ln);
      font-variant-numeric: tabular-nums;
      border-left: 2px solid transparent;
    }
    .gutter-ln.is-active {
      color: var(--code-ln-active);
      background: var(--code-active-line);
      border-left-color: #38bdf8;
    }
    .gutter-ln.is-error {
      color: var(--code-err-ln);
      background: var(--code-err-line);
      border-left-color: #ef4444;
    }
    .editor-viewport {
      flex: 1;
      position: relative;
      min-width: 0;
      min-height: 0;
      overflow: hidden;
      background: var(--code-bg);
    }
    .editor-backdrop {
      position: absolute;
      inset: 0;
      overflow: hidden;
      pointer-events: none;
    }
    .code-highlight {
      margin: 0;
      padding: var(--editor-pad-y) 0;
      min-width: 100%;
      width: max-content;
      font-family: var(--editor-font);
      font-size: var(--editor-size);
      line-height: var(--editor-lh);
      font-weight: 400;
      font-style: normal;
      font-variant-ligatures: none;
      font-kerning: none;
      letter-spacing: 0;
      tab-size: 2;
      -moz-tab-size: 2;
      white-space: pre;
      color: var(--code-fg);
      will-change: transform;
    }
    .hl-line {
      height: var(--editor-lh);
      min-height: var(--editor-lh);
      line-height: var(--editor-lh);
      padding: 0 var(--editor-pad-x);
      white-space: pre;
    }
    .hl-line.is-active { background: var(--code-active-line); }
    .hl-line.is-error { background: var(--code-err-line); }

    .code-input {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      margin: 0;
      padding: var(--editor-pad-y) var(--editor-pad-x);
      border: 0;
      outline: none;
      resize: none;
      overflow: auto;
      background: transparent;
      color: transparent;
      -webkit-text-fill-color: transparent;
      caret-color: #38bdf8;
      font-family: var(--editor-font);
      font-size: var(--editor-size);
      line-height: var(--editor-lh);
      font-weight: 400;
      font-style: normal;
      font-variant-ligatures: none;
      font-kerning: none;
      letter-spacing: 0;
      tab-size: 2;
      -moz-tab-size: 2;
      white-space: pre;
      overflow-wrap: normal;
      word-break: normal;
    }
    .code-input::selection {
      background: rgba(56, 189, 248, 0.28);
      color: transparent;
      -webkit-text-fill-color: transparent;
    }

    /* Syntax Token Palette (uniform normal weight/style for pixel-exact caret alignment) */
    .tok-comment    { color: #6e83a3; }
    .tok-env        { color: #38bdf8; }
    .tok-view       { color: #fbbf24; }
    .tok-type       { color: #34d399; }
    .tok-op         { color: #c084fc; }
    .tok-sym        { color: #f472b6; }
    .tok-opt        { color: #93c5fd; }
    .tok-opt-val    { color: #7dd3fc; }
    .tok-text-cmd   { color: #60a5fa; }
    .tok-str        { color: #86efac; }
    .tok-math-delim { color: #f59e0b; }
    .tok-num        { color: #fb923c; }
    .tok-sep        { color: #67e8f9; }
    .tok-sub        { color: #cbd5e1; }
    .tok-punct      { color: #94a3b8; }
    .tok-macro      { color: #a5b4fc; }

    .editor-foot {
      padding: 6px 14px;
      background: var(--surface-alt);
      border-top: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      font-size: 11.5px;
      color: var(--muted);
      flex: 0 0 auto;
    }
    .foot-left { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .foot-mono { font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
    .legend { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
    .legend-item { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
    .swatch { width: 7px; height: 7px; border-radius: 2px; display: inline-block; }

    /* ---------- Output Pane & Toolbar ---------- */
    .dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #94a3b8;
      display: inline-block;
    }
    .dot.ok { background: #10b981; }
    .dot.busy { background: #f59e0b; animation: pulse 1s infinite ease-in-out; }
    .dot.warn { background: #f59e0b; }
    .dot.err { background: #ef4444; }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }

    .output-body {
      flex: 1;
      min-height: 0;
      padding: 12px 14px 14px;
      display: flex;
      flex-direction: column;
    }
    .output-shell {
      flex: 1;
      min-height: 0;
      display: flex;
      flex-direction: column;
    }
    .output-shell:fullscreen { background: var(--bg); padding: 16px; }
    .output-shell:-webkit-full-screen { background: var(--bg); padding: 16px; }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px 12px;
      margin-bottom: 12px;
      flex: 0 0 auto;
    }
    .toolbar-group { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
    .toolbar-note { font-size: 12px; color: var(--muted); }
    .segmented {
      display: inline-flex;
      gap: 2px;
      padding: 3px;
      border-radius: 9px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      flex-wrap: wrap;
    }
    .seg {
      border: none;
      background: transparent;
      color: var(--muted);
      height: 28px;
      padding: 0 11px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      white-space: nowrap;
      transition: background 0.12s ease, color 0.12s ease, box-shadow 0.12s ease;
    }
    .seg:hover { color: var(--text); }
    .seg.active { background: var(--surface); color: var(--accent-text); box-shadow: var(--shadow-sm), 0 0 0 1px var(--border); }
    .seg .sdot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
    .zoom-readout {
      min-width: 54px;
      height: 28px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-2);
      border-radius: 7px;
      font-size: 12px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      cursor: pointer;
    }
    .zoom-readout:hover { border-color: var(--border-strong); background: var(--surface-hover); }

    /* ---------- Preview Stage & Cards ---------- */
    .stage {
      flex: 1;
      overflow: auto;
      padding: 16px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background-color: var(--stage-bg);
      background-image: radial-gradient(var(--stage-dot) 1px, transparent 1px);
      background-size: 16px 16px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 14px;
      min-height: 0;
      overscroll-behavior: contain;
    }
    .preview-card {
      width: 100%;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      box-shadow: var(--shadow-sm);
      overflow: hidden;
      flex: 0 0 auto;
    }
    .card-head {
      padding: 8px 12px;
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 12px;
      font-weight: 700;
      color: var(--text-2);
      flex-wrap: wrap;
    }
    .card-head-left { display: flex; align-items: center; gap: 8px; min-width: 0; }
    .card-head-right { display: flex; align-items: center; gap: 6px; }
    .card-body {
      padding: 14px;
      background: var(--paper);
      display: flex;
      flex-direction: column;
      align-items: center;
      overflow-x: auto;
    }
    .zoom-box {
      width: 100%;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
      transition: width 0.12s ease;
    }
    .svg-frame {
      background: var(--paper);
      max-width: 100%;
      width: 100%;
      display: flex;
      justify-content: center;
    }
    .svg-frame svg {
      display: block;
      width: 100%;
      max-width: 100%;
      height: auto;
    }
    .formula-page-img {
      display: block;
      max-width: 100%;
      width: auto;
      height: auto;
      border-radius: 4px;
      background: var(--paper);
    }
    .zoom-box.is-zoomed .formula-page-img { width: 100%; }
    .formula-page-sep {
      width: 100%;
      border-top: 1px dashed var(--border);
    }
    .err-box {
      width: 100%;
      background: var(--err-bg);
      border: 1px solid var(--err-border);
      border-left: 3px solid #dc2626;
      color: var(--err-fg);
      border-radius: 8px;
      padding: 10px 13px;
      font-family: var(--editor-font);
      font-size: 12px;
      line-height: 1.55;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .info-box {
      width: 100%;
      background: var(--surface-alt);
      border: 1px dashed var(--border-strong);
      color: var(--muted);
      border-radius: 8px;
      padding: 20px 14px;
      text-align: center;
      font-size: 12.5px;
    }

    /* ---------- Modal & Toast ---------- */
    .modal {
      position: fixed;
      inset: 0;
      z-index: 80;
      display: grid;
      place-items: center;
      background: rgba(2, 6, 23, 0.45);
      backdrop-filter: blur(3px);
      padding: 16px;
    }
    .modal-card {
      width: min(440px, 100%);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: var(--shadow-lg);
      overflow: hidden;
    }
    .modal-head { display: flex; justify-content: space-between; align-items: center; padding: 12px 14px 12px 18px; border-bottom: 1px solid var(--border); font-weight: 700; font-size: 14px; }
    .shortcut-list { list-style: none; margin: 0; padding: 8px 18px 16px; }
    .shortcut-list li { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 7px 0; font-size: 13px; color: var(--text-2); border-bottom: 1px dashed var(--border); }
    .shortcut-list li:last-child { border-bottom: none; }
    .shortcut-list .keys { display: flex; gap: 4px; }
    .toast {
      position: fixed;
      left: 50%;
      bottom: 24px;
      transform: translate(-50%, 16px);
      z-index: 90;
      background: var(--text);
      color: var(--bg);
      padding: 8px 14px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      box-shadow: var(--shadow-lg);
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.18s ease, transform 0.18s ease;
    }
    .toast.show { opacity: 1; transform: translate(-50%, 0); }

    /* ---------- Responsive ---------- */
    @media (max-width: 1220px) {
      .brand-text span { display: none; }
      .legend { display: none; }
    }
    @media (max-width: 980px) {
      body { height: auto; min-height: 100vh; overflow: auto; }
      main { grid-template-columns: 1fr; padding: 12px; gap: 12px; }
      .editor-pane { min-height: 420px; }
      .output-pane { min-height: 540px; }
      .pager { display: none; }
      .topbar-actions .btn .lbl { display: none; }
      .topbar-actions .btn { padding: 0 9px; }
    }
    @media (max-width: 640px) {
      .ver, .topbar .divider { display: none; }
      .example-trigger { max-width: 175px; min-width: 120px; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { transition: none !important; animation: none !important; }
    }
  </style>
</head>
<body>
  <svg width="0" height="0" style="position:absolute" aria-hidden="true">
    <defs>
      <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></symbol>
      <symbol id="i-moon" viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></symbol>
      <symbol id="i-keyboard" viewBox="0 0 24 24"><rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7 14h10"/></symbol>
      <symbol id="i-play" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4" fill="currentColor" stroke="none"/></symbol>
      <symbol id="i-refresh" viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></symbol>
      <symbol id="i-download" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></symbol>
      <symbol id="i-copy" viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></symbol>
      <symbol id="i-ext" viewBox="0 0 24 24"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></symbol>
      <symbol id="i-chev-down" viewBox="0 0 24 24"><polyline points="6 9 12 15 18 9"/></symbol>
      <symbol id="i-left" viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></symbol>
      <symbol id="i-right" viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></symbol>
      <symbol id="i-zoom-in" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></symbol>
      <symbol id="i-zoom-out" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/></symbol>
      <symbol id="i-max" viewBox="0 0 24 24"><path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3"/></symbol>
      <symbol id="i-x" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></symbol>
    </defs>
  </svg>

  <header class="topbar">
    <a class="brand" href="#" id="brandLink" title="回到示例 1">
      <div class="brand-logo" aria-hidden="true">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
          <defs>
            <linearGradient id="td-logo-bg" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#3C83ED"/>
              <stop offset="52%" stop-color="#4A67E7"/>
              <stop offset="100%" stop-color="#4F45DA"/>
            </linearGradient>
            <path id="td-logo-arm" d="M44.09 24.62C44.13 19.88 42.77 15.52 40.24 12.47C37.71 9.41 34.01 7.82 30.31 8.47C26.64 9.13 23.55 11.86 21.76 15.63C19.96 19.41 19.45 24.2 20.33 29.06C21.21 33.93 23.48 38.76 26.74 42.65C28.08 41.86 29.41 40.82 30.63 39.59C27.98 36.45 26.07 32.52 25.29 28.63C24.5 24.73 24.85 21.01 26 18.28C27.15 15.52 28.98 13.95 30.7 13.46C32.39 12.98 34.22 13.4 35.86 15.01C37.5 16.62 38.82 19.44 39.09 23C40.82 23.4 42.5 23.94 44.09 24.62Z"/>
          </defs>
          <rect width="64" height="64" rx="18" fill="url(#td-logo-bg)"/>
          <g fill="#FFFFFF">
            <use href="#td-logo-arm"/>
            <use href="#td-logo-arm" transform="rotate(120 32 33.7)"/>
            <use href="#td-logo-arm" transform="rotate(240 32 33.7)"/>
          </g>
        </svg>
      </div>
      <div class="brand-text">
        <strong>TopoDraw Live Studio</strong>
      </div>
      <span class="ver">v2.0</span>
    </a>

    <span class="divider"></span>

    <div class="example-picker">
      <div class="dropdown" id="exampleDropdown">
        <button id="exampleMenuBtn" class="example-trigger" type="button" aria-haspopup="listbox" aria-expanded="false" title="切换内置示例">
          <span id="exampleLabel" class="ex-label">加载示例…</span>
          <svg class="icon ex-chev"><use href="#i-chev-down"/></svg>
        </button>
        <div id="exampleMenu" class="example-menu hidden" role="listbox" aria-label="内置示例列表"></div>
      </div>
      <div class="pager">
        <button id="prevExampleBtn" class="icon-btn sm" type="button" title="上一个示例" aria-label="上一个示例"><svg class="icon"><use href="#i-left"/></svg></button>
        <button id="nextExampleBtn" class="icon-btn sm" type="button" title="下一个示例" aria-label="下一个示例"><svg class="icon"><use href="#i-right"/></svg></button>
      </div>
    </div>

    <div class="topbar-spacer"></div>

    <div class="topbar-actions">
      <button id="renderBtn" class="btn btn-primary" type="button" title="编译拓扑图与公式排版 (Ctrl+Enter)">
        <svg class="icon" style="width:13px;height:13px"><use href="#i-play"/></svg><span class="lbl">渲染出图</span>
      </button>
      <button id="downloadSvgBtn" class="btn" type="button" title="下载当前矢量拓扑图 SVG">
        <svg class="icon"><use href="#i-download"/></svg><span class="lbl">导出 SVG</span>
      </button>
      <button id="copyTikzBtn" class="btn" type="button" title="复制可嵌入论文的 TikZ 源码">
        <svg class="icon"><use href="#i-copy"/></svg><span class="lbl">复制 TikZ</span>
      </button>
      <span class="divider"></span>
      <button id="helpBtn" class="icon-btn" type="button" title="键盘快捷键 (?)" aria-label="键盘快捷键"><svg class="icon"><use href="#i-keyboard"/></svg></button>
      <button id="themeBtn" class="icon-btn" type="button" title="切换深色 / 浅色 (T)" aria-label="切换主题"><svg class="icon"><use id="themeIcon" href="#i-moon"/></svg></button>
    </div>
  </header>

  <main>
    <!-- Left Pane: Live Syntax-Highlighted LaTeX Code Editor -->
    <section class="pane editor-pane">
      <div class="pane-header">
        <div class="tabs">
          <span class="tab active tab-static">LaTeX 源码</span>
        </div>
        <div class="pane-actions">
          <span id="leftStatus" class="pill">就绪</span>
          <button id="copySourceBtn" class="icon-btn sm" type="button" title="复制 LaTeX 源码" aria-label="复制源码"><svg class="icon"><use href="#i-copy"/></svg></button>
        </div>
      </div>
      <div id="editorShell" class="editor-shell">
        <div id="editorGutter" class="editor-gutter" aria-hidden="true">
          <div id="editorGutterInner" class="editor-gutter-inner"></div>
        </div>
        <div class="editor-viewport">
          <div id="editorBackdrop" class="editor-backdrop" aria-hidden="true">
            <div id="codeHighlight" class="code-highlight"></div>
          </div>
          <textarea
            id="codeArea"
            class="code-input"
            spellcheck="false"
            autocomplete="off"
            autocorrect="off"
            autocapitalize="off"
            wrap="off"
            aria-label="TopoDraw LaTeX 源码编辑器"
          ></textarea>
        </div>
      </div>
      <div class="editor-foot">
        <div class="foot-left">
          <span id="cursorPos" class="foot-mono">Ln 1, Col 1</span>
          <div class="legend" aria-label="语法着色图例">
            <span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>环境</span>
            <span class="legend-item"><span class="swatch" style="background:#c084fc"></span>算子</span>
            <span class="legend-item"><span class="swatch" style="background:#fbbf24"></span>视图</span>
            <span class="legend-item"><span class="swatch" style="background:#34d399"></span>类型</span>
            <span class="legend-item"><span class="swatch" style="background:#f472b6"></span>符号</span>
            <span class="legend-item"><span class="swatch" style="background:#93c5fd"></span>选项</span>
          </div>
        </div>
        <span class="foot-mono">Tab 缩进 · Ctrl+Enter 编译</span>
      </div>
    </section>

    <!-- Right Pane: Diagram SVG & Formula Typesetting Preview -->
    <section class="pane output-pane">
      <div class="pane-header">
        <div class="tabs" id="viewTabs" role="tablist" aria-label="预览模式">
          <button class="tab active" type="button" role="tab" aria-selected="true" data-mode="split">双览对照</button>
          <button class="tab" type="button" role="tab" aria-selected="false" data-mode="diagram">
            <span id="diagramDot" class="dot"></span>渲染拓扑图
          </button>
          <button class="tab" type="button" role="tab" aria-selected="false" data-mode="formula">
            <span id="formulaDot" class="dot"></span>公式排版
          </button>
        </div>
        <div class="pane-actions">
          <span id="rightStatus" class="status-note">—</span>
        </div>
      </div>

      <div class="output-body">
        <div class="output-shell" id="outputShell">
          <div class="toolbar">
            <div id="styleSwitcher" class="segmented" role="tablist" aria-label="渲染风格"></div>
            <span id="formulaOnlyNote" class="toolbar-note hidden">由 <code>topodraw.sty [mode=source]</code> 实时编译</span>
            <div class="toolbar-group">
              <button id="zoomOutBtn" class="icon-btn sm" type="button" title="缩小 (-)" aria-label="缩小"><svg class="icon"><use href="#i-zoom-out"/></svg></button>
              <button id="zoomResetBtn" class="zoom-readout" type="button" title="重置为 100% (0)">100%</button>
              <button id="zoomInBtn" class="icon-btn sm" type="button" title="放大 (+)" aria-label="放大"><svg class="icon"><use href="#i-zoom-in"/></svg></button>
              <span class="divider"></span>
              <button id="fullscreenBtn" class="icon-btn sm" type="button" title="全屏查看 (F)" aria-label="全屏"><svg class="icon"><use href="#i-max"/></svg></button>
            </div>
          </div>

          <div id="stage" class="stage">
            <article id="diagramCard" class="preview-card">
              <div class="card-head">
                <div class="card-head-left">
                  <span>渲染拓扑图 (SVG Vector)</span>
                  <span id="diagramMeta" class="badge-ok hidden"></span>
                </div>
                <div class="card-head-right">
                  <span id="diagramStyleTag" class="pill"></span>
                  <button id="openSvgTabBtn" class="icon-btn xs" type="button" title="在新标签页打开 SVG" aria-label="在新标签页打开 SVG" disabled><svg class="icon" style="width:14px;height:14px"><use href="#i-ext"/></svg></button>
                </div>
              </div>
              <div class="card-body">
                <div id="diagramZoomBox" class="zoom-box">
                  <div id="diagramStage" class="svg-frame"></div>
                </div>
              </div>
            </article>

            <article id="formulaCard" class="preview-card">
              <div class="card-head">
                <div class="card-head-left">
                  <span>公式排版预览 (LaTeX <code>mode=source</code>)</span>
                  <span id="formulaMeta" class="badge-ok hidden"></span>
                </div>
                <div class="card-head-right">
                  <button id="refreshFormulaBtn" class="btn btn-sm" type="button" title="重新编译公式排版预览">
                    <svg class="icon" style="width:13px;height:13px"><use href="#i-refresh"/></svg>刷新公式
                  </button>
                  <button id="downloadFormulaBtn" class="btn btn-sm" type="button" title="下载公式排版 SVG" disabled>
                    <svg class="icon" style="width:13px;height:13px"><use href="#i-download"/></svg>公式 SVG
                  </button>
                </div>
              </div>
              <div class="card-body">
                <div id="formulaZoomBox" class="zoom-box">
                  <div id="formulaStage" style="width:100%; display:flex; flex-direction:column; align-items:center; gap:12px;"></div>
                </div>
              </div>
            </article>
          </div>
        </div>
      </div>
    </section>
  </main>

  <div id="helpModal" class="modal hidden" role="dialog" aria-modal="true" aria-labelledby="helpTitle">
    <div class="modal-card">
      <div class="modal-head">
        <span id="helpTitle">键盘快捷键</span>
        <button id="helpClose" class="icon-btn sm" type="button" aria-label="关闭"><svg class="icon"><use href="#i-x"/></svg></button>
      </div>
      <ul class="shortcut-list">
        <li><span>立即编译拓扑图与公式</span><span class="keys"><span class="kbd">Ctrl</span><span class="kbd">Enter</span></span></li>
        <li><span>切换预览模式（双览 / 图 / 公式）</span><span class="keys"><span class="kbd">1</span><span class="kbd">2</span><span class="kbd">3</span></span></li>
        <li><span>切换渲染风格</span><span class="keys"><span class="kbd">[</span><span class="kbd">]</span></span></li>
        <li><span>放大 / 缩小 / 重置缩放</span><span class="keys"><span class="kbd">+</span><span class="kbd">-</span><span class="kbd">0</span></span></li>
        <li><span>全屏查看预览区</span><span class="keys"><span class="kbd">F</span></span></li>
        <li><span>切换深色 / 浅色主题</span><span class="keys"><span class="kbd">T</span></span></li>
        <li><span>预览区滚轮缩放</span><span class="keys"><span class="kbd">Ctrl</span><span class="kbd">滚轮</span></span></li>
      </ul>
    </div>
  </div>
  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <script>
    const EXAMPLES = __EXAMPLES_JSON__;
    const STYLES = __STYLES_JSON__;
    const DEFAULT_STYLE = __DEFAULT_STYLE_JSON__;
    const FORMULA_AVAILABLE = __FORMULA_AVAILABLE_JSON__;

    const $ = (id) => document.getElementById(id);
    const exampleDropdown = $("exampleDropdown");
    const exampleMenuBtn = $("exampleMenuBtn");
    const exampleLabel = $("exampleLabel");
    const exampleMenu = $("exampleMenu");
    const styleSwitcher = $("styleSwitcher");
    const formulaOnlyNote = $("formulaOnlyNote");
    const codeArea = $("codeArea");
    const codeHighlight = $("codeHighlight");
    const editorGutterInner = $("editorGutterInner");
    const cursorPos = $("cursorPos");
    const leftStatus = $("leftStatus");
    const rightStatus = $("rightStatus");
    const diagramCard = $("diagramCard");
    const formulaCard = $("formulaCard");
    const diagramStage = $("diagramStage");
    const formulaStage = $("formulaStage");
    const diagramMeta = $("diagramMeta");
    const diagramStyleTag = $("diagramStyleTag");
    const formulaMeta = $("formulaMeta");
    const diagramDot = $("diagramDot");
    const formulaDot = $("formulaDot");
    const diagramZoomBox = $("diagramZoomBox");
    const formulaZoomBox = $("formulaZoomBox");
    const downloadFormulaBtn = $("downloadFormulaBtn");
    const openSvgTabBtn = $("openSvgTabBtn");

    let activeExampleIdx = 0;
    let activeViewMode = "split"; // "split" | "diagram" | "formula"
    let activeStylePreset = DEFAULT_STYLE;
    let zoomPct = 100;
    let lastSvg = "";
    let lastTikz = "";
    let lastFormulaPages = [];
    let lastFormulaFormat = "svg";
    let lastFormulaSource = null;
    let formulaBlobUrls = [];
    let errorLine = null;
    let activeLine = 1;
    let renderSeq = 0;
    let formulaSeq = 0;

    // ------------------------------------------------------------------
    // Toast, Clipboard & Theme
    // ------------------------------------------------------------------
    function toast(msg) {
      const t = $("toast");
      t.textContent = msg;
      t.classList.add("show");
      clearTimeout(toast._timer);
      toast._timer = setTimeout(() => t.classList.remove("show"), 1600);
    }

    async function copyText(text, label) {
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          ta.remove();
        }
        toast(`已复制${label ? " " + label : ""} ✓`);
      } catch (err) {
        toast("复制失败，请手动复制");
      }
    }

    function applyTheme(t) {
      document.documentElement.setAttribute("data-theme", t);
      $("themeIcon").setAttribute("href", t === "dark" ? "#i-sun" : "#i-moon");
    }

    function toggleTheme() {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try { localStorage.setItem("topodraw-theme", next); } catch (err) { /* ignore */ }
    }

    // ------------------------------------------------------------------
    // Populate Custom Example Menu & Segmented Style Switcher
    // ------------------------------------------------------------------
    function closeExampleMenu() {
      exampleMenu.classList.add("hidden");
      exampleMenuBtn.setAttribute("aria-expanded", "false");
    }

    function openExampleMenu() {
      renderExampleMenu();
      exampleMenu.classList.remove("hidden");
      exampleMenuBtn.setAttribute("aria-expanded", "true");
      const activeItem = exampleMenu.querySelector(".example-item.active");
      if (activeItem) activeItem.scrollIntoView({ block: "nearest" });
    }

    function toggleExampleMenu() {
      if (exampleMenu.classList.contains("hidden")) openExampleMenu();
      else closeExampleMenu();
    }

    function renderExampleMenu() {
      const head = `<div class="example-menu-head"><span>内置示例</span><span>${EXAMPLES.length}</span></div>`;
      const items = EXAMPLES.map((ex, i) => {
        const on = i === activeExampleIdx;
        const m = String(ex.name || "").match(/case(\d+)/);
        const num = m ? m[1] : String(i + 1);
        const fullLabel = ex.label || ex.name;
        const cleanTitle = fullLabel.replace(/^Case\s+\d+\s*·\s*/, "");
        const fname = ex.path ? ex.path.split("/").pop() : `${ex.name}.tex`;
        return `<button class="example-item ${on ? "active" : ""}" type="button" role="option" aria-selected="${on}" data-idx="${i}">
          <span class="num">${esc(num)}</span>
          <span style="min-width:0"><span class="ei-title">${esc(cleanTitle)}</span><span class="ei-sub">${esc(fname)}</span></span>
        </button>`;
      }).join("");
      exampleMenu.innerHTML = head + items;
    }

    function styleMeta(id) {
      return STYLES.find((s) => s.id === id);
    }

    function renderStyleSwitcher() {
      styleSwitcher.innerHTML = STYLES.map((st) => {
        const on = st.id === activeStylePreset;
        const tip = `${st.desc || st.label}${st.is_default ? "（全局默认）" : ""}`;
        return `<button class="seg ${on ? "active" : ""}" type="button" role="tab" aria-selected="${on}" data-preset="${esc(st.id)}" title="${esc(tip)}">${esc(st.label)}${st.is_default ? '<span class="sdot"></span>' : ""}</button>`;
      }).join("");
    }

    function setStyle(preset, announce) {
      if (!preset || preset === activeStylePreset) return;
      activeStylePreset = preset;
      renderStyleSwitcher();
      doRender({ diagramOnly: true });
      if (announce) {
        const m = styleMeta(preset);
        toast(`风格：${m ? m.label : preset}`);
      }
    }

    function cycleStyle(dir) {
      if (!STYLES.length) return;
      let i = STYLES.findIndex((s) => s.id === activeStylePreset);
      if (i < 0) i = 0;
      const next = STYLES[(i + dir + STYLES.length) % STYLES.length].id;
      if (activeViewMode === "formula") applyViewMode("split");
      setStyle(next, true);
    }

    function syncExamplePager() {
      const idx = activeExampleIdx;
      $("prevExampleBtn").disabled = !EXAMPLES.length || idx <= 0;
      $("nextExampleBtn").disabled = !EXAMPLES.length || idx >= EXAMPLES.length - 1;
      const ex = EXAMPLES[idx];
      exampleLabel.textContent = ex ? (ex.label || ex.name) : "无内置示例";
    }

    function loadExample(idx) {
      if (!EXAMPLES.length) return;
      const clamped = Math.max(0, Math.min(EXAMPLES.length - 1, idx));
      activeExampleIdx = clamped;
      closeExampleMenu();
      errorLine = null;
      codeArea.value = EXAMPLES[clamped].source;
      codeArea.scrollTop = 0;
      codeArea.scrollLeft = 0;
      activeLine = 1;
      syncExamplePager();
      renderExampleMenu();
      updateCursorState();
      updateHighlight();
      doRender({ forceFormula: false });
    }

    // ------------------------------------------------------------------
    // Single-pass TopoDraw LaTeX Syntax Highlighter
    // (Preserves 100% character-for-character parity with textarea text)
    // ------------------------------------------------------------------
    const VIEW_MACROS = new Set(["\\Render", "\\Annotate", "\\Focus", "\\Export", "\\Arrow"]);
    const TYPE_MACROS = new Set([
      "\\SimpleClosedCurve", "\\TwoSidedCurve", "\\OneSidedCurve", "\\CurveManifold",
      "\\Triangulation", "\\SpatialGraph", "\\CellComplex", "\\Assembly", "\\Manifold", "\\Surface",
    ]);
    const OP_MACROS = new Set([
      "\\LatticeTriangulate", "\\CoveringGraph", "\\PlanarDiagram",
      "\\BraidClosure", "\\GeodesicMesh", "\\SurfaceGraph", "\\KleinBottle",
      "\\Triangulate", "\\MobiusBand", "\\PantsGraph", "\\Thickening", "\\DualGraph",
      "\\TorusKnot", "\\TorusLink", "\\Longitude", "\\Meridian", "\\Puncture",
      "\\Geodesic", "\\Vertices", "\\EdgeLoop", "\\CapDisk", "\\Annulus", "\\Equator",
      "\\Immerse", "\\Polygon", "\\Surgery", "\\SelfInt", "\\Bridge", "\\Mirror",
      "\\Points", "\\Braid", "\\Embed", "\\Edges", "\\Faces", "\\Graph", "\\Pants",
      "\\Point", "\\Relax", "\\Waist", "\\Curve", "\\Core", "\\Cuff", "\\Dehn",
      "\\Disk", "\\Glue", "\\Arc", "\\Cut",
      "\\Inside", "\\Outside", "\\Disjoint", "\\Tangent", "\\On", "\\Pin",
      "\\Connect", "\\CoreIn", "\\Thread", "\\Link", "\\MeridianCut",
      "\\Vertex", "\\Edge", "\\Loop", "\\Tri", "\\Quad", "\\Face", "\\FlatDisk",
      "\\Dome", "\\Cone", "\\Strip", "\\Saddle", "\\Tube", "\\Cylinder", "\\Arch",
      "\\WedgeCap", "\\WedgeDome", "\\Homotopy", "\\PinchTube", "\\Hub", "\\Patch", "\\Plate",
      "\\Solid", "\\Ball", "\\Skeleton",
    ]);
    const SYM_MACROS = new Set([
      "\\Sigma", "\\coloneqq", "\\conn", "\\setminus", "\\sqcup", "\\amalg", "\\vee", "\\times",
      "\\circ", "\\sim", "\\partial", "\\in", "\\langle", "\\rangle", "\\looparrowright",
      "\\hookrightarrow", "\\simeq", "\\cong", "\\subset", "\\cup", "\\cap", "\\to",
      "\\rightarrow", "\\leftarrow", "\\det", "\\ast",
      "\\alpha", "\\beta", "\\gamma", "\\Gamma", "\\delta", "\\Delta", "\\epsilon", "\\varepsilon",
      "\\zeta", "\\eta", "\\theta", "\\Theta", "\\vartheta", "\\iota", "\\kappa", "\\lambda",
      "\\Lambda", "\\mu", "\\nu", "\\xi", "\\Xi", "\\pi", "\\Pi", "\\rho", "\\sigma", "\\tau",
      "\\upsilon", "\\Upsilon", "\\phi", "\\Phi", "\\varphi", "\\chi", "\\psi", "\\Psi",
      "\\omega", "\\Omega",
    ]);

    function esc(s) {
      return String(s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function wrapTok(cls, text) {
      if (!text) return "";
      return cls ? `<span class="${cls}">${esc(text)}</span>` : esc(text);
    }

    function findCommentStart(line) {
      let i = 0;
      const n = line.length;
      while (i < n) {
        const ch = line[i];
        if (ch === "\\") {
          i += 2;
          continue;
        }
        if (ch === "%") return i;
        i += 1;
      }
      return -1;
    }

    function highlightInlineTextWithMath(text) {
      let out = "";
      let i = 0;
      const n = text.length;
      while (i < n) {
        const dollar = text.indexOf("$", i);
        if (dollar < 0) {
          out += wrapTok("tok-str", text.slice(i));
          break;
        }
        if (dollar > i) {
          out += wrapTok("tok-str", text.slice(i, dollar));
        }
        out += wrapTok("tok-math-delim", "$");
        const close = text.indexOf("$", dollar + 1);
        if (close < 0) {
          out += highlightCodeSegment(text.slice(dollar + 1), false);
          break;
        }
        out += highlightCodeSegment(text.slice(dollar + 1, close), false);
        out += wrapTok("tok-math-delim", "$");
        i = close + 1;
      }
      return out;
    }

    function scanBalancedBraces(src, openIdx) {
      // openIdx points at '{'
      let depth = 0;
      let i = openIdx;
      const n = src.length;
      while (i < n) {
        const ch = src[i];
        if (ch === "\\") {
          i += 2;
          continue;
        }
        if (ch === "{") depth += 1;
        else if (ch === "}") {
          depth -= 1;
          if (depth === 0) return i;
        }
        i += 1;
      }
      return -1;
    }

    function highlightOptionClause(src, startIdx) {
      // startIdx points at '['
      const n = src.length;
      let i = startIdx + 1;
      let out = wrapTok("tok-punct", "[");
      let expectKey = true;

      while (i < n) {
        const ch = src[i];
        if (ch === "]") {
          out += wrapTok("tok-punct", "]");
          return { html: out, next: i + 1 };
        }
        if (ch === " " || ch === "\t") {
          let j = i;
          while (j < n && (src[j] === " " || src[j] === "\t")) j += 1;
          out += esc(src.slice(i, j));
          i = j;
          continue;
        }
        if (ch === ",") {
          out += wrapTok("tok-punct", ",");
          expectKey = true;
          i += 1;
          continue;
        }
        if (ch === "=") {
          out += wrapTok("tok-punct", "=");
          expectKey = false;
          i += 1;
          continue;
        }
        if (ch === "{") {
          const close = scanBalancedBraces(src, i);
          if (close >= 0) {
            out += wrapTok("tok-punct", "{");
            out += highlightInlineTextWithMath(src.slice(i + 1, close));
            out += wrapTok("tok-punct", "}");
            i = close + 1;
          } else {
            out += wrapTok("tok-punct", "{");
            out += highlightInlineTextWithMath(src.slice(i + 1));
            return { html: out, next: n };
          }
          continue;
        }
        if (expectKey) {
          const mKey = src.slice(i).match(/^[A-Za-z][A-Za-z0-9_-]*/);
          if (mKey) {
            out += wrapTok("tok-opt", mKey[0]);
            i += mKey[0].length;
            continue;
          }
        } else {
          const mNum = src.slice(i).match(/^-?[0-9]+(?:\.[0-9]+)?(?=[,\s\]}]|$)/);
          if (mNum) {
            out += wrapTok("tok-num", mNum[0]);
            i += mNum[0].length;
            continue;
          }
          const mAtom = src.slice(i).match(/^[^,\s\]={}]+/);
          if (mAtom) {
            out += wrapTok("tok-opt-val", mAtom[0]);
            i += mAtom[0].length;
            continue;
          }
        }
        out += esc(ch);
        i += 1;
      }
      return { html: out, next: n };
    }

    function highlightCodeSegment(seg, allowOptions) {
      let out = "";
      let i = 0;
      const n = seg.length;
      let expectOpt = false;

      while (i < n) {
        const ch = seg[i];

        if (ch === "[" && allowOptions && expectOpt) {
          const res = highlightOptionClause(seg, i);
          out += res.html;
          i = res.next;
          expectOpt = false;
          continue;
        }

        if (ch !== " " && ch !== "\t") {
          expectOpt = false;
        }

        if (ch === "\\") {
          const rest = seg.slice(i);

          // 1. \begin{...} / \end{...}
          const mEnv = rest.match(/^\\(?:begin|end)\{(?:topofigure|topodraw|construct|assemble|panel)\}/);
          if (mEnv) {
            out += wrapTok("tok-env", mEnv[0]);
            i += mEnv[0].length;
            expectOpt = mEnv[0].startsWith("\\begin");
            continue;
          }

          // 2. \text{...} / \mathrm{...}
          const mText = rest.match(/^\\(?:text|mathrm)(?=\{)/);
          if (mText) {
            const braceIdx = i + mText[0].length;
            const close = scanBalancedBraces(seg, braceIdx);
            out += wrapTok("tok-text-cmd", mText[0]);
            out += wrapTok("tok-punct", "{");
            if (close >= 0) {
              out += highlightInlineTextWithMath(seg.slice(braceIdx + 1, close));
              out += wrapTok("tok-punct", "}");
              i = close + 1;
            } else {
              out += highlightInlineTextWithMath(seg.slice(braceIdx + 1));
              i = n;
            }
            continue;
          }

          // 3. \mathbb{R}, \mathcal{C}, \widetilde{S}, etc.
          const mBB = rest.match(/^\\(?:mathbb|mathcal|mathscr|mathfrak|widetilde|widehat|tilde|bar)\{[A-Za-z]+\}/);
          if (mBB) {
            out += wrapTok("tok-sym", mBB[0]);
            i += mBB[0].length;
            continue;
          }

          // 4. Statement separator \\
          if (rest.startsWith("\\\\")) {
            out += wrapTok("tok-sep", "\\\\");
            i += 2;
            continue;
          }

          // 5. Escaped math symbol \{ \} \#
          if (rest.length >= 2 && (rest[1] === "{" || rest[1] === "}" || rest[1] === "#")) {
            out += wrapTok("tok-sym", rest.slice(0, 2));
            i += 2;
            continue;
          }

          // 6. Control words \Name
          const mCmd = rest.match(/^\\[A-Za-z]+/);
          if (mCmd) {
            const cmd = mCmd[0];
            if (VIEW_MACROS.has(cmd)) {
              out += wrapTok("tok-view", cmd);
              expectOpt = true;
            } else if (TYPE_MACROS.has(cmd)) {
              out += wrapTok("tok-type", cmd);
            } else if (OP_MACROS.has(cmd)) {
              out += wrapTok("tok-op", cmd);
              expectOpt = true;
            } else if (SYM_MACROS.has(cmd)) {
              out += wrapTok("tok-sym", cmd);
            } else {
              out += wrapTok("tok-macro", cmd);
            }
            i += cmd.length;
            continue;
          }

          // Fallback single backslash
          out += wrapTok("tok-macro", "\\");
          i += 1;
          continue;
        }

        if (ch === ":" && seg[i + 1] === "=") {
          out += wrapTok("tok-sym", ":=");
          i += 2;
          continue;
        }
        if (ch === "&") {
          out += wrapTok("tok-sep", "&");
          i += 1;
          continue;
        }
        if (ch === "$") {
          out += wrapTok("tok-math-delim", "$");
          i += 1;
          continue;
        }
        if (ch === "_" || ch === "^" || ch === "'") {
          out += wrapTok("tok-sub", ch);
          i += 1;
          continue;
        }
        if (ch === "{" || ch === "}" || ch === "(" || ch === ")" || ch === "[" || ch === "]") {
          out += wrapTok("tok-punct", ch);
          i += 1;
          continue;
        }
        if (ch >= "0" && ch <= "9") {
          const mNum = seg.slice(i).match(/^[0-9]+(?:\.[0-9]+)?/);
          out += wrapTok("tok-num", mNum[0]);
          i += mNum[0].length;
          continue;
        }

        // Batch plain characters for speed
        let j = i + 1;
        while (
          j < n &&
          seg[j] !== "\\" &&
          seg[j] !== "&" &&
          seg[j] !== "$" &&
          seg[j] !== "_" &&
          seg[j] !== "^" &&
          seg[j] !== "'" &&
          seg[j] !== "{" &&
          seg[j] !== "}" &&
          seg[j] !== "(" &&
          seg[j] !== ")" &&
          seg[j] !== "[" &&
          seg[j] !== "]" &&
          seg[j] !== ":" &&
          !(seg[j] >= "0" && seg[j] <= "9")
        ) {
          j += 1;
        }
        out += esc(seg.slice(i, j));
        i = j;
      }
      return out;
    }

    function highlightLine(line) {
      const cIdx = findCommentStart(line);
      const codePart = cIdx >= 0 ? line.slice(0, cIdx) : line;
      const commentPart = cIdx >= 0 ? line.slice(cIdx) : "";
      let html = highlightCodeSegment(codePart, true);
      if (commentPart) {
        html += wrapTok("tok-comment", commentPart);
      }
      return html;
    }

    function syncEditorScroll() {
      const sl = codeArea.scrollLeft;
      const st = codeArea.scrollTop;
      codeHighlight.style.transform = `translate3d(${-sl}px, ${-st}px, 0)`;
      editorGutterInner.style.transform = `translate3d(0, ${-st}px, 0)`;
    }

    function updateCursorState() {
      const val = codeArea.value;
      const pos = codeArea.selectionStart || 0;
      const before = val.slice(0, pos);
      const ln = before.split("\n").length;
      const lastNl = before.lastIndexOf("\n");
      const col = pos - lastNl;
      cursorPos.textContent = `Ln ${ln}, Col ${col}`;
      if (ln !== activeLine) {
        activeLine = ln;
        applyLineClasses();
      }
    }

    function applyLineClasses() {
      const hlLines = codeHighlight.children;
      const gutLines = editorGutterInner.children;
      for (let idx = 0; idx < hlLines.length; idx += 1) {
        const lineNo = idx + 1;
        const isErr = errorLine === lineNo;
        const isAct = activeLine === lineNo;
        hlLines[idx].classList.toggle("is-error", isErr);
        hlLines[idx].classList.toggle("is-active", !isErr && isAct);
        if (gutLines[idx]) {
          gutLines[idx].classList.toggle("is-error", isErr);
          gutLines[idx].classList.toggle("is-active", !isErr && isAct);
        }
      }
    }

    function updateHighlight() {
      const lines = codeArea.value.split("\n");
      let hlHtml = "";
      let gutHtml = "";
      for (let idx = 0; idx < lines.length; idx += 1) {
        const lineNo = idx + 1;
        const cls = errorLine === lineNo ? " is-error" : (activeLine === lineNo ? " is-active" : "");
        hlHtml += `<div class="hl-line${cls}">${highlightLine(lines[idx])}</div>`;
        gutHtml += `<div class="gutter-ln${cls}">${lineNo}</div>`;
      }
      codeHighlight.innerHTML = hlHtml;
      editorGutterInner.innerHTML = gutHtml;
      syncEditorScroll();
    }

    // ------------------------------------------------------------------
    // View mode & Zoom
    // ------------------------------------------------------------------
    function applyViewMode(mode) {
      activeViewMode = mode;
      document.querySelectorAll("#viewTabs .tab").forEach((btn) => {
        const on = btn.dataset.mode === mode;
        btn.classList.toggle("active", on);
        btn.setAttribute("aria-selected", on ? "true" : "false");
      });
      diagramCard.classList.toggle("hidden", mode === "formula");
      formulaCard.classList.toggle("hidden", mode === "diagram");
      styleSwitcher.classList.toggle("hidden", mode === "formula");
      formulaOnlyNote.classList.toggle("hidden", mode !== "formula");
      if ((mode === "formula" || mode === "split") && lastFormulaSource !== codeArea.value) {
        fetchFormula(codeArea.value, false);
      }
    }

    function applyZoom(nextPct) {
      zoomPct = Math.max(50, Math.min(250, Math.round(nextPct)));
      $("zoomResetBtn").textContent = `${zoomPct}%`;
      const widthCss = `${zoomPct}%`;
      diagramZoomBox.style.width = widthCss;
      formulaZoomBox.style.width = widthCss;
      formulaZoomBox.classList.toggle("is-zoomed", zoomPct !== 100);
    }

    function toggleFullscreen() {
      const el = $("outputShell");
      if (document.fullscreenElement) {
        document.exitFullscreen();
        return;
      }
      if (el && el.requestFullscreen) el.requestFullscreen().catch(() => toast("当前浏览器不支持全屏"));
      else toast("当前浏览器不支持全屏");
    }

    // ------------------------------------------------------------------
    // Diagram & Formula API Requests (Parallel & Independent)
    // ------------------------------------------------------------------
    function setDot(el, state) {
      el.classList.remove("ok", "busy", "warn", "err");
      if (state) el.classList.add(state);
    }

    function setMetaBadge(el, text, kind) {
      if (!text) {
        el.classList.add("hidden");
        return;
      }
      el.className = kind === "err" ? "badge-err" : (kind === "warn" ? "badge-warn" : "badge-ok");
      el.textContent = text;
    }

    function clearFormulaBlobUrls() {
      formulaBlobUrls.forEach((u) => URL.revokeObjectURL(u));
      formulaBlobUrls = [];
    }

    async function fetchDiagram(source, style) {
      const seq = ++renderSeq;
      const t0 = performance.now();
      setDot(diagramDot, "busy");
      rightStatus.textContent = "正在编译几何与 HLR…";
      const chosenStyle = style || DEFAULT_STYLE;
      const sm = styleMeta(chosenStyle);
      diagramStyleTag.textContent = sm ? sm.label : chosenStyle;

      try {
        const resp = await fetch("/api/render", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source, style: style || null }),
        });
        const data = await resp.json();
        if (seq !== renderSeq) return;
        const ms = Math.round(performance.now() - t0);

        if (!data.ok) {
          errorLine = data.line || null;
          applyLineClasses();
          setDot(diagramDot, "err");
          setMetaBadge(diagramMeta, data.code || "Error", "err");
          diagramStage.innerHTML = `<div class="err-box">${esc(data.error)}</div>`;
          openSvgTabBtn.disabled = true;
          rightStatus.textContent = `编译拦截 · ${ms} ms`;
          leftStatus.className = "badge-err";
          leftStatus.textContent = data.line ? `${data.code || "Error"} · Ln ${data.line}` : (data.code || "Error");
          return;
        }

        errorLine = null;
        applyLineClasses();
        lastSvg = data.svg;
        lastTikz = data.tikz;
        openSvgTabBtn.disabled = false;
        setDot(diagramDot, "ok");
        setMetaBadge(diagramMeta, `${data.symbols} 符号 · ${data.entities} 实体 · ${ms} ms`, "ok");
        diagramStage.innerHTML = data.svg;
        rightStatus.textContent = `${data.symbols} 符号 · ${data.entities} TIR 实体 · ${ms} ms`;
        leftStatus.className = "badge-ok";
        leftStatus.textContent = "类型校验通过";
      } catch (err) {
        if (seq !== renderSeq) return;
        setDot(diagramDot, "err");
        setMetaBadge(diagramMeta, "连接失败", "err");
        diagramStage.innerHTML = `<div class="err-box">请求失败：${esc(err)}</div>`;
        openSvgTabBtn.disabled = true;
        rightStatus.textContent = "连接失败";
        leftStatus.className = "badge-err";
        leftStatus.textContent = "连接失败";
      }
    }

    async function fetchFormula(source, force) {
      if (!force && source === lastFormulaSource && lastFormulaPages.length > 0) {
        return;
      }
      const seq = ++formulaSeq;
      lastFormulaSource = source;
      const t0 = performance.now();
      setDot(formulaDot, "busy");
      setMetaBadge(formulaMeta, "LaTeX 排版中…", "warn");
      downloadFormulaBtn.disabled = true;
      if (!lastFormulaPages.length) {
        formulaStage.innerHTML = `<div class="info-box">正在使用 <code>topodraw.sty [mode=source]</code> 编译公式排版预览…</div>`;
      }

      try {
        const resp = await fetch("/api/formula", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source }),
        });
        const data = await resp.json();
        if (seq !== formulaSeq) return;
        const ms = Math.round(performance.now() - t0);

        if (!data.ok) {
          lastFormulaPages = [];
          clearFormulaBlobUrls();
          setDot(formulaDot, "err");
          setMetaBadge(formulaMeta, data.code || "TeX Error", "err");
          formulaStage.innerHTML = `<div class="err-box">${esc(data.error)}</div>`;
          return;
        }

        clearFormulaBlobUrls();
        lastFormulaPages = data.pages || [];
        lastFormulaFormat = data.format || "svg";
        const frag = document.createDocumentFragment();

        lastFormulaPages.forEach((pageContent, idx) => {
          if (idx > 0) {
            const sep = document.createElement("div");
            sep.className = "formula-page-sep";
            frag.appendChild(sep);
          }
          const img = document.createElement("img");
          img.className = "formula-page-img";
          img.alt = `LaTeX 公式排版预览（第 ${idx + 1} 页）`;
          img.draggable = false;
          if (lastFormulaFormat === "svg") {
            const blob = new Blob([pageContent], { type: "image/svg+xml;charset=utf-8" });
            const url = URL.createObjectURL(blob);
            formulaBlobUrls.push(url);
            img.src = url;
          } else {
            img.src = `data:image/png;base64,${pageContent}`;
          }
          frag.appendChild(img);
        });

        formulaStage.innerHTML = "";
        formulaStage.appendChild(frag);
        downloadFormulaBtn.disabled = !(lastFormulaFormat === "svg" && lastFormulaPages.length > 0);
        setDot(formulaDot, "ok");
        const cacheTag = data.cached ? "缓存" : `${ms} ms`;
        setMetaBadge(formulaMeta, `${lastFormulaPages.length} 页 · ${data.engine} · ${cacheTag}`, "ok");
      } catch (err) {
        if (seq !== formulaSeq) return;
        setDot(formulaDot, "err");
        setMetaBadge(formulaMeta, "连接失败", "err");
        formulaStage.innerHTML = `<div class="err-box">公式预览请求失败：${esc(err)}</div>`;
      }
    }

    function doRender(opts = {}) {
      const src = codeArea.value;
      const overrideStyle = activeStylePreset === DEFAULT_STYLE ? null : activeStylePreset;
      fetchDiagram(src, overrideStyle);
      if (!opts.diagramOnly) {
        fetchFormula(src, Boolean(opts.forceFormula));
      }
    }

    function openHelp() { $("helpModal").classList.remove("hidden"); $("helpClose").focus(); }
    function closeHelp() { $("helpModal").classList.add("hidden"); }

    // ------------------------------------------------------------------
    // Event wiring
    // ------------------------------------------------------------------
    codeArea.addEventListener("input", () => {
      if (errorLine !== null) errorLine = null;
      updateCursorState();
      updateHighlight();
    });
    codeArea.addEventListener("scroll", syncEditorScroll);
    codeArea.addEventListener("keyup", updateCursorState);
    codeArea.addEventListener("click", updateCursorState);
    codeArea.addEventListener("select", updateCursorState);
    codeArea.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        doRender({ forceFormula: false });
        return;
      }
      if (e.key === "Tab") {
        e.preventDefault();
        if (!document.execCommand || !document.execCommand("insertText", false, "  ")) {
          const s = codeArea.selectionStart;
          const end = codeArea.selectionEnd;
          codeArea.setRangeText("  ", s, end, "end");
          codeArea.dispatchEvent(new Event("input"));
        }
      }
    });

    $("brandLink").addEventListener("click", (e) => {
      e.preventDefault();
      loadExample(0);
    });
    exampleMenuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleExampleMenu();
    });
    exampleMenu.addEventListener("click", (e) => {
      const btn = e.target.closest(".example-item");
      if (btn) loadExample(Number(btn.dataset.idx));
    });
    document.addEventListener("click", (e) => {
      if (!exampleDropdown.contains(e.target)) closeExampleMenu();
    });
    $("prevExampleBtn").addEventListener("click", () => loadExample(activeExampleIdx - 1));
    $("nextExampleBtn").addEventListener("click", () => loadExample(activeExampleIdx + 1));

    // Style switch only affects diagram rendering — formula source is unchanged!
    styleSwitcher.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-preset]");
      if (btn) setStyle(btn.dataset.preset, false);
    });

    $("renderBtn").addEventListener("click", () => doRender({ forceFormula: false }));
    $("refreshFormulaBtn").addEventListener("click", () => fetchFormula(codeArea.value, true));
    $("copySourceBtn").addEventListener("click", () => copyText(codeArea.value, "LaTeX 源码"));

    document.querySelectorAll("#viewTabs .tab").forEach((btn) => {
      btn.addEventListener("click", () => applyViewMode(btn.dataset.mode));
    });

    $("zoomOutBtn").addEventListener("click", () => applyZoom(zoomPct - 15));
    $("zoomResetBtn").addEventListener("click", () => applyZoom(100));
    $("zoomInBtn").addEventListener("click", () => applyZoom(zoomPct + 15));
    $("fullscreenBtn").addEventListener("click", toggleFullscreen);

    $("stage").addEventListener("wheel", (e) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      applyZoom(zoomPct + (e.deltaY < 0 ? 15 : -15));
    }, { passive: false });

    openSvgTabBtn.addEventListener("click", () => {
      if (!lastSvg) return;
      const blob = new Blob([lastSvg], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      window.open(url, "_blank", "noopener");
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    });

    $("downloadSvgBtn").addEventListener("click", () => {
      if (!lastSvg) return;
      const blob = new Blob([lastSvg], { type: "image/svg+xml;charset=utf-8" });
      const a = document.createElement("a");
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = "topodraw_figure.svg";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      toast("已导出 SVG ✓");
    });

    downloadFormulaBtn.addEventListener("click", () => {
      if (lastFormulaFormat !== "svg" || !lastFormulaPages.length) return;
      const blob = new Blob([lastFormulaPages[0]], { type: "image/svg+xml;charset=utf-8" });
      const a = document.createElement("a");
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = "topodraw_formula.svg";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      toast("已导出公式 SVG ✓");
    });

    $("copyTikzBtn").addEventListener("click", () => {
      if (!lastTikz) return;
      copyText(lastTikz, "TikZ");
    });

    $("themeBtn").addEventListener("click", toggleTheme);
    $("helpBtn").addEventListener("click", openHelp);
    $("helpClose").addEventListener("click", closeHelp);
    $("helpModal").addEventListener("click", (e) => { if (e.target === $("helpModal")) closeHelp(); });

    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      const onChange = (ev) => {
        let saved = null;
        try { saved = localStorage.getItem("topodraw-theme"); } catch (err) { /* ignore */ }
        if (!saved) applyTheme(ev.matches ? "dark" : "light");
      };
      if (mq.addEventListener) mq.addEventListener("change", onChange);
    }

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        doRender({ forceFormula: false });
        return;
      }
      if (e.key === "Escape") {
        if (!exampleMenu.classList.contains("hidden")) { closeExampleMenu(); exampleMenuBtn.focus(); return; }
        if (!$("helpModal").classList.contains("hidden")) { closeHelp(); return; }
        return;
      }
      const tag = (e.target && e.target.tagName || "").toLowerCase();
      const typing = tag === "input" || tag === "textarea" || tag === "select" || (e.target && e.target.isContentEditable);
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (k === "?") { openHelp(); return; }
      if (k === "t" || k === "T") { toggleTheme(); return; }
      if (k === "1") { applyViewMode("split"); return; }
      if (k === "2") { applyViewMode("diagram"); return; }
      if (k === "3") { applyViewMode("formula"); return; }
      if (k === "[" || k === "]") { cycleStyle(k === "]" ? 1 : -1); return; }
      if (k === "f" || k === "F") { toggleFullscreen(); return; }
      if (k === "+" || k === "=") { e.preventDefault(); applyZoom(zoomPct + 15); return; }
      if (k === "-" || k === "_") { e.preventDefault(); applyZoom(zoomPct - 15); return; }
      if (k === "0") { e.preventDefault(); applyZoom(100); return; }
    });

    // ------------------------------------------------------------------
    // Boot
    // ------------------------------------------------------------------
    applyTheme(document.documentElement.getAttribute("data-theme") || "light");
    renderStyleSwitcher();
    if (!FORMULA_AVAILABLE) {
      setDot(formulaDot, "warn");
    }
    if (EXAMPLES.length) {
      loadExample(0);
    } else {
      syncExamplePager();
      updateHighlight();
    }
  </script>
</body>
</html>
"""


def _safe_json_for_script(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def build_studio_html() -> bytes:
    """Render the self-contained TopoDraw Live Studio HTML page as UTF-8 bytes."""
    examples = _load_builtin_examples()
    styles = _build_style_options()
    html_text = (
        _STUDIO_HTML.replace("__EXAMPLES_JSON__", _safe_json_for_script(examples))
        .replace("__STYLES_JSON__", _safe_json_for_script(styles))
        .replace("__DEFAULT_STYLE_JSON__", _safe_json_for_script(DEFAULT_STYLE_PRESET))
        .replace("__FORMULA_AVAILABLE_JSON__", _safe_json_for_script(formula_preview_available()))
    )
    return html_text.encode("utf-8")


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create and configure the TopoDraw Live Studio HTTP server without blocking."""
    html_bytes = build_studio_html()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # quiet stdout
            return

        def _send_json(self, payload: Dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path not in {"/api/render", "/api/formula"}:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError as exc:
                self._send_json({"ok": False, "code": "BAD_JSON", "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            source = str(body.get("source", ""))

            if self.path == "/api/formula":
                res = compile_formula_preview(source)
                if res.ok:
                    self._send_json(
                        {
                            "ok": True,
                            "format": res.format,
                            "pages": list(res.pages),
                            "engine": res.engine,
                            "cached": res.cached,
                        }
                    )
                else:
                    self._send_json(
                        {
                            "ok": False,
                            "code": res.code or "TEX_ERR",
                            "engine": res.engine,
                            "error": res.error,
                        }
                    )
                return

            # /api/render
            try:
                style = body.get("style") or None
                _, check_res, ir = compile_source(source)
                rfig = render_ir_figure(ir, base_dir=_EXAMPLES_DIR, style_override=style)
                resp: Dict[str, Any] = {
                    "ok": True,
                    "svg": export_svg(rfig),
                    "tikz": export_tikz(rfig),
                    "symbols": len(check_res.symbols),
                    "entities": len(ir.entities),
                }
            except TopoDrawError as err:
                resp = {
                    "ok": False,
                    "code": err.code,
                    "error": str(err),
                    "line": err.span.line if err.span else None,
                    "col": err.span.column if err.span else None,
                }
            except Exception as exc:
                resp = {"ok": False, "code": "ERR", "error": str(exc)}
            self._send_json(resp)

    return ThreadingHTTPServer((host, port), Handler)


def run_studio_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    srv = create_studio_server(host=host, port=port)
    actual_port = srv.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"TopoDraw Live Studio running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped TopoDraw Live Studio.")
    finally:
        srv.server_close()
