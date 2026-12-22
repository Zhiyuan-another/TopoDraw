"""Authentic LaTeX-to-SVG vector glyph compiler for TopoDraw v1.1.

Compiles panel titles and mathematical annotations via `latex` + `dvisvgm --no-fonts`
into self-contained, font-independent SVG vector `<path>` glyphs using genuine
Computer Modern / AMS fonts (including `amssymb` symbols such as `\\looparrowright`,
`\\mathbb`, `\\sqcup`, `\\cong`, stacked sub/superscripts, `\\widehat`, `\\overline`).

Features:
- Single batched `latex` + `dvisvgm` pass per figure for all uncached snippets.
- Thread-safe in-memory cache + per-snippet disk cache in the OS temp directory.
- Content-addressed glyph IDs (`tdg_<sha1>`) for zero ID collisions and global
  `<defs>` deduplication across panels and inline SVGs.
- Resilient bisection fallback: if a snippet contains non-ASCII/CJK characters or
  invalid TeX, only that snippet falls back to the pure-Python SVG `<tspan>` path.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_CACHE_VERSION = "v1"
_XLINK_NS = "{http://www.w3.org/1999/xlink}"
_SVG_NS = "{http://www.w3.org/2000/svg}"

_LOCK = threading.Lock()
_MEM_CACHE: Dict[Tuple[str, str], Optional["CompiledTexGlyphs"]] = {}
_TOOLS_CHECKED = False
_TOOLS_PATHS: Tuple[Optional[str], Optional[str]] = (None, None)

_CACHE_DIR = Path(tempfile.gettempdir()) / f"topodraw_tex_svg_cache_{_CACHE_VERSION}"

_TEX_PREAMBLE = (
    "\\documentclass[10pt]{article}\n"
    "\\usepackage{amsmath,amssymb,mathtools}\n"
    "\\usepackage[active,tightpage]{preview}\n"
    "\\providecommand{\\conn}{\\mathbin{\\#}}\n"
    "\\providecommand{\\Dehn}{T}\n"
    "\\newenvironment{tdbox}{\\begin{preview}\\ignorespaces}{\\end{preview}}\n"
)


@dataclass(frozen=True)
class CompiledTexGlyphs:
    """Vectorized LaTeX glyph box in TeX `bp` coordinates (baseline at `y = 0`)."""

    min_x: float
    min_y: float
    width: float
    height: float
    # Sorted unique (canonical_glyph_id, svg_path_d) pairs referenced by `elements`
    glyph_defs: Tuple[Tuple[str, str], ...]
    # Raw SVG elements (`<use .../>`, `<rect .../>`, `<path .../>`, etc.)
    elements: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "min_x": self.min_x,
            "min_y": self.min_y,
            "width": self.width,
            "height": self.height,
            "glyph_defs": [list(pair) for pair in self.glyph_defs],
            "elements": list(self.elements),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "CompiledTexGlyphs":
        defs_raw = data.get("glyph_defs", [])
        elems_raw = data.get("elements", [])
        return cls(
            min_x=float(data["min_x"]),  # type: ignore[arg-type]
            min_y=float(data["min_y"]),  # type: ignore[arg-type]
            width=float(data["width"]),  # type: ignore[arg-type]
            height=float(data["height"]),  # type: ignore[arg-type]
            glyph_defs=tuple((str(a), str(b)) for a, b in defs_raw),  # type: ignore[misc]
            elements=tuple(str(e) for e in elems_raw),  # type: ignore[misc]
        )


def _get_tex_tools() -> Tuple[Optional[str], Optional[str]]:
    global _TOOLS_CHECKED, _TOOLS_PATHS
    if os.environ.get("TOPODRAW_NO_TEX_SVG", "").strip().lower() in {"1", "true", "yes"}:
        return (None, None)
    if not _TOOLS_CHECKED:
        with _LOCK:
            if not _TOOLS_CHECKED:
                _TOOLS_PATHS = (shutil.which("latex"), shutil.which("dvisvgm"))
                _TOOLS_CHECKED = True
    return _TOOLS_PATHS


def tex_svg_available() -> bool:
    """Return True when both `latex` and `dvisvgm` are available on PATH."""
    latex_bin, dvisvgm_bin = _get_tex_tools()
    return bool(latex_bin and dvisvgm_bin)


def _snippet_key_hash(kind: str, latex_src: str) -> str:
    payload = f"{_CACHE_VERSION}\0{kind}\0{latex_src}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _disk_cache_path(kind: str, latex_src: str) -> Path:
    return _CACHE_DIR / f"{_snippet_key_hash(kind, latex_src)}.json"


def _load_from_disk(kind: str, latex_src: str) -> Optional[CompiledTexGlyphs]:
    path = _disk_cache_path(kind, latex_src)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return CompiledTexGlyphs.from_dict(data)
    except Exception:
        return None


def _save_to_disk(kind: str, latex_src: str, compiled: CompiledTexGlyphs) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _disk_cache_path(kind, latex_src)
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(compiled.to_dict(), ensure_ascii=True), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def _is_ascii_tex(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    return all(ord(ch) < 128 for ch in s)


def _strip_ns(tag: str) -> str:
    if tag.startswith("{"):
        return tag.split("}", 1)[1]
    return tag


def _canonical_glyph_id(path_d: str) -> str:
    return "tdg_" + hashlib.sha1(path_d.encode("ascii", errors="ignore")).hexdigest()[:10]


def _serialize_dvisvgm_node(
    elem: ET.Element,
    id_map: Dict[str, str],
) -> Optional[str]:
    tag = _strip_ns(elem.tag)
    if tag == "use":
        href = elem.attrib.get(f"{_XLINK_NS}href") or elem.attrib.get("href") or ""
        ref_id = href.lstrip("#")
        canon_id = id_map.get(ref_id)
        if not canon_id:
            return None
        parts: List[str] = []
        for attr in ("x", "y", "transform"):
            val = elem.attrib.get(attr)
            if val is not None:
                parts.append(f'{attr}="{html.escape(val, quote=True)}"')
        parts.append(f'xlink:href="#{canon_id}"')
        return f'<use {" ".join(parts)}/>'

    if tag in {"rect", "path", "line", "polygon", "polyline", "circle", "ellipse"}:
        allowed = (
            "x", "y", "width", "height", "rx", "ry", "d",
            "x1", "y1", "x2", "y2", "points", "cx", "cy", "r",
            "transform", "fill-rule",
        )
        parts = []
        for attr in allowed:
            val = elem.attrib.get(attr)
            if val is not None:
                parts.append(f'{attr}="{html.escape(val, quote=True)}"')
        if elem.attrib.get("fill") == "none":
            parts.append('fill="none"')
        return f'<{tag} {" ".join(parts)}/>'

    if tag == "g":
        children: List[str] = []
        for ch in elem:
            ser = _serialize_dvisvgm_node(ch, id_map)
            if ser:
                children.append(ser)
        if not children:
            return None
        tf = elem.attrib.get("transform")
        if tf:
            return f'<g transform="{html.escape(tf, quote=True)}">{"".join(children)}</g>'
        return "".join(children)

    return None


def _parse_dvisvgm_svg(svg_text: str) -> Optional[CompiledTexGlyphs]:
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return None

    vb_raw = root.attrib.get("viewBox", "")
    vb_parts = vb_raw.split()
    if len(vb_parts) != 4:
        return None
    try:
        min_x, min_y, width, height = (float(v) for v in vb_parts)
    except ValueError:
        return None
    if width <= 0.0 or height <= 0.0:
        return None

    id_map: Dict[str, str] = {}
    glyph_defs_dict: Dict[str, str] = {}

    for defs in root.iter():
        if _strip_ns(defs.tag) != "defs":
            continue
        for node in defs:
            if _strip_ns(node.tag) == "path":
                lid = node.attrib.get("id")
                d_str = node.attrib.get("d")
                if lid and d_str:
                    cid = _canonical_glyph_id(d_str)
                    id_map[lid] = cid
                    glyph_defs_dict[cid] = d_str

    page_g: Optional[ET.Element] = None
    for child in root:
        if _strip_ns(child.tag) == "g":
            page_g = child
            break
    if page_g is None:
        return None

    elements: List[str] = []
    for child in page_g:
        ser = _serialize_dvisvgm_node(child, id_map)
        if ser:
            elements.append(ser)
    if not elements:
        return None

    # Keep only glyph defs actually referenced by serialized elements
    joined = "".join(elements)
    used_defs = tuple(
        (cid, d_str)
        for cid, d_str in sorted(glyph_defs_dict.items())
        if f"#{cid}" in joined
    )

    return CompiledTexGlyphs(
        min_x=min_x,
        min_y=min_y,
        width=width,
        height=height,
        glyph_defs=used_defs,
        elements=tuple(elements),
    )


def _subprocess_kwargs() -> Dict[str, object]:
    kw: Dict[str, object] = {}
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kw


def _run_batch_tex_compile(
    batch: Sequence[Tuple[str, str]],
    latex_bin: str,
    dvisvgm_bin: str,
) -> Optional[Dict[Tuple[str, str], Optional[CompiledTexGlyphs]]]:
    """Compile a batch of `(kind, latex_src)` pairs in one `latex` + `dvisvgm` pass."""
    pages: List[str] = []
    for kind, src in batch:
        body = f"{{\\bfseries {src}}}" if kind == "title" else src
        pages.append(f"\\begin{{tdbox}}\\mbox{{{body}}}\\end{{tdbox}}")

    tex_doc = (
        _TEX_PREAMBLE
        + "\\begin{document}\n"
        + "\n".join(pages)
        + "\n\\end{document}\n"
    )

    with tempfile.TemporaryDirectory(prefix="topodraw_texsvg_") as td:
        work = Path(td)
        (work / "batch.tex").write_text(tex_doc, encoding="utf-8")
        try:
            p_tex = subprocess.run(
                [
                    latex_bin,
                    "-no-shell-escape",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "batch.tex",
                ],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=20,
                **_subprocess_kwargs(),
            )
            if p_tex.returncode != 0 or not (work / "batch.dvi").exists():
                return None

            p_svg = subprocess.run(
                [
                    dvisvgm_bin,
                    "--no-fonts",
                    "--exact-bbox",
                    "--precision=2",
                    "--page=1-",
                    "-o",
                    "p%1p.svg",
                    "batch.dvi",
                ],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=25,
                **_subprocess_kwargs(),
            )
            if p_svg.returncode != 0:
                return None
        except (subprocess.SubprocessError, OSError):
            return None

        out: Dict[Tuple[str, str], Optional[CompiledTexGlyphs]] = {}
        for idx, key in enumerate(batch, start=1):
            svg_file = work / f"p{idx}.svg"
            if not svg_file.exists():
                return None
            parsed = _parse_dvisvgm_svg(svg_file.read_text(encoding="utf-8"))
            out[key] = parsed
        return out


def _compile_with_bisect(
    items: Sequence[Tuple[str, str]],
    latex_bin: str,
    dvisvgm_bin: str,
) -> Dict[Tuple[str, str], Optional[CompiledTexGlyphs]]:
    if not items:
        return {}
    batch_res = _run_batch_tex_compile(items, latex_bin, dvisvgm_bin)
    if batch_res is not None:
        return batch_res
    if len(items) == 1:
        return {items[0]: None}
    mid = len(items) // 2
    left = _compile_with_bisect(items[:mid], latex_bin, dvisvgm_bin)
    right = _compile_with_bisect(items[mid:], latex_bin, dvisvgm_bin)
    left.update(right)
    return left


def compile_latex_snippets(
    requests: Iterable[Tuple[str, str]],
) -> Dict[Tuple[str, str], Optional[CompiledTexGlyphs]]:
    """Compile a collection of `(kind, latex_src)` pairs into vectorized TeX glyphs.

    `kind` is either `"title"` (Computer Modern Bold + Math) or `"label"`
    (Computer Modern Roman + Math). Uncompilable or non-ASCII entries map to `None`.
    """
    unique: List[Tuple[str, str]] = []
    seen = set()
    for kind, raw in requests:
        key = (kind, raw.strip())
        if not key[1] or key in seen:
            continue
        seen.add(key)
        unique.append(key)

    if not unique:
        return {}

    latex_bin, dvisvgm_bin = _get_tex_tools()
    if not (latex_bin and dvisvgm_bin):
        return {k: None for k in unique}

    results: Dict[Tuple[str, str], Optional[CompiledTexGlyphs]] = {}
    to_compile: List[Tuple[str, str]] = []

    with _LOCK:
        for key in unique:
            if key in _MEM_CACHE:
                results[key] = _MEM_CACHE[key]
                continue
            if not _is_ascii_tex(key[1]):
                _MEM_CACHE[key] = None
                results[key] = None
                continue
            disk_hit = _load_from_disk(key[0], key[1])
            if disk_hit is not None:
                _MEM_CACHE[key] = disk_hit
                results[key] = disk_hit
            else:
                to_compile.append(key)

    if to_compile:
        compiled = _compile_with_bisect(to_compile, latex_bin, dvisvgm_bin)
        with _LOCK:
            for key, val in compiled.items():
                _MEM_CACHE[key] = val
                results[key] = val
                if val is not None:
                    _save_to_disk(key[0], key[1], val)

    return results
