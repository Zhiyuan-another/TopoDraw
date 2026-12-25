"""Authentic LaTeX-to-SVG vector glyph compiler for TopoDraw v2.0.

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

import base64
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


# =============================================================================
# Full TopoDraw Source Formula Preview (`topodraw.sty [mode=source]`)
# =============================================================================

_FORMULA_CACHE_VERSION = "v1"
_FORMULA_CACHE_DIR = Path(tempfile.gettempdir()) / f"topodraw_formula_preview_cache_{_FORMULA_CACHE_VERSION}"
_FORMULA_LOCK = threading.Lock()
_FORMULA_MEM_CACHE: Dict[str, "FormulaPreviewResult"] = {}
_FORMULA_MAX_MEM = 64
_DEFAULT_STY_PATH = Path(__file__).resolve().parent.parent / "latex" / "topodraw.sty"


@dataclass(frozen=True)
class FormulaPreviewResult:
    """Result of compiling a TopoDraw source snippet via `topodraw.sty [mode=source]`."""

    ok: bool
    format: str = "svg"  # "svg" | "png"
    pages: Tuple[str, ...] = ()
    engine: str = ""
    cached: bool = False
    error: str = ""
    code: str = ""

    def to_cache_dict(self) -> Dict[str, object]:
        return {
            "format": self.format,
            "pages": list(self.pages),
            "engine": self.engine,
        }

    @classmethod
    def from_cache_dict(cls, data: Dict[str, object]) -> "FormulaPreviewResult":
        pages_raw = data.get("pages", [])
        return cls(
            ok=True,
            format=str(data.get("format", "svg")),
            pages=tuple(str(p) for p in pages_raw),  # type: ignore[union-attr]
            engine=str(data.get("engine", "")),
            cached=True,
        )


def _strip_tex_comments(source: str) -> str:
    """Strip unescaped `% ...` LaTeX comments line by line."""
    out_lines: List[str] = []
    for line in source.splitlines():
        i = 0
        n = len(line)
        cut = n
        while i < n:
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _extract_tex_error(stdout: str, header_lines: int) -> str:
    """Extract a concise, line-adjusted diagnostic message from TeX stdout."""
    lines = stdout.splitlines()
    picked: List[str] = []
    for idx, ln in enumerate(lines):
        if ln.startswith("!"):
            picked.append(ln.rstrip())
            for j in range(idx + 1, min(len(lines), idx + 6)):
                sub = lines[j].rstrip()
                if not sub:
                    break
                m_line = re.match(r"^l\.(\d+)(.*)$", sub)
                if m_line:
                    user_ln = max(1, int(m_line.group(1)) - header_lines)
                    sub = f"line {user_ln}:{m_line.group(2)}"
                picked.append(sub)
            break
    if picked:
        return "\n".join(picked)
    tail = [ln.rstrip() for ln in lines[-12:] if ln.strip()]
    return "\n".join(tail) or "LaTeX 公式排版编译失败。"


def _page_sort_key(path: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", path.stem)
    return (int(m.group(1)) if m else 0, path.name)


def _load_formula_disk_cache(cache_key: str) -> Optional[FormulaPreviewResult]:
    path = _FORMULA_CACHE_DIR / f"{cache_key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        res = FormulaPreviewResult.from_cache_dict(data)
        return res if res.pages else None
    except Exception:
        return None


def _save_formula_disk_cache(cache_key: str, res: FormulaPreviewResult) -> None:
    try:
        _FORMULA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _FORMULA_CACHE_DIR / f"{cache_key}.json"
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(res.to_cache_dict(), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def formula_preview_available() -> bool:
    """Return True when a TeX toolchain capable of formula preview is available."""
    if os.environ.get("TOPODRAW_NO_FORMULA_TEX", "").strip().lower() in {"1", "true", "yes"}:
        return False
    has_dvi = bool(shutil.which("latex") and shutil.which("dvisvgm"))
    has_pdf = bool(shutil.which("pdflatex") and shutil.which("pdftoppm"))
    return has_dvi or has_pdf


def compile_formula_preview(
    source: str,
    sty_path: Optional[Path] = None,
) -> FormulaPreviewResult:
    """Compile TopoDraw source via `topodraw.sty [mode=source]` into SVG (or PNG) pages.

    Uses `latex` + `dvisvgm --no-fonts` for pure vector SVG output (automatically
    switching to `xelatex -no-pdf` + `ctex` when non-ASCII characters appear outside
    comments), and falls back to `pdflatex` + `pdftoppm` if `dvisvgm` is unavailable.
    Results are cached in memory and in the OS temp directory by content hash.
    """
    if not source or not source.strip():
        return FormulaPreviewResult(ok=False, code="EMPTY", error="源码为空，无法生成公式排版预览。")

    if os.environ.get("TOPODRAW_NO_FORMULA_TEX", "").strip().lower() in {"1", "true", "yes"}:
        return FormulaPreviewResult(
            ok=False,
            code="NO_TEX",
            error="公式排版预览已被环境变量 TOPODRAW_NO_FORMULA_TEX 禁用。",
        )

    resolved_sty = (sty_path or _DEFAULT_STY_PATH).resolve()
    if not resolved_sty.exists():
        return FormulaPreviewResult(
            ok=False,
            code="NO_STY",
            error=f"未找到 topodraw.sty 宏包文件：{resolved_sty}",
        )

    sty_bytes = resolved_sty.read_bytes()
    sty_hash = hashlib.sha256(sty_bytes).hexdigest()[:12]
    stripped = _strip_tex_comments(source)
    needs_cjk = any(ord(ch) >= 128 for ch in stripped)

    latex_bin = shutil.which("latex")
    xelatex_bin = shutil.which("xelatex")
    pdflatex_bin = shutil.which("pdflatex")
    dvisvgm_bin = shutil.which("dvisvgm")
    pdftoppm_bin = shutil.which("pdftoppm")

    if needs_cjk and xelatex_bin and dvisvgm_bin:
        engine = "xelatex+dvisvgm"
    elif latex_bin and dvisvgm_bin:
        engine = "latex+dvisvgm"
    elif pdflatex_bin and pdftoppm_bin:
        engine = "pdflatex+pdftoppm"
    else:
        return FormulaPreviewResult(
            ok=False,
            code="NO_TEX",
            error="未在 PATH 中检测到 latex + dvisvgm（或 pdflatex + pdftoppm），无法实时编译 LaTeX 公式排版预览。",
        )

    cache_payload = f"{_FORMULA_CACHE_VERSION}\0{sty_hash}\0{engine}\0{source}".encode("utf-8")
    cache_key = hashlib.sha256(cache_payload).hexdigest()[:28]

    with _FORMULA_LOCK:
        hit = _FORMULA_MEM_CACHE.get(cache_key)
        if hit is not None:
            return FormulaPreviewResult(
                ok=True,
                format=hit.format,
                pages=hit.pages,
                engine=hit.engine,
                cached=True,
            )

    disk_hit = _load_formula_disk_cache(cache_key)
    if disk_hit is not None:
        with _FORMULA_LOCK:
            if len(_FORMULA_MEM_CACHE) >= _FORMULA_MAX_MEM:
                _FORMULA_MEM_CACHE.pop(next(iter(_FORMULA_MEM_CACHE)))
            _FORMULA_MEM_CACHE[cache_key] = disk_hit
        return disk_hit

    header_parts = [
        r"\documentclass[11pt,preview,border=12pt,varwidth=16.5cm]{standalone}",
    ]
    if engine == "xelatex+dvisvgm":
        header_parts.append(r"\usepackage{ctex}")
    header_parts.append(r"\usepackage[mode=source]{topodraw}")
    header_parts.append(r"\begin{document}")
    header_lines = len(header_parts)
    tex_doc = "\n".join(header_parts) + "\n" + source + "\n" + r"\end{document}" + "\n"

    with tempfile.TemporaryDirectory(prefix="topodraw_formula_") as td:
        work = Path(td)
        (work / "topodraw.sty").write_bytes(sty_bytes)
        (work / "formula.tex").write_text(tex_doc, encoding="utf-8")

        try:
            if engine == "xelatex+dvisvgm":
                assert xelatex_bin and dvisvgm_bin
                p_tex = subprocess.run(
                    [
                        xelatex_bin,
                        "-no-pdf",
                        "-no-shell-escape",
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "formula.tex",
                    ],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=35,
                    **_subprocess_kwargs(),
                )
                dvi_path = work / "formula.xdv"
                if p_tex.returncode != 0 or not dvi_path.exists():
                    return FormulaPreviewResult(
                        ok=False,
                        code="TEX_ERR",
                        engine=engine,
                        error=_extract_tex_error(p_tex.stdout, header_lines),
                    )
                p_svg = subprocess.run(
                    [
                        dvisvgm_bin,
                        "--no-fonts",
                        "--exact-bbox",
                        "--precision=2",
                        "--page=1-",
                        "-o",
                        "p%1p.svg",
                        dvi_path.name,
                    ],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    **_subprocess_kwargs(),
                )
                if p_svg.returncode != 0:
                    return FormulaPreviewResult(
                        ok=False,
                        code="DVISVGM_ERR",
                        engine=engine,
                        error=(p_svg.stderr or p_svg.stdout or "dvisvgm conversion failed.").strip()[-800:],
                    )
                svg_files = sorted(work.glob("p*.svg"), key=_page_sort_key)
                if not svg_files:
                    return FormulaPreviewResult(
                        ok=False,
                        code="EMPTY_OUTPUT",
                        engine=engine,
                        error="LaTeX 编译未生成任何可视公式页面。",
                    )
                pages = tuple(f.read_text(encoding="utf-8") for f in svg_files)
                result = FormulaPreviewResult(ok=True, format="svg", pages=pages, engine=engine, cached=False)

            elif engine == "latex+dvisvgm":
                assert latex_bin and dvisvgm_bin
                p_tex = subprocess.run(
                    [
                        latex_bin,
                        "-no-shell-escape",
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "formula.tex",
                    ],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=25,
                    **_subprocess_kwargs(),
                )
                dvi_path = work / "formula.dvi"
                if p_tex.returncode != 0 or not dvi_path.exists():
                    return FormulaPreviewResult(
                        ok=False,
                        code="TEX_ERR",
                        engine=engine,
                        error=_extract_tex_error(p_tex.stdout, header_lines),
                    )
                p_svg = subprocess.run(
                    [
                        dvisvgm_bin,
                        "--no-fonts",
                        "--exact-bbox",
                        "--precision=2",
                        "--page=1-",
                        "-o",
                        "p%1p.svg",
                        dvi_path.name,
                    ],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=25,
                    **_subprocess_kwargs(),
                )
                if p_svg.returncode != 0:
                    return FormulaPreviewResult(
                        ok=False,
                        code="DVISVGM_ERR",
                        engine=engine,
                        error=(p_svg.stderr or p_svg.stdout or "dvisvgm conversion failed.").strip()[-800:],
                    )
                svg_files = sorted(work.glob("p*.svg"), key=_page_sort_key)
                if not svg_files:
                    return FormulaPreviewResult(
                        ok=False,
                        code="EMPTY_OUTPUT",
                        engine=engine,
                        error="LaTeX 编译未生成任何可视公式页面。",
                    )
                pages = tuple(f.read_text(encoding="utf-8") for f in svg_files)
                result = FormulaPreviewResult(ok=True, format="svg", pages=pages, engine=engine, cached=False)

            else:
                assert pdflatex_bin and pdftoppm_bin
                p_tex = subprocess.run(
                    [
                        pdflatex_bin,
                        "-no-shell-escape",
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "formula.tex",
                    ],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=25,
                    **_subprocess_kwargs(),
                )
                pdf_path = work / "formula.pdf"
                if p_tex.returncode != 0 or not pdf_path.exists():
                    return FormulaPreviewResult(
                        ok=False,
                        code="TEX_ERR",
                        engine=engine,
                        error=_extract_tex_error(p_tex.stdout, header_lines),
                    )
                p_png = subprocess.run(
                    [pdftoppm_bin, "-png", "-r", "180", pdf_path.name, "page"],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=25,
                    **_subprocess_kwargs(),
                )
                if p_png.returncode != 0:
                    return FormulaPreviewResult(
                        ok=False,
                        code="PDFTOPPM_ERR",
                        engine=engine,
                        error=(p_png.stderr or "pdftoppm rasterization failed.").strip()[-800:],
                    )
                png_files = sorted(work.glob("page-*.png"), key=_page_sort_key)
                if not png_files:
                    return FormulaPreviewResult(
                        ok=False,
                        code="EMPTY_OUTPUT",
                        engine=engine,
                        error="pdflatex 编译未生成任何可视公式页面。",
                    )
                pages = tuple(base64.b64encode(f.read_bytes()).decode("ascii") for f in png_files)
                result = FormulaPreviewResult(ok=True, format="png", pages=pages, engine=engine, cached=False)

        except subprocess.TimeoutExpired:
            return FormulaPreviewResult(
                ok=False,
                code="TIMEOUT",
                engine=engine,
                error="LaTeX 公式排版编译超时，请检查源码中是否存在未闭合环境或死循环宏。",
            )
        except OSError as exc:
            return FormulaPreviewResult(
                ok=False,
                code="OS_ERR",
                engine=engine,
                error=f"调用 LaTeX 工具链失败：{exc}",
            )

    with _FORMULA_LOCK:
        if len(_FORMULA_MEM_CACHE) >= _FORMULA_MAX_MEM:
            _FORMULA_MEM_CACHE.pop(next(iter(_FORMULA_MEM_CACHE)))
        _FORMULA_MEM_CACHE[cache_key] = result
    _save_formula_disk_cache(cache_key, result)
    return result
