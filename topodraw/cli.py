"""Command-line compiler `topodrawc` for TopoDraw v2.0 (Stages 1, 2 & 3)."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from . import __version__
from .errors import TopoDrawError
from .lowering import compile_source
from .parser import parse_style
from .renderer import export_svg, export_tikz, render_ir_figure


_ENV_BLOCK_RE = re.compile(
    r"\\begin\{topofigure\}[\s\S]*?\\end\{topofigure\}|\\begin\{topodraw\}[\s\S]*?\\end\{topodraw\}|\\begin\{construct\}[\s\S]*?\\end\{construct\}|\\begin\{assemble\}[\s\S]*?\\end\{assemble\}"
)
_INPUT_RE = re.compile(r"\\input\{([^}]+)\}")


def _normalize_detokenized_tex(text: str) -> str:
    """Undo TeX `\\detokenize` space insertion after control words before `{` if present."""
    for macro in ("mathbb", "text", "mathrm", "mathsf", "mathcal", "mathscr", "mathfrak", "begin", "end"):
        text = re.sub(rf"\\{macro}\s+\{{", rf"\\{macro}{{", text)
    return text


def extract_topodraw_blocks(text: str, base_dir: Optional[Path] = None) -> List[Tuple[str, Optional[Path]]]:
    """Extract all top-level topofigure/topodraw/construct/assemble blocks from a standalone file or full LaTeX paper."""
    stripped = text.strip()
    if (
        stripped.startswith("\\begin{topofigure}")
        or stripped.startswith("\\begin{topodraw}")
        or stripped.startswith("\\begin{construct}")
        or stripped.startswith("\\begin{assemble}")
    ):
        return [(text, base_dir)]

    # Expand simple \input{...} references inside a paper while preserving each file's base_dir
    blocks: List[Tuple[str, Optional[Path]]] = []
    # Scan token-by-token: match either \input{...} or topodraw/construct/assemble/topofigure environment
    combined = re.compile(
        r"(?P<env>\\begin\{topofigure\}[\s\S]*?\\end\{topofigure\}|\\begin\{topodraw\}[\s\S]*?\\end\{topodraw\}|\\begin\{construct\}[\s\S]*?\\end\{construct\}|\\begin\{assemble\}[\s\S]*?\\end\{assemble\})"
        r"|(?P<inp>\\input\{([^}]+)\})"
    )
    # Strip commented lines so commented-out examples are not compiled
    clean_lines = [ln.split("%", 1)[0] for ln in text.splitlines()]
    clean_text = "\n".join(clean_lines)

    for m in combined.finditer(clean_text):
        if m.group("env"):
            blocks.append((m.group("env"), base_dir))
        elif m.group("inp") and base_dir is not None:
            rel = m.group(3).strip()
            target = (base_dir / rel)
            if not target.exists() and not rel.endswith(".tex"):
                target = base_dir / f"{rel}.tex"
            if target.exists():
                blocks.extend(extract_topodraw_blocks(target.read_text(encoding="utf-8"), target.parent))
    return blocks


def _compile_tikz_to_pdf(tikz_code: str, out_pdf: Path, work_dir: Path) -> None:
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise RuntimeError("pdflatex was not found on PATH; cannot compile PDF output.")
    wrapper = (
        "\\documentclass[border=4pt]{standalone}\n"
        "\\usepackage{amsmath,amssymb,mathtools,tikz,graphicx}\n"
        "\\providecommand{\\conn}{\\mathbin{\\#}}\n"
        "\\begin{document}\n"
        f"{tikz_code}\n"
        "\\end{document}\n"
    )
    tex_file = work_dir / "figure.tex"
    tex_file.write_text(wrapper, encoding="utf-8")
    proc = subprocess.run(
        [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_file.name],
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    pdf_file = work_dir / "figure.pdf"
    if proc.returncode != 0 or not pdf_file.exists():
        raise RuntimeError(f"pdflatex failed (exit {proc.returncode}):\n{proc.stdout[-1200:]}")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf_file, out_pdf)


def _compile_pdf_to_png(pdf_path: Path, out_png: Path, dpi: int = 220) -> None:
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        raise RuntimeError("pdftoppm was not found on PATH; cannot rasterize PNG output.")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    prefix = out_png.with_suffix("")
    proc = subprocess.run(
        [pdftoppm, "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(prefix)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdftoppm failed (exit {proc.returncode}):\n{proc.stderr}")


def _cmd_render(args: argparse.Namespace) -> int:
    raw = args.input.read_text(encoding="utf-8")
    blocks = extract_topodraw_blocks(raw, base_dir=args.input.parent)
    if not blocks:
        blocks = [(raw, args.input.parent)]
    idx = min(max(0, args.index), len(blocks) - 1)
    src_text, blk_dir = blocks[idx]
    src_text = _normalize_detokenized_tex(src_text)

    _, _, ir = compile_source(src_text)
    rfig = render_ir_figure(
        ir,
        base_dir=blk_dir,
        style_override=args.style,
        panel_width=args.width,
        panel_height=args.height,
    )

    out_path: Optional[Path] = args.output
    fmt = args.format
    if fmt is None:
        if out_path is not None:
            ext = out_path.suffix.lower().lstrip(".")
            fmt = {"svg": "svg", "tex": "tikz", "tikz": "tikz", "pdf": "pdf", "png": "png"}.get(ext, "svg")
        else:
            fmt = "svg"

    if fmt == "svg":
        svg = export_svg(rfig)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(svg, encoding="utf-8")
            print(f"Rendered SVG -> {out_path}")
        else:
            print(svg)
        return 0

    if fmt == "tikz":
        asset_dir = args.asset_dir or (out_path.parent / "assets" if out_path else Path(".topodraw-cache/assets"))
        prefix = out_path.stem if out_path else args.input.stem
        tikz = export_tikz(rfig, asset_dir=asset_dir, asset_prefix=prefix)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(tikz, encoding="utf-8")
            print(f"Rendered TikZ -> {out_path}")
        else:
            print(tikz)
        return 0

    if fmt in {"pdf", "png"}:
        if out_path is None:
            out_path = args.input.with_suffix(f".{fmt}")
        with tempfile.TemporaryDirectory(prefix="topodraw_") as tmp:
            tmp_dir = Path(tmp)
            tikz = export_tikz(rfig, asset_dir=tmp_dir / "assets", asset_prefix=out_path.stem)
            pdf_tmp = tmp_dir / "out.pdf"
            _compile_tikz_to_pdf(tikz, pdf_tmp, tmp_dir)
            if fmt == "pdf":
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pdf_tmp, out_path)
                print(f"Rendered PDF -> {out_path}")
            else:
                _compile_pdf_to_png(pdf_tmp, out_path, dpi=args.dpi)
                print(f"Rendered PNG -> {out_path}")
        return 0

    raise ValueError(f"Unsupported format: {fmt}")


def _cmd_precompile(args: argparse.Namespace) -> int:
    paper = args.input.resolve()
    raw = paper.read_text(encoding="utf-8")
    blocks = extract_topodraw_blocks(raw, base_dir=paper.parent)
    if not blocks:
        print(f"No topodraw/construct/assemble/topofigure environments found in {paper}")
        return 0

    cache_dir = (paper.parent / args.cache_dir).resolve()
    asset_dir = cache_dir / "assets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobname = args.jobname or paper.stem

    for i, (src_text, blk_dir) in enumerate(blocks, start=1):
        _, _, ir = compile_source(_normalize_detokenized_tex(src_text))
        rfig = render_ir_figure(ir, base_dir=blk_dir, style_override=args.style)
        tikz = export_tikz(rfig, asset_dir=asset_dir, asset_prefix=f"{jobname}_fig{i}")
        out_tex = cache_dir / f"{jobname}-fig{i}.tex"
        out_tex.write_text(tikz, encoding="utf-8")
        print(f"  [{i}/{len(blocks)}] Cached TikZ -> {out_tex}")

    print(f"Precompiled {len(blocks)} figure(s) for {paper.name} in {cache_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="topodrawc",
        description="TopoDraw v2.0 LaTeX-native geometric topology compiler (Stages 1, 2 & 3)",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Parse and statically type-check a TopoDraw source file")
    p_check.add_argument("input", type=Path)

    p_ir = sub.add_parser("emit-ir", help="Compile source to Zero-3D Topological IR (JSON)")
    p_ir.add_argument("input", type=Path)
    p_ir.add_argument("-o", "--output", type=Path, default=None)

    p_style = sub.add_parser("check-style", help="Parse and validate a .style stylesheet")
    p_style.add_argument("input", type=Path)

    p_render = sub.add_parser("render", help="Compile LaTeX TopoDraw source into a rendered diagram (SVG/TikZ/PDF/PNG)")
    p_render.add_argument("input", type=Path, help="Input .tex file containing topodraw/construct/assemble/topofigure source")
    p_render.add_argument("-o", "--output", type=Path, default=None, help="Output file (.svg, .tex, .pdf, or .png)")
    p_render.add_argument("-f", "--format", choices=["svg", "tikz", "pdf", "png"], default=None)
    p_render.add_argument("--style", type=str, default=None, help="Override style preset (e.g. modern_shaded, immersion_xray, hatcher_bw)")
    p_render.add_argument("--index", type=int, default=0, help="0-based figure index if file has multiple blocks")
    p_render.add_argument("--width", type=float, default=440.0, help="Base panel width in px")
    p_render.add_argument("--height", type=float, default=360.0, help="Base panel height in px")
    p_render.add_argument("--dpi", type=int, default=220, help="DPI for PNG output")
    p_render.add_argument("--asset-dir", type=Path, default=None, help="Directory for TikZ shading assets")

    p_pre = sub.add_parser("precompile", help="Precompile all topodraw/construct/assemble/topofigure blocks in a LaTeX paper for mode=render")
    p_pre.add_argument("input", type=Path, help="Main LaTeX paper .tex file")
    p_pre.add_argument("--cache-dir", type=str, default=".topodraw-cache", help="Cache directory relative to paper")
    p_pre.add_argument("--jobname", type=str, default=None, help="Override LaTeX \\jobname")
    p_pre.add_argument("--style", type=str, default=None, help="Optional global style override")

    p_srv = sub.add_parser("serve", help="Start the local interactive LaTeX-to-diagram Live Studio web app")
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--open", action="store_true", help="Open browser automatically")

    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            text = args.input.read_text(encoding="utf-8")
            _, check_res, _ = compile_source(text)
            print(f"OK: {len(check_res.symbols)} topological symbol(s) verified.")
            for sym, rec in check_res.symbols.items():
                print(f"  {sym.display():20s} : {rec.kind} (dim={rec.dim}, orientable={rec.orientable}, chi={rec.euler_char})")
            return 0
        if args.command == "emit-ir":
            text = args.input.read_text(encoding="utf-8")
            _, _, ir = compile_source(text)
            out_json = ir.to_json()
            if args.output:
                args.output.write_text(out_json, encoding="utf-8")
                print(f"Wrote TIR v{ir.ir_version} to {args.output}")
            else:
                print(out_json)
            return 0
        if args.command == "check-style":
            text = args.input.read_text(encoding="utf-8")
            sheet = parse_style(text)
            print(f"OK: parsed {len(sheet.presets)} preset(s) and {len(sheet.rules)} top-level rule(s).")
            return 0
        if args.command == "render":
            return _cmd_render(args)
        if args.command == "precompile":
            return _cmd_precompile(args)
        if args.command == "serve":
            from .server import run_studio_server

            run_studio_server(host=args.host, port=args.port, open_browser=args.open)
            return 0
    except (TopoDrawError, RuntimeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
