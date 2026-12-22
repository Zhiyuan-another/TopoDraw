"""TopoDraw v1.1 — LaTeX-Native Geometric Topology Drawing Compiler (Stages 1, 2 & 3)."""

__version__ = "1.1.0"

from .errors import SourceSpan, TopoDrawError
from .lowering import compile_source, lower_to_ir
from .parser import parse_style, parse_topodraw
from .renderer import (
    RenderedFigure,
    export_svg,
    export_tikz,
    render_ir_figure,
    render_source_to_figure,
    render_source_to_svg,
    render_source_to_tikz,
)
from .typesys import CheckResult, TypeChecker

__all__ = [
    "CheckResult",
    "RenderedFigure",
    "SourceSpan",
    "TopoDrawError",
    "TypeChecker",
    "compile_source",
    "export_svg",
    "export_tikz",
    "lower_to_ir",
    "parse_style",
    "parse_topodraw",
    "render_ir_figure",
    "render_source_to_figure",
    "render_source_to_svg",
    "render_source_to_tikz",
]
