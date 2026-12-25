"""Typed AST nodes for TopoDraw v2.0 source (.tex) and stylesheets (.style)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from .errors import SourceSpan


# ============================================================================
# Canonical Symbol Key (Normalizes LaTeX subscripts & primes)
# ============================================================================


@dataclass(frozen=True)
class SymbolKey:
    """Canonical lexical key for bound topology identifiers.

    Examples:
        S              -> SymbolKey("S", None, 0)
        G_{\text{tet}} -> SymbolKey("G", "text:tet", 0)
        \alpha_1'      -> SymbolKey("\\alpha", "1", 1)
    """

    base: str
    sub: Optional[str] = None
    primes: int = 0

    def display(self) -> str:
        s = self.base
        if self.sub is not None:
            if self.sub.startswith("text:"):
                s += f"_{{\\text{{{self.sub[5:]}}}}}"
            elif len(self.sub) == 1 and self.sub.isalnum():
                s += f"_{self.sub}"
            else:
                s += f"_{{{self.sub}}}"
        if self.primes:
            s += "'" * self.primes
        return s


# ============================================================================
# Expressions
# ============================================================================


class Expr:
    span: Optional[SourceSpan]


@dataclass(frozen=True)
class IdentExpr(Expr):
    name: str
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class NumberExpr(Expr):
    value: Union[int, float]
    raw: str
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class TextLitExpr(Expr):
    content: str
    macro: str = "\\text"
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class BBSymbolExpr(Expr):
    canonical: str  # One of: R, S, T, D, I, K, M, RP
    raw: str
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class SigmaExpr(Expr):
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class OpMacroExpr(Expr):
    name: str  # Canonical normalized macro name, e.g. "\Immerse", "\Thickening"
    options: Dict[str, Any] = field(default_factory=dict)
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class SetLitExpr(Expr):
    elements: Tuple[Expr, ...]
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class TupleLitExpr(Expr):
    elements: Tuple[Expr, ...]
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class IntervalLitExpr(Expr):
    start: Expr
    end: Expr
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class UnaryExpr(Expr):
    op: str  # "-" | "\partial"
    operand: Expr
    index: Optional[Tuple[Expr, ...]] = None  # For \partial_i M
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class BinaryExpr(Expr):
    op: str  # "\sim" | "\setminus" | "\#" | "\sqcup" | "\vee" | "\times" | "\circ"
    left: Expr
    right: Expr
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class SubscriptExpr(Expr):
    base: Expr
    args: Tuple[Expr, ...]
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class SuperscriptExpr(Expr):
    base: Expr
    args: Tuple[Expr, ...]
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class PrimeExpr(Expr):
    base: Expr
    count: int = 1
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class CallExpr(Expr):
    callee: Expr
    args: Tuple[Expr, ...]
    is_angle: bool = False  # True for \Polygon\langle ... \rangle or \Graph\langle ... \rangle
    span: Optional[SourceSpan] = None


# ============================================================================
# Type Annotations & Statements
# ============================================================================


@dataclass(frozen=True)
class TypeAnnot:
    name: str
    args: Tuple[Union["TypeAnnot", Expr], ...] = ()
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class BindingStmt:
    targets: Tuple[SymbolKey, ...]
    value: Expr
    type_annot: Optional[TypeAnnot] = None
    span: Optional[SourceSpan] = None

    @property
    def target(self) -> SymbolKey:
        return self.targets[0]


@dataclass(frozen=True)
class ConstraintStmt:
    macro: str  # "\Inside" | "\Outside" | "\Disjoint" | "\Tangent" | "\On" | "\Pin" | "\Connect" | "\CoreIn" | "\Thread" | "\Link" | "\MeridianCut"
    options: Dict[str, Any]
    args: Tuple[Expr, ...]
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class DirectiveStmt:
    macro: str  # "\Render" | "\Annotate" | "\Focus" | "\Export" | "\Arrow"
    options: Dict[str, Any]
    args: Tuple[Expr, ...]
    span: Optional[SourceSpan] = None


Stmt = Union[BindingStmt, ConstraintStmt, DirectiveStmt]


# ============================================================================
# Blocks & Compilation Units
# ============================================================================


@dataclass(frozen=True)
class TopodrawBlock:
    options: Dict[str, Any]
    statements: Tuple[Stmt, ...]
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class ConstructBlock:
    options: Dict[str, Any]
    statements: Tuple[Stmt, ...]
    name_symbol: Optional[SymbolKey] = None
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class AssembleBlock:
    """CW-like cellular building-block assembly (0/1/2/3-skeletons)."""

    options: Dict[str, Any]
    statements: Tuple[Stmt, ...]
    name_symbol: Optional[SymbolKey] = None
    span: Optional[SourceSpan] = None


@dataclass(frozen=True)
class PanelBlock:
    options: Dict[str, Any]
    statements: Tuple[Stmt, ...]
    span: Optional[SourceSpan] = None


SharedBlock = Union[TopodrawBlock, ConstructBlock, AssembleBlock]


@dataclass(frozen=True)
class TopofigureBlock:
    options: Dict[str, Any]
    shared_blocks: Tuple[SharedBlock, ...]
    panels: Tuple[PanelBlock, ...]
    span: Optional[SourceSpan] = None


Unit = Union[TopodrawBlock, ConstructBlock, AssembleBlock, TopofigureBlock]


@dataclass(frozen=True)
class Program:
    units: Tuple[Unit, ...]


# ============================================================================
# Stylesheet (.style) AST
# ============================================================================


@dataclass(frozen=True)
class StyleFuncVal:
    name: str
    args: Tuple[Any, ...]


@dataclass(frozen=True)
class StyleSelector:
    path: Tuple[str, ...]
    attr_filters: Dict[str, str]
    pseudo_states: Tuple[str, ...]


@dataclass(frozen=True)
class StyleRule:
    selectors: Tuple[StyleSelector, ...]
    declarations: Dict[str, List[Any]]


@dataclass(frozen=True)
class StylePreset:
    name: str
    extends: Optional[str]
    rules: Tuple[StyleRule, ...]


@dataclass(frozen=True)
class StyleSheet:
    imports: Tuple[str, ...]
    presets: Tuple[StylePreset, ...]
    rules: Tuple[StyleRule, ...]
