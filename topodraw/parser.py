"""Lark LALR(1) parsers and AST transformers for TopoDraw (.tex) and (.style)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from lark import Lark, Token, Transformer, Tree, UnexpectedCharacters, UnexpectedToken
from lark.exceptions import VisitError

from .ast_nodes import (
    AssembleBlock,
    BBSymbolExpr,
    BinaryExpr,
    BindingStmt,
    CallExpr,
    ConstraintStmt,
    ConstructBlock,
    DirectiveStmt,
    Expr,
    IdentExpr,
    IntervalLitExpr,
    NumberExpr,
    OpMacroExpr,
    PanelBlock,
    PrimeExpr,
    Program,
    SetLitExpr,
    SharedBlock,
    SigmaExpr,
    StyleFuncVal,
    StylePreset,
    StyleRule,
    StyleSelector,
    StyleSheet,
    SubscriptExpr,
    SuperscriptExpr,
    SymbolKey,
    TextLitExpr,
    TopodrawBlock,
    TopofigureBlock,
    TupleLitExpr,
    TypeAnnot,
    UnaryExpr,
)
from .errors import SourceSpan, TopoDrawError

_GRAMMAR_DIR = Path(__file__).parent / "grammar"

_BB_NORMALIZE: Dict[str, str] = {
    "\\mathbb{R}\\mathrm{P}": "RP",
    "\\mathbb{RP}": "RP",
    "\\mathbb{R}P": "RP",
    "\\mathbb{R}": "R",
    "\\mathbb{S}": "S",
    "\\mathbb{T}": "T",
    "\\mathbb{D}": "D",
    "\\mathbb{B}": "D",
    "\\mathbb{I}": "I",
    "\\mathbb{K}": "K",
    "\\mathbb{M}": "M",
}

_OP_NORMALIZE: Dict[str, str] = {
    "\\GeodesicMesh": "\\GeodesicMesh",
    "\\Cylinder": "\\Tube",
    "\\WedgeDome": "\\WedgeCap",
    "\\PinchTube": "\\Homotopy",
    "\\Patch": "\\Hub",
}

_FORBIDDEN_VISUAL_OPT_KEYS = frozenset(
    {
        "color",
        "stroke",
        "stroke_width",
        "fill",
        "opacity",
        "shadow",
        "shading",
        "camera",
        "camera_angle",
        "light",
        "light_dir",
        "dash",
        "dash_array",
        "halo_color",
        "halo_width",
        "line_width",
    }
)


def _span_from_tok(tok: Token) -> SourceSpan:
    return SourceSpan(
        line=tok.line or 1,
        column=tok.column or 1,
        end_line=tok.end_line,
        end_column=tok.end_column,
    )


def _canonicalize_script_args(args: Tuple[Expr, ...]) -> str:
    parts: List[str] = []
    for arg in args:
        if isinstance(arg, TextLitExpr):
            parts.append(f"text:{arg.content}")
        elif isinstance(arg, NumberExpr):
            parts.append(arg.raw)
        elif isinstance(arg, IdentExpr):
            parts.append(arg.name)
        elif isinstance(arg, UnaryExpr) and arg.op == "-" and isinstance(arg.operand, NumberExpr):
            parts.append(f"-{arg.operand.raw}")
        else:
            parts.append(repr(arg))
    return ",".join(parts)


def _parse_opt_atom(raw: str) -> Union[int, float, str]:
    if re.fullmatch(r"-?[0-9]+", raw):
        return int(raw)
    if re.fullmatch(r"-?[0-9]+\.[0-9]+", raw):
        return float(raw)
    return raw


def _strip_braces(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == "{" and raw[-1] == "}":
        return raw[1:-1]
    return raw


def _check_visual_leakage(options: Dict[str, Any], span: Optional[SourceSpan]) -> None:
    for key in options:
        if key.lower() in _FORBIDDEN_VISUAL_OPT_KEYS:
            raise TopoDrawError(
                code="E301",
                name="StyleLeakageInTopology",
                message=f"Visual property '{key}' is forbidden inside the topological layer.",
                hint="Move all visual parameters (colors, strokes, camera, shading) to a .style stylesheet.",
                span=span,
            )


def _parse_symbol_key_from_opt(raw: Any, span: Optional[SourceSpan]) -> SymbolKey:
    """Parse a construct block `name=...` option (e.g. `X` or `R_{\\text{lk}}`) into a SymbolKey."""
    text = str(raw).strip()
    if not text:
        raise TopoDrawError(
            code="E100",
            name="InvalidConstructName",
            message="Construct block `name` option cannot be empty.",
            span=span,
        )
    # Strip optional enclosing $...$
    if len(text) >= 2 and text[0] == "$" and text[-1] == "$":
        text = text[1:-1].strip()
    # Reuse the main grammar on a tiny dummy binding to guarantee 100% SymbolKey parity
    dummy = f"\\begin{{topodraw}}\n  {text} \\coloneqq \\Point\n\\end{{topodraw}}"
    try:
        prog = parse_topodraw(dummy)
        blk = prog.units[0]
        assert isinstance(blk, TopodrawBlock) and blk.statements
        stmt = blk.statements[0]
        assert isinstance(stmt, BindingStmt)
        return stmt.targets[0]
    except TopoDrawError as exc:
        raise TopoDrawError(
            code="E100",
            name="InvalidConstructName",
            message=f"Invalid construct symbol name '{text}': {exc.message}",
            hint="Use a valid LaTeX math identifier, e.g. name=X or name={R_{\\text{lk}}}.",
            span=span,
        ) from exc


class _TopoDrawTransformer(Transformer):
    def start(self, items):
        return Program(units=tuple(items))

    def topodraw_block(self, items):
        begin_tok = items[0]
        opts: Dict[str, Any] = {}
        stmts: Tuple[Any, ...] = ()
        for item in items[1:-1]:
            if isinstance(item, dict):
                opts = item
            elif isinstance(item, tuple):
                stmts = item
        _check_visual_leakage(opts, _span_from_tok(begin_tok))
        return TopodrawBlock(options=opts, statements=stmts, span=_span_from_tok(begin_tok))

    def construct_block(self, items):
        begin_tok = items[0]
        opts: Dict[str, Any] = {}
        stmts: Tuple[Any, ...] = ()
        for item in items[1:-1]:
            if isinstance(item, dict):
                opts = item
            elif isinstance(item, tuple):
                stmts = item
        span = _span_from_tok(begin_tok)
        _check_visual_leakage(opts, span)
        name_sym: Optional[SymbolKey] = None
        if "name" in opts:
            name_sym = _parse_symbol_key_from_opt(opts["name"], span)
        return ConstructBlock(options=opts, statements=stmts, name_symbol=name_sym, span=span)

    def assemble_block(self, items):
        begin_tok = items[0]
        opts: Dict[str, Any] = {}
        stmts: Tuple[Any, ...] = ()
        for item in items[1:-1]:
            if isinstance(item, dict):
                opts = item
            elif isinstance(item, tuple):
                stmts = item
        span = _span_from_tok(begin_tok)
        _check_visual_leakage(opts, span)
        name_sym: Optional[SymbolKey] = None
        if "name" in opts:
            name_sym = _parse_symbol_key_from_opt(opts["name"], span)
        return AssembleBlock(options=opts, statements=stmts, name_symbol=name_sym, span=span)

    def topofigure_block(self, items):
        begin_tok = items[0]
        opts: Dict[str, Any] = {}
        shared: List[SharedBlock] = []
        panels: List[PanelBlock] = []
        for item in items[1:-1]:
            if isinstance(item, dict):
                opts = item
            elif isinstance(item, (TopodrawBlock, ConstructBlock, AssembleBlock)):
                shared.append(item)
            elif isinstance(item, PanelBlock):
                panels.append(item)
        _check_visual_leakage(opts, _span_from_tok(begin_tok))
        return TopofigureBlock(
            options=opts,
            shared_blocks=tuple(shared),
            panels=tuple(panels),
            span=_span_from_tok(begin_tok),
        )

    def panel_block(self, items):
        begin_tok = items[0]
        opts: Dict[str, Any] = {}
        stmts: Tuple[Any, ...] = ()
        for item in items[1:-1]:
            if isinstance(item, dict):
                opts = item
            elif isinstance(item, tuple):
                stmts = item
        _check_visual_leakage(opts, _span_from_tok(begin_tok))
        return PanelBlock(options=opts, statements=stmts, span=_span_from_tok(begin_tok))

    # -- Option clauses --

    def opt_clause(self, items):
        # items: [LSQB, opt_list?, RSQB]
        for item in items:
            if isinstance(item, dict):
                return item
        return {}

    def opt_list(self, items):
        res: Dict[str, Any] = {}
        for item in items:
            if isinstance(item, tuple):
                k, v = item
                res[k] = v
        return res

    def opt_item(self, items):
        key = str(items[0])
        if len(items) == 1:
            return (key, True)
        return (key, items[-1])

    def opt_braced(self, items):
        return _strip_braces(str(items[0]))

    def opt_atom(self, items):
        return _parse_opt_atom(str(items[0]))

    # -- Statements --

    def stmt_list(self, items):
        return tuple(x for x in items if not isinstance(x, Token))

    def directive_stmt(self, items):
        macro_tok = items[0]
        opts: Dict[str, Any] = {}
        args: Tuple[Expr, ...] = ()
        for item in items[1:]:
            if isinstance(item, dict):
                opts = item
            elif isinstance(item, tuple):
                args = item
        span = _span_from_tok(macro_tok)
        _check_visual_leakage(opts, span)
        return DirectiveStmt(macro=str(macro_tok), options=opts, args=args, span=span)

    def constraint_stmt(self, items):
        macro_tok = items[0]
        opts: Dict[str, Any] = {}
        args: Tuple[Expr, ...] = ()
        for item in items[1:]:
            if isinstance(item, dict):
                opts = item
            elif isinstance(item, tuple):
                args = item
        span = _span_from_tok(macro_tok)
        _check_visual_leakage(opts, span)
        return ConstraintStmt(macro=str(macro_tok), options=opts, args=args, span=span)

    def binding_stmt(self, items):
        # lvalue_list, optional type_annot, ASSIGN, expr
        lval_pairs = items[0]
        targets = tuple(k for k, _ in lval_pairs)
        first_span = lval_pairs[0][1]
        t_annot: Optional[TypeAnnot] = None
        expr = items[-1]
        for item in items[1:-1]:
            if isinstance(item, TypeAnnot):
                t_annot = item
        return BindingStmt(targets=targets, value=expr, type_annot=t_annot, span=first_span)

    def lvalue_list(self, items):
        return tuple(x for x in items if not isinstance(x, Token))

    def lvalue(self, items):
        base_tok = items[0]
        span = _span_from_tok(base_tok)
        sub: Optional[str] = None
        primes = 0
        if len(items) == 2:
            sub, primes = items[1]
        return (SymbolKey(base=str(base_tok), sub=sub, primes=primes), span)

    def primes(self, items):
        return len(items)

    def suffix_prime_first(self, items):
        prime_count = items[0]
        sub: Optional[str] = None
        for item in items[1:]:
            if isinstance(item, tuple):
                sub = _canonicalize_script_args(item)
        return (sub, prime_count)

    def suffix_sub_first(self, items):
        # UNDERSCORE, script_arg, optional primes
        sub = _canonicalize_script_args(items[1])
        prime_count = items[2] if len(items) == 3 else 0
        return (sub, prime_count)

    def type_annot(self, items):
        return items[-1]

    def type_expr(self, items):
        tok = items[0]
        args: Tuple[Any, ...] = ()
        for item in items[1:]:
            if isinstance(item, tuple):
                args = item
        return TypeAnnot(name=str(tok), args=args, span=_span_from_tok(tok))

    def type_arg_list(self, items):
        return tuple(x for x in items if not isinstance(x, Token))

    # -- Expressions --

    def binop_equiv(self, items):
        return BinaryExpr(op="\\sim", left=items[0], right=items[2], span=items[0].span)

    def binop_setminus(self, items):
        return BinaryExpr(op="\\setminus", left=items[0], right=items[2], span=items[0].span)

    def binop_conn(self, items):
        return BinaryExpr(op="\\#", left=items[0], right=items[2], span=items[0].span)

    def binop_disjoint(self, items):
        return BinaryExpr(op="\\sqcup", left=items[0], right=items[2], span=items[0].span)

    def binop_wedge(self, items):
        return BinaryExpr(op="\\vee", left=items[0], right=items[2], span=items[0].span)

    def binop_times(self, items):
        return BinaryExpr(op="\\times", left=items[0], right=items[2], span=items[0].span)

    def binop_compose(self, items):
        return BinaryExpr(op="\\circ", left=items[0], right=items[2], span=items[0].span)

    def unary_neg(self, items):
        return UnaryExpr(op="-", operand=items[1], span=_span_from_tok(items[0]))

    def unary_partial(self, items):
        return UnaryExpr(op="\\partial", operand=items[1], span=_span_from_tok(items[0]))

    def unary_partial_idx(self, items):
        return UnaryExpr(
            op="\\partial",
            operand=items[3],
            index=items[2],
            span=_span_from_tok(items[0]),
        )

    def post_sub(self, items):
        return SubscriptExpr(base=items[0], args=items[2], span=items[0].span)

    def post_sup(self, items):
        base = items[0]
        if isinstance(base, PrimeExpr):
            raise TopoDrawError(
                code="E103",
                name="DoubleSuperscript",
                message="Primed identifier followed directly by '^' produces a LaTeX double-superscript error.",
                hint="Wrap the primed identifier in parentheses, e.g. (\\beta')^2.",
                span=base.span,
            )
        return SuperscriptExpr(base=base, args=items[2], span=base.span)

    def post_prime(self, items):
        base = items[0]
        if isinstance(base, PrimeExpr):
            return PrimeExpr(base=base.base, count=base.count + 1, span=base.span)
        return PrimeExpr(base=base, count=1, span=base.span)

    def post_call(self, items):
        args: Tuple[Expr, ...] = ()
        for item in items[1:]:
            if isinstance(item, tuple):
                args = item
        return CallExpr(callee=items[0], args=args, is_angle=False, span=items[0].span)

    def post_angle_call(self, items):
        return CallExpr(callee=items[0], args=items[2], is_angle=True, span=items[0].span)

    def prim_op(self, items):
        tok = items[0]
        raw_name = str(tok)
        canonical = _OP_NORMALIZE.get(raw_name, raw_name)
        opts = items[1] if len(items) == 2 else {}
        span = _span_from_tok(tok)
        _check_visual_leakage(opts, span)
        return OpMacroExpr(name=canonical, options=opts, span=span)

    def prim_bb(self, items):
        tok = items[0]
        raw = str(tok)
        return BBSymbolExpr(canonical=_BB_NORMALIZE[raw], raw=raw, span=_span_from_tok(tok))

    def prim_sigma(self, items):
        return SigmaExpr(span=_span_from_tok(items[0]))

    def prim_ident(self, items):
        tok = items[0]
        return IdentExpr(name=str(tok), span=_span_from_tok(tok))

    def prim_number(self, items):
        tok = items[0]
        raw = str(tok)
        val: Union[int, float] = float(raw) if "." in raw else int(raw)
        return NumberExpr(value=val, raw=raw, span=_span_from_tok(tok))

    def prim_text(self, items):
        tok = items[0]
        raw = str(tok)
        if raw.startswith("\\text{"):
            return TextLitExpr(content=raw[6:-1], macro="\\text", span=_span_from_tok(tok))
        return TextLitExpr(content=raw[8:-1], macro="\\mathrm", span=_span_from_tok(tok))

    def prim_set(self, items):
        elems: Tuple[Expr, ...] = ()
        for item in items:
            if isinstance(item, tuple):
                elems = item
        return SetLitExpr(elements=elems, span=_span_from_tok(items[0]))

    def prim_tuple(self, items):
        return TupleLitExpr(elements=items[1], span=_span_from_tok(items[0]))

    def prim_interval(self, items):
        return IntervalLitExpr(start=items[1], end=items[3], span=_span_from_tok(items[0]))

    def prim_paren_tuple(self, items):
        # LPAR, expr, COMMA, arg_list, RPAR
        return TupleLitExpr(elements=(items[1],) + items[3], span=_span_from_tok(items[0]))

    def prim_paren(self, items):
        return items[1]

    def arg_list(self, items):
        return tuple(x for x in items if not isinstance(x, Token))

    def script_braced(self, items):
        return items[1]

    def script_atom(self, items):
        tok = items[0]
        raw = str(tok)
        span = _span_from_tok(tok)
        if raw.isdigit():
            return (NumberExpr(value=int(raw), raw=raw, span=span),)
        return (IdentExpr(name=raw, span=span),)


class _StyleTransformer(Transformer):
    def start(self, items):
        imports: List[str] = []
        presets: List[StylePreset] = []
        rules: List[StyleRule] = []
        for item in items:
            if isinstance(item, str):
                imports.append(item)
            elif isinstance(item, StylePreset):
                presets.append(item)
            elif isinstance(item, StyleRule):
                rules.append(item)
        return StyleSheet(imports=tuple(imports), presets=tuple(presets), rules=tuple(rules))

    def import_stmt(self, items):
        return str(items[0])[1:-1]

    def preset_block(self, items):
        name = str(items[0])
        extends: Optional[str] = None
        rules: List[StyleRule] = []
        for item in items[1:]:
            if isinstance(item, Token) and item.type == "STYLE_IDENT":
                extends = str(item)
            elif isinstance(item, StyleRule):
                rules.append(item)
        return StylePreset(name=name, extends=extends, rules=tuple(rules))

    def style_rule(self, items):
        selectors = items[0]
        decls: Dict[str, List[Any]] = {}
        for item in items[1:]:
            if isinstance(item, tuple):
                k, v = item
                decls[k] = v
        return StyleRule(selectors=selectors, declarations=decls)

    def selector_list(self, items):
        return tuple(x for x in items if isinstance(x, StyleSelector))

    def selector(self, items):
        path = items[0]
        attrs: Dict[str, str] = {}
        pseudos: List[str] = []
        for item in items[1:]:
            if isinstance(item, tuple) and item[0] == "attr":
                attrs[item[1]] = item[2]
            elif isinstance(item, tuple) and item[0] == "pseudo":
                pseudos.append(item[1])
        return StyleSelector(path=path, attr_filters=attrs, pseudo_states=tuple(pseudos))

    def selector_path(self, items):
        return tuple(str(x) for x in items if isinstance(x, Token) and x.type == "STYLE_IDENT")

    def attr_filter(self, items):
        return ("attr", str(items[1]), str(items[3]))

    def pseudo_state(self, items):
        return ("pseudo", str(items[1]))

    def decl(self, items):
        return (str(items[0]), items[2])

    def prop_val_list(self, items):
        return [x for x in items if not isinstance(x, Token)]

    def val_func(self, items):
        name = str(items[0])
        args: List[Any] = []
        for item in items[1:]:
            if isinstance(item, list):
                args = item
        return StyleFuncVal(name=name, args=tuple(args))

    def val_color(self, items):
        return str(items[0])

    def val_dim(self, items):
        return str(items[0])

    def val_num(self, items):
        s = str(items[0])
        return float(s) if "." in s else int(s)

    def val_string(self, items):
        return str(items[0])[1:-1]

    def val_ident(self, items):
        return str(items[0])

    def val_latex(self, items):
        return str(items[0])


@lru_cache(maxsize=2)
def _get_topodraw_parser() -> Lark:
    grammar_text = (_GRAMMAR_DIR / "topodraw.lark").read_text(encoding="utf-8")
    return Lark(grammar_text, parser="lalr", lexer="contextual", propagate_positions=True)


@lru_cache(maxsize=2)
def _get_style_parser() -> Lark:
    grammar_text = (_GRAMMAR_DIR / "style.lark").read_text(encoding="utf-8")
    return Lark(grammar_text, parser="lalr", lexer="contextual", propagate_positions=True)


def _precheck_bare_backslash(source: str) -> None:
    """Catch bare backslash followed by whitespace (E101) outside comments and text literals."""
    for lineno, line in enumerate(source.splitlines(), start=1):
        # Strip LaTeX comment
        code_part = line.split("%", 1)[0]
        m = re.search(r"(?<!\\)\\[ \t]", code_part)
        if m:
            raise TopoDrawError(
                code="E101",
                name="ForbiddenBareBackslash",
                message="Bare backslash '\\' is forbidden in TopoDraw.",
                hint="Use '\\setminus' for set difference / complement, or '\\\\' for line breaks.",
                span=SourceSpan(line=lineno, column=m.start() + 1),
            )


def parse_topodraw(source: str) -> Program:
    """Parse LaTeX-native TopoDraw source into a typed AST Program."""
    _precheck_bare_backslash(source)
    parser = _get_topodraw_parser()
    try:
        tree: Tree = parser.parse(source)
    except UnexpectedCharacters as exc:
        span = SourceSpan(line=exc.line, column=exc.column)
        if exc.char == "\\":
            raise TopoDrawError(
                code="E101",
                name="ForbiddenBareBackslash",
                message="Unrecognized or bare backslash sequence.",
                hint="Use '\\setminus' for complement or a valid TopoDraw LaTeX macro.",
                span=span,
            ) from exc
        raise TopoDrawError(
            code="E100",
            name="LexicalError",
            message=f"Unexpected character {exc.char!r}.",
            span=span,
        ) from exc
    except UnexpectedToken as exc:
        span = SourceSpan(line=exc.line, column=exc.column)
        # Detect unbraced multi-char subscript/superscript pattern like a_10
        lines = source.splitlines()
        line_text = lines[exc.line - 1] if 0 <= exc.line - 1 < len(lines) else ""
        prefix = line_text[: max(0, exc.column - 1)]
        if re.search(r"[_^][A-Za-z0-9]$", prefix) and exc.token.type in {"NUMBER", "IDENT_BASE"}:
            raise TopoDrawError(
                code="E102",
                name="UnbracedMultiCharScript",
                message=f"Unbraced multi-character subscript/superscript near '{exc.token}'.",
                hint="Wrap multi-character subscripts/superscripts in braces '{...}' to match LaTeX syntax.",
                span=span,
            ) from exc
        raise TopoDrawError(
            code="E100",
            name="SyntaxError",
            message=f"Unexpected token {exc.token!r} (expected one of {sorted(exc.expected)}).",
            span=span,
        ) from exc

    try:
        return _TopoDrawTransformer().transform(tree)
    except VisitError as exc:
        if isinstance(exc.orig_exc, TopoDrawError):
            raise exc.orig_exc from None
        raise


def parse_style(source: str) -> StyleSheet:
    """Parse a standalone .style stylesheet into a StyleSheet AST."""
    parser = _get_style_parser()
    try:
        tree: Tree = parser.parse(source)
    except (UnexpectedCharacters, UnexpectedToken) as exc:
        span = SourceSpan(line=exc.line, column=exc.column)
        raise TopoDrawError(
            code="E302",
            name="StyleSyntaxError",
            message=f"Invalid .style syntax: {exc}",
            span=span,
        ) from exc
    return _StyleTransformer().transform(tree)
