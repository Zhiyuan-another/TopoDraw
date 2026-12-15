"""Structured compile-time diagnostics for TopoDraw v1.0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SourceSpan:
    line: int
    column: int
    end_line: Optional[int] = None
    end_column: Optional[int] = None


class TopoDrawError(Exception):
    """Compile-time lexical, syntactic, topological-type, or style-boundary error."""

    def __init__(
        self,
        code: str,
        name: str,
        message: str,
        hint: Optional[str] = None,
        span: Optional[SourceSpan] = None,
    ) -> None:
        self.code = code
        self.name = name
        self.message = message
        self.hint = hint
        self.span = span
        loc = f" (line {span.line}, col {span.column})" if span else ""
        hint_txt = f"\n  hint: {hint}" if hint else ""
        super().__init__(f"[{code}] {name}{loc}: {message}{hint_txt}")
