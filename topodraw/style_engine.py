"""Cascading Stylesheet Resolution Engine for TopoDraw v2.0 Stage 3.

Loads built-in presets (`modern_shaded`, `immersion_xray`, `hatcher_bw`) and optional
user `.style` files, resolves `@preset ... extends ...` inheritance, and evaluates
selector specificity for Canvas, Camera, Surface.Shading, Silhouettes, Boundaries,
Submanifolds, SpatialGraphs, PlanarDiagrams, and Labels.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .ast_nodes import StyleFuncVal, StylePreset, StyleRule, StyleSelector, StyleSheet
from .parser import parse_style

_BUILTIN_STYLES_DIR = Path(__file__).resolve().parent / "styles"
PT_TO_PX = 1.3333333333
DEFAULT_STYLE_PRESET = "modern_shaded"
BUILTIN_STYLE_PRESETS: Tuple[str, ...] = ("modern_shaded", "immersion_xray", "hatcher_bw")
STYLE_PRESET_META: Dict[str, Dict[str, str]] = {
    "modern_shaded": {
        "label": "现代立体明暗",
        "short": "Modern Shaded",
        "desc": "全局默认 · 统一不透明立体 Phong/AO 明暗着色 + 柔润深蓝轮廓 + 一致分量配色",
    },
    "immersion_xray": {
        "label": "X-Ray 玻璃透视",
        "short": "X-Ray Glass",
        "desc": "半透明磨砂玻璃壳体 + 内部自交线/脊图/背面虚线全透视",
    },
    "hatcher_bw": {
        "label": "Hatcher 黑白线稿",
        "short": "Hatcher B/W",
        "desc": "100% 纯矢量黑白出版线稿 + 隐藏虚线 + 交叉白边断口",
    },
}


def parse_hex_color(color: str) -> Tuple[int, int, int]:
    """Convert '#RGB' or '#RRGGBB' (or '#RRGGBBAA') to (r, g, b) ints 0..255."""
    s = color.strip().lstrip("#")
    if len(s) == 3:
        return (int(s[0] * 2, 16), int(s[1] * 2, 16), int(s[2] * 2, 16))
    if len(s) >= 6:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    return (0, 0, 0)


def rgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def parse_length_px(val: Any, default: float = 1.0) -> float:
    """Convert a CSS/TopoDraw length ('2.2pt', '3px', '1mm', or number) to SVG px."""
    if isinstance(val, (int, float)):
        return float(val) * PT_TO_PX
    if not isinstance(val, str):
        return default
    m = re.match(r"^\s*(-?[0-9]+(?:\.[0-9]+)?)\s*(pt|px|mm|em|%|deg)?\s*$", val)
    if not m:
        return default
    num = float(m.group(1))
    unit = m.group(2) or "pt"
    if unit == "pt":
        return num * PT_TO_PX
    if unit == "px":
        return num
    if unit == "mm":
        return num * (96.0 / 25.4)
    if unit == "em":
        return num * 12.0
    return num


def parse_angle_deg(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return default
    m = re.match(r"^\s*(-?[0-9]+(?:\.[0-9]+)?)\s*(deg)?\s*$", val)
    return float(m.group(1)) if m else default


@dataclass
class ResolvedProps:
    """Evaluated property bag for a specific rendered primitive + state."""

    raw: Dict[str, List[Any]] = field(default_factory=dict)

    def first(self, key: str, default: Any = None) -> Any:
        vals = self.raw.get(key)
        if not vals:
            return default
        return vals[0]

    def get_str(self, key: str, default: str = "") -> str:
        v = self.first(key)
        return str(v) if v is not None else default

    def get_float(self, key: str, default: float = 0.0) -> float:
        v = self.first(key)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                return default
        return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        v = self.first(key)
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in {"true", "1", "yes"}
        return default

    def get_color(self, key: str, default: str = "#000000") -> str:
        v = self.first(key)
        return str(v) if isinstance(v, str) and v.startswith("#") else default

    def get_rgb(self, key: str, default: str = "#000000") -> Tuple[int, int, int]:
        return parse_hex_color(self.get_color(key, default))

    def get_px(self, key: str, default_pt: float = 1.0) -> float:
        v = self.first(key)
        if v is None:
            return default_pt * PT_TO_PX
        return parse_length_px(v, default_pt * PT_TO_PX)

    def get_deg(self, key: str, default: float = 0.0) -> float:
        v = self.first(key)
        if v is None:
            return default
        return parse_angle_deg(v, default)

    def get_dash_px(self, key: str = "dash_array") -> Optional[List[float]]:
        vals = self.raw.get(key)
        if not vals:
            return None
        if len(vals) == 1 and str(vals[0]).lower() == "none":
            return None
        return [max(0.5, parse_length_px(v, 3.0)) for v in vals]

    def get_vec3(self, key: str, default: Tuple[float, float, float] = (-0.35, 0.55, 0.76)) -> Tuple[float, float, float]:
        v = self.first(key)
        if isinstance(v, StyleFuncVal) and v.name == "vec3" and len(v.args) == 3:
            x, y, z = float(v.args[0]), float(v.args[1]), float(v.args[2])
            n = math.sqrt(x * x + y * y + z * z)
            return (x / n, y / n, z / n) if n > 1e-12 else default
        return default

    def is_hidden(self) -> bool:
        return self.get_str("visibility", "visible").lower() in {"hidden", "none"}


class StyleEngine:
    """Cascading rule evaluator for one resolved preset + optional custom stylesheet."""

    def __init__(self, rules: Sequence[StyleRule]) -> None:
        self._indexed: List[Tuple[Tuple[int, int, int, int], StyleSelector, Dict[str, List[Any]]]] = []
        order = 0
        for rule in rules:
            for sel in rule.selectors:
                spec = (len(sel.path), len(sel.attr_filters), len(sel.pseudo_states), order)
                self._indexed.append((spec, sel, rule.declarations))
                order += 1

    def query(
        self,
        path: Sequence[str],
        *,
        role: Optional[str] = None,
        tags: Iterable[str] = (),
        states: Iterable[str] = (),
    ) -> ResolvedProps:
        q_path = tuple(path)
        q_tags = set(tags)
        q_states = set(states)
        matches: List[Tuple[Tuple[int, int, int, int], Dict[str, List[Any]]]] = []

        for spec, sel, decls in self._indexed:
            # Exact path match (e.g. ("Submanifold", "Curve")) or prefix match
            if len(sel.path) > len(q_path):
                continue
            if sel.path != q_path[: len(sel.path)]:
                continue

            # Attribute filters (role / tag)
            ok = True
            for ak, av in sel.attr_filters.items():
                if ak == "role":
                    if role != av:
                        ok = False
                        break
                elif ak == "tag":
                    if av not in q_tags:
                        ok = False
                        break
                else:
                    ok = False
                    break
            if not ok:
                continue

            # Pseudo-states (all selector states must be active)
            if sel.pseudo_states and not all(ps in q_states for ps in sel.pseudo_states):
                continue

            matches.append((spec, decls))

        matches.sort(key=lambda item: item[0])
        merged: Dict[str, List[Any]] = {}
        for _, decls in matches:
            for k, v in decls.items():
                merged[k] = list(v)
        return ResolvedProps(raw=merged)


class StyleRegistry:
    """Loads built-in and external `.style` sheets and resolves active StyleEngine."""

    def __init__(self) -> None:
        self.presets: Dict[str, StylePreset] = {}
        self.top_rules: List[StyleRule] = []
        self._external_presets: List[StylePreset] = []
        self._load_builtins()

    def _load_builtins(self) -> None:
        if not _BUILTIN_STYLES_DIR.exists():
            return
        for path in sorted(_BUILTIN_STYLES_DIR.glob("*.style")):
            self.load_file(path, external=False)

    def load_text(self, text: str, base_dir: Optional[Path] = None, external: bool = True) -> None:
        sheet: StyleSheet = parse_style(text)
        for imp in sheet.imports:
            if base_dir is not None:
                imp_path = (base_dir / imp).resolve()
                if imp_path.exists():
                    self.load_file(imp_path, external=external)
        for preset in sheet.presets:
            self.presets[preset.name] = preset
            if external:
                self._external_presets.append(preset)
        if external:
            self.top_rules.extend(sheet.rules)

    def load_file(self, path: Path, external: bool = True) -> None:
        if not path.exists():
            return
        self.load_text(path.read_text(encoding="utf-8"), base_dir=path.parent, external=external)

    def _collect_preset_rules(self, preset_name: str, visited: Optional[set[str]] = None) -> List[StyleRule]:
        if visited is None:
            visited = set()
        if preset_name in visited or preset_name not in self.presets:
            return []
        visited.add(preset_name)
        preset = self.presets[preset_name]
        rules: List[StyleRule] = []
        if preset.extends:
            rules.extend(self._collect_preset_rules(preset.extends, visited))
        rules.extend(preset.rules)
        return rules

    def resolve(self, preset_name: str) -> StyleEngine:
        """Build a StyleEngine strictly for the explicitly named `preset_name`.

        Resolves the `@preset A extends B` inheritance chain for `preset_name` plus
        any top-level rules declared outside `@preset` blocks. Never silently
        overrides built-in presets (`modern_shaded`, `immersion_xray`, `hatcher_bw`)
        with an unrequested child preset.
        """
        active_name = preset_name if preset_name in self.presets else DEFAULT_STYLE_PRESET
        rules = self._collect_preset_rules(active_name)
        rules.extend(self.top_rules)
        return StyleEngine(rules)


def build_style_registry(
    stylesheet_path: Optional[str] = None,
    base_dir: Optional[Path] = None,
) -> StyleRegistry:
    """Create a StyleRegistry with built-ins plus optional figure stylesheet."""
    reg = StyleRegistry()
    if stylesheet_path:
        p = Path(stylesheet_path)
        if not p.is_absolute() and base_dir is not None:
            p = (base_dir / p).resolve()
        if p.exists():
            reg.load_file(p, external=True)
    return reg
