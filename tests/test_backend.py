"""End-to-end verification tests for TopoDraw v1.0 Stage 2 + Stage 3 rendering backend."""

from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from topodraw import (
    compile_source,
    export_svg,
    export_tikz,
    render_ir_figure,
    render_source_to_svg,
)
from topodraw.cli import main as cli_main
from topodraw.geometry import realize_panel_scene
from topodraw.mesh_ops import MeshDistanceField
from topodraw.style_engine import build_style_registry

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


class TestStyleEngine(unittest.TestCase):
    def test_builtin_and_extended_presets(self) -> None:
        reg = build_style_registry(
            "./styles/torus_geodesic.style", base_dir=EXAMPLES
        )
        # Explicitly resolving torus_geodesic inherits modern_shaded and applies child overrides
        eng_torus = reg.resolve("torus_geodesic")
        sh = eng_torus.query(("Surface", "Shading"))
        self.assertEqual(sh.get_str("model"), "smooth_phong")
        self.assertEqual(sh.get_color("base_color"), "#BFD8F3")

        # Asking for modern_shaded stays pure modern_shaded (no silent child override)
        eng_mod = reg.resolve("modern_shaded")
        self.assertEqual(eng_mod.query(("Surface", "Shading")).get_color("base_color"), "#B7D2F0")

        # Asking for hatcher_bw stays pure hatcher_bw
        eng_bw = reg.resolve("hatcher_bw")
        self.assertEqual(eng_bw.query(("Surface", "Shading")).get_str("model"), "flat")
        self.assertFalse(eng_bw.query(("Submanifold", "Edge"), states=("hidden",)).is_hidden())
        self.assertIsNotNone(eng_bw.query(("Submanifold", "Edge"), states=("hidden",)).get_dash_px())

    def test_xray_immersion_preset(self) -> None:
        reg = build_style_registry("./styles/immersion_xray.style", base_dir=EXAMPLES)
        eng = reg.resolve("immersion_xray")
        sh = eng.query(("Surface", "Shading"), role="context")
        self.assertEqual(sh.get_str("model"), "smooth_phong")
        self.assertLess(sh.get_float("opacity", 1.0), 0.6)
        si = eng.query(("SelfIntersection",), tags=["self_int"], states=("visible",))
        self.assertEqual(si.get_color("stroke"), "#C62828")

        # Pure hatcher_bw remains flat even when immersion_xray is loaded
        eng_bw = reg.resolve("hatcher_bw")
        self.assertEqual(eng_bw.query(("Surface", "Shading"), role="context").get_str("model"), "flat")

    def test_knot_tube_preset(self) -> None:
        reg = build_style_registry("./styles/knot_tube.style", base_dir=EXAMPLES)
        eng = reg.resolve("knot_tube")
        self.assertEqual(eng.query(("Surface", "Shading"), tags=["knot_tube"]).get_str("model"), "smooth_phong")
        self.assertEqual(eng.query(("Surface", "Shading"), tags=["comp_2"]).get_color("base_color"), "#F2A098")
        self.assertEqual(eng.query(("Surface", "Shading"), tags=["comp_3"]).get_color("base_color"), "#8AD8B0")


class TestGeometryAndRenderer(unittest.TestCase):
    def test_render_all_ten_benchmark_cases_to_valid_svg_and_tikz(self) -> None:
        case_files = sorted(EXAMPLES.glob("case*.tex"))
        self.assertEqual(len(case_files), 10)
        for path in case_files:
            with self.subTest(case=path.name):
                src = path.read_text(encoding="utf-8")
                _, _, ir = compile_source(src)
                rfig = render_ir_figure(ir, base_dir=path.parent)
                self.assertGreaterEqual(len(rfig.panels), 1)

                # Verify standalone SVG is well-formed XML with actual geometry
                svg = export_svg(rfig)
                root = ET.fromstring(svg)
                self.assertTrue(root.tag.endswith("svg"))
                paths = [el for el in root.iter() if el.tag.endswith("path")]
                self.assertGreater(len(paths), 0, f"{path.name} produced no vector paths")

                # Verify TikZ export has balanced environment and no raw Unicode chi
                with tempfile.TemporaryDirectory() as tmp:
                    tikz = export_tikz(rfig, asset_dir=Path(tmp) / "assets", asset_prefix=path.stem)
                    self.assertIn(r"\begin{tikzpicture}", tikz)
                    self.assertIn(r"\end{tikzpicture}", tikz)
                    self.assertNotIn("χ", tikz)

    def test_style_decoupling_1d_knots_tubes_vs_bw(self) -> None:
        src = (EXAMPLES / "case9_classic_links.tex").read_text(encoding="utf-8")
        svg_tubes = render_source_to_svg(src, base_dir=EXAMPLES)
        svg_bw = render_source_to_svg(src, base_dir=EXAMPLES, style_override="hatcher_bw")
        # Volumetric tubes embed Phong shading raster; Hatcher B/W switches to pure vector white-gaps
        self.assertIn("data:image/png;base64,", svg_tubes)
        self.assertNotIn("data:image/png;base64,", svg_bw)
        ET.fromstring(svg_tubes)
        ET.fromstring(svg_bw)

    def test_case10_braid_and_composite_knot_scenes(self) -> None:
        src = (EXAMPLES / "case10_braids_and_composite_knots.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)
        sc_braid = realize_panel_scene(ir, ir.figures[0].panels[0])
        sc_close = realize_panel_scene(ir, ir.figures[0].panels[1])
        sc_sq = realize_panel_scene(ir, ir.figures[0].panels[2])
        sc_gr = realize_panel_scene(ir, ir.figures[0].panels[3])
        self.assertEqual(sc_braid.mode, "braid")
        self.assertFalse(sc_braid.braids[0].closed_closure)
        self.assertEqual(len(sc_braid.braids[0].word), 4)
        self.assertEqual(sc_close.mode, "braid")
        self.assertTrue(sc_close.braids[0].closed_closure)
        self.assertEqual(sc_sq.mode, "3d")
        self.assertEqual(len(sc_sq.knot_tubes), 1)
        self.assertEqual(sc_gr.mode, "3d")
        self.assertEqual(len(sc_gr.knot_tubes), 1)

    def test_style_decoupling_override_case3(self) -> None:
        src = (EXAMPLES / "case3_torus_triangulation.tex").read_text(encoding="utf-8")
        svg_shaded = render_source_to_svg(src, base_dir=EXAMPLES)
        svg_bw = render_source_to_svg(src, base_dir=EXAMPLES, style_override="hatcher_bw")
        # Modern shaded embeds smooth Phong shading raster; Hatcher B/W is 100% pure vector
        self.assertIn("data:image/png;base64,", svg_shaded)
        self.assertNotIn("data:image/png;base64,", svg_bw)
        self.assertIn("stroke-dasharray=", svg_bw)

    def test_case2_solomon_link_and_klein_geometry(self) -> None:
        src = (EXAMPLES / "case2_klein_complement.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)
        sc1 = realize_panel_scene(ir, ir.figures[0].panels[0])
        sc2 = realize_panel_scene(ir, ir.figures[0].panels[1])
        sc3 = realize_panel_scene(ir, ir.figures[0].panels[2])
        self.assertEqual(sc1.mode, "3d")
        self.assertEqual(len(sc1.curves), 1)
        self.assertEqual(len(sc2.curves), 2)
        self.assertEqual(sc3.mode, "planar_diagram")
        self.assertEqual(sc3.planar_diagrams[0].crossing_number, 4)
        self.assertEqual(len(sc3.planar_diagrams[0].crossings), 4)

    def test_case5_polygons_and_boys_triple_point(self) -> None:
        src = (EXAMPLES / "case5_nonorientable_immersions.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)

        # Panel 1: Boy's surface — general Möller extractor must yield 3 COMPLETE CLOSED petals + 1 triple point
        sc_boy = realize_panel_scene(ir, ir.figures[0].panels[0])
        self.assertEqual(len(sc_boy.curves), 3)
        self.assertTrue(all(c.closed and len(c.points) >= 40 for c in sc_boy.curves))
        self.assertEqual(len(sc_boy.points), 1)
        tp = sc_boy.points[0].pos
        self.assertLess(abs(tp[0]), 0.05)
        self.assertLess(abs(tp[1]), 0.05)
        self.assertLess(abs(tp[2] - 0.72), 0.05)

        # Panel 2: Swept classic Klein bottle — Möller waist circle + verified zero-collision complement spines
        sc_bot = realize_panel_scene(ir, ir.figures[0].panels[1])
        self.assertEqual(len(sc_bot.meshes), 1)
        si_curves = [c for c in sc_bot.curves if c.selector_path == ("SelfIntersection",)]
        spine_curves = [c for c in sc_bot.curves if c.selector_path == ("SpatialGraph", "Edge")]
        self.assertEqual(len(si_curves), 1)
        self.assertTrue(si_curves[0].closed)
        self.assertEqual(len(spine_curves), 2)
        df = MeshDistanceField(sc_bot.meshes[0].verts, sc_bot.meshes[0].tris, grid_res=20)
        for sp in spine_curves:
            clearance = df.min_curve_clearance(sp.points)
            self.assertGreater(clearance, 0.14, f"Spine {sp.entity_id} collided with bottle wall (d={clearance})")

        # Panel 3: Fundamental polygons obey strict monochrome when overridden to hatcher_bw
        sc_poly = realize_panel_scene(ir, ir.figures[0].panels[2])
        self.assertEqual(sc_poly.mode, "fundamental_polygon")
        self.assertEqual(len(sc_poly.polygons), 2)
        self.assertEqual(len(sc_poly.polygons[0].edges), 6)
        self.assertEqual(len(sc_poly.polygons[1].edges), 8)

        svg_bw = render_source_to_svg(src, base_dir=EXAMPLES, style_override="hatcher_bw")
        self.assertNotIn("data:image/png;base64,", svg_bw)
        self.assertNotIn("#C62828", svg_bw)
        self.assertNotIn("#1565C0", svg_bw)

    def test_additional_primitives_and_surgeries_render_mechanically(self) -> None:
        # MobiusBand + one-sided Core, Roman surface Möller triple point, Puncture/CapDisk
        for snippet in [
            r"""
            \begin{topodraw}[style=hatcher_bw]
              M \coloneqq \MobiusBand \\
              c \coloneqq \Core(M) \\
              \Render[role=context](M) \\
              \Render[role=emphasis](c)
            \end{topodraw}
            """,
            r"""
            \begin{topodraw}[style=hatcher_bw]
              P \coloneqq \mathbb{R}P^2 \\
              R \coloneqq \Immerse[model=roman_surface](P, \mathbb{R}^3) \\
              \Gamma \coloneqq \SelfInt(R) \\
              \Render[role=context](R) \\
              \Render[role=emphasis](\Gamma)
            \end{topodraw}
            """,
            r"""
            \begin{topodraw}[style=hatcher_bw]
              S \coloneqq \Sigma_{2,0} \\
              S_1 \coloneqq \Puncture(S, 1) \\
              S_2 \coloneqq \CapDisk(S_1, 1) \\
              \Render(S_1)
            \end{topodraw}
            """,
        ]:
            svg = render_source_to_svg(snippet)
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))
            paths = [el for el in root.iter() if el.tag.endswith("path")]
            self.assertGreater(len(paths), 2)


class TestCLIRenderAndPrecompile(unittest.TestCase):
    def test_cli_render_svg_and_tikz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_svg = tmp_dir / "out.svg"
            rc = cli_main(["render", str(EXAMPLES / "case1_dehn_twist.tex"), "-o", str(out_svg)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_svg.exists())
            ET.fromstring(out_svg.read_text(encoding="utf-8"))

            out_tex = tmp_dir / "out.tex"
            rc2 = cli_main(["render", str(EXAMPLES / "case3_torus_triangulation.tex"), "-o", str(out_tex)])
            self.assertEqual(rc2, 0)
            self.assertIn(r"\begin{tikzpicture}", out_tex.read_text(encoding="utf-8"))

    def test_cli_precompile_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(
                [
                    "precompile",
                    str(EXAMPLES / "demo_render_mode.tex"),
                    "--cache-dir",
                    tmp,
                ]
            )
            self.assertEqual(rc, 0)
            cached = sorted(Path(tmp).glob("demo_render_mode-fig*.tex"))
            self.assertEqual(len(cached), 10)


if __name__ == "__main__":
    unittest.main()
