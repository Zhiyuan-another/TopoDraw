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
from topodraw.geometry import realize_panel_scene, v_cross, v_dot, v_sub
from topodraw.mesh_ops import MeshDistanceField
from topodraw.renderer import _latex_to_svg_tspans
from topodraw.style_engine import BUILTIN_STYLE_PRESETS, DEFAULT_STYLE_PRESET, build_style_registry
from topodraw.tex_svg import tex_svg_available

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

    def test_modern_shaded_visual_cohesion_across_roles_and_tags(self) -> None:
        reg = build_style_registry()
        eng = reg.resolve("modern_shaded")
        ref_light = eng.query(("Surface", "Shading")).get_vec3("light_dir")
        # All 3D surfaces and tubes in modern_shaded stay opaque with unified lighting
        variants = [
            (None, []),
            ("context", []),
            (None, ["immersion"]),
            ("context", ["immersion"]),
            ("primary", ["knot_tube"]),
            ("primary", ["comp_2"]),
            ("primary", ["comp_3"]),
        ]
        for role, tags in variants:
            sh = eng.query(("Surface", "Shading"), role=role, tags=tags)
            self.assertEqual(sh.get_str("model"), "smooth_phong")
            self.assertGreaterEqual(sh.get_float("opacity", 1.0), 0.99, f"role={role}, tags={tags} should be opaque")
            self.assertEqual(sh.get_vec3("light_dir"), ref_light)

        # Contrast with built-in immersion_xray, which keeps surfaces translucent glass
        xray = reg.resolve("immersion_xray")
        self.assertLess(xray.query(("Surface", "Shading")).get_float("opacity", 1.0), 0.6)
        self.assertLess(xray.query(("Surface", "Shading"), role="context").get_float("opacity", 1.0), 0.6)
        self.assertLess(xray.query(("Surface", "Shading"), tags=["immersion"]).get_float("opacity", 1.0), 0.6)


class TestGeometryAndRenderer(unittest.TestCase):
    def test_render_all_benchmark_cases_to_valid_svg_and_tikz(self) -> None:
        case_files = sorted(EXAMPLES.glob("case*.tex"))
        self.assertEqual(len(case_files), 13)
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

    def test_knot_tube_outward_triangle_winding(self) -> None:
        for fname in ("case7_prime_knots.tex", "case9_classic_links.tex"):
            src = (EXAMPLES / fname).read_text(encoding="utf-8")
            _, _, ir = compile_source(src)
            for panel in ir.figures[0].panels:
                sc = realize_panel_scene(ir, panel)
                for kt in sc.knot_tubes:
                    m = kt.tube_mesh
                    outward = sum(
                        1
                        for i0, i1, i2 in m.tris
                        if v_dot(
                            v_cross(v_sub(m.verts[i1], m.verts[i0]), v_sub(m.verts[i2], m.verts[i0])),
                            m.normals[i0],
                        ) > 0.0
                    )
                    self.assertEqual(
                        outward,
                        len(m.tris),
                        f"{fname} tube {m.entity_id} has inverted triangles ({outward}/{len(m.tris)} outward)",
                    )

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
        self.assertEqual(ir.figures[0].style_preset, DEFAULT_STYLE_PRESET)
        sc1 = realize_panel_scene(ir, ir.figures[0].panels[0])
        sc2 = realize_panel_scene(ir, ir.figures[0].panels[1])
        sc3 = realize_panel_scene(ir, ir.figures[0].panels[2])
        self.assertEqual(sc1.mode, "3d")
        self.assertEqual(len(sc1.curves), 1)
        self.assertEqual(len(sc2.curves), 2)
        self.assertEqual({c.label_latex for c in sc2.curves}, {r"$C_{\text{ext}}$", r"$C_{\text{in}}$"})
        df = MeshDistanceField(sc2.meshes[0].verts, sc2.meshes[0].tris, grid_res=22)
        for sp in sc2.curves:
            self.assertGreater(df.min_curve_clearance(sp.points), 0.16)
        self.assertEqual(sc3.mode, "planar_diagram")
        pd = sc3.planar_diagrams[0]
        self.assertEqual(pd.crossing_number, 4)
        self.assertEqual(len(pd.crossings), 4)
        self.assertEqual(pd.strand_components, [0, 1])
        self.assertEqual({cr.over_component for cr in pd.crossings}, {0, 1})
        # Free switching across all built-in presets produces valid SVG
        for preset in BUILTIN_STYLE_PRESETS:
            svg = render_source_to_svg(src, base_dir=EXAMPLES, style_override=preset)
            ET.fromstring(svg)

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

    def test_svg_fallback_looparrowright_and_math_formatting(self) -> None:
        t_loop = _latex_to_svg_tspans(r"Figure-8 Immersion $K \looparrowright \mathbb{R}^3$")
        self.assertIn("↬", t_loop)
        self.assertNotIn("↪", t_loop)

        t_hook = _latex_to_svg_tspans(r"$A \hookrightarrow B$")
        self.assertIn("↪", t_hook)

        t_upright = _latex_to_svg_tspans(r"Lattice ($\mathrm{shear}=2$, $|\det|=7$)")
        self.assertIn('<tspan font-style="normal">shear</tspan>', t_upright)
        self.assertIn('<tspan font-style="normal">det</tspan>', t_upright)

        t_nested = _latex_to_svg_tspans(r"$T_{\alpha_1}^{3}(\beta_1)$")
        self.assertNotIn("_1", t_nested)
        self.assertIn("α", t_nested)

        # Fallback SVG mode (use_tex=False) renders well-formed XML with ↬
        src = (EXAMPLES / "case2_klein_complement.tex").read_text(encoding="utf-8")
        svg_fb = render_source_to_svg(src, base_dir=EXAMPLES, use_tex=False)
        ET.fromstring(svg_fb)
        self.assertIn("↬", svg_fb)

    def test_svg_authentic_latex_vector_titles_and_resilience(self) -> None:
        if not tex_svg_available():
            self.skipTest("latex/dvisvgm not installed on PATH")

        src = (EXAMPLES / "case2_klein_complement.tex").read_text(encoding="utf-8")
        svg = render_source_to_svg(src, base_dir=EXAMPLES, use_tex=True)
        root = ET.fromstring(svg)
        title_groups = [
            el for el in root.iter()
            if el.tag.endswith("g") and el.attrib.get("class") == "td-title"
        ]
        self.assertEqual(len(title_groups), 3)
        self.assertIn(r"\looparrowright", title_groups[0].attrib.get("aria-label", ""))
        self.assertIn('id="tdg_', svg)
        self.assertIn('xlink:href="#tdg_', svg)

        # Resilience: one panel has broken TeX macro + CJK, sibling panel still compiles via LaTeX
        mixed = r"""
        \begin{topofigure}[layout=1x2]
          \begin{topodraw}
            S \coloneqq \Sigma_{2,0}
          \end{topodraw}
          \begin{panel}[title={Valid $K \looparrowright \mathbb{R}^3$}]
            \Render(S)
          \end{panel}
          \begin{panel}[title={中文标题 $\notARealTexMacro$}]
            \Render(S)
          \end{panel}
        \end{topofigure}
        """
        svg_mixed = render_source_to_svg(mixed, use_tex=True)
        root_mixed = ET.fromstring(svg_mixed)
        g_titles = [
            el for el in root_mixed.iter()
            if el.tag.endswith("g") and el.attrib.get("class") == "td-title"
        ]
        t_titles = [
            el for el in root_mixed.iter()
            if el.tag.endswith("text") and el.attrib.get("class") == "td-title"
        ]
        self.assertEqual(len(g_titles), 1)
        self.assertEqual(len(t_titles), 1)

    def test_case11_link_complement_retracts_geometry_and_hlr(self) -> None:
        src = (EXAMPLES / "case11_link_complement_retracts.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)
        self.assertEqual(len(ir.figures[0].panels), 2)

        # Panel 0: Unlinked A, B inside tangent spheres S^2 v S^2 + figure-8 bouquet S^1 v S^1 at x_0 = (0,0,0)
        sc0 = realize_panel_scene(ir, ir.figures[0].panels[0])
        self.assertEqual(len(sc0.meshes), 2)
        self.assertEqual(len(sc0.knot_tubes), 2)
        self.assertEqual(len(sc0.points), 1)
        x0_un = sc0.points[0].pos
        self.assertLess(sum(c * c for c in x0_un) ** 0.5, 1e-6)
        # Both spheres touch x_0 = (0,0,0) exactly and stay strictly separate elsewhere
        for sm in sc0.meshes:
            self.assertTrue(sm.transparent_shell)
            min_d = min(((v[0] - x0_un[0]) ** 2 + (v[1] - x0_un[1]) ** 2 + (v[2] - x0_un[2]) ** 2) ** 0.5 for v in sm.verts)
            self.assertLess(min_d, 1e-4, "Each S^2 must pass exactly through wedge point x_0")
        loops = [c for c in sc0.curves if "wedge_loop" in c.tags]
        self.assertEqual(len(loops), 2)
        for lp in loops:
            min_lp = min(((p[0] - x0_un[0]) ** 2 + (p[1] - x0_un[1]) ** 2 + (p[2] - x0_un[2]) ** 2) ** 0.5 for p in lp.points)
            self.assertLess(min_lp, 1e-4, "Each S^1 bouquet loop must pass exactly through wedge point x_0")
        # Each unlinked circle lies strictly inside its enclosing sphere and clears its linking loop cleanly
        for idx, kt in enumerate(sc0.knot_tubes):
            lp = loops[idx]
            min_sep = min(
                ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
                for a in kt.centerline
                for b in lp.points
            )
            self.assertGreater(min_sep, 0.35, f"Unlinked circle {idx} collided with S^1 loop (d={min_sep})")

        # Panel 1: Linked A, B (Hopf) separated by horizontal torus T^2 tangent to outer sphere S^2 at x_0
        sc1 = realize_panel_scene(ir, ir.figures[0].panels[1])
        self.assertEqual(len(sc1.meshes), 2)
        self.assertEqual(len(sc1.knot_tubes), 2)
        self.assertEqual(len(sc1.points), 1)
        sphere_mesh, torus_mesh = sc1.meshes[0], sc1.meshes[1]
        self.assertTrue(sphere_mesh.transparent_shell)
        self.assertTrue(torus_mesh.transparent_shell)
        r_sphere = max((v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5 for v in sphere_mesh.verts)
        x0_lk = sc1.points[0].pos
        # Exact metric wedge sum S^2 v T^2: T^2 lies inside B(0, r_sphere) and meets S^2 at single point x_0
        max_torus_r = max((v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5 for v in torus_mesh.verts)
        self.assertAlmostEqual(max_torus_r, r_sphere, places=4)
        min_t_x0 = min(((v[0] - x0_lk[0]) ** 2 + (v[1] - x0_lk[1]) ** 2 + (v[2] - x0_lk[2]) ** 2) ** 0.5 for v in torus_mesh.verts)
        self.assertLess(min_t_x0, 1e-4, "Separating torus T^2 must touch S^2 exactly at wedge point x_0")
        # Both linked circles lie strictly inside S^2 and circle B clears torus wall T^2 cleanly
        for kt in sc1.knot_tubes:
            for p in kt.centerline:
                self.assertLess((p[0] ** 2 + p[1] ** 2 + p[2] ** 2) ** 0.5, r_sphere - 0.15)
        mdf_torus = MeshDistanceField(torus_mesh.verts, torus_mesh.tris, grid_res=22)
        min_clear_b = mdf_torus.min_curve_clearance(sc1.knot_tubes[1].centerline)
        self.assertGreater(min_clear_b, 0.35, f"Linked circle B collided with separating torus wall (d={min_clear_b})")

        # Render across all 3 global presets (hatcher_bw pure vector + modern_shaded & immersion_xray shaded glass)
        rfig_bw = render_ir_figure(ir, style_override="hatcher_bw")
        self.assertEqual(len(rfig_bw.panels), 2)
        for rp in rfig_bw.panels:
            self.assertEqual(len(rp.raster_layers), 0)
            self.assertTrue(any(pl.dash_array for pl in rp.polylines))
            self.assertTrue(any(pl.z_order >= 35.0 and pl.stroke.upper() == "#FFFFFF" for pl in rp.polylines))
            lbl_texts = {lb.latex for lb in rp.labels}
            self.assertTrue({"$A$", "$B$", "$x_0$"}.issubset(lbl_texts))
        ET.fromstring(export_svg(rfig_bw, use_tex=False))

        for preset in ("modern_shaded", "immersion_xray"):
            rfig_sh = render_ir_figure(ir, style_override=preset)
            for rp in rfig_sh.panels:
                self.assertEqual(len(rp.raster_layers), 1)
                lbl_texts = {lb.latex for lb in rp.labels}
                self.assertTrue({"$A$", "$B$", "$x_0$"}.issubset(lbl_texts))
            ET.fromstring(export_svg(rfig_sh, use_tex=False))

    def test_nested_solid_torus_geometry_and_hlr(self) -> None:
        src = r"""
        \begin{topodraw}
          B &\coloneqq \Embed(\mathbb{B}^3, \mathbb{R}^3) \\
          S &\coloneqq \partial B \\
          e &\coloneqq \Equator(S) \\
          V &\coloneqq \Embed[layout=heegaard](\mathbb{S}^1 \times \mathbb{D}^2, B) \\
          T &\coloneqq \partial V \\
          \mu &\coloneqq \Meridian[count=2](T, 1) \\
          \gamma_{\text{core}} &\coloneqq \Core(V) \\
          U &\coloneqq B \setminus V \\
          \gamma_{\text{link}} &\coloneqq \Spine(U) \\
          &\Render[role=shell, tag=outer_shell](S) \\
          &\Render[role=auxiliary, tag=equator](e) \\
          &\Render[role=shell, tag=inner_shell](T) \\
          &\Render[role=auxiliary, tag=meridian](\mu) \\
          &\Render[role=emphasis, tag=comp_1](\gamma_{\text{core}}) \\
          &\Render[role=emphasis, tag=comp_2](\gamma_{\text{link}})
        \end{topodraw}
        """
        _, _, ir = compile_source(src)
        scene = realize_panel_scene(ir, ir.figures[0].panels[0])

        # Outer sphere S and nested torus T must stay coupled (not vertically stacked apart!)
        self.assertEqual(len(scene.meshes), 2)
        sphere_mesh, torus_mesh = scene.meshes[0], scene.meshes[1]
        self.assertTrue(sphere_mesh.transparent_shell)
        self.assertTrue(torus_mesh.transparent_shell)
        r_sphere = max((v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5 for v in sphere_mesh.verts)
        # Every vertex of nested torus and both linked circles lies strictly inside the outer 3-ball
        for v in torus_mesh.verts:
            self.assertLess((v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5, r_sphere - 0.02)

        spatial_curves = [c for c in scene.curves if c.selector_path == ("SpatialGraph", "Edge")]
        self.assertEqual(len(spatial_curves), 2)
        for sp in spatial_curves:
            for p in sp.points:
                self.assertLess((p[0] ** 2 + p[1] ** 2 + p[2] ** 2) ** 0.5, r_sphere - 0.05)

        # Dual linking circle must never collide with the torus surface wall
        mdf_torus = MeshDistanceField(torus_mesh.verts, torus_mesh.tris, grid_res=20)
        dual_curve = spatial_curves[1]
        min_clear = mdf_torus.min_curve_clearance(dual_curve.points)
        self.assertGreater(min_clear, 0.25, f"Dual linking circle collided with torus wall (d={min_clear})")

        # Render in hatcher_bw: pure vector, dashed back arcs, and >= 11 depth-sorted white-gap crossings
        rfig_bw = render_ir_figure(ir, style_override="hatcher_bw")
        rp_bw = rfig_bw.panels[0]
        self.assertEqual(len(rp_bw.raster_layers), 0)
        dashed = [pl for pl in rp_bw.polylines if pl.dash_array]
        self.assertGreaterEqual(len(dashed), 3)  # sphere back equator + 2 back meridian arcs
        # Exactly 10 visible-vs-visible 3D crossings (z >= 35.0) + foreground-over-dashed halos (10 < z < 11)
        vis_white_gaps = [pl for pl in rp_bw.polylines if pl.z_order >= 35.0 and pl.stroke.upper() == "#FFFFFF"]
        hid_white_gaps = [pl for pl in rp_bw.polylines if 10.1 <= pl.z_order < 11.0 and pl.stroke.upper() == "#FFFFFF"]
        self.assertEqual(len(vis_white_gaps), 10)
        self.assertGreaterEqual(len(hid_white_gaps), 4)
        svg_bw = export_svg(rfig_bw, use_tex=False)
        ET.fromstring(svg_bw)

        # Render in modern_shaded & immersion_xray: translucent glass shading raster + crisp vectors
        for preset in ("modern_shaded", "immersion_xray"):
            rfig_sh = render_ir_figure(ir, style_override=preset)
            self.assertEqual(len(rfig_sh.panels[0].raster_layers), 1)
            ET.fromstring(export_svg(rfig_sh, use_tex=False))

    def test_meridian_disks_and_tangent_sphere_layouts(self) -> None:
        src = r"""
        \begin{topofigure}[layout=1x2]
          \begin{topodraw}
            T &\coloneqq \Embed[layout=standard](\mathbb{T}^2, \mathbb{R}^3) \\
            D &\coloneqq \MeridianDisk[count=4](T, 1) \\
            S_4 &\coloneqq \mathbb{S}^2 \sqcup \mathbb{S}^2 \sqcup \mathbb{S}^2 \sqcup \mathbb{S}^2 \\
            Y &\coloneqq \Embed[layout=tangent_ring](S_4, \mathbb{R}^3) \\
            e_Y &\coloneqq \Equator(Y)
          \end{topodraw}
          \begin{panel}[title={Disks}]
            &\Render[role=shell](T) \\
            &\Render[role=auxiliary, tag=meridian_disk](D)
          \end{panel}
          \begin{panel}[title={Tangent Ring}]
            &\Render[role=primary](Y) \\
            &\Render[role=auxiliary, tag=equator](e_Y)
          \end{panel}
        \end{topofigure}
        """
        _, _, ir = compile_source(src)
        # Panel 0: torus + 4 coupled meridian disks (not vertically stacked)
        sc0 = realize_panel_scene(ir, ir.figures[0].panels[0])
        self.assertEqual(len(sc0.meshes), 5)
        disk_meshes = [m for m in sc0.meshes if m.flat_fill_polygon is not None]
        self.assertEqual(len(disk_meshes), 4)
        for dm in disk_meshes:
            cy = sum(v[1] for v in dm.verts) / len(dm.verts)
            self.assertLess(abs(cy), 2.0)

        # Panel 1: 4 tangent spheres in an exact ring touching pairwise
        sc1 = realize_panel_scene(ir, ir.figures[0].panels[1])
        self.assertEqual(len(sc1.meshes), 4)
        self.assertEqual(len(sc1.curves), 4)
        centers = [
            (
                sum(v[0] for v in m.verts) / len(m.verts),
                sum(v[1] for v in m.verts) / len(m.verts),
                sum(v[2] for v in m.verts) / len(m.verts),
            )
            for m in sc1.meshes
        ]
        r0 = max(((v[0] - centers[0][0]) ** 2 + (v[1] - centers[0][1]) ** 2 + (v[2] - centers[0][2]) ** 2) ** 0.5 for v in sc1.meshes[0].verts)
        for i in range(4):
            j = (i + 1) % 4
            dist = ((centers[i][0] - centers[j][0]) ** 2 + (centers[i][1] - centers[j][1]) ** 2 + (centers[i][2] - centers[j][2]) ** 2) ** 0.5
            self.assertAlmostEqual(dist, 2.0 * r0, places=3)

        rfig_bw = render_ir_figure(ir, style_override="hatcher_bw")
        svg_bw = export_svg(rfig_bw, use_tex=False)
        ET.fromstring(svg_bw)
        self.assertIn('fill="#D4D4D4"', svg_bw)

    def test_case12_symmetric_covering_and_vertical_arrow(self) -> None:
        src = (EXAMPLES / "case12_cyclic_covering.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)

        # Panel 0: C_5-symmetric genus-11 covering surface + 5 lifted circles C_1..C_5
        sc_cov = realize_panel_scene(ir, ir.figures[0].panels[0])
        self.assertEqual(len(sc_cov.meshes), 1)
        self.assertGreater(len(sc_cov.meshes[0].verts), 1500)
        self.assertGreater(len(sc_cov.meshes[0].tris), 3000)
        self.assertEqual(len(sc_cov.curves), 5)
        self.assertTrue(all(c.closed and len(c.points) >= 32 for c in sc_cov.curves))
        self.assertEqual({c.label_latex for c in sc_cov.curves}, {f"$C_{k}$" for k in range(1, 6)})

        # Panel 1: Genus-3 base surface + right-end meridian C
        sc_base = realize_panel_scene(ir, ir.figures[0].panels[1])
        self.assertEqual(len(sc_base.meshes), 1)
        self.assertEqual(len(sc_base.curves), 1)
        self.assertEqual(sc_base.curves[0].label_latex, "$C$")
        # Right-end meridian sits strictly on the positive-x half of the base surface
        avg_x = sum(p[0] for p in sc_base.curves[0].points) / len(sc_base.curves[0].points)
        self.assertGreater(avg_x, 0.5)

        # Verify frameless vertical diagram + downward arrow p in both hatcher_bw and modern_shaded
        for preset in ("hatcher_bw", "modern_shaded"):
            rfig = render_ir_figure(ir, style_override=preset)
            self.assertFalse(rfig.show_frames)
            self.assertEqual(len(rfig.arrows), 1)
            arr = rfig.arrows[0]
            self.assertGreater(arr.y1, arr.y0 + 15.0)  # downward vertical arrow
            self.assertEqual(arr.label_latex, "$p$")
            svg = export_svg(rfig, use_tex=False)
            ET.fromstring(svg)
            self.assertIn('class="td-arrow"', svg)
            with tempfile.TemporaryDirectory() as tmp:
                tikz = export_tikz(rfig, asset_dir=Path(tmp) / "assets", asset_prefix="case12")
                self.assertIn(r"\begin{tikzpicture}", tikz)
                self.assertIn("$p$", tikz)

        # Verify generality: 3-sheeted cyclic cover of Sigma_2 realizes and renders cleanly
        gen_src = r"""
        \begin{topofigure}[layout=2x1]
          \begin{topodraw}
            B &\coloneqq \Sigma_2 \\
            \alpha &\coloneqq \Meridian[at=right](B, 2) \\
            \widetilde{B} &\coloneqq \Cover[sheets=3](B, \alpha) \\
            \alpha_1 &\coloneqq \Lift(\widetilde{B}, \alpha, 1) \\
            \alpha_2 &\coloneqq \Lift(\widetilde{B}, \alpha, 2) \\
            \alpha_3 &\coloneqq \Lift(\widetilde{B}, \alpha, 3) \\
            &\Arrow(\widetilde{B}, B, \text{$q$})
          \end{topodraw}
          \begin{panel}
            &\Render[role=primary](\widetilde{B}) \\
            &\Render[role=primary, tag=cover_lift](\alpha_1, \alpha_2, \alpha_3)
          \end{panel}
          \begin{panel}
            &\Render[role=primary](B) \\
            &\Render[role=primary](\alpha)
          \end{panel}
        \end{topofigure}
        """
        svg_gen = render_source_to_svg(gen_src, style_override="hatcher_bw", use_tex=False)
        ET.fromstring(svg_gen)
        self.assertIn('class="td-arrow"', svg_gen)

    def test_case13_cw_homotopy_sequence_and_masking(self) -> None:
        src = (EXAMPLES / "case13_cw_homotopy_sequence.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)

        # Panel 0 (X): torus shell + 4 filled meridian disks + 4 disk rims + 1 inner equator + 4 junction dots
        sc_x = realize_panel_scene(ir, ir.figures[0].panels[0])
        self.assertEqual(len(sc_x.meshes), 5)
        self.assertEqual(sum(1 for m in sc_x.meshes if m.flat_fill_polygon is not None), 4)
        self.assertEqual(len(sc_x.curves), 5)
        self.assertEqual(len(sc_x.points), 4)

        # Panel 1 (Y): 4 tangent spheres in cyclic ring + 4 equators
        sc_y = realize_panel_scene(ir, ir.figures[0].panels[1])
        self.assertEqual(len(sc_y.meshes), 4)
        self.assertEqual(len(sc_y.curves), 4)

        # Panel 2 (Z): 4 tangent spheres in linear chain + 4 equators + 1 attached open 1-cell arc
        sc_z = realize_panel_scene(ir, ir.figures[0].panels[2])
        self.assertEqual(len(sc_z.meshes), 4)
        self.assertEqual(len(sc_z.curves), 5)
        arcs = [c for c in sc_z.curves if not c.closed]
        self.assertEqual(len(arcs), 1)
        xs_chain = [v[0] for m in sc_z.meshes for v in m.verts]
        min_x, max_x = min(xs_chain), max(xs_chain)
        p_start, p_end = arcs[0].points[0], arcs[0].points[-1]
        self.assertAlmostEqual(min(p_start[0], p_end[0]), min_x, places=2)
        self.assertAlmostEqual(max(p_start[0], p_end[0]), max_x, places=2)

        # Panel 3 (W): 4 pinched balloon spheres + 4 latitude circles + 1 closed loop meeting at origin
        sc_w = realize_panel_scene(ir, ir.figures[0].panels[3])
        self.assertEqual(len(sc_w.meshes), 4)
        for bm in sc_w.meshes:
            min_origin_d = min((v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5 for v in bm.verts)
            self.assertLess(min_origin_d, 1e-4, "Pinched balloon sphere must meet wedge point (0,0,0)")
        self.assertEqual(len(sc_w.curves), 5)
        loops = [c for c in sc_w.curves if "wedge_loop" in c.tags]
        self.assertEqual(len(loops), 1)
        self.assertTrue(loops[0].closed)
        min_loop_origin = min((p[0] ** 2 + p[1] ** 2 + p[2] ** 2) ** 0.5 for p in loops[0].points)
        self.assertLess(min_loop_origin, 1e-4, "Hanging S^1 loop must pass through wedge point (0,0,0)")

        # Render both hatcher_bw and modern_shaded: check frameless layout, captions, and X -> Y <- Z -> W arrows
        for preset in ("hatcher_bw", "modern_shaded"):
            rfig = render_ir_figure(ir, style_override=preset)
            self.assertFalse(rfig.show_frames)
            self.assertEqual([p.caption_latex for p in rfig.panels], ["$X$", "$Y$", "$Z$", "$W$"])
            self.assertEqual(len(rfig.arrows), 3)
            # Arrow 0: X -> Y (rightward)
            self.assertGreater(rfig.arrows[0].x1, rfig.arrows[0].x0 + 10.0)
            # Arrow 1: Z -> Y (leftward!)
            self.assertLess(rfig.arrows[1].x1, rfig.arrows[1].x0 - 10.0)
            # Arrow 2: Z -> W (rightward)
            self.assertGreater(rfig.arrows[2].x1, rfig.arrows[2].x0 + 10.0)
            # Panel 0 (X) renders 4 visible junction circles
            self.assertEqual(len(rfig.panels[0].circles), 4)
            svg = export_svg(rfig, use_tex=False)
            ET.fromstring(svg)
            self.assertEqual(svg.count('class="td-arrow"'), 3)
            self.assertEqual(svg.count('class="td-label"'), 4)
            with tempfile.TemporaryDirectory() as tmp:
                tikz = export_tikz(rfig, asset_dir=Path(tmp) / "assets", asset_prefix="case13")
                self.assertIn(r"\begin{tikzpicture}", tikz)
                for cap in ("$X$", "$Y$", "$Z$", "$W$"):
                    self.assertIn(cap, tikz)

    def test_sigma_multi_boundary_and_high_genus_layout_and_topology(self) -> None:
        from collections import defaultdict

        def inspect_mesh(mesh):
            used_v = set()
            edge_count = defaultdict(int)
            adj = defaultdict(set)
            for i0, i1, i2 in mesh.tris:
                used_v.update((i0, i1, i2))
                for u, v in ((i0, i1), (i1, i2), (i2, i0)):
                    e = (u, v) if u < v else (v, u)
                    edge_count[e] += 1
                    adj[u].add(v)
                    adj[v].add(u)
            chi = len(used_v) - len(edge_count) + len(mesh.tris)
            seen = set()
            comps = 0
            for v in used_v:
                if v not in seen:
                    comps += 1
                    st = [v]
                    while st:
                        cur = st.pop()
                        if cur not in seen:
                            seen.add(cur)
                            st.extend(adj[cur] - seen)
            badj = defaultdict(list)
            for (u, v), c in edge_count.items():
                if c == 1:
                    badj[u].append(v)
                    badj[v].append(u)
            bseen = set()
            bloops = 0
            for v in badj:
                if v not in bseen:
                    bloops += 1
                    st = [v]
                    while st:
                        cur = st.pop()
                        if cur not in bseen:
                            bseen.add(cur)
                            for nb in badj[cur]:
                                if nb not in bseen:
                                    st.append(nb)
            xs = [mesh.verts[v][0] for v in used_v]
            ys = [mesh.verts[v][1] for v in used_v]
            ar = (max(xs) - min(xs)) / max(1e-6, max(ys) - min(ys))
            return comps, bloops, chi, ar

        cases = [
            (0, 3), (0, 4), (0, 6),
            (1, 3), (2, 3), (2, 4), (3, 4),
            (5, 0), (5, 7), (6, 3), (7, 0), (8, 0),
            (10, 3), (11, 7), (12, 4), (12, 9), (14, 7), (16, 2), (20, 3),
        ]
        for g, b in cases:
            with self.subTest(g=g, b=b):
                src = f"\\begin{{topodraw}}\nS \\coloneqq \\Sigma_{{{g},{b}}} \\\\\n\\Render(S)\n\\end{{topodraw}}"
                _, _, ir = compile_source(src)
                sc = realize_panel_scene(ir, ir.figures[0].panels[0])
                self.assertEqual(len(sc.meshes), 1)
                m = sc.meshes[0]
                comps, bloops, chi, ar = inspect_mesh(m)
                self.assertEqual(comps, 1, f"Sigma({g},{b}) must be connected")
                self.assertEqual(bloops, b, f"Sigma({g},{b}) must have exactly {b} mesh boundary rims")
                self.assertEqual(chi, 2 - 2 * g - b, f"Sigma({g},{b}) must preserve exact Euler characteristic")
                self.assertEqual(len(m.boundary_loops), b)
                self.assertEqual(len(m.cuff_loops), b)
                if g >= 5:
                    # Compact 2D layout prevents high-genus surfaces from turning into a skinny stick
                    self.assertLessEqual(ar, 2.35, f"Sigma({g},{b}) aspect ratio too elongated (AR={ar:.2f})")
                    self.assertGreaterEqual(ar, 0.75, f"Sigma({g},{b}) aspect ratio too narrow (AR={ar:.2f})")

        # Verify curves, Dehn twists, cuffs, and functional alias \Sigma(g,b) render cleanly across presets
        curve_src = r"""
        \begin{topodraw}
          S &\coloneqq \Sigma(6, 3) \\
          \alpha &\coloneqq \Meridian(S, 1) \\
          \beta &\coloneqq \Longitude(S, 1) \\
          \gamma &\coloneqq \Geodesic(\Dehn_{\alpha}(\beta)) \\
          \delta_1 &\coloneqq \Cuff(S, 1) \\
          \delta_2 &\coloneqq \Cuff(S, 2) \\
          \delta_3 &\coloneqq \Cuff(S, 3) \\
          &\Render[role=context](S) \\
          &\Render[role=auxiliary](\alpha, \delta_1, \delta_2, \delta_3) \\
          &\Render[role=emphasis](\gamma)
        \end{topodraw}
        """
        for preset in ("modern_shaded", "hatcher_bw"):
            svg = render_source_to_svg(curve_src, style_override=preset, use_tex=False)
            ET.fromstring(svg)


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
            self.assertEqual(len(cached), 13)


if __name__ == "__main__":
    unittest.main()
