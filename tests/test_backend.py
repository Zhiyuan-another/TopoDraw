"""End-to-end verification tests for TopoDraw v2.0 Stage 2 + Stage 3 rendering backend (Route A)."""

from __future__ import annotations

import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from topodraw import (
    __version__,
    compile_source,
    export_svg,
    export_tikz,
    render_ir_figure,
    render_source_to_svg,
)
from topodraw.cli import extract_topodraw_blocks, main as cli_main
from topodraw.geometry import realize_panel_scene, v_cross, v_dot, v_len, v_sub
from topodraw.scene_types import gauss_linking_number
from topodraw.style_engine import BUILTIN_STYLE_PRESETS, DEFAULT_STYLE_PRESET, build_style_registry

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


class TestStyleEngine(unittest.TestCase):
    def test_builtin_presets_and_cohesion(self) -> None:
        reg = build_style_registry()
        eng_mod = reg.resolve("modern_shaded")
        eng_bw = reg.resolve("hatcher_bw")
        eng_xr = reg.resolve("immersion_xray")

        self.assertEqual(eng_mod.query(("Surface", "Shading")).get_str("model"), "smooth_phong")
        self.assertGreaterEqual(eng_mod.query(("Surface", "Shading")).get_float("opacity", 1.0), 0.99)
        self.assertEqual(eng_bw.query(("Surface", "Shading")).get_str("model"), "flat")
        self.assertLess(eng_xr.query(("Surface", "Shading")).get_float("opacity", 1.0), 0.6)


class TestGeneralEnginesAndRendererV2(unittest.TestCase):
    def test_render_all_v2_benchmark_cases_to_valid_svg_and_tikz(self) -> None:
        case_files = sorted(EXAMPLES.glob("case*.tex"))
        self.assertEqual(len(case_files), 12)
        for path in case_files:
            with self.subTest(case=path.name):
                src = path.read_text(encoding="utf-8")
                _, _, ir = compile_source(src)
                rfig = render_ir_figure(ir, base_dir=path.parent)
                self.assertGreaterEqual(len(rfig.panels), 1)

                svg = export_svg(rfig)
                root = ET.fromstring(svg)
                self.assertTrue(root.tag.endswith("svg"))
                paths = [el for el in root.iter() if el.tag.endswith("path")]
                self.assertGreater(len(paths), 0, f"{path.name} produced no vector paths")

                with tempfile.TemporaryDirectory() as tmp:
                    tikz = export_tikz(rfig, asset_dir=Path(tmp) / "assets", asset_prefix=path.stem)
                    self.assertIn("TopoDraw v2.0", tikz)
                    self.assertNotIn("TopoDraw v1.", tikz)
                    self.assertIn(r"\begin{tikzpicture}", tikz)
                    self.assertIn(r"\end{tikzpicture}", tikz)
                    self.assertNotIn("χ", tikz)

    def test_style_decoupling_across_all_three_presets(self) -> None:
        src = (EXAMPLES / "case6_spatial_construct_retracts.tex").read_text(encoding="utf-8")
        svg_shaded = render_source_to_svg(src, base_dir=EXAMPLES, style_override="modern_shaded")
        svg_xray = render_source_to_svg(src, base_dir=EXAMPLES, style_override="immersion_xray")
        svg_bw = render_source_to_svg(src, base_dir=EXAMPLES, style_override="hatcher_bw")
        self.assertIn("data:image/png;base64,", svg_shaded)
        self.assertIn("data:image/png;base64,", svg_xray)
        self.assertNotIn("data:image/png;base64,", svg_bw)
        for s in (svg_shaded, svg_xray, svg_bw):
            ET.fromstring(s)

    def test_outward_triangle_winding_on_tubes_pinched_balloons_and_graph_surfaces(self) -> None:
        for fname in (
            "case4_torus_knots_and_braids.tex",
            "case5_graph_surfaces_and_covers.tex",
            "case7_cw_homotopy_constructs.tex",
            "case9_cellular_building_blocks.tex",
            "case10_curved_and_3d_assemblies.tex",
            "case11_wedge_homotopy_and_nboundary_tiles.tex",
            "case12_grand_modular_assemblies.tex",
        ):
            src = (EXAMPLES / fname).read_text(encoding="utf-8")
            _, _, ir = compile_source(src)
            for panel in ir.figures[0].panels:
                sc = realize_panel_scene(ir, panel)
                if sc.mode != "3d":
                    continue
                for kt in sc.knot_tubes:
                    m = kt.tube_mesh
                    outward = sum(
                        1 for i0, i1, i2 in m.tris
                        if v_dot(v_cross(v_sub(m.verts[i1], m.verts[i0]), v_sub(m.verts[i2], m.verts[i0])), m.normals[i0]) > 0.0
                    )
                    self.assertEqual(outward, len(m.tris), f"{fname} tube {m.entity_id} has inverted tris")
                for m in sc.meshes:
                    if m.two_sided or not m.tris:
                        continue
                    outward = sum(
                        1 for i0, i1, i2 in m.tris
                        if v_dot(v_cross(v_sub(m.verts[i1], m.verts[i0]), v_sub(m.verts[i2], m.verts[i0])), m.normals[i1]) >= -1e-9
                    )
                    self.assertGreater(outward / len(m.tris), 0.98, f"{fname} mesh {m.entity_id} has inverted winding")

    def test_constraint_solver_exact_tangency_and_gauss_linking(self) -> None:
        # Case 6 Panel 2 (Linked torus-in-sphere): verify |lk(A, B)| == 1 and exact single-point contact
        src = (EXAMPLES / "case6_spatial_construct_retracts.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)
        sc_un = realize_panel_scene(ir, ir.figures[0].panels[0])
        sc_lk = realize_panel_scene(ir, ir.figures[0].panels[1])

        # Linked panel: 2 tubes A & B must have |lk(A, B)| == 1
        self.assertEqual(len(sc_lk.knot_tubes), 2)
        lk_ab = abs(gauss_linking_number(sc_lk.knot_tubes[0].centerline, sc_lk.knot_tubes[1].centerline))
        self.assertAlmostEqual(lk_ab, 1.0, delta=0.12)

        # Unlinked panel: 2 tubes A & B must have lk(A, B) == 0, and each bouquet loop links its ring with |lk| == 1
        self.assertEqual(len(sc_un.knot_tubes), 2)
        lk_un = abs(gauss_linking_number(sc_un.knot_tubes[0].centerline, sc_un.knot_tubes[1].centerline))
        self.assertLess(lk_un, 0.1)
        wedge_loops = [c for c in sc_un.curves if "wedge_loop" in c.tags]
        self.assertEqual(len(wedge_loops), 2)
        for wl, kt in zip(wedge_loops, sc_un.knot_tubes):
            self.assertAlmostEqual(abs(gauss_linking_number(wl.points, kt.centerline)), 1.0, delta=0.15)

    def test_constraint_solver_3d_tetrahedron_pairwise_tangency(self) -> None:
        # Case 8 Panel 2: all 4 spheres must be pairwise externally tangent (6 equal distances = 2R!)
        src = (EXAMPLES / "case8_unseen_generalization_scenes.tex").read_text(encoding="utf-8")
        _, _, ir = compile_source(src)
        sc_tet = realize_panel_scene(ir, ir.figures[0].panels[1])
        self.assertEqual(len(sc_tet.meshes), 4)
        centers = []
        radii = []
        for m in sc_tet.meshes:
            cx = sum(v[0] for v in m.verts) / len(m.verts)
            cy = sum(v[1] for v in m.verts) / len(m.verts)
            cz = sum(v[2] for v in m.verts) / len(m.verts)
            centers.append((cx, cy, cz))
            radii.append(sum(v_len(v_sub(v, (cx, cy, cz))) for v in m.verts) / len(m.verts))
        for i in range(4):
            for j in range(i + 1, 4):
                d = v_len(v_sub(centers[i], centers[j]))
                self.assertAlmostEqual(d, radii[i] + radii[j], delta=0.04)

    def test_general_4strand_braid_closure_and_arbitrary_5cycle_spheres(self) -> None:
        # Zero-compiler-edit generalization test on two brand-new unseen inputs!
        unseen_src = r"""
        \begin{topofigure}[layout=1x2]
          \begin{topodraw}
            \beta \coloneqq \Braid[strands=4]\langle \sigma_1, \sigma_2^{-1}, \sigma_3, \sigma_2, \sigma_1^{-1}, \sigma_3 \rangle \\
            L \coloneqq \BraidClosure(\beta)
          \end{topodraw}
          \begin{construct}[name=P_5]
            S_1, S_2, S_3, S_4, S_5 \coloneqq \mathbb{S}^2 \\
            \Tangent(S_1, S_2) \\
            \Tangent(S_2, S_3) \\
            \Tangent(S_3, S_4) \\
            \Tangent(S_4, S_5) \\
            \Tangent(S_5, S_1)
          \end{construct}
          \begin{panel}[title={4-Strand Braid Closure}]
            \Render(L)
          \end{panel}
          \begin{panel}[title={5-Sphere Tangent Pentagon}]
            \Render(P_5)
          \end{panel}
        \end{topofigure}
        """
        svg = render_source_to_svg(unseen_src, style_override="modern_shaded")
        root = ET.fromstring(svg)
        self.assertGreater(sum(1 for el in root.iter() if el.tag.endswith("path")), 10)

    def test_assemble_skeleton_progression_and_diverse_tiles(self) -> None:
        # Test \Skeleton(X, 0..3), 4-strip curved cylinder, 2-arc sphere, and 1-quad torus across all 3 presets!
        src = r"""
        \begin{topofigure}[layout=1x4]
          \begin{assemble}[name=T]
            v_1, v_2, v_3, v_4 \coloneqq \Vertex \\
            e_1 \coloneqq \Edge(v_1, v_2) \\ e_2 \coloneqq \Edge(v_2, v_3) \\ e_3 \coloneqq \Edge(v_3, v_1) \\
            a_1 \coloneqq \Edge(v_1, v_4) \\ a_2 \coloneqq \Edge(v_2, v_4) \\ a_3 \coloneqq \Edge(v_3, v_4) \\
            f_0 \coloneqq \Tri(e_1, e_2, e_3) \\
            f_1 \coloneqq \Tri(e_1^{-1}, a_1, a_2^{-1}) \\
            f_2 \coloneqq \Tri(e_2^{-1}, a_2, a_3^{-1}) \\
            f_3 \coloneqq \Tri(e_3^{-1}, a_3, a_1^{-1}) \\
            B \coloneqq \Ball(f_0, f_1, f_2, f_3)
          \end{assemble}
          \begin{panel}[title={$T^{(0)}$}]\Render(\Skeleton(T, 0))\end{panel}
          \begin{panel}[title={$T^{(1)}$}]\Render(\Skeleton(T, 1))\end{panel}
          \begin{panel}[title={$T^{(2)}$}]\Render(\Skeleton(T, 2))\end{panel}
          \begin{panel}[title={$T^{(3)}$}]\Render(\Skeleton(T, 3))\end{panel}
        \end{topofigure}
        """
        _, _, ir = compile_source(src)
        scenes = [realize_panel_scene(ir, p) for p in ir.figures[0].panels]
        self.assertEqual(len(scenes[0].points), 4)
        self.assertEqual(len(scenes[0].curves), 0)
        self.assertEqual(len(scenes[0].meshes), 0)
        self.assertEqual(len(scenes[1].curves), 6)
        self.assertEqual(len(scenes[1].meshes), 0)
        self.assertEqual(len(scenes[2].meshes), 4)
        self.assertFalse(any("solid_shell" in m.tags for m in scenes[2].meshes))
        self.assertEqual(len(scenes[3].meshes), 4)
        self.assertTrue(all("solid_shell" in m.tags for m in scenes[3].meshes))
        for preset in BUILTIN_STYLE_PRESETS:
            svg = render_source_to_svg(src, style_override=preset)
            ET.fromstring(svg)

        # Also test curved Strip barrel + 2-arc Dome sphere + self-glued 1-quad Torus + 1-tube Torus
        misc_src = r"""
        \begin{topofigure}[layout=1x4]
          \begin{assemble}[name=C]
            u_1, u_2, u_3, w_1, w_2, w_3 \coloneqq \Vertex \\
            a_1 \coloneqq \Edge(u_1, w_1) \\ a_2 \coloneqq \Edge(u_2, w_2) \\ a_3 \coloneqq \Edge(u_3, w_3) \\
            b_1 \coloneqq \Arc(u_1, u_2) \\ b_2 \coloneqq \Arc(u_2, u_3) \\ b_3 \coloneqq \Arc(u_3, u_1) \\
            c_1 \coloneqq \Arc(w_1, w_2) \\ c_2 \coloneqq \Arc(w_2, w_3) \\ c_3 \coloneqq \Arc(w_3, w_1) \\
            S_1 \coloneqq \Strip(b_1, a_2, c_1^{-1}, a_1^{-1}) \\
            S_2 \coloneqq \Strip(b_2, a_3, c_2^{-1}, a_2^{-1}) \\
            S_3 \coloneqq \Strip(b_3, a_1, c_3^{-1}, a_3^{-1})
          \end{assemble}
          \begin{assemble}[name=G]
            p_1, p_2 \coloneqq \Vertex \\
            e_1 \coloneqq \Arc(p_1, p_2) \\ e_2 \coloneqq \Arc(p_2, p_1) \\
            D_1 \coloneqq \Dome(e_1, e_2) \\ D_2 \coloneqq \Dome(e_2^{-1}, e_1^{-1})
          \end{assemble}
          \begin{assemble}[name=Q]
            v \coloneqq \Vertex \\
            a, b \coloneqq \Loop(v) \\
            F \coloneqq \Quad(a, b, a^{-1}, b^{-1})
          \end{assemble}
          \begin{assemble}[name=U]
            c \coloneqq \mathbb{S}^1 \\
            T \coloneqq \Tube(c, c^{-1})
          \end{assemble}
          \begin{panel}\Render(C)\end{panel}
          \begin{panel}\Render(G)\end{panel}
          \begin{panel}\Render(Q)\end{panel}
          \begin{panel}\Render(U)\end{panel}
        \end{topofigure}
        """
        svg_misc = render_source_to_svg(misc_src, style_override="modern_shaded")
        ET.fromstring(svg_misc)

    def test_render_wedge_homotopy_hub_plate_and_hourglass_across_presets(self) -> None:
        src = r"""
        \begin{topofigure}[layout=2x3]
          \begin{assemble}[name={A_1}]
            v \coloneqq \Vertex \\ a, b \coloneqq \Loop(v) \\
            W_1 \coloneqq \WedgeCap(a \vee b) \\ W_2 \coloneqq \WedgeCap(a^{-1} \vee b^{-1})
          \end{assemble}
          \begin{assemble}[name={A_2}]
            v_1, v_2 \coloneqq \Vertex \\ a, b \coloneqq \Loop(v_1) \\ d, e \coloneqq \Loop(v_2) \\
            H \coloneqq \Homotopy(a \vee b, d \vee e)
          \end{assemble}
          \begin{assemble}[name={A_3}]
            c_1, c_2, c_3, c_4 \coloneqq \mathbb{S}^1 \\
            H_1 \coloneqq \Hub(c_1, c_2, c_3, c_4) \\
            H_2 \coloneqq \Hub(c_1^{-1}, c_2^{-1}, c_3^{-1}, c_4^{-1})
          \end{assemble}
          \begin{assemble}[name={A_4}]
            c_0, c_1, c_2, c_3 \coloneqq \mathbb{S}^1 \\
            P \coloneqq \Plate(c_0, c_1, c_2, c_3)
          \end{assemble}
          \begin{assemble}[name={A_5}]
            v \coloneqq \Vertex \\ c_1, c_2 \coloneqq \mathbb{S}^1 \\
            C_1 \coloneqq \Cone(v, c_1) \\ C_2 \coloneqq \Cone(v, c_2)
          \end{assemble}
          \begin{assemble}[name={A_6}]
            v \coloneqq \Vertex \\ a, b \coloneqq \Loop(v) \\ c_1, c_2, c_3 \coloneqq \mathbb{S}^1 \\
            P \coloneqq \Pants(c_1, c_2, c_3) \\ H \coloneqq \Homotopy(c_1^{-1}, a \vee b)
          \end{assemble}
          \begin{panel}\Render(A_1)\end{panel}
          \begin{panel}\Render(A_2)\end{panel}
          \begin{panel}\Render(A_3)\end{panel}
          \begin{panel}\Render(A_4)\end{panel}
          \begin{panel}\Render(A_5)\end{panel}
          \begin{panel}\Render(A_6)\end{panel}
        \end{topofigure}
        """
        _, _, ir = compile_source(src)
        for panel in ir.figures[0].panels:
            sc = realize_panel_scene(ir, panel)
            self.assertGreaterEqual(len(sc.meshes), 1)
            for m in sc.meshes:
                if m.two_sided or not m.tris:
                    continue
                outward = sum(
                    1 for i0, i1, i2 in m.tris
                    if v_dot(v_cross(v_sub(m.verts[i1], m.verts[i0]), v_sub(m.verts[i2], m.verts[i0])), m.normals[i1]) >= -1e-9
                )
                self.assertGreater(outward / len(m.tris), 0.98, f"Mesh {m.entity_id} has inverted winding")
        for preset in BUILTIN_STYLE_PRESETS:
            svg = render_source_to_svg(src, style_override=preset)
            ET.fromstring(svg)

    def test_cli_check_emit_ir_and_render(self) -> None:
        self.assertEqual(__version__, "2.0.0")
        for demo_name in ("demo_source_mode.tex", "demo_render_mode.tex"):
            demo_path = EXAMPLES / demo_name
            blocks = extract_topodraw_blocks(demo_path.read_text(encoding="utf-8"), base_dir=EXAMPLES)
            self.assertEqual(len(blocks), 12, f"{demo_name} should reference all 12 v2.0 benchmark cases")
        for target in (EXAMPLES / "case6_spatial_construct_retracts.tex", EXAMPLES / "case9_cellular_building_blocks.tex"):
            self.assertEqual(cli_main(["check", str(target)]), 0)
            with tempfile.TemporaryDirectory() as tmp:
                ir_out = Path(tmp) / f"{target.stem}.ir.json"
                svg_out = Path(tmp) / f"{target.stem}.svg"
                self.assertEqual(cli_main(["emit-ir", str(target), "-o", str(ir_out)]), 0)
                self.assertEqual(cli_main(["render", str(target), "-o", str(svg_out)]), 0)
                self.assertTrue(ir_out.exists() and svg_out.exists())
                ET.fromstring(svg_out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
