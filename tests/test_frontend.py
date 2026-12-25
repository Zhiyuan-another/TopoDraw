"""End-to-end verification tests for TopoDraw v2.0 Python + Lark front-end (Route A)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from topodraw import TopoDrawError, compile_source, parse_style
from topodraw.ast_nodes import SymbolKey

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
STYLES = ROOT / "topodraw" / "styles"


class TestBenchmarksV2(unittest.TestCase):
    def test_case1_surface_mcg(self) -> None:
        src = (EXAMPLES / "case1_surface_mcg.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        s_rec = check.symbols[SymbolKey("S")]
        self.assertEqual(s_rec.kind, "OrientableSurface")
        self.assertEqual(s_rec.euler_char, -3)
        self.assertEqual(s_rec.boundary_count, 1)

        s3_rec = check.symbols[SymbolKey("S", "3")]
        self.assertEqual(s3_rec.kind, "OrientableSurface")
        self.assertEqual(s3_rec.genus_or_crosscaps, 3)
        self.assertEqual(s3_rec.euler_char, -4)

        geo_twists = {
            c.dehn_thurston[0].twist_t
            for c in ir.entities.values()
            if c.kind == "CurveOnSurface" and c.relax_flow == "geodesic"
        }
        self.assertEqual(geo_twists, {1, 2, 3})
        parsed_json = json.loads(ir.to_json())
        self.assertEqual(parsed_json["ir_version"], "2.0")

    def test_case2_torus_geodesic_lattices(self) -> None:
        src = (EXAMPLES / "case2_torus_geodesic_lattices.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertEqual(check.symbols[SymbolKey("\\mathcal{T}", "1")].metadata["V"], 18)
        self.assertEqual(check.symbols[SymbolKey("\\mathcal{T}", "2")].metadata["V"], 32)
        self.assertEqual(check.symbols[SymbolKey("\\mathcal{T}", "3")].metadata["V"], 15)

        geo_tris = [t for t in ir.entities.values() if t.kind == "Triangulation" and t.relax_mode == "geodesic"]
        self.assertEqual(len(geo_tris), 3)
        for t in geo_tris:
            n_v = len(t.mesh.vertices)
            out_deg = [0] * n_v
            for he in t.mesh.half_edges:
                self.assertIsNotNone(he.twin)
                out_deg[he.origin] += 1
            self.assertTrue(all(d == 6 for d in out_deg))

    def test_case3_immersions_and_polygons(self) -> None:
        src = (EXAMPLES / "case3_immersions_and_polygons.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertFalse(check.symbols[SymbolKey("K")].orientable)
        self.assertEqual(check.symbols[SymbolKey("K")].euler_char, 0)
        self.assertEqual(check.symbols[SymbolKey("P")].euler_char, 1)
        self.assertEqual(check.symbols[SymbolKey("D")].genus_or_crosscaps, 3)
        self.assertEqual(check.symbols[SymbolKey("H")].genus_or_crosscaps, 2)
        self.assertTrue(check.symbols[SymbolKey("H")].orientable)

        reals = [e for e in ir.entities.values() if e.kind == "Realization"]
        self.assertEqual({r.template_id for r in reals}, {"klein_figure8", "rp2_boys"})

    def test_case4_torus_knots_and_braids(self) -> None:
        src = (EXAMPLES / "case4_torus_knots_and_braids.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertEqual(check.symbols[SymbolKey("\\gamma", "3,4")].kind, "TwoSidedCurve")
        self.assertEqual(check.symbols[SymbolKey("\\beta", "1")].kind, "Braid")
        self.assertEqual(check.symbols[SymbolKey("L", "text:bor")].kind, "Link")
        self.assertEqual(check.symbols[SymbolKey("L", "text:bor")].metadata["components"], 3)
        self.assertEqual(check.symbols[SymbolKey("K", "text:sq")].kind, "Knot")

        kls = [e for e in ir.entities.values() if e.kind == "KnotLink"]
        self.assertIn("braid_closure", {k.family for k in kls})
        self.assertIn("composite_knot", {k.family for k in kls})

    def test_case5_graph_surfaces_and_covers(self) -> None:
        src = (EXAMPLES / "case5_graph_surfaces_and_covers.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        # K_4: |V|=4, |E|=6 -> genus g = 6 - 4 + 1 = 3, chi = -4
        s_tet = check.symbols[SymbolKey("S", "text:tet")]
        self.assertEqual(s_tet.genus_or_crosscaps, 3)
        self.assertEqual(s_tet.euler_char, -4)

        # 5-sheeted cyclic cover over 3-loop bouquet: |V|=5, |E|=15 -> g = 11, chi = -20 (Riemann-Hurwitz)
        s_cov = check.symbols[SymbolKey("\\widetilde{S}", "11")]
        self.assertEqual(s_cov.genus_or_crosscaps, 11)
        self.assertEqual(s_cov.euler_char, -20)

        # Cube graph Q_3: |V|=8, |E|=12 -> g = 5, chi = -8
        s_cube = check.symbols[SymbolKey("S", "text:cube")]
        self.assertEqual(s_cube.genus_or_crosscaps, 5)
        self.assertEqual(s_cube.euler_char, -8)

        surfs = [e for e in ir.entities.values() if e.kind == "Surface"]
        self.assertTrue(all(s.repr_format == "HandleGraph" for s in surfs))

    def test_case6_spatial_construct_retracts(self) -> None:
        src = (EXAMPLES / "case6_spatial_construct_retracts.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        r_un = check.symbols[SymbolKey("R", "text:un")]
        r_lk = check.symbols[SymbolKey("R", "text:lk")]
        self.assertEqual(r_un.kind, "Assembly")
        self.assertEqual(r_lk.kind, "Assembly")
        self.assertEqual(r_un.metadata["member_count"], 7)
        self.assertEqual(r_lk.metadata["member_count"], 5)

        asms = [e for e in ir.entities.values() if e.kind == "ConstraintAssembly"]
        self.assertEqual(len(asms), 2)
        # Zero 3D coordinates anywhere in TIR JSON!
        ir_text = ir.to_json()
        self.assertNotIn("center", ir_text)
        self.assertNotIn("radius", ir_text)

    def test_case7_cw_homotopy_constructs(self) -> None:
        src = (EXAMPLES / "case7_cw_homotopy_constructs.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        for name in ("X", "Y", "Z", "W"):
            self.assertEqual(check.symbols[SymbolKey(name)].kind, "Assembly")
        self.assertEqual(len(ir.figures[0].panels), 4)
        self.assertEqual(len(ir.figures[0].arrows), 3)
        self.assertFalse(ir.figures[0].show_frames)

    def test_case8_unseen_generalization_scenes(self) -> None:
        src = (EXAMPLES / "case8_unseen_generalization_scenes.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)
        self.assertEqual(check.symbols[SymbolKey("H")].kind, "Assembly")
        self.assertEqual(check.symbols[SymbolKey("K", "4")].kind, "Assembly")
        self.assertEqual(check.symbols[SymbolKey("R", "3")].kind, "Assembly")
        self.assertEqual(len(ir.figures[0].panels), 3)

    def test_case9_cellular_building_blocks(self) -> None:
        src = (EXAMPLES / "case9_cellular_building_blocks.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        bip = check.symbols[SymbolKey("K", "text:bip")]
        self.assertEqual(bip.kind, "CellComplex")
        self.assertEqual(bip.dim, 3)
        self.assertTrue(bip.orientable)
        self.assertEqual(bip.euler_char, 1)
        self.assertEqual(bip.metadata["f_vector"], [5, 9, 7, 2])

        dome = check.symbols[SymbolKey("K", "text:dome")]
        self.assertEqual(dome.dim, 2)
        self.assertEqual(dome.euler_char, 2)
        self.assertTrue(dome.closed)

        sad = check.symbols[SymbolKey("K", "text:sad")]
        self.assertEqual(sad.dim, 2)
        self.assertEqual(sad.euler_char, 1)
        self.assertFalse(sad.closed)

        hat = check.symbols[SymbolKey("K", "text:hat")]
        self.assertEqual(hat.dim, 2)
        self.assertEqual(hat.euler_char, 1)

        # Verify Zero-3D TIR contract: no coordinates in IR JSON
        ir_text = ir.to_json()
        self.assertNotIn("center", ir_text)
        self.assertNotIn("radius", ir_text)

    def test_case10_curved_and_3d_assemblies(self) -> None:
        src = (EXAMPLES / "case10_curved_and_3d_assemblies.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertEqual(check.symbols[SymbolKey("T", "text:ring")].euler_char, 0)
        self.assertEqual(check.symbols[SymbolKey("T", "text:arch")].euler_char, 0)
        self.assertEqual(check.symbols[SymbolKey("S", "text:pants")].euler_char, -2)
        ice = check.symbols[SymbolKey("K", "text:ice")]
        self.assertEqual(ice.dim, 3)
        self.assertEqual(ice.euler_char, 1)
        self.assertEqual(ice.metadata["f_vector"], [1, 1, 3, 2])

    def test_case11_wedge_homotopy_and_nboundary_tiles(self) -> None:
        src = (EXAMPLES / "case11_wedge_homotopy_and_nboundary_tiles.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        wed = check.symbols[SymbolKey("K", "text:wed")]
        self.assertEqual(wed.euler_char, 0)
        self.assertTrue(wed.orientable)
        self.assertFalse(wed.closed)

        hom = check.symbols[SymbolKey("K", "text:hom")]
        self.assertEqual(hom.euler_char, -1)
        self.assertTrue(hom.orientable)

        hom3 = check.symbols[SymbolKey("K", "text:hom3")]
        self.assertEqual(hom3.euler_char, -2)

        plt = check.symbols[SymbolKey("K", "text:plt")]
        self.assertEqual(plt.euler_char, -1)
        self.assertFalse(plt.closed)

        hub5 = check.symbols[SymbolKey("K", "text:hub5")]
        self.assertEqual(hub5.euler_char, -3)

        hub13 = check.symbols[SymbolKey("K", "text:hub13")]
        self.assertEqual(hub13.euler_char, -3)

        ir_text = ir.to_json()
        self.assertNotIn("center", ir_text)
        self.assertNotIn("radius", ir_text)

    def test_case12_grand_modular_assemblies(self) -> None:
        src = (EXAMPLES / "case12_grand_modular_assemblies.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        cath = check.symbols[SymbolKey("K", "text:cath")]
        self.assertEqual(cath.euler_char, -8)
        self.assertTrue(cath.orientable)
        self.assertTrue(cath.closed)

        coral = check.symbols[SymbolKey("K", "text:coral")]
        self.assertEqual(coral.euler_char, -9)
        self.assertTrue(coral.orientable)
        self.assertFalse(coral.closed)

        cit = check.symbols[SymbolKey("K", "text:cit")]
        self.assertEqual(cit.euler_char, -1)
        self.assertTrue(cit.orientable)
        self.assertTrue(cit.closed)

        ir_text = ir.to_json()
        self.assertNotIn("center", ir_text)
        self.assertNotIn("radius", ir_text)

    def test_vertex_free_wedge_and_cone_shorthands(self) -> None:
        src = r"""
        \begin{topofigure}[layout=1x3]
          \begin{assemble}[name={V_1}]
            B \coloneqq \mathbb{S}^1 \vee \mathbb{S}^1 \\
            W_1 \coloneqq \WedgeCap(B) \\
            W_2 \coloneqq \WedgeCap(B^{-1})
          \end{assemble}
          \begin{assemble}[name={V_2}]
            a, b, c \coloneqq \mathbb{S}^1 \\
            H \coloneqq \Homotopy(a \vee b, c) \\
            C \coloneqq \Cone(c^{-1})
          \end{assemble}
          \begin{assemble}[name={V_3}]
            B_1, B_2 \coloneqq \mathbb{S}^1 \vee \mathbb{S}^1 \\
            H \coloneqq \Homotopy(B_1, B_2)
          \end{assemble}
          \begin{panel}\Render(V_1)\end{panel}
          \begin{panel}\Render(V_2)\end{panel}
          \begin{panel}\Render(V_3)\end{panel}
        \end{topofigure}
        """
        _, chk, _ = compile_source(src)
        self.assertEqual(chk.symbols[SymbolKey("V", "1")].euler_char, 1)
        self.assertTrue(chk.symbols[SymbolKey("V", "1")].closed)
        self.assertEqual(chk.symbols[SymbolKey("V", "2")].euler_char, 0)
        self.assertEqual(chk.symbols[SymbolKey("V", "3")].euler_char, -2)

    def test_new_tile_combinations_and_aliases(self) -> None:
        src = r"""
        \begin{topofigure}[layout=2x3]
          \begin{assemble}[name={P_1}]
            v \coloneqq \Vertex \\
            a, b \coloneqq \Loop(v) \\
            W_1 \coloneqq \WedgeDome(a \vee b) \\
            W_2 \coloneqq \WedgeCap(a^{-1} \vee b^{-1})
          \end{assemble}
          \begin{assemble}[name={P_2}]
            v_1, v_2 \coloneqq \Vertex \\
            a, b \coloneqq \Loop(v_1) \\
            d, e \coloneqq \Loop(v_2) \\
            H \coloneqq \PinchTube(a \vee b, d \vee e)
          \end{assemble}
          \begin{assemble}[name={P_3}]
            c_1, c_2, c_3, c_4 \coloneqq \mathbb{S}^1 \\
            H_1 \coloneqq \Patch(c_1, c_2, c_3, c_4) \\
            H_2 \coloneqq \Hub(c_1^{-1}, c_2^{-1}, c_3^{-1}, c_4^{-1})
          \end{assemble}
          \begin{assemble}[name={P_4}]
            c_0, c_1, c_2, c_3 \coloneqq \mathbb{S}^1 \\
            P \coloneqq \Plate(c_0, c_1, c_2, c_3)
          \end{assemble}
          \begin{assemble}[name={P_5}]
            v \coloneqq \Vertex \\
            c_1, c_2 \coloneqq \mathbb{S}^1 \\
            C_1 \coloneqq \Cone(v, c_1) \\
            C_2 \coloneqq \Cone(v, c_2)
          \end{assemble}
          \begin{assemble}[name={P_6}]
            v \coloneqq \Vertex \\
            a, b \coloneqq \Loop(v) \\
            c_1, c_2, c_3 \coloneqq \mathbb{S}^1 \\
            P \coloneqq \Pants(c_1, c_2, c_3) \\
            H \coloneqq \Homotopy(c_1^{-1}, a \vee b)
          \end{assemble}
          \begin{panel}\Render(P_1)\end{panel}
          \begin{panel}\Render(P_2)\end{panel}
          \begin{panel}\Render(P_3)\end{panel}
          \begin{panel}\Render(P_4)\end{panel}
          \begin{panel}\Render(P_5)\end{panel}
          \begin{panel}\Render(P_6)\end{panel}
        \end{topofigure}
        """
        _, chk, _ = compile_source(src)
        self.assertEqual(chk.symbols[SymbolKey("P", "1")].euler_char, 1)
        self.assertTrue(chk.symbols[SymbolKey("P", "1")].closed)
        self.assertEqual(chk.symbols[SymbolKey("P", "2")].euler_char, -2)
        self.assertEqual(chk.symbols[SymbolKey("P", "3")].euler_char, -4)
        self.assertTrue(chk.symbols[SymbolKey("P", "3")].closed)
        self.assertEqual(chk.symbols[SymbolKey("P", "4")].euler_char, -2)
        self.assertEqual(chk.symbols[SymbolKey("P", "5")].euler_char, 1)
        self.assertEqual(chk.symbols[SymbolKey("P", "6")].euler_char, -2)

    def test_assemble_self_glued_orientable_torus_and_solid_torus(self) -> None:
        # 1-vertex, 2-loop, 1-quad CW Torus + 1-tube solid torus
        src = r"""
        \begin{topofigure}[layout=1x2]
          \begin{assemble}[name={T_1}]
            v \coloneqq \Vertex \\
            a, b \coloneqq \Loop(v) \\
            f \coloneqq \Quad(a, b, a^{-1}, b^{-1})
          \end{assemble}
          \begin{assemble}[name={V_1}]
            c_1, c_2 \coloneqq \mathbb{S}^1 \\
            A \coloneqq \Cylinder(c_1, c_2^{-1}) \\
            B \coloneqq \Cylinder(c_2, c_1^{-1}) \\
            W \coloneqq \Solid(A, B)
          \end{assemble}
          \begin{panel}\Render(T_1)\end{panel}
          \begin{panel}\Render(V_1)\end{panel}
        \end{topofigure}
        """
        _, chk, ir = compile_source(src)
        self.assertEqual(chk.symbols[SymbolKey("T", "1")].euler_char, 0)
        self.assertTrue(chk.symbols[SymbolKey("T", "1")].orientable)
        self.assertEqual(chk.symbols[SymbolKey("V", "1")].dim, 3)
        self.assertEqual(chk.symbols[SymbolKey("V", "1")].euler_char, 0)

    def test_non_cyclic_covering_permutation_generalization(self) -> None:
        # Irregular 3-sheeted covering with non-cyclic transposition perm={2,1,3} on a 2-edge graph
        src = r"""
        \begin{topodraw}
          G \coloneqq \Graph\langle (1,2), (2,1), (1,1) \rangle \\
          H \coloneqq \CoveringGraph[sheets=3, perm={2,3,1}](G, 3) \\
          S \coloneqq \Thickening(H)
        \end{topodraw}
        """
        _, chk, ir = compile_source(src)
        # Base G: |V|=2, |E|=3 -> g=2; 3-sheeted connected cover: |V|=6, |E|=9 -> g = 9-6+1 = 4 = 1 + 3*(2-1)
        self.assertEqual(chk.symbols[SymbolKey("S")].genus_or_crosscaps, 4)
        self.assertEqual(chk.symbols[SymbolKey("S")].euler_char, -6)


class TestStaticDiagnosticsV2(unittest.TestCase):
    def _assert_error(self, source: str, expected_code: str) -> None:
        with self.assertRaises(TopoDrawError) as ctx:
            compile_source(source)
        self.assertEqual(ctx.exception.code, expected_code, f"Got {ctx.exception}")

    def test_e101_bare_backslash(self) -> None:
        self._assert_error(r"\begin{topodraw} U \coloneqq \mathbb{R}^3 \ K \end{topodraw}", "E101")

    def test_e102_unbraced_multi_char_script(self) -> None:
        self._assert_error(r"\begin{topodraw} a_10 \coloneqq \mathbb{S}^1 \end{topodraw}", "E102")

    def test_e103_double_superscript(self) -> None:
        self._assert_error(
            r"\begin{topodraw} S \coloneqq \Sigma_2 \\ a \coloneqq \Meridian(S, 1) \\ b \coloneqq a'^2 \end{topodraw}",
            "E103",
        )

    def test_e104_unsupported_dehn_shorthand(self) -> None:
        self._assert_error(
            r"\begin{topodraw} S \coloneqq \Sigma_2 \\ \alpha \coloneqq \Meridian(S, 1) \\ \beta \coloneqq \Longitude(S, 1) \\ \gamma \coloneqq T_{\alpha}(\beta) \end{topodraw}",
            "E104",
        )

    def test_e201_one_sided_dehn_axis(self) -> None:
        self._assert_error(
            r"\begin{topodraw} M \coloneqq \MobiusBand \\ c \coloneqq \Core(M) \\ \gamma \coloneqq \Dehn_{c}(c) \end{topodraw}",
            "E201",
        )

    def test_e202_ambient_mismatch(self) -> None:
        self._assert_error(
            r"\begin{topodraw} S_1 \coloneqq \Sigma_2 \\ S_2 \coloneqq \Sigma_2 \\ \alpha \coloneqq \Meridian(S_1, 1) \\ \beta \coloneqq \Longitude(S_2, 1) \\ \gamma \coloneqq \Dehn_{\alpha}(\beta) \end{topodraw}",
            "E202",
        )

    def test_e203_non_embeddable_closed_surface(self) -> None:
        self._assert_error(r"\begin{topodraw} K \coloneqq \Embed(\KleinBottle, \mathbb{R}^3) \end{topodraw}", "E203")

    def test_e204_complement_of_abstract_manifold(self) -> None:
        self._assert_error(r"\begin{topodraw} U \coloneqq \mathbb{R}^3 \setminus \KleinBottle \end{topodraw}", "E204")

    def test_e205_connected_sum_mismatch(self) -> None:
        self._assert_error(r"\begin{topodraw} X \coloneqq \mathbb{S}^1 \conn \mathbb{T}^2 \end{topodraw}", "E205")

    def test_e208_invalid_polygon_word(self) -> None:
        self._assert_error(r"\begin{topodraw} X \coloneqq \Polygon\langle a, a, a, b \rangle \end{topodraw}", "E208")

    def test_e209_degenerate_torus_lattice(self) -> None:
        self._assert_error(r"\begin{topodraw} T \coloneqq \LatticeTriangulate[m=2, n=4](\mathbb{T}^2) \end{topodraw}", "E209")

    def test_e211_braid_generator_out_of_range(self) -> None:
        self._assert_error(r"\begin{topodraw} \beta \coloneqq \Braid[strands=3]\langle \sigma_1, \sigma_3^{-1} \rangle \end{topodraw}", "E211")

    def test_e212_non_coprime_torus_knot(self) -> None:
        self._assert_error(r"\begin{topodraw} K \coloneqq \TorusKnot(2, 4) \end{topodraw}", "E212")

    def test_e214_invalid_covering_permutation_and_disconnected_thickening(self) -> None:
        self._assert_error(
            r"\begin{topodraw} G \coloneqq \Graph\langle (1,1) \rangle \\ H \coloneqq \CoveringGraph[sheets=3, perm={1,1,2}](G, 1) \end{topodraw}",
            "E214",
        )
        # Disconnected covering (identity permutation on 2 sheets) cannot be thickened into one connected surface
        self._assert_error(
            r"\begin{topodraw} G \coloneqq \Graph\langle (1,1) \rangle \\ H \coloneqq \CoveringGraph[sheets=2, perm={1,2}](G, 1) \\ S \coloneqq \Thickening(H) \end{topodraw}",
            "E214",
        )

    def test_e220_cyclic_containment(self) -> None:
        self._assert_error(
            r"\begin{construct}[name=C] A, B \coloneqq \mathbb{S}^2 \\ \Inside(A, B) \\ \Inside(B, A) \end{construct}",
            "E220",
        )

    def test_e221_contradictory_constraint(self) -> None:
        self._assert_error(
            r"\begin{construct}[name=C] A, B \coloneqq \mathbb{S}^2 \\ \Inside(A, B) \\ \Outside(A, B) \end{construct}",
            "E221",
        )

    def test_e222_invalid_constraint_operand_and_scope(self) -> None:
        self._assert_error(
            r"\begin{construct}[name=C] S \coloneqq \mathbb{S}^2 \\ A \coloneqq \mathbb{S}^1 \\ \CoreIn(A, S) \end{construct}",
            "E222",
        )
        self._assert_error(
            r"\begin{topodraw} S \coloneqq \mathbb{S}^2 \\ A \coloneqq \mathbb{S}^1 \\ \Inside(A, S) \end{topodraw}",
            "E222",
        )

    def test_e301_style_leakage(self) -> None:
        self._assert_error(r"\begin{topodraw}[color=blue] S \coloneqq \Sigma_2 \end{topodraw}", "E301")
        self._assert_error(r"\begin{construct}[stroke=red] S \coloneqq \mathbb{S}^2 \end{construct}", "E301")
        self._assert_error(r"\begin{assemble}[color=green] v \coloneqq \Vertex \end{assemble}", "E301")

    def test_e230_non_orientable_assemble_cases(self) -> None:
        # 1. RP^2 self-glued face: Face(a, a)
        self._assert_error(
            r"\begin{assemble}[name=P] v \coloneqq \Vertex \\ a \coloneqq \Loop(v) \\ f \coloneqq \Face(a, a) \end{assemble}",
            "E230",
        )
        # 2. Klein bottle 1-quad: Quad(a, b, a, b^{-1})
        self._assert_error(
            r"\begin{assemble}[name=K] v \coloneqq \Vertex \\ a, b \coloneqq \Loop(v) \\ f \coloneqq \Quad(a, b, a, b^{-1}) \end{assemble}",
            "E230",
        )
        # 3. 3-quad Mobius band (non-orientable 2-coloring cycle w_1 != 0)
        self._assert_error(
            r"""
            \begin{assemble}[name=M]
              u_1, u_2, u_3, w_1, w_2, w_3 \coloneqq \Vertex \\
              a_1 \coloneqq \Edge(u_1, w_1) \\ a_2 \coloneqq \Edge(u_2, w_2) \\ a_3 \coloneqq \Edge(u_3, w_3) \\
              b_1 \coloneqq \Edge(u_1, u_2) \\ c_1 \coloneqq \Edge(w_1, w_2) \\
              b_2 \coloneqq \Edge(u_2, u_3) \\ c_2 \coloneqq \Edge(w_2, w_3) \\
              b_3 \coloneqq \Edge(u_3, w_1) \\ c_3 \coloneqq \Edge(w_3, u_1) \\
              Q_1 \coloneqq \Quad(b_1, a_2, c_1^{-1}, a_1^{-1}) \\
              Q_2 \coloneqq \Quad(b_2, a_3, c_2^{-1}, a_2^{-1}) \\
              Q_3 \coloneqq \Quad(b_3, a_1^{-1}, c_3^{-1}, a_3^{-1})
            \end{assemble}
            """,
            "E230",
        )
        # 4. Non-orientable 2-tube Klein bottle
        self._assert_error(
            r"\begin{assemble}[name=K] c_1, c_2 \coloneqq \mathbb{S}^1 \\ T_1 \coloneqq \Tube(c_1, c_2) \\ T_2 \coloneqq \Tube(c_2^{-1}, c_1) \end{assemble}",
            "E230",
        )
        # 5. Non-orientable pair-of-pants gluing
        self._assert_error(
            r"\begin{assemble}[name=P] c_1, c_2, c_3 \coloneqq \mathbb{S}^1 \\ P_1 \coloneqq \Pants(c_1, c_2, c_3) \\ P_2 \coloneqq \Pants(c_1^{-1}, c_2^{-1}, c_3) \end{assemble}",
            "E230",
        )
        # 6. Non-orientable double WedgeCap gluing (reverses one petal, keeps the other)
        self._assert_error(
            r"\begin{assemble}[name=W] v \coloneqq \Vertex \\ a, b \coloneqq \Loop(v) \\ W_1 \coloneqq \WedgeCap(a \vee b) \\ W_2 \coloneqq \WedgeCap(a^{-1} \vee b) \end{assemble}",
            "E230",
        )
        # 7. Non-orientable 4-cuff Hub gluing
        self._assert_error(
            r"\begin{assemble}[name=H] c_1, c_2, c_3, c_4 \coloneqq \mathbb{S}^1 \\ H_1 \coloneqq \Hub(c_1, c_2, c_3, c_4) \\ H_2 \coloneqq \Hub(c_1^{-1}, c_2^{-1}, c_3^{-1}, c_4) \end{assemble}",
            "E230",
        )

    def test_e231_invalid_cell_boundary_and_scope(self) -> None:
        # Discontinuous edge walk
        self._assert_error(
            r"\begin{assemble}[name=D] v_1, v_2, v_3 \coloneqq \Vertex \\ e_1 \coloneqq \Edge(v_1, v_2) \\ e_2 \coloneqq \Edge(v_3, v_2) \\ e_3 \coloneqq \Edge(v_3, v_1) \\ f \coloneqq \Tri(e_1, e_2, e_3) \end{assemble}",
            "E231",
        )
        # Self-edge using \Edge(v, v) instead of \Loop(v)
        self._assert_error(
            r"\begin{assemble}[name=E] v \coloneqq \Vertex \\ e \coloneqq \Edge(v, v) \end{assemble}",
            "E231",
        )
        # Backtracking spur (e, e^{-1})
        self._assert_error(
            r"\begin{assemble}[name=B] v_1, v_2 \coloneqq \Vertex \\ e \coloneqq \Edge(v_1, v_2) \\ f \coloneqq \Face(e, e^{-1}) \end{assemble}",
            "E231",
        )
        # Unclosed 3-cell boundary
        self._assert_error(
            r"\begin{assemble}[name=U] c_1, c_2 \coloneqq \mathbb{S}^1 \\ T \coloneqq \Tube(c_1, c_2) \\ D \coloneqq \Dome(c_1^{-1}) \\ B \coloneqq \Ball(T, D) \end{assemble}",
            "E231",
        )
        # WedgeCap loops at distinct base vertices
        self._assert_error(
            r"\begin{assemble}[name=W] v_1, v_2 \coloneqq \Vertex \\ a \coloneqq \Loop(v_1) \\ b \coloneqq \Loop(v_2) \\ W \coloneqq \WedgeCap(a \vee b) \end{assemble}",
            "E231",
        )
        # Plate requires at least 2 boundary circles (outer + >=1 hole)
        self._assert_error(
            r"\begin{assemble}[name=P] c_0 \coloneqq \mathbb{S}^1 \\ P \coloneqq \Plate(c_0) \end{assemble}",
            "E231",
        )
        # Cell macro used outside \begin{assemble}
        self._assert_error(r"\begin{topodraw} v \coloneqq \Vertex \end{topodraw}", "E231")

    def test_e232_unhandleable_cell_topology(self) -> None:
        # \Ball attached to a torus boundary (chi=0 != 2)
        self._assert_error(
            r"\begin{assemble}[name=T] c_1, c_2 \coloneqq \mathbb{S}^1 \\ T_1 \coloneqq \Tube(c_1, c_2^{-1}) \\ T_2 \coloneqq \Tube(c_2, c_1^{-1}) \\ B \coloneqq \Ball(T_1, T_2) \end{assemble}",
            "E232",
        )
        # Pinched figure-8 disk boundary (use \WedgeCap instead)
        self._assert_error(
            r"\begin{assemble}[name=F] v \coloneqq \Vertex \\ a, b \coloneqq \Loop(v) \\ f \coloneqq \Disk(a, b) \end{assemble}",
            "E232",
        )
        # Homotopy whose two wedge ends share the exact same pinch vertex
        self._assert_error(
            r"\begin{assemble}[name=H] v \coloneqq \Vertex \\ a, b, d, e \coloneqq \Loop(v) \\ H \coloneqq \Homotopy(a \vee b, d \vee e) \end{assemble}",
            "E232",
        )
        # Three 3-cells sharing one 2-face (impossible in R^3)
        self._assert_error(
            r"\begin{assemble}[name=S] c \coloneqq \mathbb{S}^1 \\ D_1 \coloneqq \Dome(c) \\ D_2 \coloneqq \Dome(c^{-1}) \\ D_3 \coloneqq \Dome(c) \\ M \coloneqq \FlatDisk(c^{-1}) \\ B_1 \coloneqq \Ball(D_1, M) \\ B_2 \coloneqq \Ball(D_2, M) \\ B_3 \coloneqq \Ball(D_3, M) \end{assemble}",
            "E232",
        )

    def test_builtin_styles_parse(self) -> None:
        for st_file in STYLES.glob("*.style"):
            sheet = parse_style(st_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(sheet.presets), 1)


if __name__ == "__main__":
    unittest.main()
