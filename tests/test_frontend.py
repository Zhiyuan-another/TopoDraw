"""End-to-end verification tests for TopoDraw v1.0 Python + Lark front-end."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from topodraw import TopoDrawError, compile_source, parse_style, parse_topodraw
from topodraw.ast_nodes import SymbolKey

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
STYLES = ROOT / "topodraw" / "styles"


class TestBenchmarks(unittest.TestCase):
    def test_case1_farb_margalit_dehn_twist(self) -> None:
        src = (EXAMPLES / "case1_dehn_twist.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        s_rec = check.symbols[SymbolKey("S")]
        self.assertEqual(s_rec.kind, "OrientableSurface")
        self.assertEqual(s_rec.euler_char, -3)
        self.assertEqual(s_rec.boundary_count, 1)
        self.assertTrue(s_rec.orientable)

        gamma_rec = check.symbols[SymbolKey("\\gamma")]
        self.assertEqual(gamma_rec.kind, "TwoSidedCurve")
        self.assertEqual(gamma_rec.sidedness, "TwoSided")
        self.assertTrue(gamma_rec.simple)

        # Verify PantsDecompositionGraph for Sigma_{2,1}: 2*2 - 2 + 1 = 3 pants, 3*2 - 3 + 1 = 4 seams
        surfs = [e for e in ir.entities.values() if e.kind == "Surface"]
        self.assertEqual(len(surfs), 1)
        pdg = surfs[0].repr_data
        self.assertEqual(len(pdg.pants), 3)
        self.assertEqual(len(pdg.seams), 4)
        self.assertEqual(len(pdg.open_boundaries), 1)

        # Verify Dehn-Thurston update (m=1, t=0) -> (m=1, t=1) + geodesic relax
        curves = [e for e in ir.entities.values() if e.kind == "CurveOnSurface"]
        geo_curves = [c for c in curves if c.relax_flow == "geodesic"]
        self.assertEqual(len(geo_curves), 1)
        self.assertEqual(geo_curves[0].dehn_thurston[0].intersection_m, 1)
        self.assertEqual(geo_curves[0].dehn_thurston[0].twist_t, 1)

        # Verify 2-panel figure IR and JSON serialization
        self.assertEqual(len(ir.figures), 1)
        self.assertEqual(ir.figures[0].layout, "1x2")
        self.assertEqual(len(ir.figures[0].panels), 2)
        parsed_json = json.loads(ir.to_json())
        self.assertEqual(parsed_json["ir_version"], "1.0")

    def test_case2_klein_bottle_complement_triptych(self) -> None:
        src = (EXAMPLES / "case2_klein_complement.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        k_rec = check.symbols[SymbolKey("K")]
        self.assertEqual(k_rec.kind, "NonOrientableSurface")
        self.assertFalse(k_rec.orientable)
        self.assertTrue(k_rec.closed)
        self.assertEqual(k_rec.euler_char, 0)
        self.assertEqual(k_rec.genus_or_crosscaps, 2)

        k_imm = check.symbols[SymbolKey("K", "text:imm")]
        self.assertEqual(k_imm.kind, "ImmersedManifold")
        self.assertEqual(k_imm.ambient, "R3")

        g_flat = check.symbols[SymbolKey("G", "text:flat")]
        self.assertEqual(g_flat.kind, "PlanarDiagram")

        # Verify SignHalfEdgeMesh has orientation_flip=True on the 'a' edge pair
        surf = next(e for e in ir.entities.values() if e.kind == "Surface")
        self.assertEqual(surf.repr_format, "SignHalfEdgeMesh")
        flips = [he.orientation_flip for he in surf.repr_data.half_edges]
        self.assertEqual(flips.count(True), 2)
        self.assertEqual(flips.count(False), 2)

        # Verify PlanarDiagram crossing reduction: 5 -> 4
        pdiags = [e for e in ir.entities.values() if e.kind == "PlanarDiagram"]
        minimized = [d for d in pdiags if d.minimized]
        self.assertEqual(len(minimized), 1)
        self.assertEqual(minimized[0].crossing_number, 4)

        # Verify 3 panels
        self.assertEqual(len(ir.figures[0].panels), 3)

    def test_case3_shaded_torus_triangulation(self) -> None:
        src = (EXAMPLES / "case3_torus_triangulation.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        m_rec = check.symbols[SymbolKey("M")]
        self.assertEqual(m_rec.kind, "EmbeddedManifold")
        self.assertEqual(m_rec.ambient, "R3")

        t_rec = check.symbols[SymbolKey("\\mathcal{T}")]
        self.assertEqual(t_rec.kind, "Triangulation")
        self.assertEqual(t_rec.metadata["V"], 18)
        self.assertEqual(t_rec.metadata["E"], 54)
        self.assertEqual(t_rec.metadata["F"], 36)

        # Verify SignHalfEdgeMesh topological closure & uniform degree 6
        tris = [e for e in ir.entities.values() if e.kind == "Triangulation"]
        geo_tri = next(t for t in tris if t.relax_mode == "geodesic")
        mesh = geo_tri.mesh
        self.assertEqual(len(mesh.vertices), 18)
        self.assertEqual(len(mesh.faces), 36)
        self.assertEqual(len(mesh.half_edges), 108)
        self.assertTrue(all(he.twin is not None for he in mesh.half_edges))
        out_deg = [0] * 18
        for he in mesh.half_edges:
            out_deg[he.origin] += 1
        self.assertTrue(all(d == 6 for d in out_deg))
        self.assertEqual(geo_tri.lattice.period_matrix, ((1, 1), (0, 1)))

    def test_case4_higher_genus_mcg(self) -> None:
        src = (EXAMPLES / "case4_higher_genus_mcg.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        s_rec = check.symbols[SymbolKey("S")]
        self.assertEqual(s_rec.kind, "OrientableSurface")
        self.assertEqual(s_rec.euler_char, -6)
        self.assertEqual(s_rec.boundary_count, 2)

        sum_rec = check.symbols[SymbolKey("S", "text:sum")]
        self.assertEqual(sum_rec.kind, "OrientableSurface")
        self.assertEqual(sum_rec.genus_or_crosscaps, 3)
        self.assertEqual(sum_rec.euler_char, -4)

        # Verify PantsDecompositionGraphs: Sigma_{3,2} -> 6 pants, 8 seams, 2 cuffs; T^2#T^2#T^2 -> 4 pants, 6 seams
        surfs = [e for e in ir.entities.values() if e.kind == "Surface"]
        sigma32 = next(s for s in surfs if s.invariants.euler_char == -6)
        self.assertEqual(len(sigma32.repr_data.pants), 6)
        self.assertEqual(len(sigma32.repr_data.seams), 8)
        self.assertEqual(len(sigma32.repr_data.open_boundaries), 2)

        t3 = next(s for s in surfs if s.invariants.euler_char == -4)
        self.assertEqual(len(t3.repr_data.pants), 4)
        self.assertEqual(len(t3.repr_data.seams), 6)

        # Verify exact Dehn-Thurston twist powers (+3, -2, and cancelled +2) on panel-rendered curves
        geo_twists = {
            c.dehn_thurston[0].twist_t
            for c in ir.entities.values()
            if c.kind == "CurveOnSurface" and c.relax_flow == "geodesic"
        }
        self.assertEqual(geo_twists, {-2, 2, 3})
        panel_twists = {
            item.tags[0]: ir.entities[item.entity].dehn_thurston[0].twist_t
            for p in ir.figures[0].panels
            for item in p.items
            if item.tags and item.tags[0] in {"pos_twist", "neg_twist", "net_twist"}
        }
        self.assertEqual(panel_twists, {"pos_twist": 3, "neg_twist": -2, "net_twist": 2})
        self.assertEqual(len(ir.figures[0].panels), 3)

    def test_case5_nonorientable_immersions(self) -> None:
        src = (EXAMPLES / "case5_nonorientable_immersions.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertEqual(check.symbols[SymbolKey("P")].euler_char, 1)
        self.assertFalse(check.symbols[SymbolKey("P")].orientable)
        self.assertEqual(check.symbols[SymbolKey("K", "text:sum")].euler_char, 0)
        self.assertFalse(check.symbols[SymbolKey("K", "text:sum")].orientable)
        self.assertEqual(check.symbols[SymbolKey("D")].euler_char, -1)
        self.assertEqual(check.symbols[SymbolKey("D")].genus_or_crosscaps, 3)
        self.assertEqual(check.symbols[SymbolKey("H")].euler_char, -2)
        self.assertTrue(check.symbols[SymbolKey("H")].orientable)
        self.assertEqual(check.symbols[SymbolKey("H")].genus_or_crosscaps, 2)

        reals = [e for e in ir.entities.values() if e.kind == "Realization"]
        boy = next(r for r in reals if r.template_id == "rp2_boys")
        locus_types = {loc.locus_type for loc in boy.self_intersections}
        self.assertEqual(locus_types, {"DoubleCurve", "TriplePoint"})

        bottle = next(r for r in reals if r.template_id == "klein_bottle_classic")
        self.assertEqual(len(bottle.self_intersections), 1)

        # Dyck 6-gon has 6 orientation-flipping half-edges; genus-2 octagon has 8 non-flipping half-edges
        surfs = [e for e in ir.entities.values() if e.kind == "Surface"]
        dyck = next(s for s in surfs if s.invariants.euler_char == -1)
        self.assertEqual([he.orientation_flip for he in dyck.repr_data.half_edges].count(True), 6)
        octa = next(s for s in surfs if s.invariants.euler_char == -2)
        self.assertEqual([he.orientation_flip for he in octa.repr_data.half_edges].count(False), 8)
        self.assertEqual(len(octa.repr_data.half_edges), 8)

    def test_case6_torus_sheared_lattices(self) -> None:
        src = (EXAMPLES / "case6_torus_sheared_lattices.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertEqual(check.symbols[SymbolKey("\\mathcal{T}", "1")].metadata["V"], 32)
        self.assertEqual(check.symbols[SymbolKey("\\mathcal{T}", "2")].metadata["V"], 15)

        geo_tris = [t for t in ir.entities.values() if t.kind == "Triangulation" and t.relax_mode == "geodesic"]
        self.assertEqual(len(geo_tris), 2)
        by_m = {t.lattice.m: t for t in geo_tris}

        t48 = by_m[4]
        self.assertEqual(t48.lattice.period_matrix, ((1, 2), (0, 1)))
        self.assertEqual(len(t48.mesh.vertices), 32)
        self.assertEqual(len(t48.mesh.faces), 64)
        self.assertEqual(len(t48.mesh.half_edges), 192)
        deg48 = [0] * 32
        for he in t48.mesh.half_edges:
            deg48[he.origin] += 1
        self.assertTrue(all(d == 6 for d in deg48))

        t35 = by_m[3]
        self.assertEqual(t35.lattice.period_matrix, ((1, -1), (0, 1)))
        self.assertEqual(len(t35.mesh.vertices), 15)
        self.assertEqual(len(t35.mesh.faces), 30)
        self.assertEqual(len(t35.mesh.half_edges), 90)
        deg35 = [0] * 15
        for he in t35.mesh.half_edges:
            deg35[he.origin] += 1
        self.assertTrue(all(d == 6 for d in deg35))

        skels = {e.skeleton_dim for e in ir.entities.values() if e.kind == "SubSkeleton"}
        self.assertEqual(skels, {0, 1, 2})
        self.assertEqual([p.style_preset for p in ir.figures[0].panels], ["modern_shaded", "hatcher_bw"])

    def test_case7_prime_knots(self) -> None:
        src = (EXAMPLES / "case7_prime_knots.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertEqual(check.symbols[SymbolKey("K", "3")].kind, "Knot")
        self.assertEqual(check.symbols[SymbolKey("K", "4")].kind, "Knot")
        self.assertEqual(check.symbols[SymbolKey("K", "5")].kind, "Knot")
        self.assertEqual(check.symbols[SymbolKey("K", "3")].dim, 1)

        knots = {e.name: e for e in ir.entities.values() if e.kind == "KnotLink"}
        self.assertIn("trefoil", knots)
        self.assertIn("figure_eight", knots)
        self.assertIn("three_twist", knots)
        self.assertEqual(knots["figure_eight"].invariants["determinant"], 5)
        self.assertEqual(knots["three_twist"].invariants["determinant"], 7)

        # Verify Reidemeister-I kink elimination: 4 -> 3
        pds = [e for e in ir.entities.values() if e.kind == "PlanarDiagram"]
        raw_tref = next(d for d in pds if not d.minimized and d.diagram_spec.get("name") == "trefoil")
        min_tref = next(d for d in pds if d.minimized and d.diagram_spec.get("name") == "trefoil")
        self.assertEqual(raw_tref.crossing_number, 4)
        self.assertEqual(min_tref.crossing_number, 3)
        self.assertEqual(len(ir.figures[0].panels), 4)

    def test_case8_torus_knots(self) -> None:
        src = (EXAMPLES / "case8_torus_knots.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        g23 = check.symbols[SymbolKey("\\gamma", "2,3")]
        g34 = check.symbols[SymbolKey("\\gamma", "3,4")]
        self.assertEqual(g23.kind, "TwoSidedCurve")
        self.assertEqual(g34.kind, "TwoSidedCurve")

        k25 = check.symbols[SymbolKey("K", "2,5")]
        self.assertEqual(k25.kind, "Knot")
        self.assertEqual(k25.metadata["crossing_number"], 5)
        self.assertEqual(k25.metadata["seifert_genus"], 2)

        curves = [e for e in ir.entities.values() if e.kind == "CurveOnSurface"]
        slopes = {c.slope for c in curves}
        self.assertEqual(slopes, {(2, 3), (3, 4)})

    def test_case9_classic_links(self) -> None:
        src = (EXAMPLES / "case9_classic_links.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        self.assertEqual(check.symbols[SymbolKey("C", "2")].metadata["components"], 2)
        self.assertEqual(check.symbols[SymbolKey("C", "3")].metadata["components"], 3)
        self.assertEqual(check.symbols[SymbolKey("L", "text:hopf")].kind, "Link")
        self.assertEqual(check.symbols[SymbolKey("L", "text:wh")].kind, "Link")
        self.assertEqual(check.symbols[SymbolKey("L", "text:bor")].kind, "Link")
        self.assertEqual(check.symbols[SymbolKey("U", "text:bor")].kind, "Open3Manifold")

        links = {e.name: e for e in ir.entities.values() if e.kind == "KnotLink"}
        self.assertEqual(links["hopf"].linking_matrix, [[0, 1], [1, 0]])
        self.assertEqual(links["whitehead"].linking_matrix, [[0, 0], [0, 0]])
        self.assertEqual(links["whitehead"].invariants["determinant"], 8)
        self.assertEqual(links["borromean"].components, 3)
        self.assertEqual(links["borromean"].invariants["determinant"], 16)
        self.assertTrue(links["borromean"].invariants["brunnian"])

    def test_case10_braids_and_composite_knots(self) -> None:
        src = (EXAMPLES / "case10_braids_and_composite_knots.tex").read_text(encoding="utf-8")
        _, check, ir = compile_source(src)

        b_rec = check.symbols[SymbolKey("\\beta")]
        self.assertEqual(b_rec.kind, "Braid")
        self.assertEqual(b_rec.metadata["strands"], 3)
        self.assertEqual(b_rec.metadata["closure_components"], 1)
        self.assertEqual(b_rec.metadata["writhe"], 0)

        self.assertEqual(check.symbols[SymbolKey("K", "text:cl")].kind, "Knot")
        self.assertEqual(check.symbols[SymbolKey("K", "text:sq")].kind, "Knot")
        self.assertEqual(check.symbols[SymbolKey("K", "text:gr")].kind, "Knot")

        knots = {e.name: e for e in ir.entities.values() if e.kind == "KnotLink"}
        self.assertEqual(knots["square_knot"].crossing_number, 6)
        self.assertEqual(knots["square_knot"].invariants["writhe"], 0)
        self.assertTrue(knots["square_knot"].invariants["ribbon_slice"])
        self.assertEqual(knots["granny_knot"].crossing_number, 6)
        self.assertEqual(knots["granny_knot"].invariants["writhe"], 6)
        self.assertEqual(knots["granny_knot"].invariants["determinant"], 9)


class TestStylesheets(unittest.TestCase):
    def test_parse_all_styles(self) -> None:
        for path in [
            STYLES / "hatcher_bw.style",
            STYLES / "modern_shaded.style",
            EXAMPLES / "styles" / "torus_geodesic.style",
            EXAMPLES / "styles" / "immersion_xray.style",
            EXAMPLES / "styles" / "knot_tube.style",
        ]:
            sheet = parse_style(path.read_text(encoding="utf-8"))
            self.assertEqual(len(sheet.presets), 1, f"Expected 1 preset in {path.name}")
            self.assertGreater(len(sheet.presets[0].rules), 4)


class TestStaticErrors(unittest.TestCase):
    def _assert_error(self, code: str, source: str) -> None:
        with self.assertRaises(TopoDrawError) as ctx:
            compile_source(source)
        self.assertEqual(ctx.exception.code, code, f"Expected {code}, got {ctx.exception}")

    def test_e101_bare_backslash(self) -> None:
        self._assert_error(
            "E101",
            r"\begin{topodraw} U \coloneqq \mathbb{R}^3 \ K \end{topodraw}",
        )

    def test_e102_unbraced_multichar_script(self) -> None:
        self._assert_error(
            "E102",
            r"\begin{topodraw} S \coloneqq \Sigma_{2,1} \\ a_10 \coloneqq \Meridian(S, 1) \end{topodraw}",
        )

    def test_e103_double_superscript(self) -> None:
        self._assert_error(
            "E103",
            r"\begin{topodraw} S \coloneqq \Sigma_{2,1} \\ \alpha' \coloneqq \Meridian(S, 1) \\ x \coloneqq \alpha'^2 \end{topodraw}",
        )

    def test_e104_unsupported_dehn_shorthand(self) -> None:
        self._assert_error(
            "E104",
            r"""
            \begin{topodraw}
              S \coloneqq \Sigma_{2,1} \\
              \alpha \coloneqq \Meridian(S, 1) \\
              \beta \coloneqq \Longitude(S, 1) \\
              \gamma \coloneqq T_{\alpha}(\beta)
            \end{topodraw}
            """,
        )

    def test_e201_dehn_twist_on_one_sided_curve(self) -> None:
        self._assert_error(
            "E201",
            r"""
            \begin{topodraw}
              M \coloneqq \MobiusBand \\
              c \coloneqq \Core(M) \\
              \gamma \coloneqq \Dehn_{c}(c)
            \end{topodraw}
            """,
        )

    def test_e202_ambient_surface_mismatch(self) -> None:
        self._assert_error(
            "E202",
            r"""
            \begin{topodraw}
              S_1 \coloneqq \Sigma_{2,0} \\
              S_2 \coloneqq \Sigma_{2,0} \\
              \alpha \coloneqq \Meridian(S_1, 1) \\
              \beta \coloneqq \Longitude(S_2, 1) \\
              \gamma \coloneqq \Dehn_{\alpha}(\beta)
            \end{topodraw}
            """,
        )

    def test_e203_embed_closed_non_orientable_surface(self) -> None:
        self._assert_error(
            "E203",
            r"\begin{topodraw} K \coloneqq \Embed(\KleinBottle, \mathbb{R}^3) \end{topodraw}",
        )

    def test_e204_complement_of_abstract_manifold(self) -> None:
        self._assert_error(
            "E204",
            r"\begin{topodraw} U \coloneqq \mathbb{R}^3 \setminus \KleinBottle \end{topodraw}",
        )

    def test_e205_connected_sum_dim_mismatch(self) -> None:
        self._assert_error(
            "E205",
            r"\begin{topodraw} X \coloneqq \mathbb{S}^1 \# \mathbb{T}^2 \end{topodraw}",
        )

    def test_e206_boundary_index_out_of_range(self) -> None:
        self._assert_error(
            "E206",
            r"\begin{topodraw} S \coloneqq \Sigma_{2,1} \\ c \coloneqq \partial_2 S \end{topodraw}",
        )

    def test_e207_non_simple_cut(self) -> None:
        self._assert_error(
            "E207",
            r"""
            \begin{topodraw}
              T \coloneqq \mathbb{T}^2 \\
              c \coloneqq \Curve(T, 2, 2) \\
              S' \coloneqq \Cut(T, c)
            \end{topodraw}
            """,
        )

    def test_e208_invalid_polygon_triple_edge(self) -> None:
        self._assert_error(
            "E208",
            r"\begin{topodraw} X \coloneqq \Polygon\langle a, a, a, b \rangle \end{topodraw}",
        )

    def test_e209_invalid_torus_lattice_size(self) -> None:
        self._assert_error(
            "E209",
            r"\begin{topodraw} T \coloneqq \LatticeTriangulate[m=2, n=4](\mathbb{T}^2) \end{topodraw}",
        )

    def test_e210_planar_diagram_of_surface_graph(self) -> None:
        self._assert_error(
            "E210",
            r"""
            \begin{topodraw}
              M \coloneqq \Embed(\mathbb{T}^2, \mathbb{R}^3) \\
              \mathcal{T} \coloneqq \LatticeTriangulate[m=3, n=3](M) \\
              G \coloneqq \DualGraph(\mathcal{T}) \\
              D \coloneqq \PlanarDiagram(G)
            \end{topodraw}
            """,
        )

    def test_e211_invalid_braid_generator_index(self) -> None:
        self._assert_error(
            "E211",
            r"\begin{topodraw} \beta \coloneqq \Braid[strands=3]\langle \sigma_1, \sigma_3^{-1} \rangle \end{topodraw}",
        )

    def test_e212_non_coprime_torus_knot(self) -> None:
        self._assert_error(
            "E212",
            r"\begin{topodraw} K \coloneqq \TorusKnot(2, 4) \end{topodraw}",
        )

    def test_e212_link_component_count_mismatch(self) -> None:
        self._assert_error(
            "E212",
            r"""
            \begin{topodraw}
              C \coloneqq \mathbb{S}^1 \sqcup \mathbb{S}^1 \\
              L \coloneqq \Embed[link=borromean](C, \mathbb{R}^3)
            \end{topodraw}
            """,
        )

    def test_e205_link_connected_sum_rejected(self) -> None:
        self._assert_error(
            "E205",
            r"""
            \begin{topodraw}
              L_1 \coloneqq \Link[type=hopf] \\
              L_2 \coloneqq \Link[type=hopf] \\
              X \coloneqq L_1 \conn L_2
            \end{topodraw}
            """,
        )

    def test_e301_style_leakage_in_topology(self) -> None:
        self._assert_error(
            "E301",
            r"\begin{topodraw}[color=blue] S \coloneqq \Sigma_{2,1} \end{topodraw}",
        )


class TestTopologyFeatures(unittest.TestCase):
    def test_polygons_and_connected_sums(self) -> None:
        src = r"""
        \begin{topodraw}
          T \coloneqq \Polygon\langle a, b, a^{-1}, b^{-1} \rangle \\
          P \coloneqq \Polygon\langle a, a \rangle \\
          M \coloneqq \Polygon\langle a, b, a, c \rangle \\
          X \coloneqq T \# P \\
          \alpha \in \TwoSidedCurve \coloneqq \Meridian(T, 1) \\
          \beta \coloneqq \Longitude(T, 1) \\
          f \coloneqq \Dehn_{\alpha} \circ \Dehn_{\beta}^{-1} \\
          \gamma' \coloneqq f(\beta)
        \end{topodraw}
        """
        ast = parse_topodraw(src)
        from topodraw import TypeChecker

        res = TypeChecker().check_program(ast)
        self.assertTrue(res.symbols[SymbolKey("T")].orientable)
        self.assertEqual(res.symbols[SymbolKey("T")].euler_char, 0)
        self.assertFalse(res.symbols[SymbolKey("P")].orientable)
        self.assertEqual(res.symbols[SymbolKey("P")].euler_char, 1)
        self.assertFalse(res.symbols[SymbolKey("M")].orientable)
        self.assertEqual(res.symbols[SymbolKey("M")].boundary_count, 1)
        self.assertEqual(res.symbols[SymbolKey("M")].euler_char, 0)
        self.assertFalse(res.symbols[SymbolKey("X")].orientable)
        self.assertEqual(res.symbols[SymbolKey("X")].euler_char, -1)
        self.assertEqual(res.symbols[SymbolKey("X")].genus_or_crosscaps, 3)
        self.assertEqual(res.symbols[SymbolKey("\\gamma", None, 1)].kind, "TwoSidedCurve")


if __name__ == "__main__":
    unittest.main()
