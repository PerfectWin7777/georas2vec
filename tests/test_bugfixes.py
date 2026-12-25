"""Tests de non-régression pour les correctifs et améliorations Phase 0 (v0.8+).

Exécutable avec Python seul (syntaxe, AST, invariants de tuilage, regex, intégrité CI/docs) et exécute
les tests numériques complets (blocs non carrés, calibration couleur, re-split OCR, couture de blocs)
dès que numpy/scipy/scikit-image/pandas sont installés (ex. dans GitHub Actions CI).
"""
import ast
import glob
import os
import py_compile
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "georas2vec"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _extract_pure_func(rel, name):
    """Extrait et compile une fonction pure Python sans importer les dépendances lourdes du module."""
    tree = ast.parse(_read(rel))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            mod = ast.Module(body=[node], type_ignores=[])
            ns = {}
            exec(compile(mod, rel, "exec"), ns)
            return ns[name]
    raise AssertionError(f"Function {name} not found in {rel}")


class TestSyntaxAndStructure(unittest.TestCase):
    def test_all_python_files_compile(self):
        files = sorted(
            glob.glob(os.path.join(ROOT, "georas2vec", "*.py"))
            + glob.glob(os.path.join(ROOT, "dataset", "*.py"))
            + glob.glob(os.path.join(ROOT, "scripts", "*.py"))
            + glob.glob(os.path.join(ROOT, "tests", "*.py"))
            + glob.glob(os.path.join(ROOT, "training", "*.py"))
            + glob.glob(os.path.join(ROOT, "training", "eval", "*.py"))
        )
        self.assertGreater(len(files), 30)
        for f in files:
            py_compile.compile(f, doraise=True)

    def test_no_square_image_assumption_in_naming_or_leader(self):
        for rel in ("georas2vec/naming_model.py", "georas2vec/leader.py"):
            src = _read(rel)
            self.assertNotIn("N = inst.shape[0]", src, f"{rel} still assumes square image N = inst.shape[0]")
            self.assertIn("H, W = inst.shape", src, f"{rel} should unpack H, W = inst.shape")

    def test_legend_box_offset_applied_in_vectorize(self):
        src = _read("scripts/vectorize.py")
        self.assertIn("def read_rgb(", src)
        self.assertIn('legend["x0"] = legend["x0"] + ox', src)
        self.assertIn('legend["y0"] = legend["y0"] + oy', src)
        self.assertNotIn("PL.read_text = lambda", src, "vectorize.py should not monkey-patch PL.read_text")

    def test_build_tiles_edt_roll_and_prerender_consistency(self):
        src = _read("dataset/build_tiles.py")
        self.assertNotIn("np.roll(land", src)
        self.assertNotIn("ndi.distance_transform_edt(inst > 0)", src)
        # la distance qui place les notations exclut les limites entre unités, pas seulement la mer
        self.assertIn("cv2.distanceTransform(((lab > 0) & ~bd)", _read("dataset/map_renderer.py"))
        synth_src = src[src.index("def tile_from_window"):]
        self.assertLess(synth_src.index("Uf = generalize(U_ds, 1)"), synth_src.index("render_map(src, U,"))

    def test_swatch_match_no_import_thread_side_effect(self):
        tree = ast.parse(_read("georas2vec/swatch_match.py"))
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
                self.assertNotIn("set_num_threads", call_src)

    def test_requirements_includes_pillow(self):
        self.assertIn("pillow", _read("requirements.txt").lower())

    def test_pipeline_phase0_features_present(self):
        src = _read("georas2vec/pipeline.py")
        for marker in (
            "def _run_batch(",
            "def calibrate_legend_feats(",
            "def resplit_conflicting_polygons(",
            "def _block_starts(",
            "def _collect_seam_merges(",
            "def _merge_by_pairs(",
            "absorb_slivers(rgb, lab, N",
            '"length_km"',
            '"undetermined"',
            "words = reread_codes(sub, words)",
            "def _geom_areas_km2(",
            "def _geom_lengths_km(",
        ):
            self.assertIn(marker, src, f"Missing Phase 0 feature marker: {marker}")

    def test_block_starts_invariants(self):
        block_starts = _extract_pure_func("georas2vec/pipeline.py", "_block_starts")
        for total, size, ov in (
            (512, 2048, 256),
            (2048, 2048, 256),
            (2100, 2048, 256),
            (4096, 2048, 256),
            (7000, 2048, 256),
            (2500, 1024, 128),
        ):
            pts = block_starts(total, size, ov)
            self.assertEqual(pts[0], 0)
            self.assertGreaterEqual(pts[-1] + size, total)
            if total > size:
                self.assertEqual(pts[-1] + size, total)
            for a, b in zip(pts, pts[1:]):
                self.assertGreater(b, a)
                self.assertGreaterEqual((a + size) - b, ov, f"Overlap < {ov} for {(total, size, ov)}: {pts}")

    def test_naming_regex_accepts_international_codes(self):
        src = _read("georas2vec/naming_model.py")
        m = re.search(r'raw = re\.sub\(r"([^"]+)", "", txt\)', src)
        self.assertIsNotNone(m)
        pat = m.group(1)
        for sample in ("C3-4", "j2a-b", "γ3", "β", "O_Ey", "Q", "X²g", "ЄD"):
            cleaned = re.sub(pat, "", sample)
            self.assertEqual(cleaned, sample, f"Character unexpectedly stripped from {sample!r}")

    def test_audit_docs_and_ci_present(self):
        audit_dir = os.path.join(ROOT, "docs", "audit")
        mds = sorted(glob.glob(os.path.join(audit_dir, "0[1-5]_*.md")))
        self.assertEqual(len(mds), 5)
        for f in mds:
            with open(f, encoding="utf-8") as fh:
                txt = fh.read()
            self.assertNotIn("file:///home/antigravity", txt, f"Found local VM link in {f}")
        self.assertTrue(os.path.exists(os.path.join(ROOT, ".github", "workflows", "ci.yml")))


class TestRuntimeWhenDepsAvailable(unittest.TestCase):
    def test_international_codes_and_nonsquare_runtime(self):
        try:
            import numpy as np
            import naming_model as NM
            import leader as LD
        except ImportError:
            self.skipTest("numpy/scipy/sklearn not installed in this environment")

        NM.set_vocab(["C3-4", "j2a-b", "γ3", "β", "O_Ey", "Q", "X²g", "TQ*"])
        self.assertEqual(NM.to_code("C3-4"), ("C3-4", 1.0))
        self.assertEqual(NM.to_code("γ3"), ("γ3", 1.0))
        self.assertEqual(NM.to_code("β"), ("β", 1.0))
        self.assertEqual(NM.to_code("C34")[0], "C3-4")
        self.assertEqual(NM.to_code("OEy")[0], "O_Ey")

        class _W:
            pass

        # Right-edge block (H > W): previously crashed with IndexError
        H, W = 300, 120
        inst = np.ones((H, W), dtype=np.int32)
        inst[:, 60:] = 2
        rgb = np.full((H, W, 3), 200, dtype=np.uint8)
        reg = dict(inst=inst, rgb=rgb, lum=np.full((H, W), 200.0, dtype=np.float32), area=np.bincount(inst.ravel()), flt=None)
        w = _W()
        w.x0, w.y0, w.x1, w.y1, w.conf, w.q = 80, 150, 110, 170, 0.9, 1.0
        rows = NM.candidates(reg, w)
        self.assertTrue(len(rows) > 0)
        LD.trace(reg, w)

        # Bottom-edge block (W > H): previously silently dropped words with x > H
        H2, W2 = 120, 300
        inst2 = np.ones((H2, W2), dtype=np.int32)
        rgb2 = np.full((H2, W2, 3), 200, dtype=np.uint8)
        reg2 = dict(inst=inst2, rgb=rgb2, lum=np.full((H2, W2), 200.0, dtype=np.float32), area=np.bincount(inst2.ravel()), flt=None)
        w2 = _W()
        w2.x0, w2.y0, w2.x1, w2.y1, w2.conf, w2.q = 220, 40, 260, 60, 0.9, 1.0
        rows2 = NM.candidates(reg2, w2)
        self.assertEqual(len(rows2), 1)
        self.assertEqual(rows2[0]["poly"], 1)

    def test_calibration_resplit_and_seam_stitching_runtime(self):
        try:
            import numpy as np
            import pandas as pd
            from scipy import ndimage as ndi
            from skimage.color import rgb2lab as sk_rgb2lab
        except ImportError:
            self.skipTest("numpy/pandas/scipy/skimage not installed in this environment")

        # Execute the pure-numpy helpers extracted from pipeline.py (avoids requiring torch/rasterio in lightweight CI)
        tree = ast.parse(_read("georas2vec/pipeline.py"))
        needed = {"calibrate_legend_feats", "resplit_conflicting_polygons", "_collect_seam_merges", "_merge_by_pairs"}
        ns = {"np": np, "pd": pd, "ndi": ndi, "sk_rgb2lab": sk_rgb2lab, "MWS_MIN": 20}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in needed:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "pipeline.py", "exec"), ns)

        # 1. Colorimetric calibration recovers a systematic +6 L* / -3 a* / +4 b* scan shift
        codes = np.array([f"U{i}" for i in range(6)])
        Fm = np.tile(np.array([50.0, 10.0, -5.0, 55.0, 10.0, -5.0, 45.0, 10.0, -5.0, 1.0, 1.0, 1.0]), (6, 1))
        shift = np.array([6.0, -3.0, 4.0] * 3)
        feats = Fm.copy()
        feats[:, :9] += shift
        ids = np.arange(1, 7)
        areas = np.full(6, 500)
        ch = {(0, i): ("carte", i + 1, f"U{i}", 0.95) for i in range(6)}
        Fm_cal = ns["calibrate_legend_feats"](ids, feats, areas, codes, Fm, ch)
        self.assertTrue(np.allclose(Fm_cal[:, :9], feats[:, :9], atol=1e-5))
        self.assertTrue(np.allclose(Fm_cal[:, 9:], Fm[:, 9:], atol=1e-5))

        # 2. Semantic OCR-guided re-split separates a merged 2-colour polygon along its colour boundary
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        rgb[:, :50] = (230, 80, 80)   # red left half
        rgb[:, 50:] = (80, 190, 90)   # green right half
        lab = np.ones((100, 100), dtype=np.int32)
        words = pd.DataFrame([
            dict(text="K", cy=50.0, cx=20.0),
            dict(text="J", cy=50.0, cx=80.0),
        ])
        D = pd.DataFrame([
            dict(word=0, poly=1, code="K", s=0.95),
            dict(word=1, poly=1, code="J", s=0.95),
        ])
        split_lab, changed = ns["resplit_conflicting_polygons"](rgb, lab, words, D)
        self.assertTrue(changed)
        self.assertEqual(len(np.unique(split_lab)), 2)
        self.assertNotEqual(int(split_lab[50, 20]), int(split_lab[50, 80]))

        # 3. Seam stitching merges polygons across a block boundary when overlap agrees, keeps separate otherwise
        prev_row = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int32)
        cur_row = np.array([3, 3, 3, 3, 3, 4, 4, 4, 4, 4], dtype=np.int32)
        same_mask = np.array([True, True, True, True, True, False, False, False, False, False])
        pairs = ns["_collect_seam_merges"](prev_row, cur_row, same_mask)
        self.assertEqual(pairs, [(1, 3)])
        lab_full = np.array([[1, 1, 2, 2], [3, 3, 4, 4]], dtype=np.int32)
        N_df = pd.DataFrame(
            [
                dict(code="", source_nom="non identifiée", confiance=0.2, texte_lu="", suggestions=""),
                dict(code="", source_nom="non identifiée", confiance=0.2, texte_lu="", suggestions=""),
                dict(code="K", source_nom="code lu sur la carte", confiance=0.95, texte_lu="K", suggestions="K (95%)"),
                dict(code="J", source_nom="code lu sur la carte", confiance=0.90, texte_lu="J", suggestions="J (90%)"),
            ],
            index=[1, 2, 3, 4],
        )
        m_lab, m_N = ns["_merge_by_pairs"](lab_full, N_df, pairs)
        self.assertEqual(int(m_lab[0, 0]), int(m_lab[1, 0]))
        self.assertNotEqual(int(m_lab[0, 2]), int(m_lab[1, 2]))
        self.assertEqual(m_N.loc[int(m_lab[0, 0]), "code"], "K")


if __name__ == "__main__":
    unittest.main()
