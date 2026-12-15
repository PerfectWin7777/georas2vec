"""Tests de non-régression pour les bugs critiques corrigés suite à l'audit v0.8.

Exécutable avec Python seul (syntaxe, AST, intégrité des rapports, logique regex) et exécute
les tests numériques complets (blocs non carrés, masquage) dès que numpy/scipy sont installés.
"""
import ast
import difflib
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

    def test_build_tiles_edt_and_roll_fixes(self):
        src = _read("dataset/build_tiles.py")
        self.assertNotIn("np.roll(land", src)
        self.assertNotIn("ndi.distance_transform_edt(inst > 0)", src)
        self.assertIn("ndi.distance_transform_edt((inst > 0) & ~bd)", src)

    def test_swatch_match_no_import_thread_side_effect(self):
        tree = ast.parse(_read("georas2vec/swatch_match.py"))
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
                self.assertNotIn("set_num_threads", call_src)

    def test_requirements_includes_pillow(self):
        self.assertIn("pillow", _read("requirements.txt").lower())

    def test_pipeline_fault_translations_and_native_reread(self):
        src = _read("georas2vec/pipeline.py")
        self.assertIn('"length_km"', src)
        self.assertIn('"undetermined"', src)
        self.assertIn("words = reread_codes(sub, words)", src)
        self.assertIn("def _geom_areas_km2(", src)
        self.assertIn("def _geom_lengths_km(", src)

    def test_naming_regex_accepts_international_codes(self):
        src = _read("georas2vec/naming_model.py")
        m = re.search(r'raw = re\.sub\(r"([^"]+)", "", txt\)', src)
        self.assertIsNotNone(m)
        pat = m.group(1)
        for sample in ("C3-4", "j2a-b", "γ3", "β", "O_Ey", "Q", "X²g", "ЄD"):
            cleaned = re.sub(pat, "", sample)
            self.assertEqual(cleaned, sample, f"Character unexpectedly stripped from {sample!r}")

    def test_audit_docs_present_without_local_vm_links(self):
        audit_dir = os.path.join(ROOT, "docs", "audit")
        mds = sorted(glob.glob(os.path.join(audit_dir, "0[1-5]_*.md")))
        self.assertEqual(len(mds), 5)
        for f in mds:
            with open(f, encoding="utf-8") as fh:
                txt = fh.read()
            self.assertNotIn("file:///home/antigravity", txt, f"Found local VM link in {f}")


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


if __name__ == "__main__":
    unittest.main()
