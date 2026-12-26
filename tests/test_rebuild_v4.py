"""Reconstruction du v4 : garde anti-fuite, manifeste des sources, fusion et contrôle."""
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dataset", "training", "georas2vec")]
try:
    import build_v3 as B3
    import rebuild_v4 as R
except ImportError as err:
    raise unittest.SkipTest(f"dépendances du constructeur absentes : {err}")


def record(i, split, x, kind="synthetic"):
    rng = np.random.default_rng(i)
    inst = np.ones((512, 512), np.int32)
    inst[:, 256:] = 2
    ink = np.zeros((7, 512, 512), np.float32)
    ink[1, :, 255:257] = 1
    return B3.make_v3_record(f"syn4_t_{split}_{i:05d}" if kind == "synthetic" else f"r{i}", "t", "Europe", kind, split, "EPSG:2154", {
        "rgb": rng.integers(0, 255, (512, 512, 3), np.uint8), "inst": inst, "flt": np.zeros((512, 512), np.uint8),
        "plate": np.zeros((512, 512, 3), np.uint8), "ink_bm": B3.pack_ink_bitmask(ink), "meta": {"px_size_m": 10.0, "bounds": [x, 6.5e6, x + 5120, 6.50512e6]}})


class TestRebuild(unittest.TestCase):
    def test_guard_sees_overlap_across_projections(self):
        box = [600000.0, 6600000.0, 610000.0, 6610000.0]
        g = R.Guard([{"crs": "EPSG:2154", "bounds": box}])
        self.assertFalse(g.free("EPSG:2154", [609000, 6609000, 619000, 6619000]))          # coin commun
        self.assertTrue(g.free("EPSG:2154", [610100, 6600000, 620100, 6610000]))           # voisine
        x, y = R._tf("EPSG:2154", "EPSG:3857").transform([605000], [6605000])
        self.assertFalse(g.free("EPSG:3857", [x[0] - 500, y[0] - 500, x[0] + 500, y[0] + 500]))      # petite fenêtre dedans
        self.assertFalse(g.free("EPSG:3857", [x[0] - 2e5, y[0] - 2e5, x[0] + 2e5, y[0] + 2e5]))      # grande fenêtre autour
        self.assertTrue(g.free("EPSG:3857", [x[0] + 3e5, y[0], x[0] + 4e5, y[0] + 1e5]))

    def test_manifest_is_complete(self):
        for name, m in R.FS.load_manifest().items():
            with self.subTest(name):
                self.assertTrue(m["licence"])
                self.assertTrue(len(m.get("sha256", "")) == 64 or m.get("note"))

    def test_merge_then_check_finds_leaks_and_old_tiles(self):
        with tempfile.TemporaryDirectory() as d:
            parts = Path(d, "parts")
            parts.mkdir()
            recs = [record(i, "train", 6e5 + 6000 * i) for i in range(5)] + [record(9, "test", 7e5)]
            B3.write_v3_shard(recs, str(parts / "syn_a.parquet"))
            a = types.SimpleNamespace(out=str(parts), final=str(Path(d, "final")), workers=2, compare_main=False, remote=False, passes=1)
            R.run_merge(a)
            R.run_check(a)
            rep = json.loads(Path(a.final, "check_report.json").read_text())
            self.assertEqual((rep["tuiles"], rep["anomalies"], rep["train_synth_touchant_val_test"], rep["ids_en_double"]), (6, {}, 0, 0))
            self.assertLessEqual(rep["contact_p99_max_px"], 1.0)
            leak = record(20, "train", 7e5 + 1000)                                          # recouvre la tuile de test
            leak["id"] = "GMNA_synth_train_00001"                                           # identifiant de l'ancien générateur
            B3.write_v3_shard([leak], str(parts / "syn_b.parquet"))
            R.run_merge(a)
            R.run_check(a)
            rep = json.loads(Path(a.final, "check_report.json").read_text())
            self.assertEqual(rep["train_synth_touchant_val_test"], 1)
            self.assertEqual(rep["anomalies"], {"ancienne tuile synthétique": 1})

    def test_remote_merge_in_several_passes_equals_local_merge(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as d:
            hub, parts = Path(d, "hub"), Path(d, "hub", "parts")
            parts.mkdir(parents=True)
            for k in range(3):
                B3.write_v3_shard([record(10 * k + i, "train", 6e5 + 6000 * (10 * k + i)) for i in range(4)], str(parts / f"syn_{k}.parquet"))
            twin = record(21, "train", 6e5 + 6000 * 21)                                    # même image qu'une autre tuile
            twin["id"] = "syn4_t_train_00099"
            B3.write_v3_shard([twin, record(50, "test", 9e5)], str(parts / "syn_9.parquet"))

            def pull(name, tmp):
                Path(tmp).mkdir(parents=True, exist_ok=True)
                return Path(shutil.copy(hub / name, Path(tmp) / Path(name).name))

            def push(p, name):
                q = hub / "final" / name
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, q)

            def listing(prefix):
                return sorted(str(p.relative_to(hub)) for p in hub.rglob("*.parquet") if str(p.relative_to(hub)).startswith(prefix))

            def content(folder):
                return {p.name: sorted(pq.read_table(p, columns=["id"])["id"].to_pylist()) for p in Path(folder).glob("*.parquet")}
            base = dict(out=str(parts), workers=2, compare_main=False)
            with mock.patch.multiple(R, PER_FILE=3, _pull=pull, _push_final=push, remote_files=listing,
                                     _remote_splits=lambda f: pq.read_table(hub / f, columns=["split"])["split"].to_pylist()):
                R.run_merge(types.SimpleNamespace(final=str(Path(d, "local")), remote=False, passes=1, **base))
                far = types.SimpleNamespace(final=str(Path(d, "far")), remote=True, passes=3, **base)
                R.run_merge(far)
                self.assertEqual(content(hub / "final" / "data"), content(Path(d, "local", "data")))
                self.assertGreater(len(content(hub / "final" / "data")), 2)
                self.assertEqual(list(Path(d, "far").rglob("*.parquet")), [])               # rien ne reste sur le disque
                R.run_check(far)
            rep = json.loads(Path(d, "far", "check_report.json").read_text())
            self.assertEqual((rep["tuiles"], rep["anomalies"], rep["images_en_double"], rep["ids_en_double"]), (13, {}, 0, 0))


class PrintedCodes(unittest.TestCase):
    def test_codes_de_base_de_donnees_jamais_imprimes(self):
        import build_tiles as G
        for code, sgmc, want in [("@Pcs", "TRPcs;0", "TRPcs"), ("P&m", "PPAm;0", "PIPm"), ("_l", "CAl;0", "Єl"), ("K2;2", "K2;2", "K2"),
                                 ("?m", "TRm;0", "TRm"), ("Kl?", "", "Kl?"), ("?uKv*", "", "?uKv"), ("CPdtb_h", "", "CPdtb"), ("L_hfbl", "", "L"),
                                 ("ALk.mh", "", "ALk"), ("c4b-c(BB)", "", "c4b-c(BB)"), ("none", "", ""), ("βN1", "", "βN1")]:
            self.assertEqual(G.printed_code(code, sgmc), want)


if __name__ == "__main__":
    unittest.main()
