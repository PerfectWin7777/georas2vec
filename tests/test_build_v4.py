"""Constructeur v4 : les masques d'encre et la taille du pixel arrivent bien dans les enregistrements."""
import io
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dataset", "training", "georas2vec")]

try:
    from PIL import Image

    import build_v3 as B3
    import build_v4_global as V4
except ImportError as err:
    raise unittest.SkipTest(f"dépendances du constructeur absentes : {err}")


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return {"bytes": b.getvalue(), "path": "x.png"}


def v1_row():
    """Deux unités séparées par un trait noir, une faille horizontale."""
    rgb = np.full((512, 512, 3), (235, 220, 160), np.uint8)
    rgb[:, 256:] = (150, 190, 215)
    rgb[:, 255:257] = 25
    rgb[100:103] = 15
    inst = np.ones((512, 512), np.uint16)
    inst[:, 256:] = 2
    flt = np.zeros((512, 512), np.uint8)
    flt[101] = 255
    return {"id": "t0", "source": "GMNA", "continent": "North America", "kind": "real", "px_size_m": 423.0,
            "image": png(rgb), "instances": png(inst), "faults": png(flt)}


class TestV4Records(unittest.TestCase):
    def check(self, rec, px):
        self.assertIsNotNone(rec["ink"])
        ink = B3.unpack_ink_bitmask(np.asarray(Image.open(io.BytesIO(rec["ink"]["bytes"]))))
        self.assertEqual(ink.shape, (7, 512, 512))
        self.assertGreater(ink[1].sum(), 300)            # contact
        self.assertGreater(ink[3].sum(), 300)            # faille
        self.assertEqual(rec["px_size_m"], px)
        return ink

    def test_hf_v1_pillar_keeps_ink_and_pixel_size(self):
        self.check(V4._hf_v1_record(v1_row(), "train", 0, set()), 423.0)

    def test_degraded_copies_keep_ink_and_pixel_size(self):
        base = V4._hf_v1_record(v1_row(), "train", 0, set())
        seen = {}
        for seed in range(12):
            for rec in V4._augment_existing_row((base, 2, seed)):
                seen[rec["regime"]] = rec
        self.assertGreaterEqual(len(seen), 6)
        for regime, rec in seen.items():
            with self.subTest(regime):
                self.assertIsNotNone(rec["ink"])
                self.assertEqual(rec["px_size_m"], 423.0)
        self.check(seen["aug_close_colors"], 423.0)
        topo = self.check(seen["aug_topo_dense"], 423.0)
        self.assertGreater(topo[6].sum(), 1000)          # le fond ajouté est étiqueté

    def test_unknown_key_is_refused(self):
        z = np.zeros((8, 8), np.int32)
        with self.assertRaises(ValueError):
            B3.make_v3_record("t", "s", "c", "real", "train", "EPSG:3857", {"rgb": np.zeros((8, 8, 3), np.uint8), "inst": z, "flt": z, "ink": z})


if __name__ == "__main__":
    unittest.main()
