"""Le générateur synthétique : exactitude de la vérité terrain, déterminisme, et allure de scan imprimé."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dataset", "training", "georas2vec")]

try:
    import cv2
    import geopandas as gpd
    import pandas as pd
    from scipy import ndimage as ndi
    from shapely.geometry import LineString, Point, box

    import build_tiles as G
    import map_renderer as MR
except ImportError as err:
    raise unittest.SkipTest(f"dépendances du générateur absentes : {err}")


def toy_source(crs="EPSG:3857", px=10.0, code2="Jm"):
    """Carte jouet : trois bandes, un disque, une faille rectiligne. Fenêtre de 512 px en (0, 512 px)."""
    e = 512 * px
    disc = Point(0.72 * e, 0.68 * e).buffer(0.13 * e)
    A, B, C = box(-e, -e, 0.35 * e, 2 * e), box(0.35 * e, -e, 2 * e, 0.45 * e), box(0.35 * e, 0.45 * e, 2 * e, 2 * e)
    units = gpd.GeoDataFrame({"uid": [1, 2, 3, 4], "order": [0] * 4}, geometry=[A, B, C.difference(disc), disc], crs=crs)
    tab = pd.DataFrame({"code": ["Qal", code2, "Kgr", "γ2"], "age": ["", "", "", ""], "lith": [""] * 4, "pref": [None] * 4,
                        "rgb": [np.array(c, np.float32) for c in ((250, 240, 170), (130, 180, 220), (150, 200, 140), (230, 110, 120))]},
                       index=[1, 2, 3, 4])
    faults = gpd.GeoDataFrame({"kind": ["generic"], "concealed": [False]}, geometry=[LineString([(-e, 0.15 * e), (2 * e, 0.30 * e)])], crs=crs)
    return G.Source("jouet", "Europe", units, tab, faults, (px, px))


def make(seed=0, px=10.0, **ov):
    ov = {"quality": "good", "age": 0.0, "fold": False, "hillshade": 0.0, **ov}
    return G.tile_from_window(toy_source(px=px), 0, 512 * px, px, np.random.default_rng(seed), ov, layers=True, topo="offline")


def edges(I):
    b = np.zeros(I.shape, bool)
    b[:, 1:] |= I[:, 1:] != I[:, :-1]
    b[1:] |= I[1:] != I[:-1]
    return b


class TestMapRenderer(unittest.TestCase):
    def test_deterministic_and_seed_dependent(self):
        a, b, c = make(1), make(1), make(2)
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertFalse(np.array_equal(a[0], c[0]))
        self.assertTrue(np.array_equal(a[1], c[1]))              # la vérité ne dépend que du vecteur

    def test_shapes_and_layers(self):
        for style in ("detail50k", "regional", "atlas"):
            rgb, inst, Uf, flt, meta = make(3, style=style)
            ed = meta["edition"]
            for a in (rgb, ed["_plate"]):
                self.assertEqual((a.shape, a.dtype), ((512, 512, 3), np.uint8))
            self.assertEqual(ed["_ink7"].shape, (7, 512, 512))
            self.assertEqual(int(inst.max()), 4)
            self.assertGreater(int(flt.sum()), 400)
            self.assertTrue(np.array_equal(ed["_ink7"][0] > 0, ed["_ink7"][1:].max(0) == 0))

    def test_printed_contacts_lie_on_ground_truth(self):
        for seed in range(3):
            _, inst, _, _, meta = make(seed, topo=False, c_none=0.0, c_dash=0.0, label_p=0.0)
            line = meta["edition"]["_ink7"][1] > 0
            gt = edges(inst)
            self.assertLess(np.percentile(ndi.distance_transform_edt(~gt)[line], 99), 2.6)          # rien d'imprimé ailleurs
            seen = ndi.distance_transform_edt(~(line | (meta["edition"]["_ink7"][3] > 0)))[gt] < 1.6
            self.assertGreater(seen.mean(), 0.97)                                                      # et aucune limite oubliée

    def test_printed_faults_lie_on_ground_truth(self):
        for seed in range(3):
            rgb, _, _, flt, meta = make(seed, topo=False, contacts=False, label_p=0.0)
            line = meta["edition"]["_ink7"][3] > 0
            near = ndi.distance_transform_edt(~(line))[flt > 0]
            self.assertLess(np.median(near), 1.0)
            L = rgb.mean(-1)
            self.assertLess(np.median(L[(flt > 0) & line]), np.median(L) - 40)

    def test_scan_does_not_move_the_map(self):
        """Corrélation entre les gradients de l'image finale et les limites vraies : maximale sans décalage."""
        rgb, inst, _, _, _ = make(5, topo=False, label_p=0.0, contacts=False, pattern_p=0.0, c_none=1.0)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        g = sum(np.hypot(cv2.Sobel(cv2.GaussianBlur(lab[..., k], (0, 0), 1), cv2.CV_32F, 1, 0),
                         cv2.Sobel(cv2.GaussianBlur(lab[..., k], (0, 0), 1), cv2.CV_32F, 0, 1)) for k in range(3))
        gt = edges(inst)
        s = {(i, j): g[8:-8, 8:-8][np.roll(gt, (i, j), (0, 1))[8:-8, 8:-8]].mean() for i in range(-3, 4) for j in range(-3, 4)}
        best = max(s, key=s.get)
        self.assertLessEqual(max(map(abs, best)), 1, best)

    def test_invisible_boundary_is_impossible(self):
        """Une seule couleur et « aucun contact » demandé : le trait doit être imprimé quand même."""
        _, inst, _, _, meta = make(7, topo=False, label_p=0.0, palette="mono", contacts=False)
        line = meta["edition"]["_ink7"][1] > 0
        self.assertGreater((ndi.distance_transform_edt(~line)[edges(inst)] < 2.5).mean(), 0.75)       # tireté possible

    def test_text_boxes_match_the_ink(self):
        _, _, _, _, meta = make(9, topo=False, label_p=1.0)
        txt = meta["edition"]["_ink7"][4]
        T = [t for t in meta["texts"] if t["k"] == "u" and not t.get("cut")]
        self.assertGreaterEqual(len(T), 2)                # une notation peut tomber dans la marge hors tuile
        self.assertLessEqual({t["s"] for t in T}, {"Qal", "Jm", "Kgr", "γ2"})
        for t in T:
            x0, y0, x1, y1 = [int(round(v)) for v in t["b"]]
            self.assertGreater(txt[y0:y1, x0:x1].mean(), 0.05)

    def test_looks_like_a_scan(self):
        """Du grain dans les aplats, pas d'aplat numérique, une image indexée possible, un trait adouci par l'optique."""
        rgb, inst, _, _, _ = make(4, topo=False, label_p=0.0, pattern_p=0.0)
        flat = ndi.distance_transform_edt(~edges(inst)) > 12
        L = rgb.mean(-1)
        hp = L - ndi.gaussian_filter(L, 2)
        self.assertGreater(hp[flat].std(), 0.8)
        self.assertLess(hp[flat].std(), 9)

    def test_offline_never_touches_the_network(self):
        from unittest import mock
        import urllib.request
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("réseau interdit")):
            self.assertEqual(make(2, topo=True)[4]["edition"]["topo_source"], "fractal")

    def test_every_regime_renders(self):
        import build_v3 as B3
        for regime, _ in B3.REGIME_WEIGHTS:
            ov = B3.regime_overrides(regime, np.random.default_rng(1))
            r = G.tile_from_window(toy_source(), 0, 5120, 10.0, np.random.default_rng(1), ov, layers=True, topo="offline")
            self.assertEqual(int(r[1].max()), 4, regime)

    def test_missing_dip_is_not_printed(self):
        from map_renderer import Boxes, draw_points, N
        texts = []
        draw_points([(N / 2, N / 2, "dip", 30, 999), (N / 3, N / 3, "dip", 30, 45)], np.zeros((N, N), np.uint8),
                    MR.edition(np.random.default_rng(0), "detail50k"), np.random.default_rng(0), Boxes(), texts)
        self.assertEqual([t[1] for t in texts], ["45"])


if __name__ == "__main__":
    unittest.main()
