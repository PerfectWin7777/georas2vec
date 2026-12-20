"""Tests unitaires et mathématiques pour GeoRas2Vec v2.1 (modules, pertes, warm-start, Dataset v3)."""
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "georas2vec"), str(ROOT / "training"), str(ROOT / "dataset")]

try:
    import numpy as np
    import aug_v3 as A3

    HAS_NUMPY_AUG = True
except Exception:
    HAS_NUMPY_AUG = False

try:
    import torch
    import segmentation_models_pytorch  # noqa: F401
    import gc_model as M
    import model_v2 as M2
    import modules_v2 as MOD
    import pipeline as P
    import train_v2 as T2

    HAS_TORCH_STACK = HAS_NUMPY_AUG
except Exception:
    HAS_TORCH_STACK = False

try:
    import build_v3 as B3

    HAS_BUILD_V3 = HAS_NUMPY_AUG
except Exception:
    HAS_BUILD_V3 = False


@unittest.skipUnless(HAS_TORCH_STACK, "PyTorch / SMP / Numba stack not installed")
class TestModulesV2Math(unittest.TestCase):
    def test_geodesic_path_barrier_exact_on_clean_boundary(self):
        """Vérifie le théorème discret : sur frontière 2-px perpendiculaire, pairwise_path_barrier == (1 - aff_gt)."""
        H, W = 64, 64
        # Frontière verticale pure : exact sur tous les décalages horizontaux (0, 1), (0, 3), (0, 9), (0, 27)
        inst_v = np.ones((H, W), dtype=np.int32)
        inst_v[:, 32:] = 2
        aff_v, mask_v = M.affinity_targets(inst_v)
        b_v = torch.from_numpy(M2.boundary_target(inst_v))[None, None]
        bp_v = MOD.pairwise_path_barrier(b_v, M.OFFSETS)[0].numpy()
        for k, (dy, dx) in enumerate(M.OFFSETS):
            if dy == 0 and dx != 0:
                valid = mask_v[k] > 0.5
                diff = np.abs(bp_v[k][valid] - (1.0 - aff_v[k][valid])).max()
                self.assertEqual(diff, 0.0, f"Mismatch on horizontal offset {(dy, dx)}: max_diff={diff}")

        # Frontière horizontale pure : exact sur tous les décalages verticaux (1, 0), (3, 0), (9, 0), (27, 0)
        inst_h = np.ones((H, W), dtype=np.int32)
        inst_h[36:, :] = 2
        aff_h, mask_h = M.affinity_targets(inst_h)
        b_h = torch.from_numpy(M2.boundary_target(inst_h))[None, None]
        bp_h = MOD.pairwise_path_barrier(b_h, M.OFFSETS)[0].numpy()
        for k, (dy, dx) in enumerate(M.OFFSETS):
            if dx == 0 and dy != 0:
                valid = mask_h[k] > 0.5
                diff = np.abs(bp_h[k][valid] - (1.0 - aff_h[k][valid])).max()
                self.assertEqual(diff, 0.0, f"Mismatch on vertical offset {(dy, dx)}: max_diff={diff}")

    def test_strip_fault_head_strictly_decoupled_gradients(self):
        """Vérifie que StripFaultHead(detach_trunk=True) ne renvoie AUCUN gradient dans dec_feat."""
        head = MOD.StripFaultHead(16, mid_ch=16, detach_trunk=True)
        dec = torch.randn(1, 16, 32, 32, requires_grad=True)
        base = torch.randn(1, 1, 32, 32, requires_grad=True)
        out = head(dec, base)
        out.sum().backward()
        self.assertIsNone(dec.grad)
        self.assertIsNone(base.grad)
        head_grad = sum(p.grad.abs().sum().item() for p in head.parameters() if p.grad is not None)
        self.assertGreater(head_grad, 0.0)

    def test_soft_dice_no_weight_squared_bug(self):
        """Vérifie que _soft_dice_loss reste >= 0 même avec poids >> 1 (correction du bug w² de v0.8)."""
        p = torch.ones(2, 4, 16, 16)
        t = torch.ones(2, 4, 16, 16)
        w = torch.full_like(p, 8.0)
        val = float(M2._soft_dice_loss(p, t, weight=w))
        self.assertGreaterEqual(val, 0.0)
        self.assertLess(val, 1e-5)

    def test_soft_cldice_and_tversky_bounds(self):
        t = torch.zeros(1, 1, 32, 32)
        t[:, :, 16, 4:28] = 1.0
        perfect = MOD.soft_cldice_loss(t, t, iters=3)
        wrong = MOD.soft_cldice_loss(1.0 - t, t, iters=3)
        self.assertLess(float(perfect), 0.05)
        self.assertGreater(float(wrong), 0.5)
        tv = MOD.focal_tversky_loss(t, t)
        self.assertLess(float(tv), 0.05)

    def test_weber_norm_contrast_invariance(self):
        """La normalisation de Weber préserve la séparation relative quand le contraste Lab est compressé."""
        head = MOD.RelationalAffinityHead(16, M.OFFSETS, use_lab_delta=True, weber_norm=True)
        lab_vivid = torch.zeros(1, 3, 32, 32)
        lab_vivid[:, 1, :, 16:] = 0.60
        lab_faded = lab_vivid * 0.40
        d_vivid = head._scale_delta(MOD.pairwise_feature_l2(lab_vivid, [(0, 3)]))
        d_faded = head._scale_delta(MOD.pairwise_feature_l2(lab_faded, [(0, 3)]))
        self.assertGreater(float(d_vivid.max()), 1.0)
        self.assertGreater(float(d_faded.max()), 1.0)


@unittest.skipUnless(HAS_TORCH_STACK, "PyTorch / SMP / Numba stack not installed")
class TestGeoRas2VecV2Model(unittest.TestCase):
    def test_warmstart_v08_to_v21_bit_exact(self):
        torch.manual_seed(42)
        x = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
        cfg08 = dict(
            arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
            sep_global_context=False, sep_ctx_type="none", sep_multi_label=False,
            relational_lab=False, relational_weber=False, relational_ink_barrier=False,
            fault_strip=False, aux_boundary=False, offsets=M.OFFSETS,
        )
        m08 = M2.GeoRas2VecV2(cfg08, pretrained=False).eval()
        with torch.no_grad():
            y08 = m08(x)

        cfg21 = dict(
            arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
            sep_global_context=False, sep_ctx_type="none", sep_multi_label=False,
            relational_lab=True, relational_weber=True, relational_ink_barrier=True,
            fault_strip=True, aux_boundary=False, offsets=M.OFFSETS, version="2.1",
        )
        m21 = M2.GeoRas2VecV2(cfg21, pretrained=False).eval()
        m21.load_v08_checkpoint(m08.state_dict())
        with torch.no_grad():
            y21 = m21(x)
        self.assertEqual(float((y08 - y21).abs().max()), 0.0)

    def test_has_fault_gt_zero_masking_exact(self):
        cfg21 = dict(
            arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
            offsets=M.OFFSETS, version="2.1",
        )
        m = M2.GeoRas2VecV2(cfg21, pretrained=False).train()
        x = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
        out = m(x, return_aux=True)
        aff_gt = torch.randint(0, 2, (2, len(M.OFFSETS), 64, 64)).float()
        aff_mask = torch.ones_like(aff_gt)
        flt_gt = torch.ones(2, 1, 64, 64)
        loss_fn = M2.GeoRas2VecLossV2(w_cldice=0.35)
        _, parts = loss_fn(out, aff_gt, aff_mask, flt_gt, has_fault_gt=torch.zeros(2))
        self.assertEqual(parts["fault"], 0.0)

    def test_fp16_checkpoint_pipeline_roundtrip(self):
        cfg21 = dict(
            arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
            offsets=M.OFFSETS, version="2.1",
        )
        m = M2.GeoRas2VecV2(cfg21, pretrained=False).eval()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "v21_fp16.pt")
            T2.save_fp16_checkpoint(m, p, step=10, val_score=0.123)
            m2 = P.load_model(p, device="cpu")
            self.assertIsInstance(m2, M2.GeoRas2VecV2)
            x = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
            with torch.no_grad():
                y = m2(x)
            self.assertEqual(tuple(y.shape), (1, len(M.OFFSETS) + 1, 64, 64))


class TestDatasetV3Utils(unittest.TestCase):
    @unittest.skipUnless(HAS_BUILD_V3, "GIS/Parquet dependencies not installed")
    def test_ink_bitmask_roundtrip(self):
        rng = np.random.default_rng(7)
        ink = (rng.random((7, 64, 64)) > 0.7).astype(np.float32)
        bm = B3.pack_ink_bitmask(ink)
        self.assertEqual(bm.dtype, np.uint8)
        rec = B3.unpack_ink_bitmask(bm)
        np.testing.assert_array_equal(rec, ink)

    @unittest.skipUnless(HAS_BUILD_V3, "GIS/Parquet dependencies not installed")
    def test_align_real_window_recovers_shift(self):
        H, W = 128, 128
        inst = np.ones((H, W), dtype=np.int32)
        inst[30:90, 40:100] = 2
        inst[60:110, 15:65] = 3
        rgb = np.full((H, W, 3), [220, 200, 150], dtype=np.uint8)
        rgb[inst == 2] = [110, 180, 120]
        rgb[inst == 3] = [180, 110, 160]
        rgb_shifted = np.roll(np.roll(rgb, 3, axis=0), -2, axis=1)
        dy, dx, score = B3.align_real_window(rgb_shifted, inst, max_shift=8)
        self.assertEqual((dy, dx), (3, -2))
        self.assertGreater(score, 0.8)

    @unittest.skipUnless(HAS_NUMPY_AUG, "NumPy / SciPy not installed")
    def test_aug_v3_transforms_and_multilabel_ink(self):
        rng = random.Random(123)
        rgb = np.full((128, 128, 3), [210, 190, 140], dtype=np.uint8)
        rgb[:, 64:] = [140, 190, 210]
        inst = np.ones((128, 128), dtype=np.int32)
        inst[:, 64:] = 2
        flt = np.zeros((128, 128), dtype=np.uint8)
        flt[64, 10:118] = 1
        out_t, tmask = A3.topo_overlay_with_mask(rgb, rng, strength=0.8)
        self.assertEqual(out_t.shape, rgb.shape)
        self.assertEqual(tmask.dtype, bool)
        out_c = A3.compress_unit_colors(rgb, rng, alpha=0.5)
        self.assertEqual(out_c.dtype, np.uint8)
        out_h = A3.add_hillshade(rgb, rng)
        self.assertEqual(out_h.shape, rgb.shape)
        out_f = A3.add_paper_fold(rgb, rng)
        self.assertEqual(out_f.shape, rgb.shape)
        ink = A3.derive_multilabel_ink(out_t, inst, flt, topo_mask=tmask)
        self.assertEqual(ink.shape, (7, 128, 128))
        self.assertTrue(((ink >= 0.0) & (ink <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
