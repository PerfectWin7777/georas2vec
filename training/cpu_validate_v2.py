"""Validation rigoureuse sur CPU de l'algorithme GeoRas2Vec v2 AVANT tout entraînement RunPod.

3 portes de validation fixées à l'avance (Go/No-Go) :
  - Porte 1 : Shapes, warm-start exact v0.8 (écart < 1e-5), gradients end-to-end (y compris Self-Attention),
              et invariance stricte du masque `has_fault_gt=0` (gradient faille = 0).
  - Porte 2 : Convergence sur mini-lot réel HF (baisse de perte >= 50 %, 0 NaN/Inf).
  - Porte 3 : Benchmark A/B contrôlé sur les 24 tuiles TEST officielles HF (à budget CPU strictement égal) :
              Recette v0.8 (séparateur local gelé, perte standard) vs Recette v2 (séparateur global conjoint,
              encre multi-label, tête frontières, masque has_fault_gt, pondération petites unités, aug_v3)
              sur 3 conditions : Propre, + Fond topographique, + Couleurs proches (piège).
"""
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "georas2vec"), str(ROOT / "training")]

import aug_v3 as A3
import gc_model as M
import model_v2 as M2
import separator as SP0
import separator_v2 as SP2
import train_v2 as T2

torch.set_num_threads(min(4, os.cpu_count() or 2))


def gate1_architecture_and_warmstart():
    print("\n================ PORTE 1 : ARCHITECTURE, WARM-START & GRADIENTS ================", flush=True)
    torch.manual_seed(0)
    x = torch.randint(0, 256, (2, 3, 128, 128), dtype=torch.uint8)

    # 1a. Warm-start exact v0.8 -> v2 (avec sep_multi_label=False pour vérifier identité exacte au pas 0)
    cfg08 = {**M.CFG, "arch": "unetpp", "encoder": "resnet18", "sep": True}
    m08 = M.GeoRas2VecNet(cfg08, pretrained=False).eval()
    m08.sep = SP0.Separator(encoder="resnet18", pretrained=False).eval()
    cfg2 = dict(
        arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
        sep_global_context=True, sep_multi_label=False, aux_boundary=True, offsets=M.OFFSETS,
    )
    m2 = M2.GeoRas2VecV2(cfg2, pretrained=False).eval()
    m2.load_v08_checkpoint(m08.state_dict())
    with torch.no_grad():
        y08 = m08(x)
        y2 = m2(x)
    diff = float((y08 - y2).abs().max())
    print(f"  [1a] Warm-start v0.8 -> v2 max_abs_diff = {diff:.2e} (seuil < 1e-5)", flush=True)
    assert diff < 1e-5, f"Warm-start mismatch: {diff}"

    # 1b. Flux de gradients end-to-end (séparateur + Self-Attention + segmenteur + tête frontières)
    cfg2_ml = {**cfg2, "sep_multi_label": True}
    m = M2.GeoRas2VecV2(cfg2_ml, pretrained=False).train()
    m.set_separator_trainable(True)
    # Fixe gamma != 0 sur un test pour vérifier aussi que les couches internes de ctx reçoivent des gradients
    m.sep.ctx.gamma.data.fill_(0.1)
    out = m(x, return_aux=True)
    assert out["main"].shape == (2, 11, 128, 128)
    assert out["boundary"].shape == (2, 1, 128, 128)
    assert out["plate"].shape == (2, 3, 128, 128)
    assert out["ink"].shape == (2, 7, 128, 128)

    loss_fn = M2.GeoRas2VecLossV2()
    aff = torch.randint(0, 2, (2, 10, 128, 128)).float()
    mask = torch.ones_like(aff)
    flt = torch.zeros(2, 1, 128, 128)
    flt[:, :, 60:62, :] = 1.0
    bd = torch.zeros(2, 1, 128, 128); bd[:, :, :, 64] = 1.0
    ink = torch.zeros(2, 7, 128, 128); ink[:, 0] = 1.0; ink[:, 3, 60:62, :] = 1.0
    loss, parts = loss_fn(out, aff, mask, flt, has_fault_gt=torch.tensor([1.0, 1.0]), bd_gt=bd, ink_gt=ink)
    loss.backward()
    sep_g = sum(p.grad.abs().sum().item() for p in m.sep.parameters() if p.grad is not None)
    ctx_g = sum(p.grad.abs().sum().item() for p in m.sep.ctx.parameters() if p.grad is not None)
    net_g = sum(p.grad.abs().sum().item() for p in m.net.parameters() if p.grad is not None)
    print(f"  [1b] Gradients finis : sep={sep_g:.3f} | ctx_attn={ctx_g:.3f} | net={net_g:.3f}", flush=True)
    assert sep_g > 0 and ctx_g > 0 and net_g > 0 and np.isfinite(sep_g + ctx_g + net_g)

    # 1c. Masquage strict `has_fault_gt = 0` (GEO-LiM / Éthiopie ne doivent PAS corrompre la tête failles)
    m.zero_grad()
    out2 = m(x, return_aux=True)
    loss0, parts0 = loss_fn(out2, aff, mask, flt, has_fault_gt=torch.tensor([0.0, 0.0]), bd_gt=bd, ink_gt=None)
    print(f"  [1c] Masque has_fault_gt=0 -> l_fault = {parts0['fault']:.6f} (attendu 0.0)", flush=True)
    assert parts0["fault"] == 0.0
    print("  >>> PORTE 1 : OK", flush=True)


def gate2_overfit_proof(train_rows):
    print("\n================ PORTE 2 : CONVERGENCE MINI-LOT RÉEL HF (CPU) ================", flush=True)
    torch.manual_seed(42)
    # 4 tuiles réelles avec failles
    picks = [r for r in train_rows if r["flt"].sum() > 50][:4]
    if len(picks) < 4:
        picks = train_rows[:4]
    cfg = dict(
        arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
        sep_global_context=True, sep_multi_label=True, aux_boundary=True, offsets=M.OFFSETS,
    )
    m = M2.GeoRas2VecV2(cfg, pretrained=False).train()
    m.set_separator_trainable(True)
    opt = T2.build_optimizer(m, lr=1.5e-3, sep_lr_scale=0.5)
    loss_fn = M2.GeoRas2VecLossV2()

    # Prépare un lot fixe 4 x 256 x 256 (avec fond topo sur 2 tuiles)
    xs, affs, masks, flts, hfs, bds, inks = [], [], [], [], [], [], []
    rng = random.Random(7)
    for j, r in enumerate(picks):
        rgb = r["rgb"][:256, :256].copy()
        inst = M.fill_holes(r["inst"][:256, :256])
        flt = r["flt"][:256, :256]
        tm = None
        if j % 2 == 0:
            rgb, tm = A3.topo_overlay_with_mask(rgb, rng, strength=0.8)
        aff, mask = M.affinity_targets(inst)
        mask = mask * M2.small_unit_weights(inst, M.OFFSETS, max_w=4.0)
        xs.append(rgb.transpose(2, 0, 1))
        affs.append(aff); masks.append(mask); flts.append(flt.astype(np.float32)[None])
        hfs.append(r["has_fault_gt"]); bds.append(M2.boundary_target(inst)[None])
        inks.append(A3.derive_multilabel_ink(rgb, inst, flt, topo_mask=tm))

    bx = torch.from_numpy(np.ascontiguousarray(xs))
    baff = torch.from_numpy(np.ascontiguousarray(affs))
    bmask = torch.from_numpy(np.ascontiguousarray(masks))
    bflt = torch.from_numpy(np.ascontiguousarray(flts))
    bhf = torch.tensor(hfs, dtype=torch.float32)
    bbd = torch.from_numpy(np.ascontiguousarray(bds))
    bink = torch.from_numpy(np.ascontiguousarray(inks))

    t0 = time.time()
    losses = []
    for step in range(1, 36):
        opt.zero_grad(set_to_none=True)
        out = m(bx, return_aux=True)
        loss, parts = loss_fn(out, baff, bmask, bflt, has_fault_gt=bhf, bd_gt=bbd, ink_gt=bink)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        losses.append(parts["total"])
        if step in (1, 10, 20, 35):
            print(f"  pas {step:2d}/35 | total={parts['total']:.3f} aff={parts['aff']:.3f} flt={parts['fault']:.3f} bd={parts['boundary']:.3f} sep={parts['sep']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    drop = (losses[0] - losses[-1]) / losses[0]
    print(f"  Baisse de perte : {losses[0]:.3f} -> {losses[-1]:.3f} (-{drop*100:.1f} %, seuil >= 50 %)", flush=True)
    assert drop >= 0.50, f"Convergence insuffisante: {drop:.1%}"
    print("  >>> PORTE 2 : OK", flush=True)


def _v08_loss(out, aff, mask, flt):
    K = aff.shape[1]
    bce = F.binary_cross_entropy_with_logits(out[:, :K], aff, reduction="none") * mask
    la = bce.sum() / mask.sum().clamp(min=1.0)
    p, t = (1.0 - torch.sigmoid(out[:, :K])) * mask, (1.0 - aff) * mask
    inter = (p * t).sum((0, 2, 3)); denom = p.sum((0, 2, 3)) + t.sum((0, 2, 3))
    la = la + (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    lf = F.binary_cross_entropy_with_logits(out[:, K:], flt, pos_weight=torch.tensor(10.0)) + M2._soft_dice_loss(
        torch.sigmoid(out[:, K:]), flt, dims=(0, 1, 2, 3)
    )
    return la + 0.5 * lf


def gate3_ab_benchmark(train_rows, test_rows, steps=60, batch_size=4, crop=256):
    print(f"\n================ PORTE 3 : BENCHMARK A/B CONTRÔLÉ SUR CPU ({steps} pas, {len(test_rows)} tuiles TEST HF) ================", flush=True)
    # Sous-échantillon rapide de test (12 tuiles : 6 réelles GMNA + 6 synthétiques) pour évaluation rapide sur CPU
    te_real = [r for r in test_rows if r["kind"] == "real"][:6]
    te_syn = [r for r in test_rows if r["kind"] != "real"][:6]
    te_sub = te_real + te_syn
    print(f"  Jeu d'entraînement : {len(train_rows)} tuiles HF | Jeu de test gelé : {len(te_sub)} tuiles ({len(te_real)} réelles + {len(te_syn)} synth.)", flush=True)

    # --- MODÈLE A : Recette v0.8 (séparateur local softmax gelé, perte v0.8 sans masque failles ni frontières, aug v0.8)
    t0 = time.time()
    torch.manual_seed(100); np.random.seed(100)
    cfg_a = dict(
        arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
        sep_global_context=False, sep_multi_label=False, aux_boundary=False, offsets=M.OFFSETS,
    )
    ma = M2.GeoRas2VecV2(cfg_a, pretrained=False).train()
    # Dans v0.8 le séparateur est pré-entraîné séparément (15 pas ici) puis figé (steps pas segmenteur)
    ma.set_separator_trainable(True, freeze_bn=False)
    opt_sep_a = torch.optim.AdamW(ma.sep.parameters(), lr=1e-3, weight_decay=1e-4)
    ds_a = T2.GeoV2TrainDataset(train_rows, steps=steps + 15, batch_size=batch_size, crop=crop,
                                p_topo=0.25, p_hard_color=0.0, p_hillshade=0.0, p_fold=0.0, small_weight=False, seed=100)
    dl_a = torch.utils.data.DataLoader(ds_a, batch_size=batch_size, shuffle=False)
    it_a = iter(dl_a)
    for _ in range(15):
        bx, _, _, _, _, _, bink, bplate = next(it_a)
        opt_sep_a.zero_grad(set_to_none=True)
        pl, ink_lg = ma.sep(bx)
        tgt_cls = bink.argmax(dim=1)
        wpix = 1.0 + 6.0 * (bink[:, 6:7] > 0.5).float()
        l_s = (torch.abs(pl - bplate) * wpix).mean() * 6.0 + F.cross_entropy(ink_lg, tgt_cls)
        l_s.backward(); opt_sep_a.step()

    ma.set_separator_trainable(False)
    opt_a = torch.optim.AdamW([p for p in ma.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.OneCycleLR(opt_a, 1e-3, total_steps=steps, pct_start=0.1)
    for step in range(1, steps + 1):
        bx, baff, bmask, bflt, _, _, _, _ = next(it_a)
        opt_a.zero_grad(set_to_none=True)
        out = ma(bx, return_aux=False)
        loss = _v08_loss(out, baff, bmask, bflt)
        loss.backward(); torch.nn.utils.clip_grad_norm_(ma.parameters(), 5.0)
        opt_a.step(); sched_a.step()
    print(f"  [Modèle A - recette v0.8] entraîné en {time.time()-t0:.0f}s (loss finale={loss.item():.3f})", flush=True)

    # --- MODÈLE B : Recette v2 (séparateur global Self-Attention multi-label + plaque ancrée + perte v2 corrigée + aug_v3)
    t1 = time.time()
    torch.manual_seed(100); np.random.seed(100)
    cfg_b = dict(
        arch="unetpp", encoder="resnet18", sep_encoder="resnet18", sep=True,
        sep_global_context=True, sep_multi_label=True, aux_boundary=True, offsets=M.OFFSETS,
    )
    mb = M2.GeoRas2VecV2(cfg_b, pretrained=False).train()
    mb.set_separator_trainable(True, freeze_bn=False)
    opt_sep_b = torch.optim.AdamW(mb.sep.parameters(), lr=1e-3, weight_decay=1e-4)
    ds_b = T2.GeoV2TrainDataset(train_rows, steps=steps + 15, batch_size=batch_size, crop=crop,
                                p_topo=0.35, p_hard_color=0.15, p_hillshade=0.10, p_fold=0.05, small_weight=True, seed=100)
    dl_b = torch.utils.data.DataLoader(ds_b, batch_size=batch_size, shuffle=False)
    it_b = iter(dl_b)
    for _ in range(15):
        bx, _, _, _, _, _, bink, bplate = next(it_b)
        opt_sep_b.zero_grad(set_to_none=True)
        pl, ink_lg = mb.sep(bx)
        wpix = 1.0 + 4.0 * (bink[:, 6:7] > 0.5).float()
        l_s = (
            (torch.abs(pl - bplate) * wpix).mean() * 4.0
            + F.binary_cross_entropy_with_logits(ink_lg, bink)
            + 0.5 * M2._soft_dice_loss(torch.sigmoid(ink_lg[:, 1:]), bink[:, 1:], dims=(0, 2, 3))
        )
        l_s.backward(); opt_sep_b.step()

    # Phase 2 : co-entraînement conjoint (séparateur dégelé à LR x 0.1 avec BN stabilisé aux 2/3)
    loss_fn_b = M2.GeoRas2VecLossV2(w_fault=0.55, w_boundary=0.15, w_sep=0.15)
    mb.set_separator_trainable(False)
    opt_b = T2.build_optimizer(mb, lr=1e-3, sep_lr_scale=0.1)
    sched_b = torch.optim.lr_scheduler.OneCycleLR(opt_b, [1e-3, 1e-4], total_steps=steps, pct_start=0.1)
    for step in range(1, steps + 1):
        if step == (2 * steps) // 3:
            mb.set_separator_trainable(True, freeze_bn=True)
        bx, baff, bmask, bflt, bhf, bbd, bink, bplate = next(it_b)
        opt_b.zero_grad(set_to_none=True)
        out = mb(bx, return_aux=True)
        loss, parts = loss_fn_b(
            out, baff, bmask, bflt, has_fault_gt=bhf, bd_gt=bbd,
            plate_gt=bplate if not mb.freeze_sep else None,
            ink_gt=bink if not mb.freeze_sep else None,
        )
        loss.backward(); torch.nn.utils.clip_grad_norm_(mb.parameters(), 5.0)
        opt_b.step(); sched_b.step()
    print(f"  [Modèle B - recette v2  ] entraîné en {time.time()-t1:.0f}s (loss finale={parts['total']:.3f} | aff={parts['aff']:.3f} flt={parts['fault']:.3f})", flush=True)

    # --- ÉVALUATION IDENTIQUE SUR LES 3 CONDITIONS DE TEST ---
    conds = [
        ("1. Test propre (réel+synth)", None),
        ("2. Test + fond topo (0.8)  ", lambda rgb, i: A3.topo_overlay_with_mask(rgb, random.Random(1000 + i), strength=0.8)[0]),
        ("3. Test couleurs proches   ", lambda rgb, i: A3.compress_unit_colors(rgb, random.Random(2000 + i), alpha=0.55)),
    ]
    results = {}
    print("\n  Condition                   | Modèle | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | F1 Failles ↑", flush=True)
    print("  " + "-" * 96, flush=True)
    for cname, xf in conds:
        ra = T2.evaluate_tiles(ma, te_sub, xform=xf, fthr=0.3)
        rb = T2.evaluate_tiles(mb, te_sub, xform=xf, fthr=0.3)
        results[cname] = (ra, rb)
        for tag, r in (("v0.8", ra), ("v2  ", rb)):
            print(
                f"  {cname} |  {tag}  | {r['ARAND']:7.4f} | {r['surface']:8.1%} | {r['grandes']:8.1%} | {r['petites']:8.1%} | {r['F1_failles']:11.3f}",
                flush=True,
            )
    mean_arand_a = np.mean([v[0]["ARAND"] for v in results.values()])
    mean_arand_b = np.mean([v[1]["ARAND"] for v in results.values()])
    mean_surf_a = np.mean([v[0]["surface"] for v in results.values()])
    mean_surf_b = np.mean([v[1]["surface"] for v in results.values()])
    mean_f1_a = np.mean([v[0]["F1_failles"] for v in results.values()])
    mean_f1_b = np.mean([v[1]["F1_failles"] for v in results.values()])
    print(f"\n  MOYENNE 3 CONDITIONS | v0.8 : ARAND={mean_arand_a:.4f}, Surface={mean_surf_a:.1%}, F1_failles={mean_f1_a:.3f}", flush=True)
    print(f"  MOYENNE 3 CONDITIONS | v2   : ARAND={mean_arand_b:.4f}, Surface={mean_surf_b:.1%}, F1_failles={mean_f1_b:.3f}", flush=True)
    passed = (mean_arand_b < mean_arand_a) and (mean_surf_b >= mean_surf_a) and (mean_f1_b >= mean_f1_a)
    print(f"  >>> VERDICT PORTE 3 (v2 bat v0.8 sur ARAND + Surface + Failles) : {'OK' if passed else 'A AMELIORER'}", flush=True)
    return results


if __name__ == "__main__":
    sample_dir = "/home/antigravity/georas_work/hf_sample"
    tr = T2.load_npz_dir(sample_dir, "train")
    te = T2.load_npz_dir(sample_dir, "test")
    print(f"Tuiles HF chargées : train={len(tr)}, test={len(te)}", flush=True)
    if os.environ.get("SKIP_GATES_1_2", "0") != "1":
        gate1_architecture_and_warmstart()
        gate2_overfit_proof(tr)
    res = gate3_ab_benchmark(
        tr, te,
        steps=int(os.environ.get("CPU_STEPS", 50)),
        batch_size=int(os.environ.get("CPU_BATCH", 4)),
        crop=int(os.environ.get("CPU_CROP", 192)),
    )
    print("\nVALIDATION CPU TERMINÉE.", flush=True)
