"""Banc d'ablation CPU contrôlé et reproductible pour GeoRas2Vec v2.

Usage :
    python training/ablate_cpu.py --variants multi_label,aux_bd
    python training/ablate_cpu.py --variants rel_lab,rel_emb --steps 55 --crop 160
"""
import argparse
import json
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
import train_v2 as T2

torch.set_num_threads(min(4, os.cpu_count() or 2))


def make_clean_plate_target(rgb_clean, inst, thin_dark_mask):
    """Construit une cible de plaque couleur propre sur tuiles réelles/synthétiques :
    remplace uniquement les pixels d'encre sombre fine par la médiane locale de leur unité."""
    out = rgb_clean.copy()
    if not thin_dark_mask.any():
        return out
    for uid in np.unique(inst):
        if uid == 0:
            continue
        m_u = inst == uid
        m_ink = m_u & thin_dark_mask
        if not m_ink.any():
            continue
        m_bg = m_u & ~thin_dark_mask
        if m_bg.sum() >= 8:
            med = np.median(rgb_clean[m_bg], axis=0)
            out[m_ink] = med
    return out


VARIANTS = {
    # --- Vague 1 : facteurs v2 de base (1 seul changement vs baseline v0.8) ---
    "v08_base": dict(),
    "global_ctx": dict(sep_ctx_type="transformer"),
    "multi_label": dict(sep_multi_label=True),
    "aux_bd": dict(aux_boundary=True, w_boundary=0.15),
    "mask_flt": dict(mask_flt=True),
    "small_w": dict(small_w=True),
    "unfreeze": dict(unfreeze=True, w_sep=0.15),
    "hard_aug": dict(hard_aug=True),
    # --- Vague 2 : innovations littérature vision / traitement d'images ---
    "sep_coord": dict(sep_ctx_type="coord_att"),
    "seg_coord": dict(seg_coord_att=True),
    "rel_lab": dict(relational_lab=True),
    "rel_emb": dict(relational_emb=True, w_emb=0.25),
    "rel_barrier": dict(relational_barrier=True, aux_boundary=True, w_boundary=0.15),
    "rel_gcbra": dict(relational_lab=True, relational_barrier=True, aux_boundary=True, w_boundary=0.15),
    "fault_strip": dict(fault_strip=True),
    "fault_dec": dict(fault_strip=True, w_cldice=0.35),
    "cldice": dict(w_cldice=0.35),
    "tversky": dict(use_tversky=True),
    # --- Vague 3 : combinaisons gagnantes (uniquement briques validées en Vagues 1 & 2) ---
    "v21_core": dict(
        sep_multi_label=True,
        relational_lab=True,
        fault_strip=True,
        w_cldice=0.35,
        mask_flt=True,
    ),
    "v21_inkbar": dict(
        sep_multi_label=True,
        relational_lab=True,
        relational_ink_barrier=True,
        fault_strip=True,
        w_cldice=0.35,
        mask_flt=True,
    ),
    "v21_weber": dict(
        sep_multi_label=True,
        relational_lab=True,
        relational_weber=True,
        relational_ink_barrier=True,
        fault_strip=True,
        w_cldice=0.35,
        mask_flt=True,
    ),
    "v21_weber_sm": dict(
        sep_multi_label=False,
        relational_lab=True,
        relational_weber=True,
        relational_ink_barrier=True,
        fault_strip=True,
        w_cldice=0.35,
        mask_flt=True,
    ),
    "v21_weber_aug": dict(
        sep_multi_label=True,
        relational_lab=True,
        relational_weber=True,
        relational_ink_barrier=True,
        fault_strip=True,
        w_cldice=0.35,
        mask_flt=True,
        hard_aug=True,
    ),
    "v21_weber_unf": dict(
        sep_multi_label=True,
        relational_lab=True,
        relational_weber=True,
        relational_ink_barrier=True,
        fault_strip=True,
        w_cldice=0.35,
        mask_flt=True,
        hard_aug=True,
        unfreeze=True,
        w_sep=0.20,
    ),
}


def run_variant(name, params, tr_rows, te_rows, steps=55, crop=160, sep_steps=15, seed=100, log_path=None):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    sep_ctx_type = params.get("sep_ctx_type", "none")
    multi_label = bool(params.get("sep_multi_label", False))
    aux_bd = bool(params.get("aux_boundary", False))
    mask_flt = bool(params.get("mask_flt", False))
    small_w = bool(params.get("small_w", False))
    unfreeze = bool(params.get("unfreeze", False))
    hard_aug = bool(params.get("hard_aug", False))
    seg_coord = bool(params.get("seg_coord_att", False))
    rel_lab = bool(params.get("relational_lab", False))
    rel_weber = bool(params.get("relational_weber", False))
    rel_emb = bool(params.get("relational_emb", False))
    rel_barrier = bool(params.get("relational_barrier", False))
    rel_ink_barrier = bool(params.get("relational_ink_barrier", False))
    fault_strip = bool(params.get("fault_strip", False))
    w_boundary = float(params.get("w_boundary", 0.15 if aux_bd else 0.0))
    w_sep = float(params.get("w_sep", 0.15 if unfreeze else 0.0))
    w_emb = float(params.get("w_emb", 0.0))
    w_cldice = float(params.get("w_cldice", 0.0))
    use_tversky = bool(params.get("use_tversky", False))
    w_fault = float(params.get("w_fault", 0.5))
    f_pw = float(params.get("fault_pos_weight", 10.0))

    cfg = dict(
        arch="unetpp",
        encoder="resnet18",
        sep_encoder="resnet18",
        sep=True,
        sep_global_context=(sep_ctx_type != "none"),
        sep_ctx_type=sep_ctx_type,
        sep_multi_label=multi_label,
        seg_coord_att=seg_coord,
        relational_lab=rel_lab,
        relational_weber=rel_weber,
        relational_emb=rel_emb,
        relational_barrier=rel_barrier,
        relational_ink_barrier=rel_ink_barrier,
        fault_strip=fault_strip,
        aux_boundary=aux_bd or rel_barrier,
        offsets=M.OFFSETS,
        version="2.1",
    )
    m = M2.GeoRas2VecV2(cfg, pretrained=False).train()
    n_params = sum(p.numel() for p in m.parameters()) / 1e6

    ds = T2.GeoV2TrainDataset(
        tr_rows,
        steps=steps + sep_steps,
        batch_size=4,
        crop=crop,
        p_topo=0.35 if hard_aug else 0.25,
        p_hard_color=0.15 if hard_aug else 0.0,
        p_hillshade=0.10 if hard_aug else 0.0,
        p_fold=0.05 if hard_aug else 0.0,
        small_weight=small_w,
        seed=seed,
    )
    it = iter(torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False))

    # Phase A : pré-chauffage du séparateur (strictement identique à la baseline sauf options sep)
    m.set_separator_trainable(True, freeze_bn=False)
    opt_s = torch.optim.AdamW(m.sep.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(sep_steps):
        bx, _, _, _, _, _, bink, bplate = next(it)
        opt_s.zero_grad(set_to_none=True)
        pl, ink_lg = m.sep(bx)
        wpix = 1.0 + 4.0 * (bink[:, 6:7] > 0.5).float()
        l_pl = (torch.abs(pl - bplate) * wpix).mean() * 4.0
        if multi_label:
            l_ik = F.binary_cross_entropy_with_logits(ink_lg, bink)
        else:
            l_ik = F.cross_entropy(ink_lg, bink.argmax(dim=1))
        (l_pl + l_ik).backward()
        opt_s.step()

    # Phase B : entraînement du segmenteur (et dégel optionnel du séparateur)
    m.set_separator_trainable(False)
    loss_fn = M2.GeoRas2VecLossV2(
        fault_pos_weight=f_pw,
        w_fault=w_fault,
        w_boundary=w_boundary,
        w_sep=w_sep,
        w_emb=w_emb,
        w_cldice=w_cldice,
        use_tversky=use_tversky,
    )
    opt = T2.build_optimizer(m, lr=1e-3, sep_lr_scale=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-3, 1e-4], total_steps=steps, pct_start=0.1)
    last_parts = {}
    for step in range(1, steps + 1):
        if unfreeze and step == (2 * steps) // 3:
            m.set_separator_trainable(True, freeze_bn=True)
        bx, baff, bmask, bflt, bhf, bbd, bink, bplate = next(it)
        opt.zero_grad(set_to_none=True)
        out = m(bx, return_aux=True)
        loss, last_parts = loss_fn(
            out,
            baff,
            bmask,
            bflt,
            has_fault_gt=bhf if mask_flt else None,
            bd_gt=bbd if aux_bd else None,
            plate_gt=bplate if (unfreeze and not m.freeze_sep) else None,
            ink_gt=bink if (unfreeze and not m.freeze_sep) else None,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        sched.step()

    conds = [
        ("clean", None),
        ("topo", lambda rgb, i: A3.topo_overlay_with_mask(rgb, random.Random(1000 + i), strength=0.8)[0]),
        ("color", lambda rgb, i: A3.compress_unit_colors(rgb, random.Random(2000 + i), alpha=0.55)),
    ]
    res = {cn: T2.evaluate_tiles(m, te_rows, xform=xf, fthr=0.3) for cn, xf in conds}
    dt = time.time() - t0
    summary = dict(
        variant=name,
        params_M=round(n_params, 2),
        steps=steps,
        crop=crop,
        n_test=len(te_rows),
        seed=seed,
        seconds=round(dt, 1),
        ARAND=round(float(np.mean([r["ARAND"] for r in res.values()])), 4),
        surface=round(float(np.mean([r["surface"] for r in res.values()])), 4),
        grandes=round(float(np.mean([r["grandes"] for r in res.values()])), 4),
        petites=round(float(np.mean([r["petites"] for r in res.values()])), 4),
        p40_200=round(float(np.mean([r["p40_200"] for r in res.values()])), 4),
        bord_F=round(float(np.mean([r["bord_F"] for r in res.values()])), 4),
        F1_failles=round(float(np.mean([r["F1_failles"] for r in res.values()])), 4),
        clean_ARAND=round(float(res["clean"]["ARAND"]), 4),
        topo_ARAND=round(float(res["topo"]["ARAND"]), 4),
        color_ARAND=round(float(res["color"]["ARAND"]), 4),
        clean_surf=round(float(res["clean"]["surface"]), 4),
        topo_surf=round(float(res["topo"]["surface"]), 4),
        color_surf=round(float(res["color"]["surface"]), 4),
        clean_F1=round(float(res["clean"]["F1_failles"]), 4),
        topo_F1=round(float(res["topo"]["F1_failles"]), 4),
        color_F1=round(float(res["color"]["F1_failles"]), 4),
        last_loss=round(float(last_parts.get("total", 0.0)), 4),
    )
    print(
        f"{name:14s} ({n_params:4.1f}M) | {dt:4.0f}s | "
        f"ARAND={summary['ARAND']:.4f} Surf={summary['surface']:5.1%} "
        f"Gr={summary['grandes']:5.1%} Pt={summary['petites']:4.1%} "
        f"bF={summary['bord_F']:.3f} F1={summary['F1_failles']:.3f} | "
        f"cl={summary['clean_ARAND']:.3f} tp={summary['topo_ARAND']:.3f} co={summary['color_ARAND']:.3f}",
        flush=True,
    )
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True, help="Comma-separated list of variant keys")
    ap.add_argument("--sample-dir", default="/home/antigravity/georas_work/hf_sample")
    ap.add_argument("--steps", type=int, default=55)
    ap.add_argument("--crop", type=int, default=160)
    ap.add_argument("--sep-steps", type=int, default=15)
    ap.add_argument("--n-test-per-kind", type=int, default=6)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--log", default="/home/antigravity/georas_work/ablation_results.jsonl")
    args = ap.parse_args()

    tr = T2.load_npz_dir(args.sample_dir, "train")
    te = T2.load_npz_dir(args.sample_dir, "test")
    n = args.n_test_per_kind
    te_sub = [r for r in te if r["kind"] == "real"][:n] + [r for r in te if r["kind"] != "real"][:n]

    for key in [k.strip() for k in args.variants.split(",") if k.strip()]:
        if key not in VARIANTS:
            raise SystemExit(f"Unknown variant: {key}. Available: {sorted(VARIANTS)}")
        run_variant(
            key,
            VARIANTS[key],
            tr,
            te_sub,
            steps=args.steps,
            crop=args.crop,
            sep_steps=args.sep_steps,
            seed=args.seed,
            log_path=args.log,
        )


if __name__ == "__main__":
    main()
