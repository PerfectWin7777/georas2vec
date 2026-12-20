"""Test de preuve GPU GeoRas2Vec v2.1 vs v0.8 sur le Mini-Dataset v3 (warm-start, AMP FP16, EMA).

Phases :
  0. Évaluation exacte de la baseline `v0.8` sur TOUT le split `test` gelé (367 tuiles dont BRGM Calvados 014)
     + 2 stress tests (fond topo 60 tuiles, couleurs proches 60 tuiles).
  A. Warm-start bit-à-bit exact `v0.8 -> v2.1` + adaptation du séparateur multi-label (`sep_steps=800`).
     La perte `plate` L1 est strictement masquée (`plate_mask=0`) sur les scans réels sans plaque.
  B. Entraînement conjoint `GeoRas2Vec v2.1` (`steps=4500`, AMP FP16, EMA `0.999`, dégel séparateur
     `freeze_bn=True` à `unfreeze_step=3150`, perte `GeoRas2VecLossV2` avec `w_cldice=0.35`).
  C. Rechargement du meilleur `best_fp16.pt` via `pipeline.load_model()` et duel final tête-à-tête
     `v2.1 vs v0.8` sur exactement les mêmes 367 tuiles test + 2 stress tests.
  D. Upload automatique des résultats sous `PerfectWin/georas2vec-model/v2.1-proof/`
     (NE TOUCHE JAMAIS au `best_fp16.pt` racine).

Usage :
  python training/run_gpu_proof_v21.py --data-dir /workspace/georas2vec_v3_mini --out-dir /workspace/proof_out
  python training/run_gpu_proof_v21.py --data-dir /home/antigravity/georas_work/georas2vec_v3_mini --out-dir /tmp/proof_smoke --smoke-test
"""
import argparse
import copy
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "georas2vec"), str(ROOT / "training"), str(ROOT / "dataset")]

import aug_v3 as A3
import build_v3 as B3
import gc_model as M
import model_v2 as M2
import pipeline as P
import seg_eval as SE
import train_v2 as T2

NO_FAULT_SOURCES = {"GEO-LiM", "UNESCO-Ethiopia"}


def read_v3_split_compressed(data_dir, split_prefix, max_rows=None):
    """Charge un split Parquet Zstd v3 en gardant les bytes PNG compressés en RAM (< 3 Go)."""
    cols = ["id", "source", "continent", "kind", "regime", "has_fault_gt", "image", "instances", "faults", "plate", "ink"]
    rows = []
    for sp in sorted(Path(data_dir).glob(f"{split_prefix}-*.parquet")):
        tbl = pq.read_table(sp, columns=cols).to_pylist()
        for r in tbl:
            src = str(r["source"])
            rows.append(
                dict(
                    id=str(r["id"]),
                    source=src,
                    continent=str(r["continent"]),
                    kind=str(r["kind"]),
                    regime=str(r.get("regime", "standard")),
                    has_fault_gt=float(bool(r.get("has_fault_gt", src not in NO_FAULT_SOURCES))),
                    image_b=r["image"]["bytes"],
                    inst_b=r["instances"]["bytes"],
                    flt_b=r["faults"]["bytes"],
                    plate_b=(r["plate"]["bytes"] if r.get("plate") is not None else None),
                    ink_b=(r["ink"]["bytes"] if r.get("ink") is not None else None),
                )
            )
            if max_rows is not None and len(rows) >= max_rows:
                return rows
    return rows


def decode_v3_row(r):
    rgb = np.asarray(Image.open(io.BytesIO(r["image_b"])).convert("RGB"))
    inst = np.asarray(Image.open(io.BytesIO(r["inst_b"]))).astype(np.int32)
    flt = (np.asarray(Image.open(io.BytesIO(r["flt_b"]))) > 0).astype(np.uint8)
    plate = np.asarray(Image.open(io.BytesIO(r["plate_b"])).convert("RGB")) if r["plate_b"] is not None else None
    ink_bm = np.asarray(Image.open(io.BytesIO(r["ink_b"]))).astype(np.uint8) if r["ink_b"] is not None else None
    return rgb, inst, flt, plate, ink_bm


def spread(rows, n):
    if not rows:
        return []
    if n <= 0 or len(rows) <= n:
        return list(rows)
    return [rows[i] for i in np.linspace(0, len(rows) - 1, n).astype(int)]


class V3ParquetDataset(Dataset):
    """Dataset v3 compressé en RAM : 35 % réel / 65 % synth., augmentations sur régimes `standard` uniquement."""

    def __init__(self, rows, steps, batch_size, crop=448, p_real=0.35, seed=2026):
        self.rows = rows
        self.real_idx = [i for i, r in enumerate(rows) if r["kind"] == "real"]
        self.syn_idx = [i for i, r in enumerate(rows) if r["kind"] != "real"]
        self.total = steps * batch_size
        self.crop = crop
        self.p_real = p_real
        self.seed = seed

    def __len__(self):
        return self.total

    def __getitem__(self, i):
        rng = np.random.default_rng([i, self.seed])
        py_rng = random.Random(int(rng.integers(1 << 30)))
        if self.real_idx and self.syn_idx:
            pool = self.real_idx if rng.random() < self.p_real else self.syn_idx
        else:
            pool = self.real_idx or self.syn_idx
        rec = self.rows[pool[int(rng.integers(len(pool)))]]
        rgb, inst, flt, plate, ink_bm = decode_v3_row(rec)
        inst = M.fill_holes(inst)
        has_plate = plate is not None

        H, W = rgb.shape[:2]
        y = int(rng.integers(0, H - self.crop + 1))
        x = int(rng.integers(0, W - self.crop + 1))
        rgb = rgb[y : y + self.crop, x : x + self.crop]
        inst = inst[y : y + self.crop, x : x + self.crop]
        flt = flt[y : y + self.crop, x : x + self.crop]
        if has_plate:
            plate = plate[y : y + self.crop, x : x + self.crop]
        if ink_bm is not None:
            ink_bm = ink_bm[y : y + self.crop, x : x + self.crop]

        k = int(rng.integers(4))
        rgb = np.rot90(rgb, k)
        inst = np.rot90(inst, k)
        flt = np.rot90(flt, k)
        if has_plate:
            plate = np.rot90(plate, k)
        if ink_bm is not None:
            ink_bm = np.rot90(ink_bm, k)
        if rng.random() < 0.5:
            rgb, inst, flt = rgb[:, ::-1], inst[:, ::-1], flt[:, ::-1]
            if has_plate:
                plate = plate[:, ::-1]
            if ink_bm is not None:
                ink_bm = ink_bm[:, ::-1]

        rgb = np.ascontiguousarray(rgb)
        inst = np.ascontiguousarray(inst)
        flt = np.ascontiguousarray(flt)
        if has_plate:
            plate = np.ascontiguousarray(plate)
        if ink_bm is not None:
            ink = B3.unpack_ink_bitmask(np.ascontiguousarray(ink_bm))
        else:
            ink = A3.derive_multilabel_ink(rgb, inst, flt, topo_mask=None)

        # Curriculum : augmentations fortes uniquement sur les tuiles synthétiques `standard` (évite la double dégradation)
        if rec["kind"] != "real" and rec["regime"] == "standard":
            if rng.random() < 0.12:
                a = py_rng.uniform(0.35, 0.70)
                rgb = A3.compress_unit_colors(rgb, py_rng, alpha=a)
                if has_plate:
                    plate = A3.compress_unit_colors(plate, py_rng, alpha=a)
            if rng.random() < 0.10:
                rgb = A3.add_hillshade(rgb, py_rng)
            if rng.random() < 0.05:
                rgb = A3.add_paper_fold(rgb, py_rng)
            if rng.random() < 0.20:
                rgb, tmask = A3.topo_overlay_with_mask(rgb, py_rng)
                ink[6] = np.maximum(ink[6], tmask.astype(np.float32))
                ink[0] = (ink[1:].max(axis=0) < 0.5).astype(np.float32)

        aff, mask = M.affinity_targets(inst)
        if has_plate:
            plate_gt = (plate.astype(np.float32) / 255.0).transpose(2, 0, 1)
            plate_mask = (1.0 + 4.0 * (ink[6:7] > 0.5).astype(np.float32))
        else:
            plate_gt = np.zeros((3, self.crop, self.crop), dtype=np.float32)
            plate_mask = np.zeros((1, self.crop, self.crop), dtype=np.float32)

        return (
            torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy()),
            torch.from_numpy(aff),
            torch.from_numpy(mask),
            torch.from_numpy(flt.astype(np.float32))[None],
            torch.tensor(rec["has_fault_gt"], dtype=torch.float32),
            torch.from_numpy(ink),
            torch.from_numpy(np.ascontiguousarray(plate_gt)),
            torch.from_numpy(np.ascontiguousarray(plate_mask)),
        )


def _summarize_records(df, suffix=""):
    f1 = 2 * df.tp.sum() / max(2 * df.tp.sum() + df.fp.sum() + df.fn.sum(), 1) if (df.tp.sum() + df.fn.sum()) > 0 else np.nan
    f1_50 = (
        2 * df.tp50.sum() / max(2 * df.tp50.sum() + df.fp50.sum() + df.fn50.sum(), 1)
        if (df.tp50.sum() + df.fn50.sum()) > 0
        else np.nan
    )
    out = dict(
        tuiles=int(len(df)),
        ARAND=float(df.ARAND.mean()),
        bord_F=float(df.bF.mean()),
        petites=float(df.s_ok.sum() / max(df.s_n.sum(), 1)),
        p40_200=float(df.t_ok.sum() / max(df.t_n.sum(), 1)),
        grandes=float(df.b_ok.sum() / max(df.b_n.sum(), 1)),
        surface=float(df.surf_ok.sum() / max(df.surf_n.sum(), 1)),
        F1_failles=float(f1) if pd.notna(f1) else np.nan,
        F1_f05=float(f1_50) if pd.notna(f1_50) else np.nan,
    )
    if suffix:
        return {f"{k}{suffix}": v for k, v in out.items()}
    return out


@torch.no_grad()
def evaluate_v3(model, rows, device, xform=None, min_size=20, fthr=0.3):
    model.eval()
    recs = []
    K = len(M.OFFSETS)
    for idx, r in enumerate(rows):
        rgb, inst, flt, _, _ = decode_v3_row(r)
        if xform is not None:
            rgb = xform(rgb, idx)
        x = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy())[None].to(device)
        with torch.autocast(device.type if isinstance(device, torch.device) else device, enabled=str(device).startswith("cuda")):
            logits = model(x)
        probs = torch.sigmoid(logits.float())[0].cpu().numpy()
        aff, pf = probs[:K], probs[K]
        pred = SE.mws(aff, min_size=min_size)
        m = SE.metrics(pred, pf, inst, flt, fthr=fthr)
        m50 = SE.metrics(pred, pf, inst, flt, fthr=0.5)
        m.update(tp50=m50["tp"], fp50=m50["fp"], fn50=m50["fn"], source=r["source"], kind=r["kind"], continent=r["continent"])
        recs.append(m)
    return pd.DataFrame(recs)


def full_test_suite(model, test_rows, device, n_stress=60):
    df = evaluate_v3(model, test_rows, device=device, xform=None, min_size=20, fthr=0.3)
    tables = []
    for (src, kind), g in df.groupby(["source", "kind"]):
        tables.append({"groupe": f"{src} / {kind}", **_summarize_records(g)})
    tables.append({"groupe": "TEST COMPLET", **_summarize_records(df)})

    stress_pool = spread(test_rows, min(n_stress, len(test_rows)))
    df_tp = evaluate_v3(
        model,
        stress_pool,
        device=device,
        xform=lambda rgb, i: A3.topo_overlay_with_mask(rgb, random.Random(1000 + i), strength=0.8)[0],
        min_size=20,
        fthr=0.3,
    )
    tables.append({"groupe": f"STRESS Topo ({len(stress_pool)} tuiles)", **_summarize_records(df_tp)})

    df_cl = evaluate_v3(
        model,
        stress_pool,
        device=device,
        xform=lambda rgb, i: A3.compress_unit_colors(rgb, random.Random(2000 + i), alpha=0.55),
        min_size=20,
        fthr=0.3,
    )
    tables.append({"groupe": f"STRESS Couleurs proches ({len(stress_pool)} tuiles)", **_summarize_records(df_cl)})
    return pd.DataFrame(tables).round(4)


def build_val_subset(val_rows, max_total=96):
    groups = {}
    for r in val_rows:
        groups.setdefault((r["source"], r["kind"]), []).append(r)
    per_real = 20
    per_syn = max(4, (max_total - per_real * sum(1 for k in groups if k[1] == "real")) // max(1, sum(1 for k in groups if k[1] != "real")))
    picked = []
    for key in sorted(groups):
        n = per_real if key[1] == "real" else per_syn
        picked.extend(spread(groups[key], n))
    return picked[:max_total]


def val_score_v3(model, val_sub, device):
    df = evaluate_v3(model, val_sub, device=device, xform=None, min_size=20, fthr=0.3)
    real_df = df[df["kind"] == "real"]
    syn_df = df[df["kind"] != "real"]
    real_ar = float(real_df.ARAND.mean()) if len(real_df) else float(df.ARAND.mean())
    syn_ar = float(syn_df.ARAND.mean()) if len(syn_df) else float(df.ARAND.mean())
    score = 0.5 * (real_ar + syn_ar)
    brgm = df[(df["source"] == "BRGM-50k") & (df["kind"] == "real")]
    brgm_ar = float(brgm.ARAND.mean()) if len(brgm) else np.nan
    s = _summarize_records(df)
    return score, real_ar, syn_ar, brgm_ar, s


def build_comparison_table(df08, df21):
    m = df08.merge(df21, on="groupe", suffixes=("_v08", "_v21"))
    out = pd.DataFrame(
        {
            "groupe": m["groupe"],
            "tuiles": m["tuiles_v21"],
            "ARAND_v08": m["ARAND_v08"],
            "ARAND_v21": m["ARAND_v21"],
            "dARAND": (m["ARAND_v21"] - m["ARAND_v08"]).round(4),
            "surf_v08": m["surface_v08"],
            "surf_v21": m["surface_v21"],
            "petites_v08": m["petites_v08"],
            "petites_v21": m["petites_v21"],
            "p40_200_v08": m["p40_200_v08"],
            "p40_200_v21": m["p40_200_v21"],
            "grandes_v08": m["grandes_v08"],
            "grandes_v21": m["grandes_v21"],
            "F1_v08": m["F1_failles_v08"],
            "F1_v21": m["F1_failles_v21"],
            "dF1": (m["F1_failles_v21"] - m["F1_failles_v08"]).round(4),
            "F1_05_v08": m["F1_f05_v08"],
            "F1_05_v21": m["F1_f05_v21"],
        }
    )
    return out


def make_optimizer_v21(model, lr=2.5e-4, head_lr_scale=3.0, sep_lr_scale=0.1, weight_decay=1e-4):
    sep_params = list(model.sep.parameters()) if model.sep is not None else []
    sep_ids = {id(p) for p in sep_params}
    head_params = []
    if getattr(model, "rel_head", None) is not None:
        head_params.extend(model.rel_head.parameters())
    if getattr(model, "fault_head", None) is not None:
        head_params.extend(model.fault_head.parameters())
    head_ids = {id(p) for p in head_params}
    net_params = [p for p in model.parameters() if id(p) not in sep_ids and id(p) not in head_ids]
    groups = [
        {"params": net_params, "lr": lr},
        {"params": head_params, "lr": lr * head_lr_scale},
        {"params": sep_params, "lr": lr * sep_lr_scale},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def gentle_init_new_gates(model):
    """Initialisation douce des portes v2.1 après warm-start v0.8 (évite les gradients nuls sans choc initial)."""
    with torch.no_grad():
        if model.rel_head is not None:
            if getattr(model.rel_head, "use_lab_delta", False):
                model.rel_head.plate_delta_w.fill_(0.25)
                model.rel_head.raw_delta_w.fill_(0.15)
            if getattr(model.rel_head, "use_path_barrier", False):
                model.rel_head.barrier_w.fill_(0.25)
        if model.fault_head is not None:
            model.fault_head.gamma.fill_(0.25)


def upload_proof_to_hf(out_dir, repo_id, subdir):
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[HF] HF_TOKEN absent — upload ignoré.", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    keep = ["best_fp16.pt", "history.csv", "v08_test_metrics.csv", "v21_test_metrics.csv", "comparison_v08_vs_v21.csv", "metrics.json"]
    for fn in keep:
        fp = Path(out_dir) / fn
        if fp.exists():
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"{subdir}/{fn}",
                repo_id=repo_id,
                repo_type="model",
            )
            print(f"[HF] Uploaded {repo_id}/{subdir}/{fn} ({fp.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="/workspace/proof_out")
    ap.add_argument("--v08-ckpt", default="")
    ap.add_argument("--sep-steps", type=int, default=800)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--unfreeze-step", type=int, default=3150)
    ap.add_argument("--eval-every", type=int, default=900)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=448)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--push-hf", default="PerfectWin/georas2vec-model")
    ap.add_argument("--hf-subdir", default="v2.1-proof")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        dev = torch.device("cpu")
        args.sep_steps = 1
        args.steps = 2
        args.unfreeze_step = 2
        args.eval_every = 1
        args.batch = 2
        args.crop = 128
        max_rows = 4
        eval_max = 2
        n_stress = 2
        print("[SMOKE TEST] CPU mode (resnet18, tiny batch/steps, no HF download/upload)", flush=True)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        max_rows = None
        eval_max = 96
        n_stress = 60
        print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)

    # Chargement compressé en mémoire
    train_rows = read_v3_split_compressed(args.data_dir, "train", max_rows=max_rows)
    val_rows = read_v3_split_compressed(args.data_dir, "validation", max_rows=max_rows)
    test_rows = read_v3_split_compressed(args.data_dir, "test", max_rows=max_rows)
    if args.smoke_test:
        val_rows = val_rows[:eval_max]
        test_rows = test_rows[:eval_max]
    val_sub = build_val_subset(val_rows, max_total=eval_max)
    print(f"Données v3 : train={len(train_rows)} | val={len(val_rows)} (suivi {len(val_sub)}) | test={len(test_rows)}", flush=True)

    # ------------------------------------------------------------ Phase 0 : Baseline v0.8
    if args.smoke_test:
        cfg08 = dict(
            arch="unetpp",
            encoder="resnet18",
            sep_encoder="resnet18",
            sep=True,
            sep_global_context=False,
            sep_ctx_type="none",
            sep_multi_label=False,
            relational_lab=False,
            relational_weber=False,
            relational_ink_barrier=False,
            fault_strip=False,
            aux_boundary=False,
            offsets=M.OFFSETS,
            version="0.8",
        )
        m08 = M2.GeoRas2VecV2(cfg08, pretrained=False).to(dev).eval()
        v08_sd = m08.state_dict()
        cfg21 = {**M2.DEFAULT_CFG_V2, "encoder": "resnet18", "sep_encoder": "resnet18"}
    else:
        ckpt_path = args.v08_ckpt
        if not ckpt_path:
            from huggingface_hub import hf_hub_download

            ckpt_path = hf_hub_download(
                "PerfectWin/georas2vec-model",
                "best_fp16.pt",
                token=os.environ.get("HF_TOKEN") or None,
            )
        print(f"Baseline v0.8 checkpoint: {ckpt_path}", flush=True)
        m08 = P.load_model(ckpt_path, device=str(dev))
        ck08 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        v08_sd = {k: v.float() for k, v in ck08["state_dict"].items()}
        cfg21 = {**M2.DEFAULT_CFG_V2, "offsets": list(ck08["cfg"]["offsets"]), "encoder": ck08["cfg"].get("encoder", "efficientnet-b4")}

    print("\n=== PHASE 0 : Baseline v0.8 sur test gelé ===", flush=True)
    df08 = full_test_suite(m08, test_rows, device=dev, n_stress=n_stress)
    df08.to_csv(out_dir / "v08_test_metrics.csv", index=False)
    print(df08.to_string(index=False), flush=True)
    del m08
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ Phase A : Warm-start + séparateur multi-label
    print(f"\n=== PHASE A : Warm-start v0.8 -> v2.1 + adaptation séparateur ({args.sep_steps} pas) ===", flush=True)
    model = M2.GeoRas2VecV2(cfg21, pretrained=False).to(dev)
    res_ws = model.load_v08_checkpoint(v08_sd)
    print(f"  Warm-start loaded (missing={len(res_ws.missing_keys)}, unexpected={len(res_ws.unexpected_keys)})", flush=True)
    gentle_init_new_gates(model)
    print(f"  Paramètres v2.1 : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)

    # Gel du segmenteur & têtes, dégel séparateur uniquement
    for p in model.parameters():
        p.requires_grad_(False)
    model.set_separator_trainable(True, freeze_bn=False)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_workers = 0 if args.smoke_test else min(4, os.cpu_count() or 2)

    sep_ds = V3ParquetDataset(train_rows, steps=args.sep_steps, batch_size=args.batch, crop=args.crop, seed=args.seed + 1)
    sep_dl = DataLoader(sep_ds, batch_size=args.batch, shuffle=False, num_workers=n_workers, pin_memory=use_amp, drop_last=True)
    opt_s = torch.optim.AdamW(model.sep.parameters(), lr=2e-4, weight_decay=1e-4)
    sched_s = torch.optim.lr_scheduler.OneCycleLR(opt_s, max_lr=2e-4, total_steps=args.sep_steps, pct_start=0.1)
    model.train()
    for step, batch in enumerate(sep_dl, 1):
        bx, _, _, _, _, bink, bplate, bpmask = (t.to(dev, non_blocking=use_amp) for t in batch)
        opt_s.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, enabled=use_amp):
            pl, ink_lg = model.sep(bx)
            l_pl = (torch.abs(pl.float() - bplate) * bpmask).sum() / (bpmask.sum().clamp(min=1.0) * 3.0) * 4.0
            l_ik = F.binary_cross_entropy_with_logits(ink_lg.float(), bink) + 0.5 * M2._soft_dice_loss(
                torch.sigmoid(ink_lg.float()[:, 1:]), bink[:, 1:], dims=(0, 2, 3)
            )
            loss_s = l_pl + l_ik
        if torch.isfinite(loss_s):
            scaler.scale(loss_s).backward()
            scaler.unscale_(opt_s)
            torch.nn.utils.clip_grad_norm_(model.sep.parameters(), 5.0)
            scaler.step(opt_s)
            scaler.update()
        sched_s.step()
        if step % max(1, args.sep_steps // 4) == 0 or step == args.sep_steps:
            print(f"  [SEP] {step}/{args.sep_steps} | loss={float(loss_s):.4f} (plate={float(l_pl):.4f}, ink={float(l_ik):.4f})", flush=True)
    del sep_dl, sep_ds, opt_s, sched_s

    # ------------------------------------------------------------ Phase B : Entraînement conjoint v2.1
    print(f"\n=== PHASE B : Entraînement GeoRas2Vec v2.1 ({args.steps} pas, dégel sep à {args.unfreeze_step}) ===", flush=True)
    for p in model.parameters():
        p.requires_grad_(True)
    model.set_separator_trainable(False)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    EMA_DECAY = 0.999

    loss_fn = M2.GeoRas2VecLossV2(fault_pos_weight=10.0, w_fault=0.55, w_boundary=0.0, w_sep=0.15, w_cldice=0.35)
    opt = make_optimizer_v21(model, lr=args.lr, head_lr_scale=3.0, sep_lr_scale=0.1)
    max_lrs = [g["lr"] for g in opt.param_groups]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=args.steps, pct_start=0.08)

    tr_ds = V3ParquetDataset(train_rows, steps=args.steps, batch_size=args.batch, crop=args.crop, seed=args.seed + 100)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=False, num_workers=n_workers, pin_memory=use_amp, drop_last=True)

    hist, best_sc, run_loss, n_loss = [], 1e9, 0.0, 0
    t_tr = time.time()
    model.train()
    for step, batch in enumerate(tr_dl, 1):
        if step == args.unfreeze_step:
            print(f"  [UNFREEZE] Dégel du séparateur à pas {step} (freeze_bn=True, lr×0.1)", flush=True)
            model.set_separator_trainable(True, freeze_bn=True)
        bx, baff, bmask, bflt, bhf, bink, bplate, bpmask = (t.to(dev, non_blocking=use_amp) for t in batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, enabled=use_amp):
            out = model(bx, return_aux=True)
            loss, parts = loss_fn(
                out,
                baff,
                bmask,
                bflt,
                has_fault_gt=bhf,
                plate_gt=bplate if not model.freeze_sep else None,
                plate_mask=bpmask if not model.freeze_sep else None,
                ink_gt=bink if not model.freeze_sep else None,
            )
        if not torch.isfinite(loss):
            print(f"  [WARN] step {step}: non-finite loss, skipped", flush=True)
            sched.step()
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        with torch.no_grad():
            d = min(EMA_DECAY, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1.0 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        run_loss += float(loss.detach())
        n_loss += 1
        if step % max(1, min(250, args.eval_every)) == 0 or step == args.steps:
            print(
                f"  pas {step:4d}/{args.steps} | loss={run_loss/max(n_loss,1):.4f} "
                f"(aff={parts.get('aff',0):.3f} flt={parts.get('fault',0):.3f} sep={parts.get('sep',0):.3f}) "
                f"| {(time.time()-t_tr)/60:.1f} min",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            row = dict(step=step, loss=round(run_loss / max(n_loss, 1), 4), minutes=round((time.time() - t_start) / 60.0, 2))
            for tag, net_eval in (("modele", model), ("ema", ema)):
                sc, rar, sar, bar, summ = val_score_v3(net_eval, val_sub, dev)
                row.update(
                    {
                        f"{tag}_score": round(sc, 4),
                        f"{tag}_reel": round(rar, 4),
                        f"{tag}_synth": round(sar, 4),
                        f"{tag}_brgm": round(bar, 4) if pd.notna(bar) else None,
                        f"{tag}_F1": round(summ["F1_failles"], 4) if pd.notna(summ["F1_failles"]) else None,
                    }
                )
                if sc < best_sc:
                    best_sc = sc
                    torch.save({"state_dict": net_eval.state_dict(), "cfg": model.cfg, "step": step, "val_score": float(sc), "poids": tag}, out_dir / "best.pt")
                    T2.save_fp16_checkpoint(net_eval, str(out_dir / "best_fp16.pt"), step=step, val_score=float(sc))
                    row["meilleur"] = tag
            model.train()
            if not model.freeze_sep:
                model.set_separator_trainable(True, freeze_bn=True)
            hist.append(row)
            pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
            print("  VALIDATION:", json.dumps(row, ensure_ascii=False), flush=True)
            run_loss, n_loss = 0.0, 0

    del tr_dl, tr_ds, ema, opt, sched
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ Phase C : Duel final v2.1 vs v0.8
    print("\n=== PHASE C : Évaluation finale GeoRas2Vec v2.1 (best_fp16.pt via pipeline.load_model) ===", flush=True)
    m21 = P.load_model(str(out_dir / "best_fp16.pt"), device=str(dev))
    df21 = full_test_suite(m21, test_rows, device=dev, n_stress=n_stress)
    df21.to_csv(out_dir / "v21_test_metrics.csv", index=False)
    cmp_df = build_comparison_table(df08, df21)
    cmp_df.to_csv(out_dir / "comparison_v08_vs_v21.csv", index=False)
    print("\n=== COMPARAISON FINALE v0.8 vs v2.1 ===", flush=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(cmp_df.to_string(index=False), flush=True)

    meta = dict(
        version="2.1-proof",
        seed=args.seed,
        sep_steps=args.sep_steps,
        steps=args.steps,
        unfreeze_step=args.unfreeze_step,
        batch=args.batch,
        crop=args.crop,
        lr=args.lr,
        best_val_score=round(float(best_sc), 4),
        total_minutes=round((time.time() - t_start) / 60.0, 2),
        cfg=cfg21,
        comparison=cmp_df.to_dict("records"),
    )
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------ Phase D : Upload HF
    if not args.smoke_test and args.push_hf:
        upload_proof_to_hf(out_dir, args.push_hf, args.hf_subdir)
    print(f"\n=== FIN DU TEST DE PREUVE v2.1 en {(time.time() - t_start) / 60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
