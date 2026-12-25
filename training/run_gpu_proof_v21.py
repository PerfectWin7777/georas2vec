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
import gc
import io
import json
import os
import random
import resource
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

RESNET34_URL = "https://download.pytorch.org/models/resnet34-b627a593.pth"
EFFB4_URL = "https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b4-6ed6700e.pth"

PUBLISHED_V08_REF = [
    {
        "groupe": "BRGM-50k / real",
        "tuiles_v08": 64,
        "ARAND_v08": 0.1231,
        "surface_v08": 0.906,
        "petites_v08": 0.458,
        "p40_200_v08": 0.204,
        "grandes_v08": 0.823,
        "F1_failles_v08": np.nan,
        "F1_f05_v08": 0.0243,
    },
    {
        "groupe": "TEST COMPLET",
        "tuiles_v08": 672,
        "ARAND_v08": 0.1053,
        "surface_v08": 0.923,
        "petites_v08": np.nan,
        "p40_200_v08": np.nan,
        "grandes_v08": np.nan,
        "F1_failles_v08": 0.9624,
        "F1_f05_v08": np.nan,
    },
]


def get_rss_mb():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_imagenet_encoders_direct(model):
    """Charge resnet34 & efficientnet-b4 ImageNet directement sans HF Xet (contourne HTTP 403 cas-server)."""
    # 1) Séparateur ResNet34
    sep_enc = model.sep.net.encoder
    sd_r = torch.hub.load_state_dict_from_url(RESNET34_URL, map_location="cpu", progress=False)
    sep_keys = sep_enc.state_dict()
    sd_r_filt = {k: v for k, v in sd_r.items() if k in sep_keys and sep_keys[k].shape == v.shape}
    miss_r = [k for k in sep_keys if k not in sd_r_filt and "num_batches_tracked" not in k]
    if miss_r:
        raise RuntimeError(f"Clés manquantes resnet34 ({len(miss_r)}): {miss_r[:10]}")
    sep_enc.load_state_dict(sd_r_filt, strict=False)
    print(f"  [IMAGENET] resnet34 chargé depuis download.pytorch.org ({len(sd_r_filt)} tenseurs, 0 manquant)", flush=True)

    # 2) Segmenteur EfficientNet-B4 (avec adaptation RGB -> c_in identique à smp.encoders._utils.patch_first_conv)
    seg_enc = model.net.encoder
    sd_e = torch.hub.load_state_dict_from_url(EFFB4_URL, map_location="cpu", progress=False)
    seg_keys = seg_enc.state_dict()
    if "_conv_stem.weight" in sd_e and "_conv_stem.weight" in seg_keys:
        w3 = sd_e["_conv_stem.weight"].float()
        c_in = seg_keys["_conv_stem.weight"].shape[1]
        if w3.shape[1] == 3 and c_in != 3:
            w_new = torch.empty(seg_keys["_conv_stem.weight"].shape, dtype=w3.dtype)
            for i in range(c_in):
                w_new[:, i] = w3[:, i % 3]
            sd_e["_conv_stem.weight"] = w_new * (3.0 / float(c_in))
    sd_e_filt = {k: v for k, v in sd_e.items() if k in seg_keys and seg_keys[k].shape == v.shape}
    miss_e = [k for k in seg_keys if k not in sd_e_filt and "num_batches_tracked" not in k]
    if miss_e:
        raise RuntimeError(f"Clés manquantes efficientnet-b4 ({len(miss_e)}): {miss_e[:10]}")
    seg_enc.load_state_dict(sd_e_filt, strict=False)
    print(f"  [IMAGENET] efficientnet-b4 chargé depuis GitHub ({len(sd_e_filt)} tenseurs, 0 manquant)", flush=True)
    del sd_r, sd_r_filt, sd_e, sd_e_filt
    gc.collect()


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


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
                del tbl
                gc.collect()
                return rows
        del tbl
        gc.collect()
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

    def __init__(self, rows, steps, batch_size, crop=448, p_real=0.35, seed=2026, start_idx=0, real_fault_boost=1.0):
        self.rows = rows
        self.real_idx = [i for i, r in enumerate(rows) if r["kind"] == "real"]
        self.syn_idx = [i for i, r in enumerate(rows) if r["kind"] != "real"]
        self.total = max(0, int(steps * batch_size))
        self.crop = crop
        self.p_real = p_real
        self.seed = seed
        self.start_idx = int(start_idx)
        self.real_fault_boost = float(real_fault_boost)

    def __len__(self):
        return self.total

    def __getitem__(self, i):
        rng = np.random.default_rng([self.start_idx + i, self.seed])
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

        flt_w = float(rec["has_fault_gt"]) * (
            self.real_fault_boost if (rec["source"] == "BRGM-50k" and rec["kind"] == "real") else 1.0
        )

        return (
            torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy()),
            torch.from_numpy(aff),
            torch.from_numpy(mask),
            torch.from_numpy(flt.astype(np.float32))[None],
            torch.tensor(flt_w, dtype=torch.float32),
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


@torch.no_grad()
def calibrate_fault_threshold(model, val_rows, device, thresholds=(0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)):
    """Calibre le seuil failles uniquement sur validation (Manche 050 + global val_rows) — zéro fuite sur test."""
    from scipy import ndimage as ndi

    model.eval()
    K = len(M.OFFSETS)
    all_stats = {t: [0, 0, 0] for t in thresholds}
    brgm_stats = {t: [0, 0, 0] for t in thresholds}
    for r in val_rows:
        if r.get("has_fault_gt", 1.0) <= 0.0:
            continue
        rgb, _, flt, _, _ = decode_v3_row(r)
        x = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy())[None].to(device)
        with torch.autocast(device.type if isinstance(device, torch.device) else device, enabled=str(device).startswith("cuda")):
            logits = model(x)
        pf = torch.sigmoid(logits.float())[0, K].cpu().numpy()
        gt = flt > 0
        gt_d = ndi.binary_dilation(gt, iterations=3)
        is_brgm = (r["source"] == "BRGM-50k" and r["kind"] == "real")
        for t in thresholds:
            pr = pf > t
            pr_d = ndi.binary_dilation(pr, iterations=3)
            tp = int((pr & gt_d).sum())
            fp = int((pr & ~gt_d).sum())
            fn = int((gt & ~pr_d).sum())
            all_stats[t][0] += tp
            all_stats[t][1] += fp
            all_stats[t][2] += fn
            if is_brgm:
                brgm_stats[t][0] += tp
                brgm_stats[t][1] += fp
                brgm_stats[t][2] += fn

    curve = []
    best_thr, best_obj = 0.30, -1.0
    for t in thresholds:
        tp_a, fp_a, fn_a = all_stats[t]
        tp_b, fp_b, fn_b = brgm_stats[t]
        f1_a = 2 * tp_a / max(2 * tp_a + fp_a + fn_a, 1)
        p_b = tp_b / max(tp_b + fp_b, 1)
        r_b = tp_b / max(tp_b + fn_b, 1)
        f1_b = 2 * tp_b / max(2 * tp_b + fp_b + fn_b, 1)
        obj = 0.5 * f1_a + 0.5 * f1_b
        curve.append(dict(thr=t, F1_val_all=round(f1_a, 4), P_val_brgm=round(p_b, 4), R_val_brgm=round(r_b, 4), F1_val_brgm=round(f1_b, 4), obj=round(obj, 4)))
        if obj > best_obj:
            best_obj = obj
            best_thr = t
    return float(best_thr), curve


def upload_proof_to_hf(out_dir, repo_id, subdir):
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[HF] HF_TOKEN absent — upload ignoré.", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    keep = [
        "best_fp16.pt",
        "history.csv",
        "v08_test_metrics.csv",
        "v21_test_metrics.csv",
        "v22_calibrated_test_metrics.csv",
        "comparison_v08_vs_v21.csv",
        "metrics.json",
    ]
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
    ap.add_argument("--v08-csv", default="", help="Chemin vers v08_test_metrics.csv déjà calculé (évite de relancer Phase 0).")
    ap.add_argument("--init-v21-ckpt", default="", help="Checkpoint v2.1 best_fp16.pt pour fine-tuning v2.2 direct (saute Phase 0 & A).")
    ap.add_argument("--from-imagenet", action="store_true", help="Initialise v2.1 depuis ImageNet (sans télécharger v0.8 ni exécuter la Phase 0).")
    ap.add_argument("--sep-steps", type=int, default=800)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--unfreeze-step", type=int, default=3150)
    ap.add_argument("--eval-every", type=int, default=900)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--val-max", type=int, default=96)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--crop", type=int, default=448)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--real-fault-boost", type=float, default=1.0, help="Multiplicateur de perte failles sur scans réels BRGM-50k (ex. 2.5 pour v2.2).")
    ap.add_argument("--fault-pos-weight", type=float, default=10.0, help="Poids pos_weight BCE sur les pixels de faille (ex. 12.0 pour v2.2).")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--push-hf", default="PerfectWin/georas2vec-model")
    ap.add_argument("--hf-subdir", default="v2.1-proof")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grad_accum = max(1, int(args.grad_accum))

    if args.smoke_test:
        dev = torch.device("cpu")
        args.sep_steps = 1
        args.steps = 2
        args.unfreeze_step = 2
        args.eval_every = 1
        args.log_every = 1
        args.batch = 2
        args.crop = 128
        args.val_max = 2
        max_rows = 4
        eval_max = 2
        n_stress = 2
        print(f"[SMOKE TEST] CPU mode (resnet18, grad_accum={grad_accum}, save_every={args.save_every}, resume={args.resume})", flush=True)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        max_rows = None
        eval_max = max(1, int(args.val_max))
        n_stress = 60
        print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)

    if dev.type == "cpu":
        n_threads = max(1, os.cpu_count() or 2)
        torch.set_num_threads(n_threads)
        n_workers = 0
        print(f"CPU config: threads={torch.get_num_threads()}, num_workers=0, batch={args.batch}x{grad_accum}={args.batch*grad_accum}, crop={args.crop}", flush=True)
    else:
        n_workers = min(4, os.cpu_count() or 2)

    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log_every = max(1, min(args.log_every, args.eval_every))

    # Chargement compressé en mémoire (diffère test_rows en --from-imagenet pour économiser la RAM)
    train_rows = read_v3_split_compressed(args.data_dir, "train", max_rows=max_rows)
    val_rows = read_v3_split_compressed(args.data_dir, "validation", max_rows=max_rows)
    if args.from_imagenet:
        test_rows = None
    else:
        test_rows = read_v3_split_compressed(args.data_dir, "test", max_rows=max_rows)
        if args.smoke_test:
            test_rows = test_rows[:eval_max]
    if args.smoke_test:
        val_rows = val_rows[:eval_max]
    val_sub = build_val_subset(val_rows, max_total=eval_max)
    t_label = "différé (Phase C)" if test_rows is None else str(len(test_rows))
    print(f"Données v3 : train={len(train_rows)} | val={len(val_rows)} (suivi {len(val_sub)}) | test={t_label} | RSS={get_rss_mb():.0f} Mo", flush=True)

    sep_ckpt_path = out_dir / "sep_done.pt"
    last_ckpt_path = out_dir / "last_state.pt"
    v08_csv_path = out_dir / "v08_test_metrics.csv"

    have_resume_last = args.resume and last_ckpt_path.exists()
    have_resume_sep = args.resume and sep_ckpt_path.exists()

    # ------------------------------------------------------------ Phase 0 : Baseline v0.8 (ou init v2.1 / ImageNet)
    df08 = None
    v08_sd = None
    v21_init_sd = None
    if args.v08_csv and Path(args.v08_csv).exists():
        df08 = pd.read_csv(args.v08_csv)
        df08.to_csv(v08_csv_path, index=False)
        print(f"\n=== PHASE 0 : Baseline v0.8 chargée depuis {args.v08_csv} ===", flush=True)

    if args.init_v21_ckpt:
        ck21 = torch.load(args.init_v21_ckpt, map_location="cpu", weights_only=True)
        v21_init_sd = {k: v.float() for k, v in ck21["state_dict"].items()}
        cfg21 = dict(ck21["cfg"])
        print(f"\n=== PHASE 0 : Fine-tuning v2.2 depuis {args.init_v21_ckpt} (step={ck21.get('step')}) ===", flush=True)
    elif args.from_imagenet:
        if args.smoke_test:
            cfg21 = {**M2.DEFAULT_CFG_V2, "encoder": "resnet18", "sep_encoder": "resnet18"}
        else:
            cfg21 = dict(M2.DEFAULT_CFG_V2)
        print("\n=== PHASE 0 : Ignorée (--from-imagenet -> init ImageNet pour efficientnet-b4 + resnet34) ===", flush=True)
    elif args.smoke_test:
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
        if df08 is None:
            if args.resume and v08_csv_path.exists():
                df08 = pd.read_csv(v08_csv_path)
                print("\n=== PHASE 0 : v08_test_metrics.csv rechargé (--resume) ===", flush=True)
            else:
                print("\n=== PHASE 0 : Baseline v0.8 sur test gelé ===", flush=True)
                df08 = full_test_suite(m08, test_rows, device=dev, n_stress=n_stress)
                df08.to_csv(v08_csv_path, index=False)
                print(df08.to_string(index=False), flush=True)
        del m08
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
        ck08 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        v08_sd = {k: v.float() for k, v in ck08["state_dict"].items()}
        cfg21 = {**M2.DEFAULT_CFG_V2, "offsets": list(ck08["cfg"]["offsets"]), "encoder": ck08["cfg"].get("encoder", "efficientnet-b4")}
        if df08 is None:
            if args.resume and v08_csv_path.exists():
                df08 = pd.read_csv(v08_csv_path)
                print("\n=== PHASE 0 : v08_test_metrics.csv rechargé (--resume) ===", flush=True)
            else:
                m08 = P.load_model(ckpt_path, device=str(dev))
                print("\n=== PHASE 0 : Baseline v0.8 sur test gelé ===", flush=True)
                df08 = full_test_suite(m08, test_rows, device=dev, n_stress=n_stress)
                df08.to_csv(v08_csv_path, index=False)
                print(df08.to_string(index=False), flush=True)
                del m08
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------ Phase A : Warm-start/ImageNet + séparateur multi-label
    need_pretrained = bool(args.from_imagenet and not args.init_v21_ckpt and not args.smoke_test and not have_resume_last and not have_resume_sep)
    model = M2.GeoRas2VecV2(cfg21, pretrained=False).to(dev)
    if need_pretrained:
        load_imagenet_encoders_direct(model)
    if have_resume_last:
        print(f"\n=== PHASE A : Ignorée (--resume depuis {last_ckpt_path.name}) ===", flush=True)
    elif v21_init_sd is not None:
        model.load_state_dict(v21_init_sd, strict=True)
        print(f"\n=== PHASE A : Ignorée (fine-tuning direct depuis v2.1 {args.init_v21_ckpt}) ===", flush=True)
    elif have_resume_sep:
        sep_ck = torch.load(sep_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sep_ck["state_dict"])
        print(f"\n=== PHASE A : Ignorée (--resume depuis {sep_ckpt_path.name}, sep_steps={sep_ck.get('sep_steps')}) ===", flush=True)
    else:
        if args.from_imagenet:
            gentle_init_new_gates(model)
            print(f"\n=== PHASE A : Init ImageNet directe (pretrained={need_pretrained}) + entraînement séparateur ({args.sep_steps} pas, eff_batch={args.batch*grad_accum}) ===", flush=True)
        else:
            print(f"\n=== PHASE A : Warm-start v0.8 -> v2.1 + adaptation séparateur ({args.sep_steps} pas, eff_batch={args.batch*grad_accum}) ===", flush=True)
            res_ws = model.load_v08_checkpoint(v08_sd)
            print(f"  Warm-start loaded (missing={len(res_ws.missing_keys)}, unexpected={len(res_ws.unexpected_keys)})", flush=True)
            gentle_init_new_gates(model)
        print(f"  Paramètres v2.1 : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M | RSS={get_rss_mb():.0f} Mo", flush=True)

        for p in model.parameters():
            p.requires_grad_(False)
        model.set_separator_trainable(True, freeze_bn=False)

        sep_ds = V3ParquetDataset(train_rows, steps=args.sep_steps * grad_accum, batch_size=args.batch, crop=args.crop, seed=args.seed + 1)
        sep_dl = DataLoader(sep_ds, batch_size=args.batch, shuffle=False, num_workers=n_workers, pin_memory=use_amp, drop_last=True)
        sep_it = iter(sep_dl)
        opt_s = torch.optim.AdamW(model.sep.parameters(), lr=2e-4 if not args.from_imagenet else 3e-4, weight_decay=1e-4)
        sched_s = torch.optim.lr_scheduler.OneCycleLR(opt_s, max_lr=opt_s.param_groups[0]["lr"], total_steps=args.sep_steps, pct_start=0.1)
        sep_log_every = max(1, min(args.log_every, max(1, args.sep_steps // 4)))
        t_sep = time.time()
        model.train()
        for step in range(1, args.sep_steps + 1):
            opt_s.zero_grad(set_to_none=True)
            step_loss, step_pl, step_ik, good_ga = 0.0, 0.0, 0.0, 0
            for _ in range(grad_accum):
                batch = next(sep_it)
                bx, _, _, _, _, bink, bplate, bpmask = (t.to(dev, non_blocking=use_amp) for t in batch)
                with torch.autocast(dev.type, enabled=use_amp):
                    pl, ink_lg = model.sep(bx)
                    l_pl = (torch.abs(pl.float() - bplate) * bpmask).sum() / (bpmask.sum().clamp(min=1.0) * 3.0) * 4.0
                    l_ik = F.binary_cross_entropy_with_logits(ink_lg.float(), bink) + 0.5 * M2._soft_dice_loss(
                        torch.sigmoid(ink_lg.float()[:, 1:]), bink[:, 1:], dims=(0, 2, 3)
                    )
                    loss_s = l_pl + l_ik
                if torch.isfinite(loss_s):
                    scaler.scale(loss_s / grad_accum).backward()
                    step_loss += float(loss_s.detach())
                    step_pl += float(l_pl.detach())
                    step_ik += float(l_ik.detach())
                    good_ga += 1
            if good_ga > 0:
                scaler.unscale_(opt_s)
                torch.nn.utils.clip_grad_norm_(model.sep.parameters(), 5.0)
                scaler.step(opt_s)
                scaler.update()
            sched_s.step()
            if step % sep_log_every == 0 or step == args.sep_steps:
                el = time.time() - t_sep
                eta_min = (el / step) * (args.sep_steps - step) / 60.0
                denom = max(good_ga, 1)
                print(
                    f"  [SEP] {step:4d}/{args.sep_steps} | loss={step_loss/denom:.4f} "
                    f"(plate={step_pl/denom:.4f}, ink={step_ik/denom:.4f}) | "
                    f"{el/60:.1f} min | ETA {eta_min:.1f} min | RSS={get_rss_mb():.0f} Mo",
                    flush=True,
                )
        save_atomic({"state_dict": model.state_dict(), "sep_steps": args.sep_steps, "cfg": cfg21}, sep_ckpt_path)
        print(f"  [SEP] Checkpoint sauvegardé -> {sep_ckpt_path}", flush=True)
        del sep_it, sep_dl, sep_ds, opt_s, sched_s

    # ------------------------------------------------------------ Phase B : Entraînement conjoint v2.1
    print(f"\n=== PHASE B : Entraînement GeoRas2Vec v2.1 ({args.steps} pas, dégel sep à {args.unfreeze_step}, eff_batch={args.batch*grad_accum}) ===", flush=True)
    for p in model.parameters():
        p.requires_grad_(True)
    model.set_separator_trainable(False)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    EMA_DECAY = 0.999

    loss_fn = M2.GeoRas2VecLossV2(fault_pos_weight=args.fault_pos_weight, w_fault=0.55, w_boundary=0.0, w_sep=0.15, w_cldice=0.35)
    head_scale = 1.5 if (args.from_imagenet or args.init_v21_ckpt) else 3.0
    opt = make_optimizer_v21(model, lr=args.lr, head_lr_scale=head_scale, sep_lr_scale=0.1)
    max_lrs = [g["lr"] for g in opt.param_groups]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=args.steps, pct_start=0.08)

    hist, best_sc, start_step, prior_elapsed = [], 1e9, 0, 0.0
    if have_resume_last:
        ck = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best_sc = float(ck["best_sc"])
        hist = list(ck["hist"])
        start_step = int(ck["step"])
        prior_elapsed = float(ck.get("elapsed_sec", 0.0))
        if start_step >= args.unfreeze_step:
            model.set_separator_trainable(True, freeze_bn=True)
        print(f"  [RESUME] Reprise exacte au pas {start_step}/{args.steps} (best_sc={best_sc:.4f}, déjà {prior_elapsed/3600:.2f} h)", flush=True)

    rem_steps = max(0, args.steps - start_step)
    t_tr = time.time()
    if rem_steps > 0:
        tr_ds = V3ParquetDataset(
            train_rows,
            steps=rem_steps * grad_accum,
            batch_size=args.batch,
            crop=args.crop,
            seed=args.seed + 100,
            start_idx=start_step * args.batch * grad_accum,
            real_fault_boost=args.real_fault_boost,
        )
        tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=False, num_workers=n_workers, pin_memory=use_amp, drop_last=True)
        tr_it = iter(tr_dl)

        run_loss, n_loss = 0.0, 0
        run_aff, run_flt, run_sep = 0.0, 0.0, 0.0
        model.train()
        if start_step >= args.unfreeze_step:
            model.set_separator_trainable(True, freeze_bn=True)

        for step in range(start_step + 1, args.steps + 1):
            if step == args.unfreeze_step:
                print(f"  [UNFREEZE] Dégel du séparateur à pas {step} (freeze_bn=True, lr×0.1)", flush=True)
                model.set_separator_trainable(True, freeze_bn=True)

            opt.zero_grad(set_to_none=True)
            step_loss, step_aff, step_flt, step_sep, good_ga = 0.0, 0.0, 0.0, 0.0, 0
            for _ in range(grad_accum):
                batch = next(tr_it)
                bx, baff, bmask, bflt, bhf, bink, bplate, bpmask = (t.to(dev, non_blocking=use_amp) for t in batch)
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
                if torch.isfinite(loss):
                    scaler.scale(loss / grad_accum).backward()
                    step_loss += float(loss.detach())
                    step_aff += float(parts.get("aff", 0.0))
                    step_flt += float(parts.get("fault", 0.0))
                    step_sep += float(parts.get("sep", 0.0))
                    good_ga += 1
                else:
                    print(f"  [WARN] step {step}: non-finite micro-batch loss, skipped", flush=True)

            if good_ga > 0:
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

            if good_ga > 0:
                run_loss += step_loss / good_ga
                run_aff += step_aff / good_ga
                run_flt += step_flt / good_ga
                run_sep += step_sep / good_ga
                n_loss += 1

            session_sec = time.time() - t_tr
            total_el_sec = prior_elapsed + session_sec
            done_this_session = step - start_step
            sec_per_step = session_sec / max(done_this_session, 1)
            eta_hr = sec_per_step * (args.steps - step) / 3600.0

            if step % log_every == 0 or step == args.steps:
                nl = max(n_loss, 1)
                print(
                    f"  pas {step:4d}/{args.steps} | loss={run_loss/nl:.4f} "
                    f"(aff={run_aff/nl:.3f} flt={run_flt/nl:.3f} sep={run_sep/nl:.3f}) | "
                    f"{sec_per_step:.1f}s/pas | {total_el_sec/3600:.2f}h | ETA {eta_hr:.1f}h | RSS={get_rss_mb():.0f} Mo",
                    flush=True,
                )

            did_eval = (step % args.eval_every == 0 or step == args.steps)
            if did_eval:
                nl = max(n_loss, 1)
                row = dict(step=step, loss=round(run_loss / nl, 4), minutes=round(total_el_sec / 60.0, 2))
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
                        save_atomic(
                            {"state_dict": net_eval.state_dict(), "cfg": model.cfg, "step": step, "val_score": float(sc), "poids": tag},
                            out_dir / "best.pt",
                        )
                        T2.save_fp16_checkpoint(net_eval, str(out_dir / "best_fp16.pt"), step=step, val_score=float(sc))
                        row["meilleur"] = tag
                model.train()
                if not model.freeze_sep:
                    model.set_separator_trainable(True, freeze_bn=True)
                hist.append(row)
                pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
                print("  VALIDATION:", json.dumps(row, ensure_ascii=False), flush=True)
                run_loss, run_aff, run_flt, run_sep, n_loss = 0.0, 0.0, 0.0, 0.0, 0

            if (args.save_every > 0 and step % args.save_every == 0) or did_eval:
                save_atomic(
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "best_sc": float(best_sc),
                        "hist": hist,
                        "elapsed_sec": float(prior_elapsed + (time.time() - t_tr)),
                        "cfg": model.cfg,
                    },
                    last_ckpt_path,
                )

        del tr_it, tr_dl, tr_ds

    if not (out_dir / "best_fp16.pt").exists():
        T2.save_fp16_checkpoint(ema, str(out_dir / "best_fp16.pt"), step=args.steps, val_score=float(best_sc))
    del ema, opt, sched, model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ Phase C : Calibration seuil sur validation + Évaluation finale
    print("\n=== PHASE C : Calibration du seuil failles sur VALIDATION (Manche 050 + global, zéro fuite test) ===", flush=True)
    m21 = P.load_model(str(out_dir / "best_fp16.pt"), device=str(dev))
    best_fthr, cal_curve = calibrate_fault_threshold(m21, val_sub, device=dev)
    print(pd.DataFrame(cal_curve).to_string(index=False), flush=True)
    print(f"  -> Seuil optimal sur validation : fthr = {best_fthr:.2f}", flush=True)

    if test_rows is None:
        del train_rows, val_rows, val_sub
        gc.collect()
        test_rows = read_v3_split_compressed(args.data_dir, "test", max_rows=max_rows)
        if args.smoke_test:
            test_rows = test_rows[:eval_max]
        print(f"Split test chargé pour Phase C : {len(test_rows)} tuiles | RSS={get_rss_mb():.0f} Mo", flush=True)
    print("\n=== PHASE C : Évaluation finale (seuil standard 0.3 / 0.5) ===", flush=True)
    df21 = full_test_suite(m21, test_rows, device=dev, n_stress=n_stress)
    df21.to_csv(out_dir / "v21_test_metrics.csv", index=False)
    print("\n=== RÉSULTATS FINAUX (SEUIL STANDARD 0.3 / 0.5) ===", flush=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(df21.to_string(index=False), flush=True)

    cal_test_records = []
    if abs(best_fthr - 0.30) > 1e-6:
        print(f"\n=== ÉVALUATION TEST AU SEUIL CALIBRÉ SUR VALIDATION (fthr={best_fthr:.2f}) ===", flush=True)
        df_cal = evaluate_v3(m21, test_rows, device=dev, xform=None, min_size=20, fthr=best_fthr)
        cal_rows = []
        for (src, kind), g in df_cal.groupby(["source", "kind"]):
            cal_rows.append({"groupe": f"{src} / {kind}", **_summarize_records(g)})
        cal_rows.append({"groupe": "TEST COMPLET", **_summarize_records(df_cal)})
        df_cal_tbl = pd.DataFrame(cal_rows).round(4)
        df_cal_tbl.to_csv(out_dir / "v22_calibrated_test_metrics.csv", index=False)
        print(df_cal_tbl.to_string(index=False), flush=True)
        cal_test_records = df_cal_tbl.to_dict("records")

    if df08 is not None:
        cmp_df = build_comparison_table(df08, df21)
        cmp_name = "comparison_v08_vs_v21.csv"
    else:
        ref_df = pd.DataFrame(PUBLISHED_V08_REF)
        m = ref_df.merge(df21, on="groupe", how="inner")
        cmp_df = pd.DataFrame(
            {
                "groupe": m["groupe"],
                "tuiles_v08ref": m["tuiles_v08"],
                "tuiles_v21": m["tuiles"],
                "ARAND_v08ref": m["ARAND_v08"],
                "ARAND_v21": m["ARAND"],
                "dARAND": (m["ARAND"] - m["ARAND_v08"]).round(4),
                "surf_v08ref": m["surface_v08"],
                "surf_v21": m["surface"],
                "petites_v08ref": m["petites_v08"],
                "petites_v21": m["petites"],
                "p40_200_v08ref": m["p40_200_v08"],
                "p40_200_v21": m["p40_200"],
                "grandes_v08ref": m["grandes_v08"],
                "grandes_v21": m["grandes"],
                "F1_v08ref": m["F1_failles_v08"],
                "F1_v21": m["F1_failles"],
                "F1_05_v08ref": m["F1_f05_v08"],
                "F1_05_v21": m["F1_f05"],
            }
        )
        cmp_name = "comparison_v08ref_vs_v21.csv"

    cmp_df.to_csv(out_dir / cmp_name, index=False)
    print(f"\n=== COMPARAISON ({cmp_name}) ===", flush=True)
    if len(cmp_df):
        print(cmp_df.to_string(index=False), flush=True)

    meta = dict(
        version="2.2-proof" if args.init_v21_ckpt else ("2.1-cpu-imagenet" if args.from_imagenet else "2.1-proof"),
        from_imagenet=bool(args.from_imagenet),
        init_v21_ckpt=args.init_v21_ckpt,
        real_fault_boost=args.real_fault_boost,
        fault_pos_weight=args.fault_pos_weight,
        calibrated_fthr_val=best_fthr,
        val_calibration_curve=cal_curve,
        seed=args.seed,
        sep_steps=args.sep_steps,
        steps=args.steps,
        unfreeze_step=args.unfreeze_step,
        batch=args.batch,
        grad_accum=grad_accum,
        eff_batch=args.batch * grad_accum,
        crop=args.crop,
        lr=args.lr,
        val_max=eval_max,
        best_val_score=round(float(best_sc), 4),
        total_minutes=round((prior_elapsed + (time.time() - t_start)) / 60.0, 2),
        peak_rss_mb=round(get_rss_mb(), 1),
        cfg=cfg21,
        comparison=cmp_df.to_dict("records"),
        calibrated_test=cal_test_records,
    )
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------ Phase D : Upload HF
    if not args.smoke_test and args.push_hf:
        upload_proof_to_hf(out_dir, args.push_hf, args.hf_subdir)
    print(f"\n=== FIN DU TEST DE PREUVE en {(prior_elapsed + (time.time() - t_start)) / 60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
