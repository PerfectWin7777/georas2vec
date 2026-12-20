"""Script d'entraînement unifié GeoRas2Vec v2 (compatible CPU pour validation et GPU RunPod/Kaggle).

Points clés vs v0.8 (`training/train.py` et `georas2vec-layers.ipynb`) :
- Utilise `GeoRas2VecV2` (séparateur global Self-Attention multi-label + tête auxiliaire frontières)
  et `GeoRas2VecLossV2` (masque `has_fault_gt`, pondération petites unités, OHEM sur coupures).
- Entraînement en 2 phases :
  - Phase A (`sep` gelé ou pré-chauffage séparateur) : stabilisation rapide du segmenteur 16 ch.
  - Phase B (`sep` dégelé à LR x 0.1) : co-adaptation de bout en bout séparateur + segmenteur.
- Reprise automatique par checkpoint (`last_ck.pt`), EMA 0.999, export FP16 `best_fp16.pt` compatible `pipeline.py`.
"""
import copy
import glob
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "georas2vec"), str(ROOT / "training")]

import aug_v3 as A3
import gc_model as M
import model_v2 as M2
import seg_eval as SE

NO_FAULT_SOURCES = {"GEO-LiM", "UNESCO-Ethiopia"}


def load_npz_dir(folder, split_prefix):
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, f"{split_prefix}__*.npz"))):
        z = np.load(f)
        src = str(z["source"])
        rows.append(
            dict(
                id=str(z["id"]),
                source=src,
                continent=str(z["continent"]),
                kind=str(z["kind"]),
                rgb=z["rgb"],
                inst=z["inst"].astype(np.int32),
                flt=(z["flt"] > 0).astype(np.uint8),
                has_fault_gt=0.0 if src in NO_FAULT_SOURCES else 1.0,
            )
        )
    return rows


def load_parquet_v3_dir(folder, split_prefix, max_rows=None):
    """Charge un split Parquet Zstd Dataset v3 (image, instances, faults, plate, bitmask ink 7-ch, has_fault_gt)."""
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(Path(folder).glob(f"{split_prefix}-*.parquet")):
        tbl = pq.read_table(f).to_pylist()
        for r in tbl:
            rgb = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
            inst = np.asarray(Image.open(io.BytesIO(r["instances"]["bytes"]))).astype(np.int32)
            flt = (np.asarray(Image.open(io.BytesIO(r["faults"]["bytes"]))) > 0).astype(np.uint8)
            plate = (
                np.asarray(Image.open(io.BytesIO(r["plate"]["bytes"])).convert("RGB"))
                if r.get("plate") is not None
                else None
            )
            ink_bm = (
                np.asarray(Image.open(io.BytesIO(r["ink"]["bytes"]))).astype(np.uint8)
                if r.get("ink") is not None
                else None
            )
            src = str(r["source"])
            has_flt = float(bool(r.get("has_fault_gt", src not in NO_FAULT_SOURCES)))
            rows.append(
                dict(
                    id=str(r["id"]),
                    source=src,
                    continent=str(r["continent"]),
                    kind=str(r["kind"]),
                    regime=str(r.get("regime", "standard")),
                    rgb=rgb,
                    inst=inst,
                    flt=flt,
                    plate=plate,
                    ink_bm=ink_bm,
                    has_fault_gt=has_flt,
                )
            )
            if max_rows is not None and len(rows) >= max_rows:
                return rows
    return rows


def color_aug(rgb, rng):
    x = rgb.astype(np.float32) / 255.0
    if rng.random() < 0.7:
        T = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], np.float32)
        a = rng.uniform(-np.pi, np.pi)
        Rm = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], np.float32)
        Rm[1:, 1:] *= rng.uniform(0.65, 1.25)
        x = x @ (np.linalg.inv(T) @ Rm @ T).T
    if rng.random() < 0.25:
        x = x[..., rng.permutation(3)]
    x = x * rng.uniform(0.88, 1.12, 3) + rng.uniform(-0.05, 0.05, 3)
    m = x.mean()
    x = (x - m) * rng.uniform(0.8, 1.2) + m
    if rng.random() < 0.25:
        x = x + rng.normal(0, rng.uniform(0.005, 0.025), x.shape)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


class GeoV2TrainDataset(Dataset):
    """Dataset d'entraînement v2 avec augmentations v3 (topo masqué, hillshade, plis, couleurs proches)."""

    def __init__(self, rows, steps, batch_size, crop=448, offsets=None, p_real=0.4, p_topo=0.35,
                 p_hard_color=0.15, p_hillshade=0.2, p_fold=0.1, small_weight=True, seed=2026):
        self.rows = rows
        self.real_idx = [i for i, r in enumerate(rows) if r["kind"] == "real"]
        self.syn_idx = [i for i, r in enumerate(rows) if r["kind"] != "real"]
        self.total = steps * batch_size
        self.crop = crop
        self.offsets = offsets or M2.OFFSETS_V2
        self.p_real = p_real
        self.p_topo = p_topo
        self.p_hard_color = p_hard_color
        self.p_hillshade = p_hillshade
        self.p_fold = p_fold
        self.small_weight = small_weight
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
        rgb, inst, flt = rec["rgb"].copy(), M.fill_holes(rec["inst"]), rec["flt"].copy()

        H, W = rgb.shape[:2]
        y = int(rng.integers(0, H - self.crop + 1))
        x = int(rng.integers(0, W - self.crop + 1))
        rgb = rgb[y : y + self.crop, x : x + self.crop]
        inst = inst[y : y + self.crop, x : x + self.crop]
        flt = flt[y : y + self.crop, x : x + self.crop]

        k = int(rng.integers(4))
        rgb, inst, flt = np.rot90(rgb, k), np.rot90(inst, k), np.rot90(flt, k)
        if rng.random() < 0.5:
            rgb, inst, flt = rgb[:, ::-1], inst[:, ::-1], flt[:, ::-1]
        rgb = np.ascontiguousarray(rgb)
        inst = np.ascontiguousarray(inst)
        flt = np.ascontiguousarray(flt)

        rgb = color_aug(rgb, rng)
        if rng.random() < self.p_hard_color:
            rgb = A3.compress_unit_colors(rgb, py_rng)
        if rng.random() < self.p_hillshade:
            rgb = A3.add_hillshade(rgb, py_rng)
        if rng.random() < self.p_fold:
            rgb = A3.add_paper_fold(rgb, py_rng)

        rgb_clean = rgb.copy()   # cible plaque exacte pour l'effacement du fond topographique (et pixels hors encre)
        topo_mask = None
        if rng.random() < self.p_topo:
            rgb, topo_mask = A3.topo_overlay_with_mask(rgb, py_rng)

        aff, mask = M.affinity_targets(inst)
        if self.small_weight:
            sw = M2.small_unit_weights(inst, self.offsets, max_w=1.8, max_offset=3)
            mask = mask * sw
        bd = M2.boundary_target(inst)[None]
        ink = A3.derive_multilabel_ink(rgb, inst, flt, topo_mask=topo_mask)
        plate_gt = (rgb_clean.astype(np.float32) / 255.0).transpose(2, 0, 1)

        return (
            torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy()),
            torch.from_numpy(aff),
            torch.from_numpy(mask),
            torch.from_numpy(flt.astype(np.float32))[None],
            torch.tensor(rec["has_fault_gt"], dtype=torch.float32),
            torch.from_numpy(bd),
            torch.from_numpy(ink),
            torch.from_numpy(np.ascontiguousarray(plate_gt)),
        )


def build_optimizer(model, lr=3e-4, sep_lr_scale=0.1, weight_decay=1e-4):
    sep_params = list(model.sep.parameters()) if model.sep is not None else []
    sep_ids = {id(p) for p in sep_params}
    net_params = [p for p in model.parameters() if id(p) not in sep_ids]
    groups = [{"params": net_params, "lr": lr}]
    if sep_params:
        groups.append({"params": sep_params, "lr": lr * sep_lr_scale})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


@torch.no_grad()
def evaluate_tiles(model, rows, device="cpu", xform=None, fthr=0.3):
    model.eval()
    out = []
    for idx, r in enumerate(rows):
        rgb = r["rgb"]
        if xform is not None:
            rgb = xform(rgb, idx)
        x = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy())[None].to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            logits = model(x)
        probs = torch.sigmoid(logits.float())[0].cpu().numpy()
        K = len(M.OFFSETS)
        aff, pf = probs[:K], probs[K]
        pred = SE.mws(aff, min_size=20)
        m = SE.metrics(pred, pf, r["inst"], r["flt"], fthr=fthr)
        m["kind"] = r["kind"]
        m["source"] = r["source"]
        out.append(m)
    df = pd.DataFrame(out)
    s = SE.summarize(df)
    return {k: (float(v) if pd.notna(v) else np.nan) for k, v in s.items()}


def save_fp16_checkpoint(model, path, step, val_score=None):
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "cfg": model.cfg, "step": int(step), "val_score": val_score}, path)
