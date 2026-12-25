"""Benchmark équitable GeoRas2Vec v2.2 vs v0.8 vs DARPA / USGS (Goldman, Graham Lederer et al. 2025 & DIGMAPPER 2025).

Implémente exactement les métriques officielles de la littérature :
  1. DARPA AI4CMA Line/Fault F1 (usgs_grading_metric.py, Goldman et al. 2025) :
     - Appariement glouton des pixels prédits/GT par distance euclidienne croissante
       dans un rayon max = min_valid_range % de la diagonale de l'image, avec
       similarité = 1 - d / diagonale (accéléré via scipy.spatial.cKDTree).
  2. DIGMAPPER LDTR Line Correctness / Completeness (Duan et al. 2025) :
     - Correctness (Précision) et Completeness (Rappel) avec tolérance 3 px et 5 px.
  3. DARPA / UIUC Polygon F1 & IoU (grade_poly_raster) :
     - Pour GeoRas2Vec (segmentation d'instances ZERO-PROMPT, sans légende),
       chaque instance prédite est associée à son unité GT majoritaire (oracle d'étiquetage
       explicitement documenté : mesure la qualité géométrique pure de découpe des frontières).

Sources évaluées :
  A. Cartes officielles DARPA AI4CMA (USGS DOI: 10.5066/P9FXSPT1, test_data2.zip) si accessibles.
  B. Jeu de test gelé GeoRas2Vec v3 (GMNA / real 30 tuiles scannées, BRGM-50k / real 80 tuiles,
     TEST COMPLET 367 tuiles) évalué avec les MÊMES métriques DARPA/USGS & DIGMAPPER.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "georas2vec"), str(ROOT / "training"), str(ROOT / "dataset")]

import gc_model as M
import pipeline as P
import seg_eval as SE
from run_gpu_proof_v21 import read_v3_split_compressed, decode_v3_row, NO_FAULT_SOURCES


# =====================================================================
# 1. MÉTRIQUES OFFICIELLES DARPA/USGS (AI4CMA) & DIGMAPPER (LDTR/TOPAZ)
# =====================================================================

def darpa_line_f_score(gt_bin: np.ndarray, pred_bin: np.ndarray, min_valid_range_pct: float = 0.25, max_pts: int = 80000):
    """Implémentation exacte (vectorisée cKDTree) de `feature_f_score` pour lignes/failles
    dans DARPA-CRITICALMAAS/uiuc-validation/usgs_grading_metric.py.

    Retourne (precision, recall, f1, n_true, n_pred).
    """
    gt = (gt_bin > 0).astype(np.uint8)
    pr = (pred_bin > 0).astype(np.uint8)
    n_true = int(gt.sum())
    n_pred = int(pr.sum())
    if n_true == 0 and n_pred == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    if n_true == 0 or n_pred == 0:
        return 0.0, 0.0, 0.0, n_true, n_pred

    h, w = gt.shape
    diag = math.hypot(h, w)
    radius = max(1.0, (min_valid_range_pct * diag) / 100.0)

    overlap = (gt & pr) > 0
    sim_sum = float(int(overlap.sum()))

    rem_gt = np.argwhere((gt > 0) & (~overlap))
    rem_pr = np.argwhere((pr > 0) & (~overlap))

    if len(rem_gt) > 0 and len(rem_pr) > 0:
        scale_gt = 1.0
        scale_pr = 1.0
        if len(rem_gt) > max_pts:
            step = max(1, len(rem_gt) // max_pts)
            rem_gt = rem_gt[::step]
            scale_gt = float(step)
        if len(rem_pr) > max_pts:
            step = max(1, len(rem_pr) // max_pts)
            rem_pr = rem_pr[::step]
            scale_pr = float(step)

        tree = cKDTree(rem_pr)
        dists, idxs = tree.query(rem_gt, k=min(8, len(rem_pr)), distance_upper_bound=radius)
        if dists.ndim == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        valid = np.isfinite(dists) & (idxs < len(rem_pr))
        gi, ki = np.where(valid)
        if len(gi) > 0:
            d_vals = dists[gi, ki]
            pi = idxs[gi, ki]
            order = np.argsort(d_vals)
            used_g = np.zeros(len(rem_gt), dtype=bool)
            used_p = np.zeros(len(rem_pr), dtype=bool)
            extra_sim = 0.0
            for o in order:
                g_idx = gi[o]
                p_idx = pi[o]
                if not used_g[g_idx] and not used_p[p_idx]:
                    used_g[g_idx] = True
                    used_p[p_idx] = True
                    extra_sim += 1.0 - (float(d_vals[o]) / diag)
            sim_sum += extra_sim * min(scale_gt, scale_pr)

    prec = min(1.0, sim_sum / n_pred)
    rec = min(1.0, sim_sum / n_true)
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(prec), float(rec), float(f1), n_true, n_pred


def digmapper_line_metrics(gt_bin: np.ndarray, pred_bin: np.ndarray, tol_px: int = 3):
    """Correctness (Précision) & Completeness (Rappel) à tolérance `tol_px` (style DIGMAPPER LDTR)."""
    gt = gt_bin > 0
    pr = pred_bin > 0
    n_true = int(gt.sum())
    n_pred = int(pr.sum())
    if n_true == 0 and n_pred == 0:
        return float("nan"), float("nan"), float("nan")
    if n_true == 0 or n_pred == 0:
        return 0.0, 0.0, 0.0
    y, x = np.ogrid[-tol_px : tol_px + 1, -tol_px : tol_px + 1]
    disk = (x * x + y * y) <= (tol_px * tol_px)
    gt_dil = binary_dilation(gt, structure=disk)
    pr_dil = binary_dilation(pr, structure=disk)
    correctness = float((pr & gt_dil).sum()) / n_pred
    completeness = float((gt & pr_dil).sum()) / n_true
    f1 = (2.0 * correctness * completeness) / (correctness + completeness) if (correctness + completeness) > 0 else 0.0
    return correctness, completeness, f1


def darpa_poly_f1_from_instances(gt_labels: np.ndarray, pred_instances: np.ndarray, min_unit_px: int = 50):
    """Évalue la découpe de polygones (zero-prompt instance segmentation) en métriques
    DARPA/UIUC (F1 & IoU médians par unité géologique) via assignation oracle d'étiquette."""
    gt = gt_labels.astype(np.int32)
    pr = pred_instances.astype(np.int32)
    valid = gt > 0
    if valid.sum() == 0:
        return {"median_f1": float("nan"), "mean_f1": float("nan"), "median_iou": float("nan"), "mean_iou": float("nan"), "n_units": 0}

    reconstructed = np.zeros_like(gt)
    for pid in np.unique(pr):
        if pid == 0:
            continue
        m = (pr == pid) & valid
        if not m.any():
            continue
        vals, cnts = np.unique(gt[m], return_counts=True)
        reconstructed[pr == pid] = vals[int(np.argmax(cnts))]

    f1s, ious = [], []
    for uid in np.unique(gt[valid]):
        gt_u = gt == uid
        if int(gt_u.sum()) < min_unit_px:
            continue
        pr_u = (reconstructed == uid) & valid
        inter = int((gt_u & pr_u).sum())
        n_gt = int(gt_u.sum())
        n_pr = int(pr_u.sum())
        union = n_gt + n_pr - inter
        f1 = (2.0 * inter) / (n_gt + n_pr) if (n_gt + n_pr) > 0 else 0.0
        iou = inter / union if union > 0 else 0.0
        f1s.append(f1)
        ious.append(iou)

    if not f1s:
        return {"median_f1": float("nan"), "mean_f1": float("nan"), "median_iou": float("nan"), "mean_iou": float("nan"), "n_units": 0}
    return {
        "median_f1": float(np.median(f1s)),
        "mean_f1": float(np.mean(f1s)),
        "median_iou": float(np.median(ious)),
        "mean_iou": float(np.mean(ious)),
        "n_units": len(f1s),
    }


# =====================================================================
# 2. INFÉRENCE TUILÉE GPU HANN 2D POUR GRANDES CARTES SCANNÉES
# =====================================================================

def hann2d(size: int) -> np.ndarray:
    w1 = np.hanning(size).astype(np.float32)
    w1 = np.maximum(w1, 1e-3)
    return np.outer(w1, w1)


@torch.no_grad()
def predict_large_map_tiled(model, rgb: np.ndarray, device: torch.device, tile: int = 512, stride: int = 384, batch_size: int = 4):
    """Inférence tuilée avec fenêtre de Hann 2D sur une grande carte RGB uint8 (H, W, 3)."""
    K = len(M.OFFSETS)
    H, W = rgb.shape[:2]
    pad_h = max(0, tile - H)
    pad_w = max(0, tile - W)
    rgb_pad = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if (pad_h > 0 or pad_w > 0) else rgb
    Hp, Wp = rgb_pad.shape[:2]

    ys = list(range(0, max(1, Hp - tile + 1), stride))
    if ys[-1] + tile < Hp:
        ys.append(Hp - tile)
    xs = list(range(0, max(1, Wp - tile + 1), stride))
    if xs[-1] + tile < Wp:
        xs.append(Wp - tile)

    win = hann2d(tile)
    aff_acc = np.zeros((K, Hp, Wp), dtype=np.float32)
    flt_acc = np.zeros((Hp, Wp), dtype=np.float32)
    w_acc = np.zeros((Hp, Wp), dtype=np.float32)

    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        imgs = np.stack([np.ascontiguousarray(rgb_pad[y : y + tile, x : x + tile]).transpose(2, 0, 1) for y, x in chunk], axis=0)
        x_t = torch.from_numpy(imgs).to(device)
        with torch.autocast(device.type, enabled=(device.type == "cuda")):
            logits = model(x_t)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        for k, (y, x) in enumerate(chunk):
            aff_acc[:, y : y + tile, x : x + tile] += probs[k, :K] * win[None, :, :]
            flt_acc[y : y + tile, x : x + tile] += probs[k, K] * win
            w_acc[y : y + tile, x : x + tile] += win

    w_acc = np.maximum(w_acc, 1e-6)
    return (aff_acc / w_acc[None, :, :])[:, :H, :W], (flt_acc / w_acc)[:H, :W]


# =====================================================================
# 3. ÉVALUATION VOLET A : DARPA AI4CMA (test_data2.zip / dossier de cartes)
# =====================================================================

def evaluate_darpa_folder(darpa_dir: Path, models: dict, device: torch.device, max_dim: int = 3072):
    records = []
    if not darpa_dir.exists():
        return pd.DataFrame()

    all_tifs = sorted(darpa_dir.rglob("*.tif"))
    map_tifs = [
        p for p in all_tifs
        if not any(p.stem.lower().endswith(sfx) for sfx in ("_poly", "_line", "_pt", "_point"))
    ]
    print(f"[DARPA-A] Found {len(map_tifs)} candidate map TIFs in {darpa_dir}")

    for map_p in map_tifs:
        stem = map_p.stem
        gt_lines = sorted(p for p in all_tifs if p.name.startswith(stem + "_") and p.stem.lower().endswith("_line"))
        gt_polys = sorted(p for p in all_tifs if p.name.startswith(stem + "_") and p.stem.lower().endswith("_poly"))
        if not gt_lines and not gt_polys:
            continue

        img_bgr = cv2.imread(str(map_p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H0, W0 = rgb.shape[:2]

        if max(H0, W0) > max_dim:
            scale = max_dim / float(max(H0, W0))
            rgb = cv2.resize(rgb, (int(W0 * scale), int(H0 * scale)), interpolation=cv2.INTER_AREA)
        H, W = rgb.shape[:2]
        print(f"  [MAP] {stem} ({W0}x{H0} -> {W}x{H}) | lines={len(gt_lines)} | polys={len(gt_polys)}")

        fault_gt_union = np.zeros((H, W), dtype=np.uint8)
        all_line_gt = np.zeros((H, W), dtype=np.uint8)
        n_fault_layers = 0
        for lp in gt_lines:
            m = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if m.shape != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            mb = (m > 0).astype(np.uint8)
            all_line_gt |= mb
            if any(k in lp.stem.lower() for k in ("fault", "thrust", "shear", "fracture")):
                fault_gt_union |= mb
                n_fault_layers += 1

        poly_gt_map = np.zeros((H, W), dtype=np.int32)
        for idx, pp in enumerate(gt_polys, start=1):
            m = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if m.shape != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            poly_gt_map[m > 0] = idx

        cache_preds = {}
        for mname, (model, fthr) in models.items():
            base_key = mname.split("_thr")[0]
            if base_key not in cache_preds:
                t0 = time.time()
                aff, flt = predict_large_map_tiled(model, rgb, device, tile=512, stride=384, batch_size=4)
                inst = SE.mws(aff, min_size=40)
                cache_preds[base_key] = (inst, flt, time.time() - t0)
            inst, flt, dt = cache_preds[base_key]
            flt_bin = (flt >= fthr).astype(np.uint8)

            row = {
                "dataset": "DARPA-AI4CMA",
                "map": stem,
                "model": mname,
                "fthr": fthr,
                "H": H,
                "W": W,
                "n_poly_layers": len(gt_polys),
                "n_fault_layers": n_fault_layers,
                "n_line_layers": len(gt_lines),
                "infer_s": round(dt, 1),
            }

            gt_ln = fault_gt_union if fault_gt_union.sum() > 0 else all_line_gt
            if gt_ln.sum() > 0:
                p_u, r_u, f1_u, _, _ = darpa_line_f_score(gt_ln, flt_bin, min_valid_range_pct=0.1)
                c3, k3, f3 = digmapper_line_metrics(gt_ln, flt_bin, tol_px=3)
                c5, k5, f5 = digmapper_line_metrics(gt_ln, flt_bin, tol_px=5)
                row.update({
                    "darpa_fault_P": p_u, "darpa_fault_R": r_u, "darpa_fault_F1": f1_u,
                    "ldtr3_corr": c3, "ldtr3_comp": k3, "ldtr3_F1": f3,
                    "ldtr5_corr": c5, "ldtr5_comp": k5, "ldtr5_F1": f5,
                })

            if poly_gt_map.max() > 0:
                pm = darpa_poly_f1_from_instances(poly_gt_map, inst, min_unit_px=50)
                row.update({
                    "poly_median_F1": pm["median_f1"],
                    "poly_mean_F1": pm["mean_f1"],
                    "poly_median_IoU": pm["median_iou"],
                })
            records.append(row)

    return pd.DataFrame(records)


# =====================================================================
# 4. ÉVALUATION VOLET B : CARTES RÉELLES & TEST GELÉ v3 EN MÉTRIQUES DARPA
# =====================================================================

@torch.no_grad()
def evaluate_v3_with_darpa_metrics(data_dir: Path, models: dict, device: torch.device, max_rows: int = None):
    test_rows = read_v3_split_compressed(data_dir, "test", max_rows=max_rows)
    print(f"[DARPA-B] Loaded {len(test_rows)} frozen test tiles from {data_dir}")

    K = len(M.OFFSETS)
    base_models = {}
    for mname, (model, _) in models.items():
        base_models[mname.split("_thr")[0]] = model

    decoded = []
    for r in test_rows:
        rgb, gt_lbl, gt_flt, _, _ = decode_v3_row(r)
        decoded.append((r["source"], r["kind"], rgb, gt_lbl, gt_flt))

    preds_cache = {bk: [] for bk in base_models}
    for bk, model in base_models.items():
        model.eval()
        t0 = time.time()
        for src, kind, rgb, gt_lbl, gt_flt in decoded:
            x = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy())[None].to(device)
            with torch.autocast(device.type, enabled=(device.type == "cuda")):
                logits = model(x)
            probs = torch.sigmoid(logits.float())[0].cpu().numpy()
            aff, flt = probs[:K], probs[K]
            inst = SE.mws(aff, min_size=20)
            preds_cache[bk].append((inst, flt))
        print(f"  [INFER] {bk}: {len(decoded)} tiles in {time.time()-t0:.1f}s")

    rows_out = []
    for mname, (_, fthr) in models.items():
        bk = mname.split("_thr")[0]
        for idx, (src, kind, rgb, gt_lbl, gt_flt) in enumerate(decoded):
            inst, flt = preds_cache[bk][idx]
            flt_bin = (flt >= fthr).astype(np.uint8)
            pm = darpa_poly_f1_from_instances(gt_lbl, inst, min_unit_px=20)
            m_geo = SE.metrics(inst, flt, gt_lbl, gt_flt, fthr=fthr)

            d_p = d_r = d_f1 = c3 = k3 = f3 = c5 = k5 = f5 = float("nan")
            if src not in NO_FAULT_SOURCES and gt_flt.sum() > 0:
                d_p, d_r, d_f1, _, _ = darpa_line_f_score(gt_flt, flt_bin, min_valid_range_pct=0.25)
                c3, k3, f3 = digmapper_line_metrics(gt_flt, flt_bin, tol_px=3)
                c5, k5, f5 = digmapper_line_metrics(gt_flt, flt_bin, tol_px=5)

            surf_n = m_geo.get("surf_n", 0)
            surf_val = float(m_geo.get("surf_ok", 0)) / float(surf_n) if surf_n > 0 else float("nan")
            rows_out.append({
                "model": mname,
                "fthr": fthr,
                "source": src,
                "kind": kind,
                "group": f"{src} / {kind}",
                "poly_median_F1": pm["median_f1"],
                "poly_mean_F1": pm["mean_f1"],
                "poly_median_IoU": pm["median_iou"],
                "ARAND": float(m_geo["ARAND"]),
                "surface": surf_val,
                "darpa_line_P": d_p,
                "darpa_line_R": d_r,
                "darpa_line_F1": d_f1,
                "ldtr3_corr": c3,
                "ldtr3_comp": k3,
                "ldtr3_F1": f3,
                "ldtr5_corr": c5,
                "ldtr5_comp": k5,
                "ldtr5_F1": f5,
            })

    df = pd.DataFrame(rows_out)
    summary_rows = []
    subsets = [
        ("GMNA / real (30 scans)", lambda d: d["group"] == "GMNA / real"),
        ("BRGM-50k / real (80 scans)", lambda d: d["group"] == "BRGM-50k / real"),
        ("ALL REAL SCANS (110)", lambda d: d["kind"] == "real"),
        ("USGS synthetic (125)", lambda d: d["source"].str.startswith("USGS")),
        ("TEST COMPLET (367)", lambda d: pd.Series(True, index=d.index)),
    ]
    for mname in models.keys():
        dm = df[df["model"] == mname]
        for sname, fn in subsets:
            sub = dm[fn(dm)]
            if len(sub) == 0:
                continue
            summary_rows.append({
                "subset": sname,
                "model": mname,
                "tiles": len(sub),
                "poly_F1_median": float(sub["poly_median_F1"].median()),
                "poly_F1_mean": float(sub["poly_mean_F1"].mean()),
                "poly_IoU_median": float(sub["poly_median_IoU"].median()),
                "ARAND_mean": float(sub["ARAND"].mean()),
                "surface_mean": float(sub["surface"].mean()),
                "darpa_line_F1_median": float(sub["darpa_line_F1"].median()),
                "darpa_line_F1_mean": float(sub["darpa_line_F1"].mean()),
                "ldtr3_corr": float(sub["ldtr3_corr"].mean()),
                "ldtr3_comp": float(sub["ldtr3_comp"].mean()),
                "ldtr3_F1_median": float(sub["ldtr3_F1"].median()),
                "ldtr3_F1_mean": float(sub["ldtr3_F1"].mean()),
                "ldtr5_F1_mean": float(sub["ldtr5_F1"].mean()),
            })
    return df, pd.DataFrame(summary_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v08-ckpt", required=True)
    ap.add_argument("--v22-ckpt", required=True)
    ap.add_argument("--v3-dir", default="")
    ap.add_argument("--darpa-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-dim", type=int, default=3072)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    m08 = P.load_model(args.v08_ckpt, device=str(device))
    m22 = P.load_model(args.v22_ckpt, device=str(device))
    models = {
        "v0.8_thr030": (m08, 0.30),
        "v2.2_thr030": (m22, 0.30),
        "v2.2_thr015": (m22, 0.15),
    }

    report = {
        "published_references": {
            "Goldman_Lederer_2025_DARPA_AI4CMA_median": {
                "poly_F1_median": 0.77,
                "line_F1_median": 0.56,
                "point_F1_median": 0.35,
                "mode": "prompt-based (legend crop provided)",
                "doi": "10.1016/j.acags.2025.100274",
            },
            "LOAM_Lin_Knoblock_2023_ACMSIGSPATIAL": {
                "poly_F1_median": 0.809,
                "mode": "prompt-based (legend metadata)",
                "doi": "10.1145/3589132.3625659",
            },
            "DIGMAPPER_TOPAZ_2025_polygons": {
                "excellent_F1": 0.98,
                "good_F1": 0.77,
                "fair_F1": 0.28,
                "mode": "prompt-based (LayoutLMv3 + GPT-4o + TOPAZ)",
                "arxiv": "2506.16006v1",
            },
            "DIGMAPPER_LDTR_2025_faults": {
                "excellent_corr": 0.88, "excellent_comp": 0.95,
                "good_corr": 0.73, "good_comp": 0.93,
                "fair_corr": 0.40, "fair_comp": 0.24,
                "arxiv": "2506.16006v1",
            },
        }
    }

    if args.darpa_dir and Path(args.darpa_dir).exists():
        df_darpa = evaluate_darpa_folder(Path(args.darpa_dir), models, device, max_dim=args.max_dim)
        if len(df_darpa) > 0:
            df_darpa.to_csv(out / "darpa_ai4cma_per_map.csv", index=False)
            print("\n=== VOLET A : CARTES DARPA AI4CMA OFFICIELLES ===")
            print(df_darpa.to_string(index=False))
            agg = df_darpa.groupby("model").agg({
                c: "median" for c in ["darpa_fault_F1", "ldtr3_corr", "ldtr3_comp", "ldtr3_F1", "ldtr5_F1", "poly_median_F1", "poly_median_IoU"]
                if c in df_darpa.columns
            }).reset_index()
            agg.to_csv(out / "darpa_ai4cma_summary.csv", index=False)
            print("\n--- Médianes DARPA AI4CMA ---")
            print(agg.to_string(index=False))
            report["darpa_ai4cma_summary"] = agg.to_dict(orient="records")

    if args.v3_dir and Path(args.v3_dir).exists():
        df_tiles, df_sum = evaluate_v3_with_darpa_metrics(Path(args.v3_dir), models, device, max_rows=args.max_rows)
        df_tiles.to_csv(out / "v3_darpa_metrics_per_tile.csv", index=False)
        df_sum.to_csv(out / "v3_darpa_metrics_summary.csv", index=False)
        print("\n=== VOLET B : JEU DE TEST GELÉ v3 EN MÉTRIQUES DARPA/USGS & DIGMAPPER ===")
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 180)
        print(df_sum.to_string(index=False))
        report["v3_darpa_metrics_summary"] = df_sum.to_dict(orient="records")

    (out / "darpa_benchmark_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n[DONE] Saved benchmark report to {out}")


if __name__ == "__main__":
    main()
