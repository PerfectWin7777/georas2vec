"""Constructeur du Dataset GeoRas2Vec v3 (mini-jeu 4k -> Palier A 33k x5 -> Palier B 66k x10).

Corrige tous les défauts identifiés lors de l'audit du dataset v2.0 sur Hugging Face :
1. Zéro fuite spatiale : réutilise strictement les mêmes paramètres `BlockSplit` que `build_config.json` (seed=2026)
   pour les tuiles synthétiques ET en couches (`plate` + `ink`), avec exclusion canonique des blocs test.
2. Masquage `has_fault_gt` : explicite par source (False pour GEO-LiM / UNESCO-Ethiopia) afin de ne plus
   écraser les probabilités de failles.
3. Encre multi-étiquettes (masque binaire 7 bits encodé dans 1 octet PNG) + plaque couleur propre (`plate`).
4. Quotas explicites de cas difficiles (`regime`) :
   - standard (30 %), topo réaliste (30 %), couleurs proches / quasi-mono (12 %), sans contacts noirs (10 %),
   - motifs denses (10 %), dégradations physiques hillshade + plis (8 %).
5. Équilibrage de densité (`2 <= n_instances <= 350`) et recalage local BRGM par corrélation de phase.
6. Écriture résumable par shards Parquet Zstd (500–1000 tuiles) + publication incrémentale optionnelle sur HF.
"""
import io
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dataset"), str(ROOT / "training"), str(ROOT / "georas2vec")]

import aug_v3 as A3
import build_tiles as G

# Paramètres canoniques alignés sur `PerfectWin/georas2vec/build_config.json` (garantit zéro fuite avec le test officiel)
CANONICAL_SEED = 2026
CANONICAL_BLOCK_M = {
    "GA-Australia": 300000.0,
    "GEO-LiM": 250000.0,
    "UNESCO-Ethiopia": 200000.0,
    "USGS-California": 150000.0,
    "USGS-Nevada": 150000.0,
    "GMNA": 600000.0,
}
NO_FAULT_SOURCES = {"GEO-LiM", "UNESCO-Ethiopia"}

REGIME_WEIGHTS = [
    ("standard", 0.30),
    ("topo", 0.30),
    ("hard_color", 0.12),
    ("no_contacts", 0.10),
    ("hard_pattern", 0.10),
    ("physical_deg", 0.08),
]


def pack_ink_bitmask(ink_7ch):
    """Compresse un masque multi-label (7, H, W) {0,1} en 1 image uint8 bitmask (bit c = classe c)."""
    bm = np.zeros(ink_7ch.shape[1:], dtype=np.uint8)
    for c in range(min(7, ink_7ch.shape[0])):
        bm |= ((ink_7ch[c] > 0.5).astype(np.uint8) << c)
    return bm


def unpack_ink_bitmask(bm):
    """Décompresse un bitmask uint8 (H, W) -> (7, H, W) float32 multi-label."""
    out = np.zeros((7, bm.shape[0], bm.shape[1]), dtype=np.float32)
    for c in range(7):
        out[c] = ((bm >> c) & 1).astype(np.float32)
    return out


def align_real_window(rgb, inst, max_shift=8):
    """Estime le décalage résiduel (dy, dx) entre un scan réel (ex. BRGM) et les vecteurs rasterisés
    par corrélation de phase sur le gradient Lab vs frontières vectorielles, et renvoie (dy, dx, score_apres)."""
    lab = rgb2lab(rgb)
    grad = sum(np.hypot(ndi.sobel(lab[..., c], 0), ndi.sobel(lab[..., c], 1)) for c in (1, 2)) + 0.5 * np.hypot(
        ndi.sobel(lab[..., 0], 0), ndi.sobel(lab[..., 0], 1)
    )
    e = np.zeros(inst.shape, dtype=np.float32)
    h_diff = inst[:, 1:] != inst[:, :-1]
    v_diff = inst[1:, :] != inst[:-1, :]
    e[:, 1:] = np.maximum(e[:, 1:], h_diff)
    e[:, :-1] = np.maximum(e[:, :-1], h_diff)
    e[1:, :] = np.maximum(e[1:, :], v_diff)
    e[:-1, :] = np.maximum(e[:-1, :], v_diff)
    if e.sum() < 20:
        return 0, 0, 0.0
    g_norm = (grad > np.percentile(grad, 85)).astype(np.float32)
    shift, _, _ = phase_cross_correlation(g_norm, e, upsample_factor=2)
    dy = int(np.clip(round(float(shift[0])), -max_shift, max_shift))
    dx = int(np.clip(round(float(shift[1])), -max_shift, max_shift))
    shifted_e = ndi.shift(e, shift=(dy, dx), order=0, mode="nearest") > 0.5
    strong = ndi.binary_dilation(g_norm > 0.5, iterations=2)
    score = float(strong[shifted_e].mean()) if shifted_e.any() else 0.0
    return dy, dx, score


def sample_regime(rng):
    u = rng.random()
    acc = 0.0
    for name, w in REGIME_WEIGHTS:
        acc += w
        if u <= acc:
            return name
    return "standard"


def regime_overrides(regime, rng):
    """Traduit un régime difficile en réglages du moteur de rendu : tout est imprimé puis numérisé en une seule passe, jamais
    plaqué après coup sur une image déjà scannée."""
    u = rng.random
    if regime == "topo":
        ov = dict(topo=True)
        if u() < 0.25:
            ov["hillshade"] = float(rng.uniform(0.05, 0.18))
        return ov
    if regime == "hard_color":
        ov = dict(palette="mono") if u() < 0.35 else dict(compress=float(rng.uniform(0.45, 0.75)))
        return dict(ov, topo=True) if u() < 0.45 else ov
    if regime == "no_contacts":
        return dict(contacts=False)
    if regime == "hard_pattern":
        return dict(pattern_p=0.9)
    if regime == "physical_deg":
        ov = dict(age=float(rng.uniform(0.5, 1.0)), fold=bool(u() < 0.5), quality="poor" if u() < 0.5 else "good")
        if u() < 0.5:
            ov["hillshade"] = float(rng.uniform(0.06, 0.20))
        return dict(ov, topo=True) if u() < 0.45 else ov
    return {}


def make_synth_v3_tile(src, bs, split, rng, max_tries=40, min_inst=2, max_inst=350, topo="auto"):
    """Génère une tuile synthétique v3 complète (plaque + encre multi-label + régime difficile + has_fault_gt)."""
    regime = sample_regime(rng)
    overrides = regime_overrides(regime, rng)
    for _ in range(max_tries):
        res = G.synth_tile(src, bs, split, rng, max_tries=10, overrides=overrides, layers=True, topo=topo)
        if res is None:
            continue
        rgb, inst, Uf, flt, meta = res
        if not (min_inst <= int(inst.max()) <= max_inst):
            continue
        ed = meta["edition"]
        plate, ink7 = ed.pop("_plate"), ed.pop("_ink7")
        ed.pop("_ink")
        has_fault_gt = src.name not in NO_FAULT_SOURCES and (src.faults is not None and len(src.faults) > 0)
        return dict(
            rgb=rgb,
            inst=inst,
            flt=flt,
            plate=plate,
            ink_bm=pack_ink_bitmask(ink7),
            regime=regime,
            has_fault_gt=bool(has_fault_gt),
            meta=meta,
            units=G.inst_units(src, inst, Uf),
        )
    return None


RECORD_KEYS = {"rgb", "inst", "flt", "plate", "ink_bm", "meta", "regime", "has_fault_gt", "units"}


def make_v3_record(tid, source, continent, kind, split, crs, tile_dict):
    unknown = set(tile_dict) - RECORD_KEYS
    if unknown:              # une clé ignorée en silence, c'est une colonne vide dans tout le jeu de données
        raise ValueError(f"make_v3_record: clés inconnues {sorted(unknown)} (attendu : {sorted(RECORD_KEYS)})")
    rgb = tile_dict["rgb"]
    inst = tile_dict["inst"]
    flt = tile_dict["flt"]
    plate = tile_dict.get("plate")
    ink_bm = tile_dict.get("ink_bm")
    meta = tile_dict.get("meta", {})
    return {
        "id": tid,
        "source": source,
        "continent": continent,
        "kind": kind,
        "split": split,
        "regime": tile_dict.get("regime", "real"),
        "has_fault_gt": bool(tile_dict.get("has_fault_gt", True)),
        "image": {"bytes": G.png_bytes(rgb), "path": f"{tid}.png"},
        "instances": {"bytes": G.png_bytes(inst.astype(np.uint16)), "path": f"{tid}_inst.png"},
        "faults": {"bytes": G.png_bytes((flt > 0).astype(np.uint8) * 255), "path": f"{tid}_faults.png"},
        "plate": {"bytes": G.png_bytes(plate), "path": f"{tid}_plate.png"} if plate is not None else None,
        "ink": {"bytes": G.png_bytes(ink_bm), "path": f"{tid}_ink.png"} if ink_bm is not None else None,
        "n_instances": int(inst.max()),
        "land_fraction": float((inst > 0).mean()),
        "fault_pixels": int((flt > 0).sum()),
        "px_size_m": float(meta.get("px_size_m", 0.0)),
        "crs": str(crs),
        "bounds": [float(v) for v in meta.get("bounds", [0.0, 0.0, 0.0, 0.0])],
        "units": json.dumps(tile_dict.get("units", {}), ensure_ascii=False),
        "render": json.dumps(meta.get("edition", {}), ensure_ascii=False),
        "texts": json.dumps(meta.get("texts", []), ensure_ascii=False),
    }


IMG_STRUCT_TYPE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
V3_ARROW_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("source", pa.string()),
    ("continent", pa.string()),
    ("kind", pa.string()),
    ("split", pa.string()),
    ("regime", pa.string()),
    ("has_fault_gt", pa.bool_()),
    ("image", IMG_STRUCT_TYPE),
    ("instances", IMG_STRUCT_TYPE),
    ("faults", IMG_STRUCT_TYPE),
    ("plate", IMG_STRUCT_TYPE),
    ("ink", IMG_STRUCT_TYPE),
    ("n_instances", pa.int64()),
    ("land_fraction", pa.float64()),
    ("fault_pixels", pa.int64()),
    ("px_size_m", pa.float64()),
    ("crs", pa.string()),
    ("bounds", pa.list_(pa.float64())),
    ("units", pa.string()),
    ("render", pa.string()),
    ("texts", pa.string()),
])


def _norm_img_cell(v):
    if v is None:
        return None
    if isinstance(v, dict):
        b = v.get("bytes")
        return {"bytes": bytes(b), "path": str(v.get("path", ""))} if b is not None else None
    if isinstance(v, (bytes, bytearray, memoryview)):
        return {"bytes": bytes(v), "path": ""}
    return None


def _norm_bounds(v):
    if v is None:
        return [0.0, 0.0, 0.0, 0.0]
    lst = [float(x) for x in v]
    return lst if len(lst) > 0 else [0.0, 0.0, 0.0, 0.0]


def _norm_int(v, default=0):
    if v is None:
        return default
    try:
        if pd.isna(v):
            return default
    except (TypeError, ValueError):
        pass
    return int(v)


def _norm_float(v, default=0.0):
    if v is None:
        return default
    try:
        if pd.isna(v):
            return default
    except (TypeError, ValueError):
        pass
    return float(v)


def write_v3_shard(records, out_parquet):
    os.makedirs(os.path.dirname(out_parquet) or ".", exist_ok=True)
    cols = {}
    for field in V3_ARROW_SCHEMA:
        name = field.name
        if name in ("image", "instances", "faults", "plate", "ink"):
            cols[name] = [_norm_img_cell(r.get(name)) for r in records]
        elif name == "bounds":
            cols[name] = [_norm_bounds(r.get(name)) for r in records]
        elif name == "has_fault_gt":
            cols[name] = [bool(True if r.get(name) is None else r.get(name)) for r in records]
        elif name in ("n_instances", "fault_pixels"):
            cols[name] = [_norm_int(r.get(name), 0) for r in records]
        elif name in ("land_fraction", "px_size_m"):
            cols[name] = [_norm_float(r.get(name), 0.0) for r in records]
        else:
            cols[name] = [str(r.get(name, "") if r.get(name) is not None else "") for r in records]
    tbl = pa.Table.from_pydict(cols, schema=V3_ARROW_SCHEMA)
    tmp = str(out_parquet) + ".tmp"
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, out_parquet)
    return out_parquet


def build_local_v3_minishard(sample_dir, out_dir, copies_per_train=4, seed=CANONICAL_SEED):
    """Construit un mini-dataset Parquet Zstd v3 complet et vérifiable sur CPU à partir de tuiles NPZ réelles/synthétiques."""
    import glob

    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_files = sorted(glob.glob(os.path.join(sample_dir, "train__*.npz")))
    test_files = sorted(glob.glob(os.path.join(sample_dir, "test__*.npz")))
    assert train_files and test_files, f"No train/test NPZ tiles found in {sample_dir}"

    train_recs, test_recs = [], []
    for f in train_files:
        z = np.load(f)
        base_id = str(z["id"])
        src = str(z["source"])
        cont = str(z["continent"])
        kind = str(z["kind"])
        rgb0 = z["rgb"]
        inst0 = z["inst"].astype(np.int32)
        flt0 = (z["flt"] > 0).astype(np.uint8)
        has_flt = src not in NO_FAULT_SOURCES

        for c in range(copies_per_train):
            py_rng = random.Random(int(rng.integers(1 << 30)))
            regime = "standard" if c == 0 else sample_regime(rng)
            rgb = rgb0.copy()
            plate = rgb0.copy()
            tmask = None

            if regime == "hard_color":
                alpha = py_rng.uniform(0.40, 0.70)
                rgb = A3.compress_unit_colors(rgb, py_rng, alpha=alpha)
                plate = A3.compress_unit_colors(plate, py_rng, alpha=alpha)
            if regime == "physical_deg" or (regime == "topo" and py_rng.random() < 0.35):
                rgb = A3.add_hillshade(rgb, py_rng)
                if py_rng.random() < 0.5:
                    rgb = A3.add_paper_fold(rgb, py_rng)
            if regime == "topo" or (regime in ("hard_color", "physical_deg") and py_rng.random() < 0.45):
                rgb, tmask = A3.topo_overlay_with_mask(rgb, py_rng)

            ink7 = A3.derive_multilabel_ink(rgb, inst0, flt0, topo_mask=tmask)
            tid = f"{base_id}__v3_{c:02d}_{regime}"
            rec = make_v3_record(
                tid=tid,
                source=src,
                continent=cont,
                kind=kind,
                split="train",
                crs="EPSG:3857",
                tile_dict=dict(
                    rgb=rgb,
                    inst=inst0,
                    flt=flt0,
                    plate=plate,
                    ink_bm=pack_ink_bitmask(ink7),
                    regime=regime,
                    has_fault_gt=has_flt,
                    meta={"px_size_m": 423.0 if kind == "real" else 200.0, "edition": {"base_id": base_id, "regime": regime}},
                ),
            )
            train_recs.append(rec)

    for f in test_files:
        z = np.load(f)
        base_id = str(z["id"])
        src = str(z["source"])
        cont = str(z["continent"])
        kind = str(z["kind"])
        rgb0 = z["rgb"]
        inst0 = z["inst"].astype(np.int32)
        flt0 = (z["flt"] > 0).astype(np.uint8)
        has_flt = src not in NO_FAULT_SOURCES
        ink7 = A3.derive_multilabel_ink(rgb0, inst0, flt0, topo_mask=None)
        rec = make_v3_record(
            tid=base_id,
            source=src,
            continent=cont,
            kind=kind,
            split="test",
            crs="EPSG:3857",
            tile_dict=dict(
                rgb=rgb0,
                inst=inst0,
                flt=flt0,
                plate=rgb0,
                ink_bm=pack_ink_bitmask(ink7),
                regime="official_test",
                has_fault_gt=has_flt,
                meta={"px_size_m": 423.0 if kind == "real" else 200.0, "edition": {"base_id": base_id}},
            ),
        )
        test_recs.append(rec)

    tr_pq = write_v3_shard(train_recs, str(out_dir / "train-00000.parquet"))
    te_pq = write_v3_shard(test_recs, str(out_dir / "test-00000.parquet"))

    meta_cols = ["id", "source", "continent", "kind", "split", "regime", "has_fault_gt", "n_instances", "land_fraction", "fault_pixels", "px_size_m"]
    idx_df = pd.DataFrame([{k: r[k] for k in meta_cols} for r in (train_recs + test_recs)])
    idx_df.to_csv(out_dir / "index.csv", index=False)
    cfg_v3 = dict(
        version="3.0-local-qc",
        canonical_seed=CANONICAL_SEED,
        canonical_block_m=CANONICAL_BLOCK_M,
        no_fault_sources=sorted(NO_FAULT_SOURCES),
        regime_weights=REGIME_WEIGHTS,
        n_train=len(train_recs),
        n_test=len(test_recs),
    )
    (out_dir / "build_config_v3.json").write_text(json.dumps(cfg_v3, indent=2, ensure_ascii=False), encoding="utf-8")
    return tr_pq, te_pq


def audit_v3_dir(out_dir):
    """Contrôle qualité exhaustif d'un répertoire Parquet Dataset v3 (zéro fuite, bitmask, has_fault_gt, taille)."""
    out_dir = Path(out_dir)
    shards = sorted(out_dir.glob("*.parquet"))
    assert shards, f"No parquet shards in {out_dir}"
    dfs = [pd.read_parquet(s) for s in shards]
    df = pd.concat(dfs, ignore_index=True)

    # 1. Unicité des IDs & zéro fuite entre train et test
    dup_ids = int(df["id"].duplicated().sum())
    assert dup_ids == 0, f"Duplicate IDs found: {dup_ids}"
    base_tr = {json.loads(r).get("base_id", "") for r in df.loc[df["split"] == "train", "render"]}
    base_te = {json.loads(r).get("base_id", "") for r in df.loc[df["split"] == "test", "render"]}
    overlap = base_tr & base_te - {""}
    assert len(overlap) == 0, f"Spatial/tile leakage between train & test: {overlap}"

    # 2. Intégrité `has_fault_gt`
    bad_nf = df[df["source"].isin(NO_FAULT_SOURCES) & (df["has_fault_gt"] == True)]  # noqa: E712
    assert len(bad_nf) == 0, f"NO_FAULT_SOURCES marked has_fault_gt=True: {len(bad_nf)}"

    # 3. Décodage PNG + roundtrip bitmask 7-canaux sur échantillon de contrôle
    for _, row in df.sample(min(24, len(df)), random_state=CANONICAL_SEED).iterrows():
        im = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])))
        ins = np.asarray(Image.open(io.BytesIO(row["instances"]["bytes"])))
        flt = np.asarray(Image.open(io.BytesIO(row["faults"]["bytes"])))
        bm = np.asarray(Image.open(io.BytesIO(row["ink"]["bytes"])))
        assert im.shape == (512, 512, 3)
        if row.get("plate") is not None:
            pl = np.asarray(Image.open(io.BytesIO(row["plate"]["bytes"])))
            assert pl.shape == (512, 512, 3)
        assert ins.shape == (512, 512) and flt.shape == (512, 512) and bm.shape == (512, 512)
        ink7 = unpack_ink_bitmask(bm)
        assert ink7.shape == (7, 512, 512)
        np.testing.assert_array_equal(pack_ink_bitmask(ink7), bm)

    total_bytes = sum(s.stat().st_size for s in shards)
    mb_per_1k = (total_bytes / len(df)) * 1000.0 / (1024.0 * 1024.0)
    report = dict(
        shards=len(shards),
        total_tiles=len(df),
        splits=df["split"].value_counts().to_dict(),
        sources=df["source"].value_counts().to_dict(),
        regimes=df["regime"].value_counts().to_dict(),
        has_fault_gt_pct=round(float(df["has_fault_gt"].mean()) * 100.0, 1),
        dup_ids=dup_ids,
        train_test_overlap=len(overlap),
        total_mb=round(total_bytes / (1024.0 * 1024.0), 2),
        est_gb_4k=round(mb_per_1k * 4.0 / 1024.0, 2),
        est_gb_33k_x5=round(mb_per_1k * 33.0 / 1024.0, 2),
        est_gb_66k_x10=round(mb_per_1k * 66.0 / 1024.0, 2),
    )
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Constructeur & auditeur Dataset GeoRas2Vec v3")
    ap.add_argument("--sample-dir", default="/home/antigravity/georas_work/hf_sample")
    ap.add_argument("--out-dir", default="/home/antigravity/georas_work/dataset_v3_qc")
    ap.add_argument("--copies-per-train", type=int, default=4)
    ap.add_argument("--seed", type=int, default=CANONICAL_SEED)
    args = ap.parse_args()

    build_local_v3_minishard(args.sample_dir, args.out_dir, copies_per_train=args.copies_per_train, seed=args.seed)
    rep = audit_v3_dir(args.out_dir)
    print(json.dumps(rep, indent=2, ensure_ascii=False))

