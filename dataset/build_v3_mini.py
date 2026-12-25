"""Constructeur complet du Mini-Dataset GeoRas2Vec v3 (~3 600 tuiles, ~1,6 Go Parquet Zstd).

Combine 4 piliers complémentaires sans aucune fuite spatiale :
1. `BRGM-50k` réel (1:50 000, ~4,2 m/px) : scans WMS `SCAN_D_GEOL50` + vecteurs BD Charm-50 recalés
   par corrélation de phase (`align_real_window`) ; split strict par département (`014` Calvados gelé en TEST).
2. `BRGM-50k-synth` (4–26 m/px) : mêmes départements strictement séparés par split, rendus multi-styles
   (`plate` + `ink` 7 bits exacts + 6 régimes difficiles).
3. `USGS-SGMC` (35–300 m/px, 6 États riches en failles : CA, NV, CO, AZ, UT, ID) : split spatial canonique
   `BlockSplit(150 km, seed=2026)`, 6 régimes difficiles, `has_fault_gt=True`.
4. `HF-MultiContinent` (`GMNA` réel 423 m/px + `GA-Australia` + `GEO-LiM` + `UNESCO-Ethiopia`) :
   split officiel HF strictement préservé, `has_fault_gt=False` sur GEO-LiM et UNESCO-Ethiopia.

Usage :
    python dataset/build_v3_mini.py --out-dir /home/antigravity/georas_work/georas2vec_v3_mini --stage all
    python dataset/build_v3_mini.py --smoke-test
"""
import argparse
import glob
import io
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dataset"), str(ROOT / "training"), str(ROOT / "georas2vec")]

import aug_v3 as A3
import build_tiles as G
import build_v3 as B3
import seg_eval as SE

BRGM_WMS = (
    "http://geoservices.brgm.fr/geologie?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
    "&LAYERS=SCAN_D_GEOL50&STYLES=&CRS=EPSG:2154&BBOX={},{},{},{}&WIDTH=2048&HEIGHT=2048&FORMAT=image/png"
)
BRGM_ZIP_URL = "https://infoterre.brgm.fr/telechargements/BDCharm50/GEO050K_HARM_{dep}.zip"
USGS_ZIP_URL = "https://mrdata.usgs.gov/geology/state/shp/{st}.zip"

# Départements BRGM strictement disjoints par split (014 Calvados = benchmark test v0.8 gelé !)
BRGM_SPLITS = {
    "train": ["029", "021", "063", "073", "009", "034", "088", "024"],
    "validation": ["050"],
    "test": ["014"],
}
USGS_STATES = ["CA", "NV", "CO", "AZ", "UT", "ID"]


def download_cached(url, dst, timeout=180):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    is_zip = dst.suffix.lower() == ".zip"
    if dst.exists() and dst.stat().st_size > 10_000:
        if not is_zip or zipfile.is_zipfile(dst):
            return dst
        dst.unlink(missing_ok=True)
    tmp = Path(str(dst) + ".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if is_zip and not zipfile.is_zipfile(tmp):
                tmp.unlink(missing_ok=True)
                raise zipfile.BadZipFile(f"Non-ZIP response from {url} (HTML/error page)")
            os.replace(tmp, dst)
            return dst
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    return dst


def extract_cached(zip_path, out_dir):
    out_dir = Path(out_dir)
    marker = out_dir / ".extracted"
    if marker.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")
    return out_dir


def load_brgm_raw(dep, raw_dir):
    """Télécharge et charge les shapefiles BD Charm-50 d'un département (`S_FGEOL`, failles `L_STRUCT` + `L_FGEOL`)."""
    zpath = download_cached(BRGM_ZIP_URL.format(dep=dep), Path(raw_dir) / f"GEO050K_HARM_{dep}.zip")
    edir = extract_cached(zpath, Path(raw_dir) / f"GEO050K_HARM_{dep}")
    s_shps = glob.glob(str(edir / "**" / "*S_FGEOL*.shp"), recursive=True)
    assert s_shps, f"Missing S_FGEOL in {edir}"
    P = G._read(s_shps[0])
    if P.crs is None:
        P = P.set_crs("EPSG:2154")
    else:
        P = P.to_crs("EPSG:2154")
    P = P[P.geometry.notnull() & ~P.geometry.is_empty].reset_index(drop=True)

    l_shps = glob.glob(str(edir / "**" / "*L_STRUCT*.shp"), recursive=True) + glob.glob(
        str(edir / "**" / "*L_FGEOL*.shp"), recursive=True
    )
    flts = []
    for f in l_shps:
        g = G._read(f)
        if len(g) == 0:
            continue
        if g.crs is None:
            g = g.set_crs("EPSG:2154")
        else:
            g = g.to_crs("EPSG:2154")
        if "DESCR" in g.columns:
            g = g[g["DESCR"].astype(str).str.contains("aille|chevauch|charriage|décroch", case=False, na=False)]
        if len(g):
            flts.append(g)
    L = pd.concat(flts, ignore_index=True) if flts else gpd.GeoDataFrame(columns=["DESCR", "geometry"], crs="EPSG:2154")
    L = L[L.geometry.notnull() & ~L.geometry.is_empty].reset_index(drop=True)
    return P, L


def decode_notation(t):
    """Les notations BD Charm-50 codent le grec en ISO-8859-7 dans un champ Latin-1 : « æã4 » se lit « ζγ4 ».
    Û y tient lieu du Є du Cambrien ; les autres signes de la police BRGM, sans équivalent sûr, sont omis."""
    out = ""
    t = re.sub("[û¡¥©ü]", "", t.replace("Û", "Є"))
    for c in t:
        try:
            out += bytes([ord(c)]).decode("iso8859_7") if 0xC1 <= ord(c) <= 0xF9 else c
        except UnicodeDecodeError:
            out += c
    return out


def load_brgm_source(dep, raw_dir, simplify_m=3.0):
    """Construit un objet `build_tiles.Source` 1:50 000 à partir de BD Charm-50 pour le rendu synthétique multi-styles."""
    P, L = load_brgm_raw(dep, raw_dir)
    P = G._clean(P, "EPSG:2154", simplify_m=simplify_m)
    P["NOTATION"] = P["NOTATION"].fillna("?").astype(str).map(decode_notation)
    P["DESCR"] = P["DESCR"].fillna("").astype(str)
    units, tab = G.build_units(P, "NOTATION", "NOTATION", "DESCR", "DESCR")
    # Préfère la couleur CMJN officielle BRGM quand elle est renseignée, sinon charte CGMW
    if all(c in P.columns for c in ("C_FOND", "M_FOND", "J_FOND", "N_FOND")):
        first = P.drop_duplicates("NOTATION").set_index("NOTATION")
        for uid, row in tab.iterrows():
            code = row["code"]
            if code in first.index:
                r = first.loc[code]
                cmyk = [float(r[c] or 0) / 100.0 for c in ("C_FOND", "M_FOND", "J_FOND", "N_FOND")]
                if sum(cmyk) > 0.01:
                    C, M_, Y, K = cmyk
                    rgb = np.array([255 * (1 - C) * (1 - K), 255 * (1 - M_) * (1 - K), 255 * (1 - Y) * (1 - K)], np.float32)
                    tab.at[uid, "rgb"] = np.clip(rgb, 0, 255)
    if len(L):
        L = L.copy()
        d = L["DESCR"].astype(str).str.lower() if "DESCR" in L.columns else pd.Series("", index=L.index)
        L["kind"] = np.where(d.str.contains("chevauch|inverse|charriage"), "thrust", np.where(d.str.contains("normale"), "normal", "generic"))
        L["concealed"] = d.str.contains("suppos|masqu|cach|incertain")
        flts = gpd.GeoDataFrame(L[["kind", "concealed"]], geometry=L.geometry, crs="EPSG:2154")
    else:
        flts = None
    # 1/50 000 numérisé entre 150 et 370 dpi : 3,4 à 8,5 m/px (le vrai scan BRGM est à 4,2 m/px)
    src = G.Source(f"BRGM-50k-{dep}", "Europe", units, tab, flts, px_range=(3.4, 8.5), min_land=0.75)
    src.points = load_brgm_points(dep, raw_dir)
    return src


def load_brgm_points(dep, raw_dir):
    """Pendages, foliations (P_STRUCT) et carrières / sondages (P_DIVERS) réellement imprimés sur la feuille."""
    parts = []
    for f in glob.glob(str(Path(raw_dir) / f"GEO050K_HARM_{dep}" / "**" / "*P_*.shp"), recursive=True):
        g = G._read(f)
        if not len(g):
            continue
        g = (g.set_crs("EPSG:2154") if g.crs is None else g.to_crs("EPSG:2154"))
        d = g["DESCR"].astype(str).str.lower()
        kind = np.select(
            [d.str.contains("horizontal"), d.str.contains("vertical"), d.str.contains("schistosit|foliation"), d.str.contains("stratification"),
             d.str.contains("sondage|forage|puits"), d.str.contains("carri"), d.str.contains("source|doline|grotte|gîte")],
            ["horizontal", "vertical", "foliation", "dip", "borehole", "quarry", "ring"], "")
        num = lambda c: pd.to_numeric(g[c], errors="coerce").fillna(0) if c in g.columns else 0
        g = gpd.GeoDataFrame({"kind": kind, "az": num("AZIMUT"), "dip": num("PENDAGE")}, geometry=g.geometry, crs="EPSG:2154")
        g["dip"] = g.dip.where(g.dip.between(1, 90), 0)                       # 999 = valeur manquante, jamais imprimée
        bad = ~g.az.between(0, 360) & g.kind.isin(["horizontal", "vertical", "foliation", "dip"])
        parts.append(g[(g.kind != "") & g.geometry.notnull() & ~bad])
    parts = [p for p in parts if len(p)]
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:2154") if parts else None


def load_usgs_sgmc_source(st, raw_dir, simplify_m=25.0):
    """Télécharge et charge un État USGS SGMC (`*_geol_poly.shp` + `*_structure.shp`) en `build_tiles.Source`."""
    zpath = download_cached(USGS_ZIP_URL.format(st=st), Path(raw_dir) / f"USGS_{st}.zip")
    edir = extract_cached(zpath, Path(raw_dir) / f"USGS_{st}")
    p_shps = glob.glob(str(edir / "**" / "*geol_poly*.shp"), recursive=True)
    s_shps = glob.glob(str(edir / "**" / "*structure*.shp"), recursive=True)
    assert p_shps, f"Missing geol_poly in {edir}"
    g = G._clean(G._read(p_shps[0]), "EPSG:5070", simplify_m=simplify_m)
    lbl_col = "ORIG_LABEL" if "ORIG_LABEL" in g.columns else "SGMC_LABEL"
    g = g[~g[lbl_col].astype(str).str.lower().isin(["water", "h2o", "ice"])].reset_index(drop=True)
    desc_col = "GENERALIZE" if "GENERALIZE" in g.columns else lbl_col
    units, tab = G.build_units(g, lbl_col, lbl_col, desc_col, desc_col)

    flts = None
    if s_shps:
        a = G._read(s_shps[0])
        if len(a):
            a = a.to_crs("EPSG:5070")
            a = a[a.geometry.notnull() & ~a.geometry.is_empty].reset_index(drop=True)
            dcol = "DESCRIPT" if "DESCRIPT" in a.columns else a.columns[0]
            d = a[dcol].astype(str).str.lower()
            a = a[d.str.contains("fault|thrust|shear|detachment", na=False)].reset_index(drop=True)
            if len(a):
                d2 = a[dcol].astype(str).str.lower()
                a["kind"] = np.where(d2.str.contains("thrust|reverse"), "thrust", np.where(d2.str.contains("normal"), "normal", "generic"))
                a["concealed"] = d2.str.contains("conceal|inferred|approx|queried|buried")
                flts = gpd.GeoDataFrame(a[["kind", "concealed"]], geometry=a.geometry, crs="EPSG:5070")
    return G.Source(f"USGS-{st}", "North America", units, tab, flts, px_range=(35.0, 280.0), min_land=0.75)


def fetch_brgm_wms_window(x, y, S=8600):
    url = BRGM_WMS.format(int(x), int(y), int(x) + S, int(y) + S)
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                ct = str(r.headers.get("Content-Type", ""))
                data = r.read()
                if "image" not in ct or len(data) < 5000:
                    raise RuntimeError(f"Unexpected WMS response: ctype={ct}, len={len(data)}")
                return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def sample_brgm_windows(P, n_win, rng, S=8600, min_units=12):
    b = P.total_bounds
    sidx = P.sindex
    cand = []
    for _ in range(3000):
        if b[2] - b[0] <= S or b[3] - b[1] <= S:
            break
        x = rng.uniform(b[0], b[2] - S)
        y = rng.uniform(b[1], b[3] - S)
        win_geom = gpd.GeoSeries.from_xy([x + S / 2], [y + S / 2]).buffer(S / 2, cap_style=3).iloc[0]
        hit = P.iloc[sidx.query(win_geom)]
        if len(hit) < min_units:
            continue
        Q = hit.clip((x, y, x + S, y + S))
        if len(Q) >= min_units and Q.area.sum() / (S * S) > 0.92 and Q["NOTATION"].nunique() >= max(4, min_units // 3):
            if all(abs(x - a) > S or abs(y - c) > S for a, c in cand):
                cand.append((x, y))
        if len(cand) >= n_win:
            break
    return cand


def build_brgm_real_dept(dep, split, n_win, raw_dir, min_align=0.52):
    """Construit des tuiles réelles BRGM 1:50 000 recalées par corrélation de phase (`align_real_window`)."""
    P, L = load_brgm_raw(dep, raw_dir)
    rng = random.Random(B3.CANONICAL_SEED + int(dep) * 97)
    S, PX, T = 8600, 2048, 512
    wins = sample_brgm_windows(P, n_win, rng, S=S)
    recs = []
    for (x, y) in wins:
        rgb = fetch_brgm_wms_window(x, y, S=S)
        if rgb is None or rgb.shape != (PX, PX, 3):
            continue
        # Rejette les fenêtres blanches/vides
        if float((rgb.mean(axis=-1) < 250).mean()) < 0.35:
            continue
        tr = from_bounds(x, y, x + S, y + S, PX, PX)
        Q = P.cx[x : x + S, y : y + S]
        codes = {c: k + 1 for k, c in enumerate(sorted(Q["NOTATION"].fillna("?").astype(str).unique()))}
        unit = rasterize(zip(Q.geometry, Q["NOTATION"].fillna("?").astype(str).map(codes)), out_shape=(PX, PX), transform=tr, fill=0, dtype="int32")
        inst = np.zeros_like(unit)
        n_c = 0
        for c in np.unique(unit[unit > 0]):
            lc, k = ndi.label(unit == c)
            inst[lc > 0] = lc[lc > 0] + n_c
            n_c += k
        inst = SE.remove_small(inst, 40) if inst.max() else inst
        L_win = L.cx[x : x + S, y : y + S]
        flt = rasterize(((g, 1) for g in L_win.geometry), out_shape=(PX, PX), transform=tr, fill=0, dtype="uint8") if len(L_win) else np.zeros((PX, PX), np.uint8)

        # Recalage fin par corrélation de phase sur la fenêtre 2048x2048 (sur échantillon central 1024x1024 pour rapidité)
        dy, dx, score = B3.align_real_window(rgb[512:1536, 512:1536], inst[512:1536, 512:1536], max_shift=8)
        print(f"  [BRGM-{dep} {split}] win ({int(x)},{int(y)}) shift=({dy:+d},{dx:+d}) align={score:.2f} inst={inst.max()}", flush=True)
        if score < min_align:
            continue
        if dy != 0 or dx != 0:
            inst = ndi.shift(inst, shift=(dy, dx), order=0, mode="nearest")
            flt = ndi.shift(flt, shift=(dy, dx), order=0, mode="nearest")

        names = {v: k for k, v in codes.items()}
        for i in range(0, PX, T):
            for j in range(0, PX, T):
                ti = inst[i : i + T, j : j + T]
                ids = np.unique(ti[ti > 0])
                if len(ids) < 2 or len(ids) > 400:
                    continue
                trgb = np.ascontiguousarray(rgb[i : i + T, j : j + T])
                if float((trgb.mean(axis=-1) < 250).mean()) < 0.40:
                    continue
                mp = np.zeros(int(ti.max()) + 1, np.int32)
                mp[ids] = np.arange(1, len(ids) + 1)
                t2 = mp[ti].astype(np.uint16)
                tf = (flt[i : i + T, j : j + T] > 0).astype(np.uint8)
                ink7 = A3.derive_multilabel_ink(trgb, t2, tf, topo_mask=None)
                # Sur scan réel BRGM, les lignes sombres non-contact/non-faille incluent le fond topo IGN
                units_meta = {str(k + 1): {"unit": names.get(int(np.bincount(unit[i : i + T, j : j + T][ti == v]).argmax()), "?"), "age": "", "lithology": ""} for k, v in enumerate(ids)}
                tid = f"BRGM-{dep}_real_{split}_{int(x)}_{int(y)}_{i}_{j}"
                rec = B3.make_v3_record(
                    tid=tid,
                    source="BRGM-50k",
                    continent="Europe",
                    kind="real",
                    split=split,
                    crs="EPSG:2154",
                    tile_dict=dict(
                        rgb=trgb,
                        inst=t2,
                        flt=tf,
                        plate=None,
                        ink_bm=B3.pack_ink_bitmask(ink7),
                        regime="real_brgm50k",
                        has_fault_gt=True,
                        units=units_meta,
                        meta=dict(
                            px_size_m=float(S / PX),
                            bounds=[x + j * S / PX, y + S - (i + T) * S / PX, x + (j + T) * S / PX, y + S - i * S / PX],
                            edition=dict(dep=dep, shift=[dy, dx], align_score=round(score, 3), base_id=tid),
                        ),
                    ),
                )
                recs.append(rec)
    return recs


class _FixedSplit:
    """Split fixe par département compatible `build_tiles.synth_tile` (garantit zéro fuite pour BRGM-50k-synth)."""

    def __init__(self, src, split_name, block_m=15_000.0, min_land=0.25):
        x0, y0, x1, y1 = src.units.total_bounds
        self.x0, self.y0, self.b = float(x0), float(y0), float(block_m)
        nx = max(1, int(np.ceil((x1 - x0) / block_m)))
        ny = max(1, int(np.ceil((y1 - y0) / block_m)))
        cell = 1000.0
        k = max(1, int(round(block_m / cell)))
        mask = rasterize(
            ((g, 1) for g in src.units.geometry.values),
            out_shape=(ny * k, nx * k),
            transform=from_bounds(x0, y0, x0 + nx * block_m, y0 + ny * block_m, nx * k, ny * k),
            fill=0,
            dtype="uint8",
        )
        frac = mask.reshape(ny, k, nx, k).mean(axis=(1, 3))[::-1]
        land = [(i, j) for i in range(nx) for j in range(ny) if frac[j, i] >= min_land]
        if not land:
            land = [(0, 0)]
        self.split = {blk: split_name for blk in land}
        self.blocks = {s: (land if s == split_name else []) for s in ("train", "validation", "test")}

    def window_split(self, x0, y0, x1, y1):
        i0, i1 = int((x0 - self.x0) // self.b), int((x1 - self.x0) // self.b)
        j0, j1 = int((y0 - self.y0) // self.b), int((y1 - self.y0) // self.b)
        s = {self.split.get((i, j), "none") for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)}
        s.discard("none")
        return s.pop() if len(s) == 1 else None


_WORKER_CTX = {}


def _synth_worker(args):
    i, split, seed_offset, source_label = args
    src = _WORKER_CTX["src"]
    bs = _WORKER_CTX["bs"]
    rng = np.random.default_rng(B3.CANONICAL_SEED + seed_offset + i * 131)
    td = B3.make_synth_v3_tile(src, bs, split, rng, max_tries=40, min_inst=2, max_inst=350)
    if td is None:
        return None
    tid = f"{src.name}_synth_{split}_{i:05d}"
    td["meta"]["edition"]["base_id"] = tid
    return B3.make_v3_record(
        tid=tid,
        source=source_label,
        continent=src.continent,
        kind="synthetic",
        split=split,
        crs=str(src.crs),
        tile_dict=td,
    )


def _gen_synth_batch(src, bs, split, n_tiles, seed_offset, source_label, workers=2):
    import multiprocessing as mp

    jobs = [(i, split, seed_offset, source_label) for i in range(n_tiles)]
    if workers <= 1 or n_tiles <= 4:
        _WORKER_CTX["src"] = src
        _WORKER_CTX["bs"] = bs
        return [r for r in (_synth_worker(j) for j in jobs) if r is not None]
    _WORKER_CTX["src"] = src
    _WORKER_CTX["bs"] = bs
    with mp.get_context("fork").Pool(workers) as pool:
        recs = [r for r in pool.imap_unordered(_synth_worker, jobs, chunksize=2) if r is not None]
    return recs


def _hf_row_to_v3_record(row, split):
    im_b = row["image"]["bytes"] if isinstance(row["image"], dict) and "bytes" in row["image"] else row["image"]
    in_b = row["instances"]["bytes"] if isinstance(row["instances"], dict) and "bytes" in row["instances"] else row["instances"]
    fl_b = row["faults"]["bytes"] if isinstance(row["faults"], dict) and "bytes" in row["faults"] else row["faults"]
    rgb = np.asarray(Image.open(io.BytesIO(im_b)).convert("RGB"))
    inst = np.asarray(Image.open(io.BytesIO(in_b))).astype(np.int32)
    flt = (np.asarray(Image.open(io.BytesIO(fl_b))) > 0).astype(np.uint8)
    src = str(row["source"])
    has_flt = src not in B3.NO_FAULT_SOURCES
    ink7 = A3.derive_multilabel_ink(rgb, inst, flt, topo_mask=None)
    tid = str(row["id"])
    raw_bounds = row.get("bounds", [0.0, 0.0, 0.0, 0.0])
    if isinstance(raw_bounds, str):
        try:
            raw_bounds = json.loads(raw_bounds)
        except Exception:
            raw_bounds = [0.0, 0.0, 0.0, 0.0]
    return B3.make_v3_record(
        tid=tid,
        source=src,
        continent=str(row["continent"]),
        kind=str(row["kind"]),
        split=split,
        crs=str(row.get("crs", "")),
        tile_dict=dict(
            rgb=rgb,
            inst=inst,
            flt=flt,
            plate=None,
            ink_bm=B3.pack_ink_bitmask(ink7),
            regime="real_gmna" if row["kind"] == "real" else "hf_v2_anchor",
            has_fault_gt=has_flt,
            meta=dict(
                px_size_m=float(row.get("px_size_m", 0.0)),
                bounds=list(raw_bounds) if raw_bounds is not None else [0.0, 0.0, 0.0, 0.0],
                edition={"base_id": tid, "from_hf_v2": True},
            ),
        ),
    )


def fetch_hf_multicontinent(split, target_counts, out_dir):
    """Télécharge un échantillon stratifié (respectant le split officiel) depuis HF Parquet rapide ou `datasets-server`."""
    from concurrent.futures import ThreadPoolExecutor

    if os.environ.get("HF_FAST_PARQUET") == "1":
        try:
            import pyarrow.parquet as pq
            from huggingface_hub import snapshot_download

            snap_dir = snapshot_download(
                "PerfectWin/georas2vec",
                repo_type="dataset",
                allow_patterns=[f"{split}-*.parquet", "index.csv"],
                token=os.environ.get("HF_TOKEN") or None,
            )
            shards = sorted(Path(snap_dir).glob(f"{split}-*.parquet"))
            if shards:
                rng = np.random.default_rng(B3.CANONICAL_SEED + (0 if split == "train" else 1 if split == "validation" else 2))
                all_rows = []
                for sp in shards:
                    all_rows.extend(pq.read_table(sp).to_pylist())
                picked = []
                for (src_name, kind_name), n_want in target_counts.items():
                    pool = [r for r in all_rows if str(r["source"]) == src_name and str(r["kind"]) == kind_name]
                    if not pool:
                        continue
                    idxs = rng.choice(len(pool), size=min(n_want, len(pool)), replace=False)
                    picked.extend(pool[int(i)] for i in sorted(idxs))
                recs = [_hf_row_to_v3_record(r, split) for r in picked]
                print(f"  [HF FAST PARQUET] {split}: {len(recs)} tuiles lues depuis {len(shards)} shards", flush=True)
                return recs
        except Exception as e:
            print(f"  [HF FAST PARQUET fallback -> datasets-server]: {e}", flush=True)

    base = "https://datasets-server.huggingface.co/rows?dataset=PerfectWin%2Fgeoras2vec&config=default"
    idx_cache = Path(out_dir).parent / "hf_index_v2.csv"
    if not idx_cache.exists():
        download_cached("https://huggingface.co/datasets/PerfectWin/georas2vec/resolve/main/index.csv", idx_cache)
    idx_df = pd.read_csv(idx_cache)
    sub = idx_df[idx_df["split"] == split].reset_index(drop=True)

    wanted_indices = []
    rng = np.random.default_rng(B3.CANONICAL_SEED + (0 if split == "train" else 1 if split == "validation" else 2))
    for (src_name, kind_name), n_want in target_counts.items():
        pool = sub[(sub["source"] == src_name) & (sub["kind"] == kind_name)].index.tolist()
        if not pool:
            continue
        pick = rng.choice(pool, size=min(n_want, len(pool)), replace=False).tolist()
        wanted_indices.extend(sorted(pick))

    wanted_set = set(wanted_indices)
    buckets = sorted({i // 100 * 100 for i in wanted_indices})
    raw_rows = []
    for off in buckets:
        url = f"{base}&split={split}&offset={off}&length=100"
        data = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read().decode("utf-8"))
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        if not data:
            continue
        for item in data.get("rows", []):
            if int(item["row_idx"]) in wanted_set:
                raw_rows.append(item["row"])

    def _fetch_one(row):
        try:
            def _dl_img(info):
                for att in range(3):
                    try:
                        req = urllib.request.Request(info["src"], headers={"User-Agent": "Mozilla/5.0"})
                        with urllib.request.urlopen(req, timeout=45) as resp:
                            return resp.read()
                    except Exception:
                        if att == 2:
                            raise
                        time.sleep(1.5 * (att + 1))

            im_b = _dl_img(row["image"])
            in_b = _dl_img(row["instances"])
            fl_b = _dl_img(row["faults"])
            rgb = np.asarray(Image.open(io.BytesIO(im_b)).convert("RGB"))
            inst = np.asarray(Image.open(io.BytesIO(in_b))).astype(np.int32)
            flt = (np.asarray(Image.open(io.BytesIO(fl_b))) > 0).astype(np.uint8)
            src = str(row["source"])
            has_flt = src not in B3.NO_FAULT_SOURCES
            ink7 = A3.derive_multilabel_ink(rgb, inst, flt, topo_mask=None)
            tid = str(row["id"])
            return B3.make_v3_record(
                tid=tid,
                source=src,
                continent=str(row["continent"]),
                kind=str(row["kind"]),
                split=split,
                crs=str(row.get("crs", "")),
                tile_dict=dict(
                    rgb=rgb,
                    inst=inst,
                    flt=flt,
                    plate=None,
                    ink_bm=B3.pack_ink_bitmask(ink7),
                    regime="real_gmna" if row["kind"] == "real" else "hf_v2_anchor",
                    has_fault_gt=has_flt,
                    meta=dict(
                        px_size_m=float(row.get("px_size_m", 0.0)),
                        bounds=row.get("bounds", [0.0, 0.0, 0.0, 0.0]),
                        edition={"base_id": tid, "from_hf_v2": True},
                    ),
                ),
            )
        except Exception as e:
            print(f"  [HF skip {row.get('id')}]: {e}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        recs = [r for r in ex.map(_fetch_one, raw_rows) if r is not None]
    return recs


def write_sharded(records, out_dir, split, shard_size=500):
    paths = []
    for k in range(0, len(records), shard_size):
        p = Path(out_dir) / f"{split}-{k // shard_size:05d}.parquet"
        B3.write_v3_shard(records[k : k + shard_size], str(p))
        paths.append(p)
    return paths


def run_smoke_test(raw_dir):
    print("=== SMOKE TEST : BRGM-014 réel + BRGM-014 synth + USGS-NV synth ===", flush=True)
    t0 = time.time()
    recs_real = build_brgm_real_dept("014", "test", n_win=1, raw_dir=raw_dir, min_align=0.45)
    print(f"  BRGM-014 réel : {len(recs_real)} tuiles en {time.time()-t0:.1f}s", flush=True)
    assert len(recs_real) >= 4, "Expected at least 4 real BRGM tiles from 1 window"

    t1 = time.time()
    src_b = load_brgm_source("014", raw_dir)
    recs_bs = _gen_synth_batch(src_b, _FixedSplit(src_b, "test"), "test", n_tiles=4, seed_offset=11, source_label="BRGM-50k-synth", workers=1)
    print(f"  BRGM-014 synth : {len(recs_bs)} tuiles en {time.time()-t1:.1f}s (regimes={[r['regime'] for r in recs_bs]})", flush=True)
    assert len(recs_bs) >= 3

    t2 = time.time()
    src_u = load_usgs_sgmc_source("NV", raw_dir)
    bs_u = G.BlockSplit(src_u, 150_000.0, B3.CANONICAL_SEED)
    recs_us = _gen_synth_batch(src_u, bs_u, "train", n_tiles=4, seed_offset=22, source_label="USGS-NV", workers=1)
    print(f"  USGS-NV synth : {len(recs_us)} tuiles en {time.time()-t2:.1f}s (regimes={[r['regime'] for r in recs_us]})", flush=True)
    assert len(recs_us) >= 3
    print("=== SMOKE TEST 100 % OK ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/home/antigravity/georas_work/raw_sources")
    ap.add_argument("--out-dir", default="/home/antigravity/georas_work/georas2vec_v3_mini")
    ap.add_argument("--stage", default="all", choices=["all", "brgm_real", "brgm_synth", "usgs", "hf", "merge"])
    ap.add_argument("--deps", default="", help="Optional comma-separated BRGM dept filter, e.g. 029,021")
    ap.add_argument("--states", default="", help="Optional comma-separated USGS state filter, e.g. CA,NV")
    ap.add_argument("--usgs-train", type=int, default=200)
    ap.add_argument("--usgs-eval", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args.raw_dir)
        return

    dep_filter = {d.strip() for d in args.deps.split(",") if d.strip()}
    st_filter = {s.strip().upper() for s in args.states.split(",") if s.strip()}

    out = Path(args.out_dir)
    staging = out / "_staging"
    staging.mkdir(parents=True, exist_ok=True)

    # 1. BRGM-50k RÉEL (scans WMS + recalage phase)
    if args.stage in ("all", "brgm_real"):
        for split, deps in BRGM_SPLITS.items():
            n_win = 4 if split == "train" else 5
            for dep in deps:
                if dep_filter and dep not in dep_filter:
                    continue
                p = staging / f"brgm_real_{split}_{dep}.parquet"
                if p.exists():
                    print(f"[SKIP] {p.name}", flush=True)
                    continue
                t0 = time.time()
                recs = build_brgm_real_dept(dep, split, n_win=n_win, raw_dir=args.raw_dir)
                if recs:
                    B3.write_v3_shard(recs, str(p))
                print(f"[DONE] {p.name}: {len(recs)} tuiles en {time.time()-t0:.1f}s", flush=True)

    # 2. BRGM-50k SYNTHÉTIQUE (4-24 m/px, 6 régimes difficiles, plaque + encre 7 bits exactes)
    if args.stage in ("all", "brgm_synth"):
        for split, deps in BRGM_SPLITS.items():
            n_per_dep = 100
            for idx, dep in enumerate(deps):
                if dep_filter and dep not in dep_filter:
                    continue
                p = staging / f"brgm_synth_{split}_{dep}.parquet"
                if p.exists():
                    print(f"[SKIP] {p.name}", flush=True)
                    continue
                t0 = time.time()
                src = load_brgm_source(dep, args.raw_dir)
                recs = _gen_synth_batch(
                    src,
                    _FixedSplit(src, split),
                    split,
                    n_tiles=n_per_dep,
                    seed_offset=10000 + int(dep) * 313 + idx,
                    source_label="BRGM-50k-synth",
                    workers=args.workers,
                )
                if recs:
                    B3.write_v3_shard(recs, str(p))
                print(f"[DONE] {p.name}: {len(recs)} tuiles en {time.time()-t0:.1f}s", flush=True)

    # 3. USGS SGMC 6 États (35-280 m/px, split spatial canonique BlockSplit 150 km seed 2026)
    if args.stage in ("all", "usgs"):
        quotas = {"train": args.usgs_train, "validation": args.usgs_eval, "test": args.usgs_eval}
        for s_idx, st in enumerate(USGS_STATES):
            if st_filter and st not in st_filter:
                continue
            src = None
            bs = None
            for split, n_q in quotas.items():
                p = staging / f"usgs_{st}_{split}.parquet"
                if p.exists():
                    print(f"[SKIP] {p.name}", flush=True)
                    continue
                if src is None:
                    t_ld = time.time()
                    src = load_usgs_sgmc_source(st, args.raw_dir)
                    bs = G.BlockSplit(src, 150_000.0, B3.CANONICAL_SEED)
                    print(f"  [LOAD] USGS-{st} prêt en {time.time()-t_ld:.1f}s", flush=True)
                t0 = time.time()
                recs = _gen_synth_batch(
                    src,
                    bs,
                    split,
                    n_tiles=n_q,
                    seed_offset=50000 + s_idx * 1000 + (0 if split == "train" else 300 if split == "validation" else 600),
                    source_label=f"USGS-{st}",
                    workers=args.workers,
                )
                if recs:
                    B3.write_v3_shard(recs, str(p))
                print(f"[DONE] {p.name}: {len(recs)} tuiles en {time.time()-t0:.1f}s", flush=True)

    # 4. HF Multi-Continent Anchor (GMNA réel + GA-Australia + GEO-LiM + UNESCO-Ethiopia, split officiel)
    if args.stage in ("all", "hf"):
        hf_quotas = {
            "train": {("GMNA", "real"): 220, ("GA-Australia", "synthetic"): 80, ("GEO-LiM", "synthetic"): 50, ("UNESCO-Ethiopia", "synthetic"): 50},
            "validation": {("GMNA", "real"): 30, ("GA-Australia", "synthetic"): 12, ("GEO-LiM", "synthetic"): 10, ("UNESCO-Ethiopia", "synthetic"): 10},
            "test": {("GMNA", "real"): 30, ("GA-Australia", "synthetic"): 12, ("GEO-LiM", "synthetic"): 10, ("UNESCO-Ethiopia", "synthetic"): 10},
        }
        for split, q in hf_quotas.items():
            p = staging / f"hf_anchor_{split}.parquet"
            if p.exists():
                print(f"[SKIP] {p.name}", flush=True)
                continue
            t0 = time.time()
            recs = fetch_hf_multicontinent(split, q, out)
            if recs:
                B3.write_v3_shard(recs, str(p))
            print(f"[DONE] {p.name}: {len(recs)} tuiles en {time.time()-t0:.1f}s", flush=True)

    # 5. Fusion finale par split en shards Parquet Zstd (500 tuiles) + index + QC complet
    if args.stage in ("all", "merge"):
        meta_cols = ["id", "source", "continent", "kind", "split", "regime", "has_fault_gt", "n_instances", "land_fraction", "fault_pixels", "px_size_m"]
        idx_rows = []
        for split in ("train", "validation", "test"):
            parts = sorted(staging.glob(f"*_{split}*.parquet"))
            dfs = [pd.read_parquet(f) for f in parts]
            if not dfs:
                continue
            df = pd.concat(dfs, ignore_index=True)
            df = df.drop_duplicates(subset=["id"]).sample(frac=1.0, random_state=B3.CANONICAL_SEED).reset_index(drop=True)
            # Nettoie anciens shards de ce split avant réécriture propre
            for old in out.glob(f"{split}-*.parquet"):
                old.unlink()
            for k in range(0, len(df), 500):
                sp = out / f"{split}-{k // 500:05d}.parquet"
                tmp = str(sp) + ".tmp"
                df.iloc[k : k + 500].to_parquet(tmp, index=False, compression="zstd")
                os.replace(tmp, sp)
            idx_rows.append(df[meta_cols])
            print(f"[MERGED] {split}: {len(df)} tuiles -> {(len(df) + 499) // 500} shards", flush=True)

        full_idx = pd.concat(idx_rows, ignore_index=True)
        full_idx.to_csv(out / "index.csv", index=False)
        rep = B3.audit_v3_dir(out)
        (out / "qc_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== RAPPORT QC FINAL MINI-DATASET V3 ===", flush=True)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
