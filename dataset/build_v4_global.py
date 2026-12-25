"""Constructeur du Dataset Global GeoRas2Vec v4 (~62 000 tuiles ≈ x10, 6 continents, 10 régimes difficiles).

Combine 3 grands piliers 100 % vérifiés sans aucune fuite spatiale (~87 % train / ~6.5 % val / ~6.5 % test) :
  1. `Macrostrat-Global` (CC-BY-4.0, 6 continents : Afrique, Asie, Amérique du Sud, Europe, Océanie, Amérique du Nord) :
     ~36 000 tuiles (6 000 / continent), polygones vectoriels + vraies couleurs + failles/chevauchements,
     split spatial strict par macro-bloc z=5 (~1 200 km) : 85 % train / 7.5 % val / 7.5 % test.
  2. `HF-v1-MultiContinent` (`PerfectWin/georas2vec`, 6 600 tuiles officielles dont 1 300 vrais scans GMNA 300 dpi,
     GA-Australia, GEO-LiM, UNESCO-Ethiopia, USGS-CA/NV) + variantes dégradées réalistes sur le split TRAIN uniquement
     (papier vieux/sale/jauni, plis, fond topo dense, mauvais scan JPEG) -> ~16 600 tuiles.
  3. `V3-BRGM-USGS` (`tonywinter/georas2vec-v3-mini`, 3 398 tuiles dont vrais scans BRGM 1:50k + 6 États USGS) :
     split test gelé de 367 tuiles (dont 110 vrais scans GMNA + BRGM Calvados 014) PRÉSERVÉ INTACT +
     variantes dégradées réalistes sur le split TRAIN uniquement -> ~9 400 tuiles.

Total cible : ~62 000 tuiles (~x9.5–x10 du v1), 6 continents, 10 régimes de difficulté réalistes.

Usage :
    python dataset/build_v4_global.py --smoke-test
    python dataset/build_v4_global.py --out-dir /workspace/v4_global --v3-dir /workspace/v3_mini --workers 16 --push-hf PerfectWin/georas2vec-v4
"""

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import mapbox_vector_tile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dataset"), str(ROOT / "training"), str(ROOT / "georas2vec")]

import aug_v3 as A3
import build_v3 as B3

# =====================================================================
# 1. 10 RÉGIMES DE DIFFICULTÉ CARTOGRAPHIQUE RÉALISTES (v4)
# =====================================================================

V4_REGIMES = [
    ("clean", 0.14),
    ("topo_medium", 0.14),
    ("topo_dense", 0.14),
    ("hillshade", 0.08),
    ("close_colors", 0.10),
    ("paper_fold", 0.08),
    ("aged_dirty", 0.10),
    ("bad_scan", 0.08),
    ("combo_topo_aged", 0.08),
    ("combo_close_topo", 0.06),
]

HARD_REGIMES_ONLY = [
    "topo_dense", "paper_fold", "aged_dirty", "bad_scan",
    "combo_topo_aged", "combo_close_topo", "close_colors", "hillshade",
]


def sample_v4_regime(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for name, p in V4_REGIMES:
        acc += p
        if r <= acc:
            return name
    return "clean"


def apply_v4_regime(rgb: np.ndarray, inst: np.ndarray, flt: np.ndarray, rng: random.Random, regime: str = None):
    """Applique un des 10 régimes difficiles réalistes et retourne (rgb_out, topo_mask, regime)."""
    regime = regime or sample_v4_regime(rng)
    out = rgb.copy()
    topo_mask = None

    if regime == "clean":
        pass
    elif regime == "topo_medium":
        out, topo_mask = A3.topo_overlay_with_mask(out, rng=rng, strength=rng.uniform(0.45, 0.70))
    elif regime == "topo_dense":
        out, topo_mask = A3.topo_overlay_with_mask(out, rng=rng, strength=rng.uniform(0.75, 1.0))
    elif regime == "hillshade":
        out = A3.add_hillshade(out, rng=rng, strength=rng.uniform(0.12, 0.26))
    elif regime == "close_colors":
        out = A3.compress_unit_colors(out, rng=rng, alpha=rng.uniform(0.40, 0.72))
    elif regime == "paper_fold":
        out = A3.add_double_fold(out, rng=rng) if rng.random() < 0.5 else A3.add_paper_fold(out, rng=rng)
    elif regime == "aged_dirty":
        out = A3.add_aged_dirty_paper(out, rng=rng)
    elif regime == "bad_scan":
        out = A3.add_scan_degradation(out, rng=rng)
    elif regime == "combo_topo_aged":
        out, topo_mask = A3.topo_overlay_with_mask(out, rng=rng, strength=rng.uniform(0.55, 0.85))
        out = A3.add_aged_dirty_paper(out, rng=rng)
        if rng.random() < 0.6:
            out = A3.add_paper_fold(out, rng=rng)
        if rng.random() < 0.5:
            out = A3.add_scan_degradation(out, rng=rng)
    elif regime == "combo_close_topo":
        out = A3.compress_unit_colors(out, rng=rng, alpha=rng.uniform(0.35, 0.65))
        out, topo_mask = A3.topo_overlay_with_mask(out, rng=rng, strength=rng.uniform(0.50, 0.85))
        if rng.random() < 0.6:
            out = A3.add_scan_degradation(out, rng=rng)

    return out, topo_mask, regime


# =====================================================================
# 2. PILIER 1 : MACROSTRAT GLOBAL 6 CONTINENTS (MVT CC-BY-4.0)
# =====================================================================

MACROSTRAT_REGIONS = [
    # AFRIQUE (z=9 sur Afrique du Sud haute-résolution + z=8 sur 10 grandes ceintures géologiques)
    ("Africa-SouthAfrica", "Africa", 9, 17.5, -34.2, 31.5, -22.5),
    ("Africa-Morocco", "Africa", 8, -10.5, 27.5, -1.5, 35.5),
    ("Africa-Algeria-Atlas", "Africa", 8, -1.5, 31.0, 10.5, 36.8),
    ("Africa-Ethiopia", "Africa", 8, 34.0, 4.0, 44.0, 15.0),
    ("Africa-Cameroon", "Africa", 8, 8.5, 1.8, 16.5, 12.5),
    ("Africa-Madagascar", "Africa", 8, 43.2, -25.5, 50.5, -12.0),
    ("Africa-Namibia", "Africa", 8, 13.5, -28.5, 21.0, -17.5),
    ("Africa-EastRift", "Africa", 8, 28.5, -10.0, 39.5, 2.5),
    ("Africa-Egypt-RedSea", "Africa", 8, 31.0, 22.0, 36.5, 30.0),
    ("Africa-Zimbabwe-Zambia", "Africa", 8, 25.0, -22.0, 33.5, -10.5),
    ("Africa-WestAfrica", "Africa", 8, -12.0, 5.0, 4.0, 15.0),
    # ASIE (z=9 sur Japon/Oman-Iran + z=8 sur grandes chaînes asiatiques)
    ("Asia-Japan", "Asia", 9, 130.0, 31.5, 141.5, 43.5),
    ("Asia-Oman-Iran", "Asia", 9, 51.0, 21.5, 60.0, 33.0),
    ("Asia-Himalaya", "Asia", 8, 72.0, 26.0, 94.0, 36.5),
    ("Asia-Turkey", "Asia", 8, 26.0, 36.0, 44.0, 42.0),
    ("Asia-Indonesia", "Asia", 8, 105.0, -8.8, 123.0, 2.0),
    ("Asia-ArabianShield", "Asia", 8, 36.0, 15.0, 46.0, 28.0),
    ("Asia-India-Deccan", "Asia", 8, 72.5, 10.0, 84.0, 24.5),
    ("Asia-China-Sichuan", "Asia", 8, 98.0, 24.0, 112.0, 34.0),
    # AMÉRIQUE DU SUD (z=9 sur Colombie + z=8 sur Andes/Brésil/Patagonie)
    ("SA-Colombia", "SouthAmerica", 9, -77.5, 1.0, -72.0, 10.5),
    ("SA-Andes-Peru", "SouthAmerica", 8, -81.0, -18.5, -68.5, -3.5),
    ("SA-Andes-Chile", "SouthAmerica", 8, -74.0, -44.0, -66.5, -18.5),
    ("SA-Brazil-SE", "SouthAmerica", 8, -51.0, -26.5, -39.0, -11.5),
    ("SA-Brazil-NE", "SouthAmerica", 8, -45.0, -11.5, -35.0, -2.5),
    ("SA-Bolivia-Altiplano", "SouthAmerica", 8, -69.5, -22.5, -60.0, -11.5),
    ("SA-Argentina-Patagonia", "SouthAmerica", 8, -71.5, -48.0, -63.0, -32.0),
    # EUROPE (hors France déjà couverte par BRGM 1:50k ; z=9 haute résolution)
    ("EU-Alps", "Europe", 9, 6.0, 45.2, 15.5, 47.8),
    ("EU-Iberia", "Europe", 9, -8.5, 36.5, 1.5, 43.5),
    ("EU-UK", "Europe", 9, -5.5, 50.2, 1.0, 58.2),
    ("EU-Norway", "Europe", 9, 5.0, 58.5, 16.0, 68.5),
    ("EU-Italy", "Europe", 8, 8.5, 37.5, 16.5, 45.5),
    ("EU-Germany-Bohemia", "Europe", 8, 7.5, 47.8, 17.5, 53.5),
    ("EU-Greece-Balkans", "Europe", 8, 18.0, 36.5, 26.5, 43.5),
    # OCÉANIE (z=9 haute résolution sur Australie + Nouvelle-Zélande)
    ("OC-Australia-WA", "Oceania", 9, 114.5, -34.5, 125.0, -20.0),
    ("OC-Australia-East", "Oceania", 9, 141.0, -38.0, 153.0, -18.0),
    ("OC-NewZealand", "Oceania", 9, 167.0, -46.2, 178.0, -35.0),
    ("OC-Australia-Central", "Oceania", 8, 128.0, -31.0, 140.5, -18.0),
    # AMÉRIQUE DU NORD (hors 6 États USGS ; z=9 haute résolution)
    ("NA-Canada-West", "NorthAmerica", 9, -128.0, 49.0, -114.0, 58.5),
    ("NA-Mexico", "NorthAmerica", 9, -106.5, 16.5, -96.0, 26.5),
    ("NA-Alaska", "NorthAmerica", 9, -154.0, 59.5, -140.0, 66.5),
    ("NA-US-Appalachians", "NorthAmerica", 9, -84.0, 34.0, -74.0, 42.5),
    ("NA-Canada-Shield", "NorthAmerica", 8, -86.0, 45.0, -66.0, 54.0),
]


def lonlat_to_tile(lon: float, lat: float, z: int):
    lat_rad = math.radians(max(-85.0, min(85.0, lat)))
    n = 2.0 ** z
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def macro_block_split(z: int, x: int, y: int) -> str:
    """Split spatial strict au niveau macro-bloc z=5 (~1 200 km) : 85% train / 7.5% val / 7.5% test."""
    shift = max(0, z - 5)
    bx, by = x >> shift, y >> shift
    h = int(hashlib.md5(f"macro_v4_{bx}_{by}".encode()).hexdigest()[:8], 16) % 1000
    if h < 850:
        return "train"
    elif h < 925:
        return "validation"
    return "test"


def hex_to_rgb(hx: str, rng: random.Random):
    if isinstance(hx, str) and hx.startswith("#") and len(hx) >= 7:
        try:
            return (int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16))
        except ValueError:
            pass
    return (rng.randint(120, 240), rng.randint(120, 240), rng.randint(120, 240))


def _mvt_poly_to_px(coords, extent: int, size: int):
    arr = np.asarray(coords, dtype=np.float32)
    pts = np.empty((len(arr), 2), dtype=np.int32)
    pts[:, 0] = np.clip((arr[:, 0] / extent) * size, 0, size - 1).astype(np.int32)
    pts[:, 1] = np.clip(((extent - arr[:, 1]) / extent) * size, 0, size - 1).astype(np.int32)
    return pts


def _draw_dashed_line(img, pts, color, thickness, dash=10, gap=6):
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if dist < 1.0:
            continue
        n_steps = max(1, int(dist // (dash + gap)))
        for s in range(n_steps + 1):
            t0 = (s * (dash + gap)) / dist
            t1 = min(1.0, (s * (dash + gap) + dash) / dist)
            if t0 >= 1.0:
                break
            q0 = (int(p0[0] + t0 * (p1[0] - p0[0])), int(p0[1] + t0 * (p1[1] - p0[1])))
            q1 = (int(p0[0] + t1 * (p1[0] - p0[0])), int(p0[1] + t1 * (p1[1] - p0[1])))
            cv2.line(img, q0, q1, color, thickness, lineType=cv2.LINE_AA)


def render_macrostrat_mvt(raw_bytes: bytes, region: str, continent: str, z: int, x: int, y: int, n_crops: int = 3, seed: int = 0):
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    tile = mapbox_vector_tile.decode(raw_bytes)
    units_lyr = tile.get("units", {})
    lines_lyr = tile.get("lines", {})
    unit_feats = units_lyr.get("features", [])
    line_feats = lines_lyr.get("features", [])
    if len(unit_feats) < 3:
        return []

    rng = random.Random(seed)
    S = 1024
    extent_u = int(units_lyr.get("extent", 4096))
    extent_l = int(lines_lyr.get("extent", 4096))

    plate = np.full((S, S, 3), 244, dtype=np.uint8)
    inst_full = np.zeros((S, S), dtype=np.int32)
    flt_full = np.zeros((S, S), dtype=np.uint8)

    legend_colors = {}
    next_inst = 1

    for feat in unit_feats:
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        props = feat.get("properties") or {}
        lid = props.get("legend_id") or props.get("map_id") or next_inst
        if lid not in legend_colors:
            c = hex_to_rgb(props.get("color", ""), rng)
            # Désaturation / pastelisation douce vers une palette d'imprimerie papier réaliste
            paper = (242, 238, 226)
            blend = rng.uniform(0.12, 0.35)
            c = tuple(int(np.clip(ch * (1.0 - blend) + p * blend + rng.randint(-8, 8), 35, 246)) for ch, p in zip(c, paper))
            legend_colors[lid] = c
        col = legend_colors[lid]

        polys = [geom["coordinates"]] if gtype == "Polygon" else (geom["coordinates"] if gtype == "MultiPolygon" else [])
        for poly in polys:
            if not poly or len(poly[0]) < 3:
                continue
            ext_pts = _mvt_poly_to_px(poly[0], extent_u, S)
            cv2.fillPoly(plate, [ext_pts], col)
            cv2.fillPoly(inst_full, [ext_pts], next_inst)
            for hole in poly[1:]:
                if len(hole) >= 3:
                    h_pts = _mvt_poly_to_px(hole, extent_u, S)
                    cv2.fillPoly(inst_full, [h_pts], 0)
            next_inst += 1

    if (inst_full > 0).mean() < 0.25:
        return []

    rgb_full = plate.copy()
    contact_thick = rng.choice([1, 1, 2])
    contact_col = tuple([rng.randint(15, 55)] * 3)
    bd = np.zeros((S, S), dtype=np.uint8)
    bd[:, 1:] |= (inst_full[:, 1:] != inst_full[:, :-1]).astype(np.uint8)
    bd[1:, :] |= (inst_full[1:, :] != inst_full[:-1, :]).astype(np.uint8)
    if contact_thick > 1:
        bd = ndi.binary_dilation(bd > 0, iterations=1).astype(np.uint8)
    rgb_full[bd > 0] = contact_col

    has_fault_gt = False
    fault_style = rng.choice(["solid", "solid", "dashed", "thick"])
    fault_thick = 3 if fault_style == "thick" else rng.choice([2, 2, 3])
    fault_col = (rng.randint(5, 35), rng.randint(5, 35), rng.randint(5, 35))
    if rng.random() < 0.15:
        fault_col = (rng.randint(140, 200), rng.randint(15, 45), rng.randint(15, 45))

    for feat in line_feats:
        props = feat.get("properties") or {}
        ltype = str(props.get("type") or "").lower()
        if any(k in ltype for k in ("fault", "thrust", "shear", "fracture", "lineament")):
            has_fault_gt = True
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            lines = [geom["coordinates"]] if gtype == "LineString" else (geom["coordinates"] if gtype == "MultiLineString" else [])
            for ln in lines:
                if len(ln) < 2:
                    continue
                pts = _mvt_poly_to_px(ln, extent_l, S)
                cv2.polylines(flt_full, [pts], False, 1, thickness=2)
                if fault_style == "dashed":
                    _draw_dashed_line(rgb_full, pts, fault_col, fault_thick, dash=rng.randint(8, 14), gap=rng.randint(4, 8))
                else:
                    cv2.polylines(rgb_full, [pts], False, fault_col, thickness=fault_thick, lineType=cv2.LINE_AA)

    pil_im = Image.fromarray(rgb_full)
    draw = ImageDraw.Draw(pil_im)
    code_pool = ["Qal", "Tv", "Kgr", "Jm", "Tr", "Pz", "pC", "D1", "C2", "O3", "M2", "E1", "Ng", "Pg"]
    uids, counts = np.unique(inst_full[inst_full > 0], return_counts=True)
    for iid in uids[counts > 1800][:40]:
        ys, xs = np.where(inst_full == iid)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        draw.text((cx - 8, cy - 5), rng.choice(code_pool), fill=(25, 25, 25))
    rgb_full = np.asarray(pil_im, dtype=np.uint8)

    quads = [(0, 0), (0, 512), (512, 0), (512, 512)]
    rng.shuffle(quads)
    split = macro_block_split(z, x, y)
    px_size_m = round(156543.0 * math.cos(0.5) / (2 ** z) / 4.0, 1)

    records = []
    for qi, (y0, x0) in enumerate(quads[:n_crops]):
        c_inst = inst_full[y0 : y0 + 512, x0 : x0 + 512].copy()
        land = c_inst > 0
        if land.mean() < 0.35:
            continue
        u_vals, u_cnts = np.unique(c_inst[land], return_counts=True)
        if len(u_vals) < 5 or (u_cnts.max() / float(u_cnts.sum())) > 0.85:
            continue
        _, inv = np.unique(c_inst, return_inverse=True)
        c_inst_rel = inv.reshape(512, 512).astype(np.int32)
        if c_inst.min() > 0:
            c_inst_rel += 1
        c_flt = flt_full[y0 : y0 + 512, x0 : x0 + 512].copy()
        c_plate = plate[y0 : y0 + 512, x0 : x0 + 512].copy()
        c_rgb0 = rgb_full[y0 : y0 + 512, x0 : x0 + 512].copy()

        c_rgb, topo_mask, regime = apply_v4_regime(c_rgb0, c_inst_rel, c_flt, rng)
        ink7 = A3.derive_multilabel_ink(c_rgb, c_inst_rel, c_flt, topo_mask=topo_mask)

        tid = f"macro_{region}_{z}_{x}_{y}_q{qi}"
        tile_dict = {
            "rgb": c_rgb,
            "inst": c_inst_rel,
            "flt": c_flt,
            "plate": c_plate,
            "ink": ink7,
            "has_fault_gt": bool(has_fault_gt),
            "regime": regime,
            "px_size_m": px_size_m,
        }
        rec = B3.make_v3_record(tid, f"Macrostrat-{region}", continent, "synthetic", split, "EPSG:3857", tile_dict)
        records.append(rec)
    return records


def _fetch_and_render_one(args):
    region, continent, z, x, y, n_crops, seed = args
    url = f"https://tiles.macrostrat.org/carto/{z}/{x}/{y}.mvt"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "arkheox-rix-v4/1.0"})
            with urllib.request.urlopen(req, timeout=18) as r:
                raw = r.read()
            if len(raw) < 200:
                return []
            return render_macrostrat_mvt(raw, region, continent, z, x, y, n_crops=n_crops, seed=seed)
        except Exception:
            if attempt == 2:
                return []
            time.sleep(0.5 * (attempt + 1))
    return []


def build_macrostrat_pillar(out_dir: Path, target_tiles: int = 36000, workers: int = 16, smoke: bool = False):
    staging = out_dir / "_staging"
    staging.mkdir(parents=True, exist_ok=True)

    per_region_jobs = {}
    for reg, cont, z, lon0, lat0, lon1, lat1 in MACROSTRAT_REGIONS:
        x0, y1 = lonlat_to_tile(lon0, lat0, z)
        x1, y0 = lonlat_to_tile(lon1, lat1, z)
        coords = [(x, y) for x in range(min(x0, x1), max(x0, x1) + 1) for y in range(min(y0, y1), max(y0, y1) + 1)]
        random.Random(hash(reg) & 0xFFFFFFFF).shuffle(coords)
        per_region_jobs[(reg, cont, z)] = coords

    if smoke:
        seen_cont = set()
        jobs = []
        for (reg, cont, z), coords in per_region_jobs.items():
            if cont in seen_cont or not coords:
                continue
            seen_cont.add(cont)
            for x, y in coords[:3]:
                jobs.append((reg, cont, z, x, y, 2, 1000 + len(jobs)))
        recs = []
        for j in jobs:
            recs.extend(_fetch_and_render_one(j))
        return recs

    by_cont = {}
    for (reg, cont, z), coords in per_region_jobs.items():
        by_cont.setdefault(cont, []).extend([(reg, cont, z, x, y, 4, 50000 + i) for i, (x, y) in enumerate(coords)])
    for cont in by_cont:
        random.Random(42 + hash(cont)).shuffle(by_cont[cont])

    per_cont_target = max(500, target_tiles // len(by_cont))
    total_saved = 0
    for cont, jobs in by_cont.items():
        done_marker = staging / f".done_macro_{cont.lower()}"
        if done_marker.exists():
            print(f"[SKIP] Macrostrat/{cont} already done", flush=True)
            continue
        t0 = time.time()
        cont_recs = []
        batch_sz = max(32, workers * 8)
        idx = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            while len(cont_recs) < per_cont_target and idx < len(jobs):
                chunk = jobs[idx : idx + batch_sz]
                idx += batch_sz
                futs = [ex.submit(_fetch_and_render_one, j) for j in chunk]
                for fu in as_completed(futs):
                    res = fu.result()
                    if res:
                        cont_recs.extend(res)
                print(f"  [Macrostrat/{cont}] {len(cont_recs)}/{per_cont_target} tuiles ({idx}/{len(jobs)} MVT, {time.time()-t0:.0f}s)", flush=True)
        cont_recs = cont_recs[:per_cont_target]
        # Écrit par split en tranches de <=1000 tuiles (évite tout dépassement 2 Go PyArrow binary offset)
        for sp in ("train", "validation", "test"):
            sp_recs = [r for r in cont_recs if r["split"] == sp]
            for ci in range(0, len(sp_recs), 1000):
                B3.write_v3_shard(sp_recs[ci : ci + 1000], str(staging / f"macro_{cont.lower()}_p{ci // 1000:02d}_{sp}.parquet"))
        done_marker.write_text(str(len(cont_recs)))
        total_saved += len(cont_recs)
        print(f"[DONE] Macrostrat/{cont}: {len(cont_recs)} tuiles en {time.time()-t0:.1f}s", flush=True)
    return total_saved


# =====================================================================
# 3. PILIER 2 & 3 : AUGMENTATION RÉALISTE DES VRAIS SCANS (HF v1 + v3 mini)
# =====================================================================

def _unwrap_bytes(b):
    return b["bytes"] if isinstance(b, dict) else b


def _decode_png_bytes(b, mode="RGB"):
    return np.asarray(Image.open(io.BytesIO(_unwrap_bytes(b))).convert(mode))


def _augment_existing_row(args):
    row_dict, copies, seed_base = args
    rng = random.Random(seed_base)
    rgb0 = _decode_png_bytes(row_dict["image"], "RGB")
    inst = np.asarray(Image.open(io.BytesIO(_unwrap_bytes(row_dict["instances"]))), dtype=np.int32)
    flt = (np.asarray(Image.open(io.BytesIO(_unwrap_bytes(row_dict["faults"]))), dtype=np.uint8) > 0).astype(np.uint8)
    has_plate = bool(row_dict.get("has_plate", False))
    plate_raw = _unwrap_bytes(row_dict.get("plate"))
    plate = _decode_png_bytes(plate_raw, "RGB") if (has_plate and plate_raw) else None

    out_recs = []
    for c in range(copies):
        regime = rng.choice(HARD_REGIMES_ONLY)
        rgb_aug, topo_mask, regime = apply_v4_regime(rgb0, inst, flt, rng, regime=regime)
        ink7 = A3.derive_multilabel_ink(rgb_aug, inst, flt, topo_mask=topo_mask)
        tile_dict = {
            "rgb": rgb_aug,
            "inst": inst,
            "flt": flt,
            "plate": plate,
            "ink": ink7,
            "has_fault_gt": bool(row_dict.get("has_fault_gt", True)),
            "regime": f"aug_{regime}",
            "px_size_m": float(row_dict.get("px_size_m", 10.0) or 10.0),
        }
        tid = f"{row_dict['id']}_v4aug{c}"
        rec = B3.make_v3_record(
            tid, row_dict["source"], row_dict["continent"], row_dict["kind"],
            "train", row_dict.get("crs", "EPSG:3857"), tile_dict,
        )
        out_recs.append(rec)
    return out_recs


def build_v3_mini_pillar(v3_dir: Path, out_dir: Path, train_aug_copies: int = 2, workers: int = 16):
    """Intègre intégralement v3_mini (dont le test gelé 367 tuiles intact !) + copies dégradées sur TRAIN uniquement."""
    staging = out_dir / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    done_marker = staging / ".done_v3_mini"
    if done_marker.exists():
        print("[SKIP] v3_mini pillar already done", flush=True)
        return

    t0 = time.time()
    for split in ("train", "validation", "test"):
        shards = sorted(v3_dir.glob(f"{split}-*.parquet"))
        if not shards:
            continue
        dfs = [pd.read_parquet(s) for s in shards]
        df = pd.concat(dfs, ignore_index=True)
        df.to_parquet(staging / f"v3mini_orig_{split}.parquet", index=False, compression="zstd")
        print(f"  [v3_mini] copied {split}: {len(df)} tuiles", flush=True)

        if split == "train" and train_aug_copies > 0:
            rows = df.to_dict(orient="records")
            jobs = [(r, train_aug_copies, 90000 + i) for i, r in enumerate(rows)]
            aug_recs = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(_augment_existing_row, jobs, chunksize=16):
                    aug_recs.extend(res)
            for ci in range(0, len(aug_recs), 1000):
                B3.write_v3_shard(aug_recs[ci : ci + 1000], str(staging / f"v3mini_aug_p{ci // 1000:02d}_train.parquet"))
            print(f"  [v3_mini] augmented train: +{len(aug_recs)} tuiles en {time.time()-t0:.1f}s", flush=True)

    done_marker.write_text("ok")


def build_hf_v1_pillar(out_dir: Path, train_aug_copies: int = 2, workers: int = 16):
    """Télécharge et intègre les 6 600 tuiles de PerfectWin/georas2vec (GMNA real 1300, GA-Australia 1500, etc.)
    + variantes dégradées réalistes sur le split TRAIN uniquement."""
    from huggingface_hub import HfApi, hf_hub_download

    staging = out_dir / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    done_marker = staging / ".done_hf_v1"
    if done_marker.exists():
        print("[SKIP] hf_v1 pillar already done", flush=True)
        return

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
    api = HfApi(token=tok)
    files = api.list_repo_files("PerfectWin/georas2vec", repo_type="dataset")
    pq_files = sorted(f for f in files if f.endswith(".parquet"))
    print(f"[HF-v1] Found {len(pq_files)} parquet files in PerfectWin/georas2vec", flush=True)

    NO_FAULT = {"GEO-LiM", "UNESCO-Ethiopia"}
    by_split = {"train": [], "validation": [], "test": []}
    for pf in pq_files:
        sp = "train" if "train" in pf else ("validation" if "val" in pf else "test")
        local_p = hf_hub_download("PerfectWin/georas2vec", pf, repo_type="dataset", token=tok)
        df = pd.read_parquet(local_p)
        for idx, r in df.iterrows():
            img_b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            inst_b = r["instances"]["bytes"] if isinstance(r["instances"], dict) else r["instances"]
            flt_b = r["faults"]["bytes"] if isinstance(r["faults"], dict) else r["faults"]
            rgb = _decode_png_bytes(img_b, "RGB")
            inst = np.asarray(Image.open(io.BytesIO(inst_b)), dtype=np.int32)
            flt = (np.asarray(Image.open(io.BytesIO(flt_b)), dtype=np.uint8) > 0).astype(np.uint8)
            src = str(r.get("source", "HF-v1"))
            cont = str(r.get("continent", "Unknown"))
            kind = str(r.get("kind", "synthetic"))
            tid = f"hfv1_{r.get('id', f'{sp}_{idx}')}"
            ink7 = A3.derive_multilabel_ink(rgb, inst, flt, topo_mask=None)
            tile_dict = {
                "rgb": rgb, "inst": inst, "flt": flt, "plate": None, "ink": ink7,
                "has_fault_gt": src not in NO_FAULT,
                "regime": "hf_v1_orig",
                "px_size_m": float(r.get("px_size_m", 100.0) or 100.0),
            }
            rec = B3.make_v3_record(tid, src, cont, kind, sp, "EPSG:3857", tile_dict)
            by_split[sp].append(rec)

    for sp, recs in by_split.items():
        if not recs:
            continue
        for ci in range(0, len(recs), 1000):
            B3.write_v3_shard(recs[ci : ci + 1000], str(staging / f"hfv1_orig_p{ci // 1000:02d}_{sp}.parquet"))
        print(f"  [HF-v1] saved {sp}: {len(recs)} tuiles", flush=True)

    if train_aug_copies > 0 and by_split["train"]:
        t0 = time.time()
        jobs = [(r, train_aug_copies, 200000 + i) for i, r in enumerate(by_split["train"])]
        aug_recs = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_augment_existing_row, jobs, chunksize=16):
                aug_recs.extend(res)
        for ci in range(0, len(aug_recs), 1000):
            B3.write_v3_shard(aug_recs[ci : ci + 1000], str(staging / f"hfv1_aug_p{ci // 1000:02d}_train.parquet"))
        print(f"  [HF-v1] augmented train: +{len(aug_recs)} tuiles en {time.time()-t0:.1f}s", flush=True)

    done_marker.write_text("ok")


# =====================================================================
# 4. MERGE PAR SHARDS (1 000 TUILES) + UPLOAD PROGRESSIF HUGGING FACE
# =====================================================================

def _save_visual_qc_sheet(samples: list, out_path: Path):
    """Génère une planche 4x4 (16 tuiles variées) pour inspection visuelle directe (règle d'or)."""
    if not samples:
        return
    cols, rows = 4, 4
    cell = 256
    canvas = Image.new("RGB", (cols * cell, rows * (cell + 26)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, s in enumerate(samples[: cols * rows]):
        r, c = divmod(idx, cols)
        im = Image.open(io.BytesIO(_unwrap_bytes(s["image"]))).convert("RGB").resize((cell, cell), Image.BILINEAR)
        x0, y0 = c * cell, r * (cell + 26)
        canvas.paste(im, (x0, y0 + 26))
        lbl = f"{s['continent'][:6]}|{s['kind'][:4]}|{s['regime'][:14]}"
        draw.text((x0 + 4, y0 + 6), lbl, fill=(240, 240, 240))
    canvas.save(out_path)


def merge_and_push_v4(out_dir: Path, push_hf: str = "", shard_size: int = 1000):
    from huggingface_hub import HfApi

    staging = out_dir / "_staging"
    meta_cols = ["id", "source", "continent", "kind", "split", "regime", "has_fault_gt", "n_instances", "land_fraction", "fault_pixels", "px_size_m"]
    api = None
    if push_hf:
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
        api = HfApi(token=tok)
        api.create_repo(push_hf, repo_type="dataset", private=True, exist_ok=True)
        print(f"[HF] Target dataset repo ready: {push_hf} (private)", flush=True)

    idx_parts = []
    qc_samples = []
    seen_qc_keys = set()
    summary = {"total_tiles": 0, "splits": {}, "continents": {}, "regimes": {}, "kinds": {}}

    for split in ("train", "validation", "test"):
        parts = sorted(staging.glob(f"*_{split}.parquet"))
        if not parts:
            continue
        print(f"[MERGE] {split}: {len(parts)} staging files", flush=True)
        seen_ids = set()
        buf_rows = []
        shard_idx = 0
        split_count = 0

        def flush_shard(rows_list, sidx):
            df_s = pd.DataFrame(rows_list).sample(frac=1.0, random_state=B3.CANONICAL_SEED + sidx).reset_index(drop=True)
            sp_path = out_dir / f"data/{split}-{sidx:05d}.parquet"
            sp_path.parent.mkdir(parents=True, exist_ok=True)
            df_s.to_parquet(sp_path, index=False, compression="zstd")
            idx_parts.append(df_s[meta_cols])
            print(f"  [SHARD] {sp_path.name}: {len(df_s)} tuiles ({sp_path.stat().st_size/1e6:.1f} MB)", flush=True)
            if api is not None:
                api.upload_file(
                    path_or_fileobj=str(sp_path),
                    path_in_repo=f"data/{sp_path.name}",
                    repo_id=push_hf,
                    repo_type="dataset",
                )
                print(f"  [HF-UP] Uploaded data/{sp_path.name}", flush=True)
                sp_path.unlink(missing_ok=True)  # libère le disque sur le pod

        for p in parts:
            pf = pq.ParquetFile(str(p))
            for rg in range(pf.num_row_groups):
                df_p = pf.read_row_group(rg).to_pandas()
                for r in df_p.to_dict(orient="records"):
                    rid = r["id"]
                    if rid in seen_ids:
                        continue
                    seen_ids.add(rid)
                    if len(qc_samples) < 16:
                        qk = (str(r.get("continent", "")), str(r.get("kind", "")), str(r.get("regime", "")))
                        if qk not in seen_qc_keys:
                            seen_qc_keys.add(qk)
                            qc_samples.append({
                                "image": r["image"],
                                "continent": str(r.get("continent", "?")),
                                "kind": str(r.get("kind", "?")),
                                "regime": str(r.get("regime", "?")),
                            })
                    buf_rows.append(r)
                    split_count += 1
                    if len(buf_rows) >= shard_size:
                        flush_shard(buf_rows, shard_idx)
                        shard_idx += 1
                        buf_rows = []
            p.unlink(missing_ok=True)  # libère le disque au fur et à mesure
        if buf_rows:
            flush_shard(buf_rows, shard_idx)
            shard_idx += 1

        summary["splits"][split] = split_count
        summary["total_tiles"] += split_count
        print(f"[MERGED] {split}: {split_count} tuiles ({shard_idx} shards)", flush=True)

    full_idx = pd.concat(idx_parts, ignore_index=True)
    full_idx.to_csv(out_dir / "index.csv", index=False)
    summary["continents"] = full_idx["continent"].value_counts().to_dict()
    summary["regimes"] = full_idx["regime"].value_counts().to_dict()
    summary["kinds"] = full_idx["kind"].value_counts().to_dict()
    summary["sources_top20"] = full_idx["source"].value_counts().head(20).to_dict()
    (out_dir / "qc_report_v4.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    _save_visual_qc_sheet(qc_samples, out_dir / "v4_visual_check.png")
    print("\n=== RÉSUMÉ FINAL DATASET V4 GLOBAL ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if api is not None:
        for fn in ("index.csv", "qc_report_v4.json", "v4_visual_check.png"):
            fp = out_dir / fn
            if fp.exists():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=fn,
                    repo_id=push_hf,
                    repo_type="dataset",
                )
        print(f"[HF-UP] Uploaded index.csv, qc_report_v4.json & v4_visual_check.png to {push_hf}", flush=True)


def run_smoke_test():
    print("=== SMOKE TEST DATASET V4 GLOBAL (6 CONTINENTS + 10 RÉGIMES) ===", flush=True)
    t0 = time.time()
    recs = build_macrostrat_pillar(Path("/tmp/v4_smoke"), workers=1, smoke=True)
    df = pd.DataFrame([{k: r[k] for k in ("id", "source", "continent", "split", "regime", "has_fault_gt", "n_instances", "fault_pixels")} for r in recs])
    print(f"Généré {len(df)} tuiles en {time.time()-t0:.1f}s")
    print("Continents:", df["continent"].value_counts().to_dict())
    print("Régimes:", df["regime"].value_counts().to_dict())
    print("Splits:", df["split"].value_counts().to_dict())
    assert len(df["continent"].unique()) >= 5
    assert len(df) >= 10
    print("=== SMOKE TEST V4 100 % OK ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/workspace/georas2vec_v4")
    ap.add_argument("--v3-dir", default="")
    ap.add_argument("--macrostrat-tiles", type=int, default=36000)
    ap.add_argument("--hf-aug-copies", type=int, default=2)
    ap.add_argument("--v3-aug-copies", type=int, default=2)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--push-hf", default="")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    build_macrostrat_pillar(out, target_tiles=args.macrostrat_tiles, workers=args.workers, smoke=False)
    build_hf_v1_pillar(out, train_aug_copies=args.hf_aug_copies, workers=args.workers)
    if args.v3_dir and Path(args.v3_dir).exists():
        build_v3_mini_pillar(Path(args.v3_dir), out, train_aug_copies=args.v3_aug_copies, workers=args.workers)
    merge_and_push_v4(out, push_hf=args.push_hf, shard_size=1000)


if __name__ == "__main__":
    main()
