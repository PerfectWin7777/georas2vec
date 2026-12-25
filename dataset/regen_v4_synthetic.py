"""Régénération des tuiles synthétiques du Dataset v4 avec le nouveau moteur encre-par-encre,
poussée STRICTEMENT sur la branche HF `regen` de `PerfectWin/georas2vec-v4` (jamais sur `main`).

Règles strictes :
- Ne touche JAMAIS à la branche `main` (révision de référence `f2d57883` intacte).
- Mode `--mode pilot200` : génère 200 tuiles représentatives (80 Macrostrat + 60 USGS + 60 BRGM-50k-synth)
  sur `split == "train"` uniquement, mesure le temps réel par tuile (global & par pilier & par cœur),
  vérifie le schéma PyArrow uniforme (`ink` & `plate` = `struct<bytes: binary, path: string>`),
  génère `pilot200_visual_check.png`, et publie sur la branche HF `regen` sous `pilot200/`.
- Mode `--mode repair-reals` : trie ligne par ligne (`kind == "real"`, jamais par fichier) les 17 148
  tuiles réelles + 1 778 val + 1 852 test de `main`, complète `ink_bm` et `px_size_m` sur les tuiles
  réelles incomplètes SANS toucher aux images, et écrit avec le schéma PyArrow uniforme `V3_ARROW_SCHEMA`.
"""

import argparse
import io
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dataset"), str(ROOT / "training"), str(ROOT / "georas2vec")]

import aug_v3 as A3
import build_tiles as G
import build_v3 as B3
import build_v3_mini as BM
import build_v4_global as BV4

# Miroir officiel OpenDataArchives (évite les 503 de infoterre.brgm.fr)
BM.BRGM_ZIP_URL = "https://files.opendatarchives.fr/data.cquest.org/brgm/bd_charm_50/2019/GEO050K_HARM_{dep}.zip"


def _unwrap_bytes(v):
    if v is None:
        return None
    return v["bytes"] if isinstance(v, dict) else v


def _save_visual_qc(records, out_path: Path):
    if not records:
        return
    cols, rows = 4, 4
    cell = 256
    canvas = Image.new("RGB", (cols * cell, rows * (cell + 24)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    step = max(1, len(records) // (cols * rows))
    picked = records[::step][: cols * rows]
    for idx, r in enumerate(picked):
        rr, cc = divmod(idx, cols)
        im = Image.open(io.BytesIO(_unwrap_bytes(r["image"]))).convert("RGB").resize((cell, cell), Image.BILINEAR)
        x0, y0 = cc * cell, rr * (cell + 24)
        canvas.paste(im, (x0, y0 + 24))
        lbl = f"{r['source'][:14]}|{r['regime'][:14]}"
        draw.text((x0 + 4, y0 + 5), lbl, fill=(240, 240, 240))
    canvas.save(out_path)


def _gen_macrostrat_train_only(n_target: int, workers: int, seed: int = 4242):
    """Génère `n_target` tuiles Macrostrat STRICTEMENT sur `split == 'train'`."""
    t0 = time.time()
    jobs = []
    for reg, cont, z, lon0, lat0, lon1, lat1 in BV4.MACROSTRAT_REGIONS:
        x0, y1 = BV4.lonlat_to_tile(lon0, lat0, z)
        x1, y0 = BV4.lonlat_to_tile(lon1, lat1, z)
        coords = [
            (x, y)
            for x in range(min(x0, x1), max(x0, x1) + 1)
            for y in range(min(y0, y1), max(y0, y1) + 1)
            if BV4.macro_block_split(z, x, y) == "train"
        ]
        random.Random(f"regen_{seed}_{reg}").shuffle(coords)
        for i, (x, y) in enumerate(coords[: max(4, n_target // len(BV4.MACROSTRAT_REGIONS) + 2)]):
            jobs.append((reg, cont, z, x, y, 2, seed + i * 31 + x * 7 + y))
    random.Random(seed).shuffle(jobs)
    # Limite la file initiale tout en gardant de la marge pour les tuiles vides
    jobs = jobs[: max(n_target * 2, 120)]

    recs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(BV4._fetch_and_render_one, jobs, chunksize=2):
            for r in res:
                if r.get("split") == "train":
                    recs.append(r)
                    if len(recs) >= n_target:
                        break
            if len(recs) >= n_target:
                break
    dt = time.time() - t0
    return recs[:n_target], dt


def _gen_usgs_train_only(n_target: int, raw_dir: Path, workers: int, seed_base: int = 70000):
    """Génère `n_target` tuiles USGS (CA, NV, CO, AZ, UT, ID) STRICTEMENT sur `split == 'train'`."""
    import urllib.request
    t0 = time.time()
    states = ["CA", "NV", "CO", "AZ", "UT", "ID"]
    per_st = max(1, (n_target + len(states) - 1) // len(states))
    recs = []
    failed_states = []
    # Si aucun zip USGS n'est en cache, sonde rapide (10s) pour éviter 6x12 min d'attente en cas de 502 USGS
    if not any((Path(raw_dir) / f"USGS_{st}.zip").exists() for st in states):
        try:
            req = urllib.request.Request(BM.USGS_ZIP_URL.format(st="CA"), method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status >= 500:
                    raise RuntimeError(f"HTTP {r.status}")
        except Exception as e:
            print(f"  [USGS FAST-SKIP] mrdata.usgs.gov indisponible ({e}) et aucun zip en cache.", flush=True)
            return [], time.time() - t0, [("ALL", str(e))]

    for si, st in enumerate(states):
        need = min(per_st, n_target - len(recs))
        if need <= 0:
            break
        try:
            src = BM.load_usgs_sgmc_source(st, str(raw_dir))
            bs = G.BlockSplit(src, 150_000.0, B3.CANONICAL_SEED)
            batch = BM._gen_synth_batch(
                src,
                bs,
                "train",
                n_tiles=need,
                seed_offset=seed_base + si * 10000,
                source_label=f"USGS-{st}",
                workers=workers,
            )
            recs.extend(batch)
        except Exception as e:
            failed_states.append((st, str(e)))
            print(f"  [USGS WARN] state {st} failed: {e}", flush=True)
    dt = time.time() - t0
    return recs[:n_target], dt, failed_states


def _gen_brgm_synth_train_only(n_target: int, raw_dir: Path, workers: int, seed_base: int = 90000, cleanup: bool = True):
    """Génère `n_target` tuiles BRGM-50k-synth STRICTEMENT sur les 8 départements train (jamais 014/050)."""
    t0 = time.time()
    deps = list(BM.BRGM_SPLITS["train"])
    per_dep = max(1, (n_target + len(deps) - 1) // len(deps))
    recs = []
    failed_deps = []
    for di, dep in enumerate(deps):
        need = min(per_dep, n_target - len(recs))
        if need <= 0:
            break
        try:
            src = BM.load_brgm_source(dep, str(raw_dir))
            batch = BM._gen_synth_batch(
                src,
                BM._FixedSplit(src, "train"),
                "train",
                n_tiles=need,
                seed_offset=seed_base + di * 5000 + int(dep) * 17,
                source_label="BRGM-50k-synth",
                workers=workers,
            )
            recs.extend(batch)
        except Exception as e:
            failed_deps.append((dep, str(e)))
            print(f"  [BRGM-synth WARN] dep {dep} failed: {e}", flush=True)
        finally:
            if cleanup:
                shutil.rmtree(Path(raw_dir) / f"GEO050K_HARM_{dep}", ignore_errors=True)
                (Path(raw_dir) / f"GEO050K_HARM_{dep}.zip").unlink(missing_ok=True)
    dt = time.time() - t0
    return recs[:n_target], dt, failed_deps


def run_pilot200(args):
    out = Path(args.out_dir)
    raw = Path(args.raw_dir) if args.raw_dir else (out / "_raw")
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    cleanup_brgm = not bool(args.raw_dir)

    ncpu = os.cpu_count() or 4
    workers = args.workers or ncpu
    print(f"=== ESSAI PILOTE 200 TUILES (nouveau moteur encre-par-encre) | workers={workers} / {ncpu} CPUs ===", flush=True)

    t_all = time.time()
    r_macro, dt_macro = _gen_macrostrat_train_only(80, workers=workers)
    print(f"  [Macrostrat] {len(r_macro)} tuiles en {dt_macro:.1f}s ({dt_macro/max(1,len(r_macro)):.2f} s/tuile mur, {dt_macro*workers/max(1,len(r_macro)):.2f} s/tuile/cœur)", flush=True)

    r_usgs, dt_usgs, failed_usgs = _gen_usgs_train_only(60, raw_dir=raw, workers=workers)
    print(f"  [USGS-SGMC]  {len(r_usgs)} tuiles en {dt_usgs:.1f}s ({dt_usgs/max(1,len(r_usgs)):.2f} s/tuile mur, {dt_usgs*workers/max(1,len(r_usgs)):.2f} s/tuile/cœur)", flush=True)

    brgm_target = 60 if len(r_usgs) >= 30 else (120 - len(r_usgs))
    r_brgm, dt_brgm, failed_brgm = _gen_brgm_synth_train_only(brgm_target, raw_dir=raw, workers=workers, cleanup=cleanup_brgm)
    print(f"  [BRGM-synth] {len(r_brgm)} tuiles en {dt_brgm:.1f}s ({dt_brgm/max(1,len(r_brgm)):.2f} s/tuile mur, {dt_brgm*workers/max(1,len(r_brgm)):.2f} s/tuile/cœur)", flush=True)

    all_recs = r_macro + r_usgs + r_brgm
    dt_total = time.time() - t_all
    n_total = len(all_recs)

    # Écriture avec schéma PyArrow canonique uniforme (ink & plate = struct<bytes, path>)
    shard_path = out / "pilot200.parquet"
    B3.write_v3_shard(all_recs, str(shard_path))
    pf = pq.ParquetFile(str(shard_path))
    schema_types = {f.name: str(f.type) for f in pf.schema_arrow}
    tbl = pf.read()
    n_null_ink = tbl["ink"].null_count
    n_null_plate = tbl["plate"].null_count
    px_arr = tbl["px_size_m"].to_numpy()
    n_zero_px = int((px_arr <= 0).sum())

    vis_path = out / "pilot200_visual_check.png"
    _save_visual_qc(all_recs, vis_path)

    report = {
        "mode": "pilot200",
        "workers": workers,
        "cpus": ncpu,
        "n_tiles": n_total,
        "total_wall_s": round(dt_total, 2),
        "sec_per_tile_wall": round(dt_total / max(1, n_total), 3),
        "sec_per_tile_per_core": round(dt_total * workers / max(1, n_total), 3),
        "est_hours_33839_tiles_same_machine": round((dt_total / max(1, n_total)) * 33839 / 3600.0, 2),
        "pillars": {
            "macrostrat": {"n": len(r_macro), "wall_s": round(dt_macro, 2), "s_per_tile_wall": round(dt_macro / max(1, len(r_macro)), 3)},
            "usgs_sgmc": {"n": len(r_usgs), "wall_s": round(dt_usgs, 2), "s_per_tile_wall": round(dt_usgs / max(1, len(r_usgs)), 3), "failed_states": failed_usgs},
            "brgm_synth": {"n": len(r_brgm), "wall_s": round(dt_brgm, 2), "s_per_tile_wall": round(dt_brgm / max(1, len(r_brgm)), 3), "failed_deps": failed_brgm},
        },
        "schema_check": {
            "ink_type": schema_types["ink"],
            "plate_type": schema_types["plate"],
            "ink_null_count": int(n_null_ink),
            "plate_null_count": int(n_null_plate),
            "px_size_m_zero_count": n_zero_px,
            "px_size_m_min": round(float(px_arr.min()), 2) if n_total else 0.0,
            "px_size_m_max": round(float(px_arr.max()), 2) if n_total else 0.0,
        },
        "shard_mb": round(shard_path.stat().st_size / 1e6, 2),
    }
    rep_path = out / "pilot200_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== RAPPORT ESSAI PILOTE 200 TUILES ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)

    if args.push_hf:
        assert args.hf_branch != "main", "REFUS DE SÉCURITÉ : ne jamais pousser directement sur main !"
        from huggingface_hub import HfApi
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
        api = HfApi(token=tok)
        api.create_branch(args.push_hf, branch=args.hf_branch, revision="main", repo_type="dataset", exist_ok=True)
        for fn in ("pilot200.parquet", "pilot200_report.json", "pilot200_visual_check.png"):
            fp = out / fn
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"pilot200/{fn}",
                repo_id=args.push_hf,
                repo_type="dataset",
                revision=args.hf_branch,
            )
        print(f"[HF-UP] Poussé sur {args.push_hf} (branche '{args.hf_branch}', dossier pilot200/ — main intact !)", flush=True)


def _base_tile_id(tid: str) -> str:
    s = str(tid)
    if s.startswith("hfv1_"):
        s = s[5:]
    import re
    s = re.sub(r"_v4aug\d+$", "", s)
    return s


def _load_px_lookup(tok: str) -> dict:
    """Construit la table `base_id -> px_size_m` depuis `PerfectWin/georas2vec/index.csv` (v1) + v3_mini si présent."""
    from huggingface_hub import hf_hub_download
    lut = {}
    try:
        p_v1 = hf_hub_download("PerfectWin/georas2vec", "index.csv", repo_type="dataset", token=tok)
        df_v1 = pd.read_csv(p_v1)
        if "id" in df_v1.columns and "px_size_m" in df_v1.columns:
            for tid, px in zip(df_v1["id"].astype(str), df_v1["px_size_m"]):
                if pd.notna(px) and float(px) > 0:
                    lut[tid] = float(px)
                    lut[f"hfv1_{tid}"] = float(px)
    except Exception as e:
        print(f"  [WARN] Impossible de lire v1 index.csv pour px_size_m : {e}", flush=True)
    return lut


def run_repair_reals(args):
    """Trie ligne par ligne (`kind == 'real'` pour train, + TOUT validation et test) depuis `main` de
    `PerfectWin/georas2vec-v4`, complète `ink_bm` et `px_size_m` sur les tuiles réelles incomplètes
    SANS toucher aux images (vérification octet pour octet), et écrit avec `V3_ARROW_SCHEMA` sur `regen`."""
    assert args.hf_branch != "main", "REFUS DE SÉCURITÉ : ne jamais pousser directement sur main !"
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
    api = HfApi(token=tok)
    px_lut = _load_px_lookup(tok)
    print(f"[REPAIR] Loaded {len(px_lut)} px_size_m reference entries from v1", flush=True)

    v4_files = sorted(api.list_repo_files(args.push_hf, repo_type="dataset", revision="main"))
    data_shards = [f for f in v4_files if f.startswith("data/") and f.endswith(".parquet")]
    print(f"[REPAIR] Scanning {len(data_shards)} shards on {args.push_hf}@main row-by-row...", flush=True)

    out = Path(args.out_dir) / "repaired_shards"
    out.mkdir(parents=True, exist_ok=True)
    if args.push_hf:
        api.create_branch(args.push_hf, branch=args.hf_branch, revision="main", repo_type="dataset", exist_ok=True)

    stats = {
        "kept_train_real": 0,
        "kept_val": 0,
        "kept_test": 0,
        "skipped_train_synth": 0,
        "repaired_ink": 0,
        "repaired_px_from_lut": 0,
        "repaired_px_fallback": 0,
        "byte_identical_verified": 0,
    }
    bufs = {"train_real": [], "validation": [], "test": []}
    shard_idx = {"train_real": 0, "validation": 0, "test": 0}
    shard_size = 1000

    def flush(bucket: str):
        rows = bufs[bucket]
        if not rows:
            return
        prefix = "train_real" if bucket == "train_real" else bucket
        fname = f"repaired/{prefix}-{shard_idx[bucket]:05d}.parquet"
        lp = out / f"{prefix}-{shard_idx[bucket]:05d}.parquet"
        B3.write_v3_shard(rows, str(lp))
        if args.push_hf:
            api.upload_file(
                path_or_fileobj=str(lp),
                path_in_repo=fname,
                repo_id=args.push_hf,
                repo_type="dataset",
                revision=args.hf_branch,
            )
            lp.unlink(missing_ok=True)
        shard_idx[bucket] += 1
        bufs[bucket] = []
        print(f"  [FLUSH] {fname} ({len(rows)} rows)", flush=True)

    for sf in data_shards:
        lp = hf_hub_download(args.push_hf, sf, repo_type="dataset", revision="main", token=tok)
        pf = pq.ParquetFile(lp)
        for rg in range(pf.num_row_groups):
            df_rg = pf.read_row_group(rg).to_pandas()
            for r in df_rg.to_dict(orient="records"):
                sp = str(r.get("split", ""))
                kind = str(r.get("kind", ""))
                if sp == "train":
                    if kind != "real":
                        stats["skipped_train_synth"] += 1
                        continue
                    bucket = "train_real"
                    stats["kept_train_real"] += 1
                elif sp == "validation":
                    bucket = "validation"
                    stats["kept_val"] += 1
                elif sp == "test":
                    bucket = "test"
                    stats["kept_test"] += 1
                else:
                    continue

                orig_img_b = _unwrap_bytes(r.get("image"))
                # Compléter ink_bm et px_size_m SANS toucher à l'image
                if kind == "real":
                    ink_b = _unwrap_bytes(r.get("ink"))
                    if ink_b is None:
                        rgb = np.asarray(Image.open(io.BytesIO(orig_img_b)).convert("RGB"))
                        inst = np.asarray(Image.open(io.BytesIO(_unwrap_bytes(r["instances"]))), dtype=np.int32)
                        flt = (np.asarray(Image.open(io.BytesIO(_unwrap_bytes(r["faults"]))), dtype=np.uint8) > 0).astype(np.uint8)
                        ink7 = A3.derive_multilabel_ink(rgb, inst, flt, topo_mask=None)
                        ink_bm = B3.pack_ink_bitmask(ink7)
                        r["ink"] = {"bytes": G.png_bytes(ink_bm), "path": f"{r['id']}_ink.png"}
                        stats["repaired_ink"] += 1

                    px_val = B3._norm_float(r.get("px_size_m"), 0.0)
                    if px_val <= 0.0:
                        bid = _base_tile_id(r["id"])
                        if bid in px_lut:
                            r["px_size_m"] = px_lut[bid]
                            stats["repaired_px_from_lut"] += 1
                        else:
                            r["px_size_m"] = 4.2 if "BRGM" in str(r.get("source", "")) else 423.0
                            stats["repaired_px_fallback"] += 1

                # Vérification stricte : l'image d'origine n'a pas changé d'un seul octet
                assert _unwrap_bytes(r.get("image")) == orig_img_b, f"Image modified on {r.get('id')}!"
                stats["byte_identical_verified"] += 1

                bufs[bucket].append(r)
                if len(bufs[bucket]) >= shard_size:
                    flush(bucket)
        try:
            os.remove(lp)
        except OSError:
            pass

    for b in ("train_real", "validation", "test"):
        flush(b)

    stats["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    rep_p = out / "repair_reals_report.json"
    rep_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    if args.push_hf:
        api.upload_file(
            path_or_fileobj=str(rep_p),
            path_in_repo="repaired/repair_reals_report.json",
            repo_id=args.push_hf,
            repo_type="dataset",
            revision=args.hf_branch,
        )
    print("\n=== RAPPORT REPAIR-REALS (BRANCHE regen) ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pilot200", choices=["pilot200", "repair-reals"])
    ap.add_argument("--out-dir", default="/tmp/regen_v4")
    ap.add_argument("--raw-dir", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--push-hf", default="PerfectWin/georas2vec-v4")
    ap.add_argument("--hf-branch", default="regen")
    args = ap.parse_args()

    if args.hf_branch == "main":
        raise SystemExit("ERREUR DE SÉCURITÉ : --hf-branch ne peut pas être 'main'.")

    if args.mode == "pilot200":
        run_pilot200(args)
    elif args.mode == "repair-reals":
        run_repair_reals(args)


if __name__ == "__main__":
    main()
