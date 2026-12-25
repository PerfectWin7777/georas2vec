"""Aspirateur massif de VRAIS scans BRGM 1:50 000 (40 nouveaux départements -> ~8 000–12 000 vrais scans).

Réutilise `dataset/build_v3_mini.py:build_brgm_real_dept` (WMS public SCAN_D_GEOL50 + BD Charm-50 +
recalage par corrélation de phase) sur 40 départements français strictement disjoints de :
  - 014 (Calvados, test gelé)
  - 050 (Manche, validation)
  - 009, 021, 024, 029, 034, 063, 073, 088 (déjà présents dans v3_mini)

Uploade progressivement par shards de 1 000 tuiles vers `PerfectWin/georas2vec-real-brgm` (Hugging Face Datasets, 0 $).
"""

import argparse
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dataset"), str(ROOT / "training"), str(ROOT / "georas2vec")]

import build_v3 as B3
import build_v3_mini as BM

BM.BRGM_ZIP_URL = "https://files.opendatarchives.fr/data.cquest.org/brgm/bd_charm_50/2019/GEO050K_HARM_{dep}.zip"

NEW_BRGM_40_DEPS = [
    # Alpes / Jura / Vosges (plis, chevauchements, failles denses)
    "038", "074", "005", "004", "006", "001", "025", "039", "068", "070",
    # Pyrénées / Languedoc / Provence
    "064", "065", "066", "031", "011", "030", "013", "083", "084", "026",
    # Massif Central (socle cristallin, volcanisme, failles)
    "007", "012", "015", "019", "023", "042", "043", "046", "048", "081",
    # Massif Armoricain / Poitou / Limousin / Bourgogne
    "022", "035", "044", "056", "085", "079", "087", "003", "016", "071",
]


def _unwrap_bytes(b):
    return b["bytes"] if isinstance(b, dict) else b


def _save_visual_qc(samples, out_path: Path):
    if not samples:
        return
    cols, rows = 4, 4
    cell = 256
    canvas = Image.new("RGB", (cols * cell, rows * (cell + 22)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, s in enumerate(samples[: cols * rows]):
        r, c = divmod(idx, cols)
        im = Image.open(io.BytesIO(_unwrap_bytes(s["image"]))).convert("RGB").resize((cell, cell), Image.BILINEAR)
        x0, y0 = c * cell, r * (cell + 22)
        canvas.paste(im, (x0, y0 + 22))
        draw.text((x0 + 4, y0 + 4), str(s.get("id", "?"))[:32], fill=(240, 240, 240))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/tmp/brgm_real_40")
    ap.add_argument("--n-win", type=int, default=18)
    ap.add_argument("--min-align", type=float, default=0.52)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--push-hf", default="PerfectWin/georas2vec-real-brgm")
    ap.add_argument("--deps", nargs="*", default=NEW_BRGM_40_DEPS)
    args = ap.parse_args()

    out = Path(args.out_dir)
    raw = out / "_raw"
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    api = None
    if args.push_hf:
        from huggingface_hub import HfApi
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
        api = HfApi(token=tok)
        api.create_repo(args.push_hf, repo_type="dataset", private=True, exist_ok=True)
        print(f"[HF] Repo ready: {args.push_hf} (private)", flush=True)

    buf = []
    qc_samples = []
    per_dep = {}
    shard_idx = 0
    total_tiles = 0
    t0 = time.time()

    def flush(rows_list, sidx):
        sp_path = out / f"data/brgm_real-{sidx:05d}.parquet"
        sp_path.parent.mkdir(parents=True, exist_ok=True)
        B3.write_v3_shard(rows_list, str(sp_path))
        print(f"  [SHARD] {sp_path.name}: {len(rows_list)} vrais scans ({sp_path.stat().st_size/1e6:.1f} MB)", flush=True)
        if api is not None:
            api.upload_file(
                path_or_fileobj=str(sp_path),
                path_in_repo=f"data/{sp_path.name}",
                repo_id=args.push_hf,
                repo_type="dataset",
            )
            print(f"  [HF-UP] Uploaded data/{sp_path.name}", flush=True)
            sp_path.unlink(missing_ok=True)

    for di, dep in enumerate(args.deps, 1):
        if dep in ("014", "050"):
            print(f"[SKIP] Forbidden split dep {dep}", flush=True)
            continue
        td = time.time()
        try:
            recs = BM.build_brgm_real_dept(dep, split="train", n_win=args.n_win, raw_dir=raw, min_align=args.min_align)
            per_dep[dep] = len(recs)
            total_tiles += len(recs)
            if recs and len(qc_samples) < 16:
                qc_samples.append({"id": recs[0]["id"], "image": recs[0]["image"]})
            buf.extend(recs)
            print(f"[{di:02d}/{len(args.deps)}] BRGM-{dep}: +{len(recs)} vrais scans (cumul={total_tiles}, {time.time()-td:.0f}s)", flush=True)
        except Exception as e:
            per_dep[dep] = f"ERR: {e}"
            print(f"[{di:02d}/{len(args.deps)}] BRGM-{dep} FAILED: {e}", flush=True)
        finally:
            # Libère immédiatement le zip et les shapefiles du département
            shutil.rmtree(raw / f"GEO050K_HARM_{dep}", ignore_errors=True)
            (raw / f"GEO050K_HARM_{dep}.zip").unlink(missing_ok=True)

        while len(buf) >= args.shard_size:
            flush(buf[: args.shard_size], shard_idx)
            buf = buf[args.shard_size :]
            shard_idx += 1

    if buf:
        flush(buf, shard_idx)
        shard_idx += 1

    summary = {
        "total_real_brgm_tiles": total_tiles,
        "n_shards": shard_idx,
        "n_deps_attempted": len(args.deps),
        "n_deps_ok": sum(1 for v in per_dep.values() if isinstance(v, int) and v > 0),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "per_dep": per_dep,
    }
    (out / "qc_report_brgm40.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    _save_visual_qc(qc_samples, out / "brgm40_visual_check.png")
    print("\n=== RÉSUMÉ FINAL BRGM 40 DÉPARTEMENTS (VRAIS SCANS) ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if api is not None:
        for fn in ("qc_report_brgm40.json", "brgm40_visual_check.png"):
            fp = out / fn
            if fp.exists():
                api.upload_file(path_or_fileobj=str(fp), path_in_repo=fn, repo_id=args.push_hf, repo_type="dataset")
        print(f"[HF-UP] Uploaded qc_report_brgm40.json & brgm40_visual_check.png to {args.push_hf}", flush=True)


if __name__ == "__main__":
    main()
