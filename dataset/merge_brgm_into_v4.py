"""Fusionne les nouveaux vrais scans BRGM (`PerfectWin/georas2vec-real-brgm`) dans
le dataset principal `PerfectWin/georas2vec-v4` (0 doublon, 0 fuite vers 014/050),
met à jour `index.csv` + `qc_report_v4.json` + planche visuelle QC, puis supprime
le dépôt temporaire de staging une fois l'intégrité vérifiée.
"""

import argparse
import io
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

META_COLS = [
    "id",
    "source",
    "continent",
    "kind",
    "split",
    "regime",
    "has_fault_gt",
    "n_instances",
    "land_fraction",
    "fault_pixels",
    "px_size_m",
]


def _unwrap_bytes(b):
    return b["bytes"] if isinstance(b, dict) else b


def _save_visual_qc(samples: list, out_path: Path):
    if not samples:
        return
    cols, rows = 4, 4
    cell = 256
    canvas = Image.new("RGB", (cols * cell, rows * (cell + 24)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, s in enumerate(samples[: cols * rows]):
        r, c = divmod(idx, cols)
        im = Image.open(io.BytesIO(_unwrap_bytes(s["image"]))).convert("RGB").resize((cell, cell), Image.BILINEAR)
        x0, y0 = c * cell, r * (cell + 24)
        canvas.paste(im, (x0, y0 + 24))
        draw.text((x0 + 4, y0 + 5), str(s.get("id", "?"))[:32], fill=(240, 240, 240))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-repo", default="PerfectWin/georas2vec-v4")
    ap.add_argument("--staging-repo", default="PerfectWin/georas2vec-real-brgm")
    ap.add_argument("--work-dir", default="/tmp/merge_brgm_v4")
    ap.add_argument("--delete-staging", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
    if not tok:
        raise RuntimeError("Missing HF_TOKEN / HUGGING_FACE_WRITE_TOKEN")
    api = HfApi(token=tok)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    # 1. Inspect existing v4 repo
    v4_files = sorted(api.list_repo_files(args.v4_repo, repo_type="dataset"))
    train_shards = [f for f in v4_files if re.fullmatch(r"data/train-\d{5}\.parquet", f)]
    max_idx = max((int(re.search(r"(\d{5})", f).group(1)) for f in train_shards), default=-1)
    next_idx = max_idx + 1
    print(f"[V4] Existing train shards: {len(train_shards)} (max_idx={max_idx}, next_idx={next_idx})", flush=True)

    idx_local = hf_hub_download(args.v4_repo, "index.csv", repo_type="dataset", token=tok)
    existing_idx = pd.read_csv(idx_local)
    seen_ids = set(existing_idx["id"].astype(str).tolist())
    print(f"[V4] Existing index.csv rows: {len(existing_idx)} (unique ids={len(seen_ids)})", flush=True)

    # 2. List staging shards
    staging_files = sorted(api.list_repo_files(args.staging_repo, repo_type="dataset"))
    brgm_shards = [f for f in staging_files if f.startswith("data/brgm_real-") and f.endswith(".parquet")]
    if not brgm_shards:
        raise RuntimeError(f"No data/brgm_real-*.parquet shards found in {args.staging_repo}")
    print(f"[STAGING] Found {len(brgm_shards)} BRGM real shards in {args.staging_repo}", flush=True)

    new_idx_parts = []
    qc_samples = []
    seen_deps_qc = set()
    uploaded_shards = []
    added_total = 0
    skipped_dup = 0
    skipped_forbidden = 0

    for sf in brgm_shards:
        lp = hf_hub_download(args.staging_repo, sf, repo_type="dataset", token=tok)
        df = pq.read_table(lp).to_pandas()
        keep_rows = []
        for r in df.to_dict(orient="records"):
            rid = str(r["id"])
            # Hard anti-leak check against frozen test (014) and val (050)
            if "brgm014_" in rid.lower() or "brgm050_" in rid.lower() or "_014_" in rid or "_050_" in rid:
                skipped_forbidden += 1
                continue
            if rid in seen_ids:
                skipped_dup += 1
                continue
            seen_ids.add(rid)
            r["split"] = "train"
            r["kind"] = "real"
            r["continent"] = "Europe"
            keep_rows.append(r)

            if len(qc_samples) < 16:
                dep_key = rid[:12]
                if dep_key not in seen_deps_qc:
                    seen_deps_qc.add(dep_key)
                    qc_samples.append({"id": rid, "image": r["image"]})

        # Remove downloaded cache copy if possible
        try:
            os.remove(lp)
        except OSError:
            pass

        if not keep_rows:
            print(f"  [SKIP] {sf}: 0 new rows after dedup", flush=True)
            continue

        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import build_v3 as B3
        df_out = pd.DataFrame(keep_rows)
        target_name = f"data/train-{next_idx:05d}.parquet"
        out_pq = work / f"train-{next_idx:05d}.parquet"
        B3.write_v3_shard(keep_rows, str(out_pq))
        sz_mb = out_pq.stat().st_size / 1e6
        api.upload_file(
            path_or_fileobj=str(out_pq),
            path_in_repo=target_name,
            repo_id=args.v4_repo,
            repo_type="dataset",
        )
        out_pq.unlink(missing_ok=True)
        uploaded_shards.append(target_name)
        new_idx_parts.append(df_out[META_COLS])
        added_total += len(df_out)
        next_idx += 1
        print(f"  [MERGED] {sf} -> {target_name} ({len(df_out)} real tiles, {sz_mb:.1f} MB | cumul +{added_total})", flush=True)

    if added_total == 0:
        raise RuntimeError("No new tiles were merged! Aborting metadata overwrite and staging deletion.")

    # 3. Rebuild index.csv & qc_report_v4.json
    full_idx = pd.concat([existing_idx] + new_idx_parts, ignore_index=True)
    # Normalize "NorthAmerica" vs "North America" only in summary? Keep raw column intact to preserve lineage.
    idx_out = work / "index.csv"
    full_idx.to_csv(idx_out, index=False)

    kinds_dict = full_idx["kind"].value_counts().to_dict()
    total_tiles = int(len(full_idx))
    real_tiles = int(kinds_dict.get("real", 0))
    summary = {
        "total_tiles": total_tiles,
        "real_tiles": real_tiles,
        "real_fraction_pct": round(100.0 * real_tiles / max(1, total_tiles), 2),
        "brgm40_added_tiles": int(added_total),
        "brgm40_skipped_dup": int(skipped_dup),
        "brgm40_skipped_forbidden": int(skipped_forbidden),
        "splits": {k: int(v) for k, v in full_idx["split"].value_counts().to_dict().items()},
        "continents": {k: int(v) for k, v in full_idx["continent"].value_counts().to_dict().items()},
        "regimes": {k: int(v) for k, v in full_idx["regime"].value_counts().to_dict().items()},
        "kinds": {k: int(v) for k, v in kinds_dict.items()},
        "sources_top20": {k: int(v) for k, v in full_idx["source"].value_counts().head(20).to_dict().items()},
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    qc_out = work / "qc_report_v4.json"
    qc_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    vis_out = work / "brgm40_merged_visual_check.png"
    _save_visual_qc(qc_samples, vis_out)

    for fn in ("index.csv", "qc_report_v4.json", "brgm40_merged_visual_check.png"):
        fp = work / fn
        if fp.exists():
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=fn,
                repo_id=args.v4_repo,
                repo_type="dataset",
            )
    print(f"[HF-UP] Updated index.csv, qc_report_v4.json & brgm40_merged_visual_check.png on {args.v4_repo}", flush=True)

    # 4. Verify all uploaded shards exist in v4 repo before deleting staging
    v4_files_after = set(api.list_repo_files(args.v4_repo, repo_type="dataset"))
    missing = [s for s in uploaded_shards if s not in v4_files_after]
    if missing or "qc_report_v4.json" not in v4_files_after or "index.csv" not in v4_files_after:
        raise RuntimeError(f"Verification failed! Missing in {args.v4_repo}: {missing}")
    print(f"[VERIFY] OK: all {len(uploaded_shards)} new shards + metadata verified in {args.v4_repo}", flush=True)

    if args.delete_staging:
        api.delete_repo(repo_id=args.staging_repo, repo_type="dataset")
        print(f"[CLEANUP] Deleted temporary staging repo {args.staging_repo}", flush=True)

    print("\n=== RÉSUMÉ FINAL DATASET V4 (APRÈS FUSION BRGM 40 DÉPARTEMENTS) ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
