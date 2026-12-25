"""Mesure les couleurs RÉELLEMENT imprimées sur de vrais scans d'entraînement -> dataset/palettes_real.json.

    python dataset/build_palette_bank.py --brgm brgm_real-*.parquet --gmna train-*.parquet

Une palette = les couleurs de fond (sans encre) des unités d'une même fenêtre de scan. N'utiliser que des tuiles du split train :
les palettes servent au générateur, les scans de test ne doivent jamais y entrer (le script l'impose).
"""
import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

OUT = Path(__file__).resolve().parent / "palettes_real.json"


def _im(b):
    return Image.open(io.BytesIO(b["bytes"] if isinstance(b, dict) else b))


def unit_colors(rgb, inst, units, min_px=700):
    """{code: (couleur de fond, pixels)} : moyenne des pixels entre les centiles 45 et 90 de luminosité, loin des limites."""
    out = {}
    for k, u in units.items():
        m = cv2.erode((inst == int(k)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if m.sum() < min_px:
            continue
        v = rgb[m].astype(np.float32)
        L = v.sum(1)
        a, b = np.percentile(L, [45, 90])
        out.setdefault(u["unit"], []).append((v[(L >= a) & (L <= b)].mean(0), int(m.sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brgm", nargs="*", default=[])
    ap.add_argument("--gmna", nargs="*", default=[])
    ap.add_argument("--max-per-series", type=int, default=260)
    args = ap.parse_args()
    bank = {}
    for name, files in (("detail50k", args.brgm), ("atlas", args.gmna)):
        sheets = defaultdict(lambda: defaultdict(list))
        for f in files:
            t = pq.ParquetFile(f)
            for rg in range(t.num_row_groups):
                for r in t.read_row_group(rg, columns=["id", "kind", "split", "image", "instances", "units"]).to_pylist():
                    if r["kind"] != "real":
                        continue
                    assert r["split"] == "train", f"tuile hors train : {r['id']}"
                    key = r["id"].rsplit("_", 2)[0] if name == "detail50k" else r["id"].split("_r")[0] + f"_{int(r['id'].split('_r')[1].split('_')[0]) // 1536}"
                    rgb, inst = np.asarray(_im(r["image"]).convert("RGB")), np.asarray(_im(r["instances"])).astype(np.int32)
                    for u, L in unit_colors(rgb, inst, json.loads(r["units"])).items():
                        sheets[key][u] += L
        pals = []
        for key, U in sorted(sheets.items()):
            cols = [np.average([c for c, _ in L], axis=0, weights=[n for _, n in L]).round().astype(int).tolist() for L in U.values()]
            if len(cols) >= 4:
                pals.append(cols)
        step = max(1, len(pals) // args.max_per_series)
        bank[name] = pals[::step][:args.max_per_series]
        print(name, len(pals), "palettes,", sum(map(len, bank[name])), "couleurs gardées", flush=True)
    OUT.write_text(json.dumps(bank, separators=(",", ":")))
    print(OUT, OUT.stat().st_size // 1000, "ko")


if __name__ == "__main__":
    main()
