# Petites unités BRGM ratées : fusionnées avec un voisin, ou découpées ? contraste de couleur avec ce voisin ?
import glob, numpy as np, pandas as pd
from PIL import Image
from skimage.color import rgb2lab
rows = []
for f in sorted(glob.glob("../brgm/img/scan_*.png")):
    lab_img = rgb2lab(np.asarray(Image.open(f).convert("RGB")))
    for tag in ("actuel", "layers"):
        Z = np.load(f[:-4] + f"_res_{tag}.npz"); P, T = Z["lab"], Z["inst"]
        n = int(T.max()); a_t = np.bincount(T.ravel(), minlength=n + 1); a_p = np.bincount(P.ravel())
        for u in range(1, n + 1):
            if not 40 <= a_t[u] < 1000:
                continue
            m = T == u; pv, pc = np.unique(P[m], return_counts=True); k = pc.argmax(); p = pv[k]
            inter = pc[k]; iou = inter / (a_t[u] + a_p[p] - inter)
            if iou >= 0.5:
                kind = "ok"
            elif inter / a_t[u] >= 0.5:
                kind = "fusionnée"          # le polygone prédit déborde largement sur un voisin
            else:
                kind = "découpée"
            # contraste avec la vraie unité voisine qui partage le plus le polygone prédit
            nb = T[(P == p) & ~m]; dE = np.nan
            if kind == "fusionnée" and nb.size:
                v = np.bincount(nb).argmax(); dE = float(np.linalg.norm(np.median(lab_img[m], 0) - np.median(lab_img[T == v], 0)))
            rows.append(dict(modele=tag, kind=kind, dE=dE))
D = pd.DataFrame(rows)
print(pd.crosstab(D.modele, D.kind, normalize="index").round(3))
F = D[D.kind == "fusionnée"]
print("contraste médian (ΔE Lab) des fusions :", F.groupby("modele").dE.median().round(1).to_dict(),
      "| part des fusions à fort contraste (ΔE>10) :", F.groupby("modele").dE.apply(lambda x: (x > 10).mean()).round(2).to_dict())
