"""Post-traitement : re-découpe un polygone prédit qui contient deux couleurs nettement différentes sur la plaque
(carte sans encre prédite par le séparateur)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab


def split_by_plate(lab, plate, dE=12.0, min_px=40, min_region=150):
    L = rgb2lab(ndi.median_filter(plate, size=(7, 7, 1)))       # lissage : les motifs (points, hachures) ne comptent pas
    out = lab.copy(); nxt = int(lab.max()) + 1
    objs = ndi.find_objects(lab)
    for r, sl in enumerate(objs, 1):
        if sl is None:
            continue
        m = lab[sl] == r; n = int(m.sum())
        if n < min_region:
            continue
        X = L[sl][m]
        c0, c1 = X[X[:, 0].argmin()], X[X[:, 0].argmax()]          # k-moyennes à 2 classes, 8 itérations
        for _ in range(8):
            d0, d1 = np.linalg.norm(X - c0, axis=1), np.linalg.norm(X - c1, axis=1); a = d1 < d0
            if a.all() or (~a).all():
                break
            c0, c1 = X[~a].mean(0), X[a].mean(0)
        else:
            pass
        if a.all() or (~a).all() or np.linalg.norm(c0 - c1) < dE:
            continue
        A = np.zeros(m.shape, np.int32); A[m] = np.where(a, 2, 1)
        parts = []
        for k in (1, 2):
            cc, nc = ndi.label(A == k)
            for j in range(1, nc + 1):
                pj = cc == j
                if pj.sum() >= min_px:
                    parts.append(pj)
        if len(parts) < 2:
            continue
        sub = out[sl]
        parts.sort(key=lambda p: -p.sum())
        for p in parts[1:]:                                           # la plus grande partie garde l'identifiant r
            sub[p] = nxt; nxt += 1
        out[sl] = sub
    return out
