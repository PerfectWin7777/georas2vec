"""Banc de réalisme : un jeu de tuiles synthétiques est-il distinguable de vrais scans ?

    python dataset/verify_realism.py --real DOSSIER_REEL --syn NOUVEAU=DOSSIER [ANCIEN=DOSSIER ...] --out rapport.json

Les dossiers contiennent des PNG 512 x 512 nommés <fenêtre>__<k>.png ; les tuiles d'une même fenêtre ne sont jamais séparées entre
apprentissage et test. Trois mesures, chacune avec son plancher réel contre réel (moitié des fenêtres contre l'autre) :
  1. statistiques physiques : spectre, bruit des zones plates, contraste et part d'encre, couleurs (écart en unités d'IQR réel) ;
  2. KID sur les activations d'un ResNet-18 ImageNet (0 = même distribution) ;
  3. test du classifieur (C2ST) : exactitude d'un classifieur réel / synthétique en validation croisée. 0,50 = indiscernable.
"""
import argparse
import glob
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
STATS = ["spec_02", "spec_05", "spec_10", "spec_20", "spec_30", "spec_40", "bruit_plat", "correl_bruit", "encre_part", "encre_noire",
         "grad_p50", "grad_p90", "grad_p99", "L_p01", "L_p50", "L_p95", "ab_med", "ab_std", "log_couleurs"]


def stats(path):
    rgb = np.asarray(Image.open(path).convert("RGB"))
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    n = L.shape[0]
    w = np.hanning(n)[:, None] * np.hanning(n)[None]
    p = np.abs(np.fft.rfft2((L - L.mean()) * w)) ** 2
    r = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    sp = [np.log10(p[(r > a) & (r < b)].mean() + 1e-6) for a, b in ((.01, .03), (.04, .06), (.08, .12), (.17, .23), (.27, .33), (.37, .45))]
    bg = cv2.medianBlur(rgb, 21).astype(np.float32)
    ratio = (rgb / np.maximum(bg, 20)).mean(-1)
    hp = L - cv2.GaussianBlur(L, (0, 0), 2)
    flat = cv2.dilate((ratio < 0.93).astype(np.uint8), np.ones((7, 7))) == 0
    v = hp[flat]
    if flat.sum() > 500:
        a, b, m = hp[:, :-1], hp[:, 1:], flat[:, :-1] & flat[:, 1:]
        noise, corr = v.std(), (a[m] * b[m]).mean() / (v.var() + 1e-6)
    else:
        noise, corr = np.nan, np.nan
    g = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1))
    ch = np.hypot(lab[..., 1], lab[..., 2])
    return sp + [noise, corr, (ratio < .8).mean(), (ratio < .5).mean(), *np.log(np.percentile(g, [50, 90, 99]) + 1),
                 *np.percentile(lab[..., 0], [1, 50, 95]), np.median(ch), ch.std(), np.log(len(np.unique(rgb.reshape(-1, 3), axis=0)))]


def deep(paths):
    import timm
    import torch
    torch.set_num_threads(os.cpu_count())
    net = timm.create_model("resnet18.a1_in1k", pretrained=True, features_only=True).eval()
    mu, sd = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            x = torch.stack([(torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1) / 255 - mu) / sd for p in paths[i:i + 16]])
            F = net(x.float())
            out.append(torch.cat([torch.cat([f.mean((2, 3)), f.std((2, 3))], 1) for f in F[1:4]], 1).numpy())
    return np.concatenate(out)


def kid(a, b):
    """MMD² non biaisée, noyau polynomial de degré 3."""
    k = lambda x, y: (x @ y.T / x.shape[1] + 1) ** 3
    n, m = len(a), len(b)
    A, B = k(a, a), k(b, b)
    return float((A.sum() - np.trace(A)) / n / (n - 1) + (B.sum() - np.trace(B)) / m / (m - 1) - 2 * k(a, b).mean())


def c2st(a, ga, b, gb, seeds=3):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, g = np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[ga, gb]
    acc = []
    for s in range(seeds):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced")).fit(X[tr], y[tr])
            p = m.predict(X[te])
            acc.append(np.mean([(p[y[te] == c] == c).mean() for c in (0, 1) if (y[te] == c).any()]))
    return float(np.mean(acc))


def load(d):
    f = sorted(glob.glob(os.path.join(d, "*.png")))
    return f, np.array([os.path.basename(x).split("__")[0] for x in f])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--syn", nargs="+", required=True, help="NOM=DOSSIER")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sets = {"reel": args.real, **dict(s.split("=", 1) for s in args.syn)}
    F, G, S = {}, {}, {}
    with ProcessPoolExecutor() as ex:
        for k, d in sets.items():
            F[k], G[k] = load(d)
            S[k] = np.array(list(ex.map(stats, F[k], chunksize=4)))
    D = {k: deep(f) for k, f in F.items()}
    mu, sd = D["reel"].mean(0), D["reel"].std(0) + 1e-3
    D = {k: (v - mu) / sd for k, v in D.items()}
    med, iqr = np.nanmedian(S["reel"], 0), np.subtract(*np.nanpercentile(S["reel"], [75, 25], axis=0))
    iqr = np.maximum(iqr, 0.02 * np.abs(med) + 1e-3)
    fill = lambda s: np.where(np.isfinite(s), s, med)
    w = np.unique(G["reel"])
    half = np.isin(G["reel"], w[::2])
    rep = {"plancher_reel_vs_reel": {"n": len(F["reel"]), "KID": kid(D["reel"][half], D["reel"][~half]),
                                     "C2ST_profond": c2st(D["reel"][half], G["reel"][half], D["reel"][~half], G["reel"][~half]),
                                     "C2ST_physique": c2st(fill(S["reel"][half]), G["reel"][half], fill(S["reel"][~half]), G["reel"][~half])}}
    for k in list(sets)[1:]:
        dz = (np.nanmedian(S[k], 0) - med) / iqr
        rep[k] = {"n": len(F[k]), "KID": kid(D["reel"], D[k]), "C2ST_profond": c2st(D["reel"], G["reel"], D[k], G[k]),
                  "C2ST_physique": c2st(fill(S["reel"]), G["reel"], fill(S[k]), G[k]), "ecart_moyen_IQR": float(np.abs(dz).mean()),
                  "ecarts": {n: round(float(z), 2) for n, z in zip(STATS, dz)}}
    for k, r in rep.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
