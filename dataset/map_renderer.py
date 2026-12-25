"""Moteur de rendu : polygones + failles + topographie -> scan réaliste d'une carte géologique imprimée, avec vérité exacte.

Principe : on fabrique les plaques d'impression dans l'ordre où l'imprimeur les a posées (teintes de fond tramées, figurés, fond
topographique bistre, hydrographie, plaque noire de géologie), on les superpose sur du papier selon le modèle d'encre de
`print_model.py`, puis on numérise. La vérité terrain vient des mêmes tableaux que l'encre : la plaque noire n'est jamais
décalée, une limite de la vérité est toujours sous le trait imprimé (ou sous un changement de couleur visible s'il n'y a pas de trait).

Trois familles de cartes :
  detail50k  feuilles détaillées sur fond topographique complet (BRGM 1/50 000, px < 15 m)
  regional   cartes d'état / régionales, topographie allégée (1/100 000 à 1/1 000 000)
  atlas      planches de petite échelle, mers, isobathes, graticule (USGS GMNA 1/5 000 000)

On dessine toujours une marge PAD autour de la tuile puis on recadre : textes, symboles et traits sont coupés par le bord comme
dans une vraie découpe de scan.
"""
import colorsys
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2lab
from skimage.graph import MCP_Geometric
from skimage.measure import find_contours, label as cc_label

import lettering as LT
import print_model as PM
import topo_base as TB

TILE, PAD, SS = 512, 40, 4                 # tuile finale, marge de rendu (px finaux), pixels internes par pixel final
CANVAS = TILE + 2 * PAD                    # côté du canevas en px finaux
N = CANVAS * SS                            # côté du canevas en px internes

INK_CLASSES = ["none", "contact", "coast", "fault", "text", "other_line", "topo"]
PRIORITY = (3, 1, 2, 4, 6, 5)              # carte à une classe : faille > contact > côte > texte > topo > autre trait


def style_for(px_m):
    return "detail50k" if px_m < 15 else ("regional" if px_m < 130 else "atlas")


@lru_cache(maxsize=1)
def palette_bank():
    p = Path(__file__).resolve().parent / "palettes_real.json"
    return json.loads(p.read_text())


# =====================================================================================
#  ÉDITION : tous les choix de fabrication d'une feuille
# =====================================================================================
def edition(rng, style):
    d = style == "detail50k"
    e = dict(style=style)
    e["palette"] = "bank" if rng.random() < (0.93 if d else 0.80) else "legend"
    e["contacts"] = True
    e["c_w"] = float(rng.uniform(1.15, 2.0) if style != "atlas" else rng.uniform(1.0, 1.8))
    e["c_dash"] = float(rng.uniform(0, 0.12) if d else rng.uniform(0, 0.22))   # part de limites « supposées », tiretées
    e["c_none"] = float(rng.uniform(0, 0.05) if rng.random() < 0.85 else rng.uniform(0.7, 1.0))                                  # part de limites sans trait (arrêts de couleur)
    e["f_w"] = float(rng.uniform(2.1, 3.4) if d else rng.uniform(2.0, 3.6))
    e["f_ink"] = "black" if rng.random() < 0.9 else str(rng.choice(["red", "blue"]))
    e["dash"] = (float(rng.uniform(9, 20)), float(rng.uniform(4, 9)))
    e["pattern_p"] = float(rng.uniform(0.04, 0.22) if d else rng.uniform(0.05, 0.30))
    e["label_p"] = float(rng.uniform(0.55, 1.0)) if rng.random() < 0.96 else 0.0
    e["label_font"] = str(rng.choice(["sans", "sansi", "geo", "cond", "sans"] if d else ["sans", "sans", "sans", "geo", "serif"]))
    e["label_size"] = float(rng.uniform(21, 33) if d else rng.uniform(15, 23))
    e["digits"] = str(rng.choice(["flat", "small", "sub"]))
    e["halftone"] = bool(rng.random() < (0.9 if style != "atlas" else 0.25))
    e["lpi"] = float(rng.uniform(1.55, 2.45))                                   # période de trame en px finaux (~120-195 lpi à 300 dpi)
    e["misreg"] = float(rng.gamma(2.0, 0.16)) if rng.random() < 0.9 else float(rng.uniform(0.5, 1.2))
    e["topo"] = bool(rng.random() < {"detail50k": 0.97, "regional": 0.55, "atlas": 0.0}[style])
    e["topo_ink"] = str(rng.choice(["bistre", "bistre", "bistre", "bistre", "sepia", "sepia", "grey"]))
    e["contour_ink"] = str(rng.choice(["orange", "orange", "orange", "orange", "orange", "brown", "bistre"]))
    e["hydro_ink"] = str(rng.choice(["blue", "blue", "blue", "bistre"] if d else ["cyan", "blue", "cyan"]))
    e["topo_dens"] = float(rng.uniform(0.85, 1.0))
    e["contour_dens"] = float(rng.uniform(0.55, 0.95))
    e["topo_gain"] = float(rng.uniform(0.12, 0.30))                            # encrage du fond : grossit traits et lettres
    e["hillshade"] = float(rng.uniform(0.05, 0.16)) if rng.random() < (0.02 if d else 0.08) else 0.0
    e["age"] = float(rng.uniform(0.25, 1.0)) if rng.random() < 0.18 else float(rng.uniform(0, 0.2))
    e["fold"] = bool(rng.random() < 0.05)
    e["quality"] = None
    e["compress"] = 0.0                                                        # > 0 : couleurs d'unités rapprochées
    e["sea"] = [(228, 229, 238), (214, 233, 245), (246, 247, 246), (200, 222, 240), (232, 233, 234)][int(rng.integers(5))]
    return e


# =====================================================================================
#  COULEURS
# =====================================================================================
def _lab(c):
    return rgb2lab(np.clip(np.asarray(c, np.float64), 0, 255)[None] / 255)[0]


def unit_palette(base, uids, e, rng):
    """{uid: RVB imprimé}. base : (K, 3) couleurs de légende théoriques, dans l'ordre de uids."""
    K = len(uids)
    if e.get("palette_rgb"):
        return np.array([e["palette_rgb"].get(u, base[i]) for i, u in enumerate(uids)], np.float32)
    if e["palette"] == "mono":              # piège : une seule couleur, seuls les traits séparent les unités
        c = np.array(colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.12, 0.45), rng.uniform(0.78, 0.95))) * 255
        return np.tile(c, (K, 1)).astype(np.float32)
    if e["palette"] == "random":
        h = (rng.random() + rng.permutation(K) / max(K, 1)) % 1
        return np.array([colorsys.hsv_to_rgb(x, rng.uniform(0.2, 0.6), rng.uniform(0.7, 0.95)) for x in h], np.float32) * 255
    if e["palette"] == "legend":            # charte officielle, éclaircie comme une teinte tramée
        w = rng.uniform(0.15, 0.55)
        c = base * (1 - w) + 246 * w
        return np.clip(c * (1 + rng.normal(0, 0.04, (K, 1))) + rng.normal(0, 4, (K, 3)), 25, 252).astype(np.float32)
    P = palette_bank()["atlas" if e["style"] == "atlas" else "detail50k"]
    pal = np.array(P[int(rng.integers(len(P)))], np.float32)
    if len(pal) > 45:
        pal = pal[rng.choice(len(pal), 45, replace=False)]
    while len(pal) < K:                     # plus d'unités que de couleurs mesurées : variantes voisines, comme les sous-unités
        pal = np.concatenate([pal, np.clip(pal * (1 + rng.normal(0, 0.05, (len(pal), 1))) + rng.normal(0, 7, pal.shape), 30, 252)])
    d = np.linalg.norm(_lab(base)[:, None] - _lab(pal)[None], axis=-1)
    i, j = linear_sum_assignment(d + rng.normal(0, rng.uniform(3, 25), d.shape))
    out = np.empty((K, 3), np.float32)
    out[i] = pal[j]
    return np.clip(out + rng.normal(0, 1.5, out.shape), 25, 253).astype(np.float32)


# =====================================================================================
#  TRACÉ (coordonnées en px internes)
# =====================================================================================
_Q = 4                                     # bits de sous-pixel de cv2


def _pts(xy):
    return np.round(np.clip(np.asarray(xy, np.float64), -3e4, 3e4) * (1 << _Q)).astype(np.int32).reshape(-1, 1, 2)


def line(m, xy, w, v=255, closed=False):
    if len(xy) > 1:
        cv2.polylines(m, [_pts(xy)], closed, int(v), max(1, int(round(w))), cv2.LINE_AA, _Q)


def poly(m, xy, v=255):
    cv2.fillPoly(m, [_pts(xy)], int(v), cv2.LINE_AA, _Q)


def disc(m, x, y, r, v=255, t=-1):
    if -200 < x < m.shape[1] + 200 and -200 < y < m.shape[0] + 200:
        cv2.circle(m, (int(round(x * 16)), int(round(y * 16))), max(1, int(round(r * 16))), int(v), t, cv2.LINE_AA, _Q)


def resample(xy, step):
    xy = np.asarray(xy, np.float64)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    if s[-1] < step:
        return None
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])], 1)


def clip_near(xy, n=N, m=60 * SS):
    xy = np.asarray(xy)
    return xy[:, 0].max() > -m and xy[:, 0].min() < n + m and xy[:, 1].max() > -m and xy[:, 1].min() < n + m


def dashed(m, xy, w, on, off, dots=0, start=0.0):
    """Tirets de longueur `on` séparés de `off` ; dots > 0 : trait mixte (tiret-point)."""
    p = resample(xy, max(1.0, SS / 2))
    if p is None:
        line(m, xy, w)
        return
    st = max(1.0, SS / 2)
    a, b = max(1, int(on / st)), max(1, int(off / st))
    i = int(-start / st)
    while i < len(p):
        q = p[max(i, 0):max(i + a + 1, 0)]
        if len(q) > 1:
            line(m, q, w)
        i += a + b
        for _ in range(dots):
            if 0 <= i < len(p):
                disc(m, *p[i], w * 0.6)
            i += b


# =====================================================================================
#  FIGURÉS
# =====================================================================================
PATTERNS = ["dots"] * 9 + ["mixed", "mixed", "crystals", "crystals", "circles", "lines", "hlines", "dashes",
                           "discs", "plus", "vees", "tri", "bricks", "waves", "worms"]


def pattern(kind, box, rng):
    """Masque du figuré `kind` sur une boîte (y0, x0, y1, x1) du canevas."""
    y0, x0, y1, x1 = box
    h, w = y1 - y0, x1 - x0
    m = np.zeros((h, w), np.uint8)
    s = rng.uniform(9, 20) * SS
    lw = rng.uniform(0.8, 1.35) * SS
    if kind in ("bricks", "vees", "tri", "plus", "discs"):                      # figurés lourds : toujours aérés
        s *= rng.uniform(1.15, 1.6)
    if kind in ("lines", "hlines"):
        a = 0.0 if kind == "hlines" else rng.choice([0.785, -0.785, 1.05, -1.05, 1.571])
        yy, xx = np.arange(h, dtype=np.float32)[:, None] + y0, np.arange(w, dtype=np.float32)[None] + x0
        u = (yy * math.cos(a) + xx * math.sin(a)) % (s * 0.7)
        return (np.clip(lw / 2 + 0.5 - np.abs(u - s * 0.35), 0, 1) * 255).astype(np.uint8)
    r = rng.uniform(0.09, 0.17) * s
    k = rng.uniform(0.22, 0.34) * s
    jit = 0.0 if kind in ("bricks", "discs", "circles") else rng.choice([0.0, 0.0, 0.12, 0.28])
    ang0 = rng.uniform(-0.3, 0.3) if rng.random() < 0.3 else 0.0
    c, sn = math.cos(ang0), math.sin(ang0)
    R = int(math.hypot(h, w) / s / 0.86) // 2 + 2
    for i in range(-R, R + 1):
        for j in range(-R, R + 1):
            u, v = (j + 0.5 * (i & 1)) * s, i * s * 0.86
            x, y = w / 2 + u * c - v * sn, h / 2 + u * sn + v * c
            if not (-s < x < w + s and -s < y < h + s):
                continue
            if jit:
                x, y = x + rng.normal(0, jit * s), y + rng.normal(0, jit * s)
            if kind == "dots":
                disc(m, x, y, r)
            elif kind == "discs":
                disc(m, x, y, r * 1.9)
            elif kind == "circles":
                disc(m, x, y, k, t=max(1, int(lw)))
            elif kind == "mixed":
                disc(m, x, y, r * (2.2 if (i + 3 * j) % 7 == 0 else 0.8))
            elif kind == "plus":
                line(m, [(x - k, y), (x + k, y)], lw)
                line(m, [(x, y - k), (x, y + k)], lw)
            elif kind == "vees":
                line(m, [(x - k, y - k), (x, y + k), (x + k, y - k)], lw)
            elif kind == "tri":
                poly(m, [(x - k, y + k * 0.8), (x + k, y + k * 0.8), (x, y - k)])
            elif kind == "dashes":
                line(m, [(x - k, y), (x + k, y)], lw)
            elif kind == "bricks":
                line(m, [(x - s / 2, y - s * 0.43), (x + s / 2, y - s * 0.43)], lw)
                line(m, [(x, y - s * 0.43), (x, y + s * 0.43)], lw)
            elif kind == "waves":
                t = np.linspace(-1, 1, 9)
                line(m, np.stack([x + t * s * 0.42, y + np.sin(t * np.pi) * s * 0.13], 1), lw)
            elif kind == "crystals":                      # tirets d'orientation quelconque : granites
                a = rng.uniform(0, np.pi)
                line(m, [(x - k * math.cos(a), y - k * math.sin(a)), (x + k * math.cos(a), y + k * math.sin(a))], lw)
            elif kind == "worms":                         # vermiculé : moraines, éboulis
                a, p = rng.uniform(0, 2 * np.pi), [(x, y)]
                for _ in range(5):
                    a += rng.normal(0, 0.9)
                    p.append((p[-1][0] + s * 0.2 * math.cos(a), p[-1][1] + s * 0.2 * math.sin(a)))
                line(m, p, lw * 1.2)
    return m


# =====================================================================================
#  LIMITES D'UNITÉS
# =====================================================================================
def boundary(U):
    b = np.zeros(U.shape, bool)
    b[:, 1:] |= U[:, 1:] != U[:, :-1]
    b[1:, :] |= U[1:, :] != U[:-1, :]
    return b


def _pair_ids(U, b, K):
    """Pour chaque pixel de limite : identifiant de la paire d'unités en contact."""
    ys, xs = np.nonzero(b)
    u = U[ys, xs]
    l, t = U[ys, np.maximum(xs - 1, 0)], U[np.maximum(ys - 1, 0), xs]
    v = np.where(l != u, l, t)
    return ys, xs, np.minimum(u, v).astype(np.int64) * K + np.maximum(u, v)


def _dash_ridge(b, on, off):
    """Efface des intervalles réguliers le long d'un trait de 1 px (distance géodésique depuis une extrémité)."""
    lab, n = ndi.label(b, np.ones((3, 3)))
    keep = b.copy()
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == k
        if m.sum() < 2.2 * (on + off):
            continue
        cost = np.where(m, 1.0, -1.0)
        p = np.argwhere(m)[0]
        d = MCP_Geometric(cost).find_costs([tuple(p)])[0]
        d[~np.isfinite(d)] = -1
        q = np.unravel_index(np.argmax(d), d.shape)
        d = MCP_Geometric(cost).find_costs([tuple(q)])[0]
        d[~np.isfinite(d)] = 0
        keep[sl] &= ~(m & ((d + on / 2) % (on + off) >= on))
    return keep


def line_from_ridge(b, w):
    """Trait d'épaisseur w (px internes) centré sur la limite."""
    if not b.any():
        return np.zeros(b.shape, np.uint8)
    d = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    return (np.clip(w / 2 + 0.5 - d, 0, 1) * 255).astype(np.uint8)


def contact_plates(U, land, col, e, rng):
    """(contacts, côtes, limites réellement sans trait). U : indices compacts, 0 = mer / hors carte."""
    b = boundary(U)
    b[:, 1:] &= land[:, 1:] | land[:, :-1]
    coast = np.zeros_like(b)
    coast[:, 1:] |= land[:, 1:] != land[:, :-1]
    coast[1:, :] |= land[1:, :] != land[:-1, :]
    b &= ~coast
    K = int(U.max()) + 1
    ys, xs, pid = _pair_ids(U, b, K)
    up = np.unique(pid)
    L = _lab(col)                                          # col[k] : couleur imprimée de l'indice k
    dE = np.linalg.norm(L[up // K] - L[up % K], axis=1) if len(up) else np.zeros(0)
    p_none = 1.0 if not e["contacts"] else e["c_none"]
    # Règle de vérité : une limite sans trait doit se voir à la couleur ; sinon le trait est imprimé.
    none = (rng.random(len(up)) < p_none) & (dE > 9.0)
    dash = (rng.random(len(up)) < e["c_dash"]) & ~none
    no = np.isin(pid, up[none])
    b[ys[no], xs[no]] = False
    ds = np.isin(pid, up[dash])
    if ds.any():
        bd = np.zeros_like(b)
        bd[ys[ds], xs[ds]] = True
        b &= ~bd
        b |= _dash_ridge(bd, e["dash"][0] * 0.62 * SS, e["dash"][1] * 0.75 * SS)
    return line_from_ridge(b, e["c_w"] * SS), coast, bool(none.any())


# =====================================================================================
#  FAILLES
# =====================================================================================
def draw_fault(m, xy, kind, concealed, e, rng, side):
    w = e["f_w"] * SS
    if concealed:
        if rng.random() < 0.8:
            dashed(m, xy, w, e["dash"][0] * SS, e["dash"][1] * SS)
        else:
            p = resample(xy, 2.6 * w)
            for q in (p if p is not None else []):
                disc(m, *q, w * 0.55)
    else:
        line(m, xy, w)
    if kind not in ("thrust", "normal"):
        return
    p = resample(xy, SS)
    if p is None:
        return
    gap = int(rng.uniform(16, 30) if kind == "thrust" else rng.uniform(34, 60))
    for i in range(gap // 2, len(p) - 4, gap):
        t = p[min(i + 3, len(p) - 1)] - p[max(i - 3, 0)]
        n = math.hypot(*t) or 1
        t = t / n
        nn = np.array([-t[1], t[0]]) * side
        if kind == "thrust":                              # dents pleines côté chevauchant
            h = w * 1.7
            poly(m, [p[i] - t * h, p[i] + t * h, p[i] + nn * h * 1.6])
        else:                                             # barbule (+ point) côté abaissé
            q = p[i] + nn * w * 2.8
            line(m, [p[i], q], w * 0.55)
            disc(m, *q, w * 0.65)


# =====================================================================================
#  FOND TOPOGRAPHIQUE
# =====================================================================================
class Boxes:
    """Placement sans collision (boîtes en px internes)."""

    def __init__(self):
        self.b = []

    def overlap(self, q):
        if not self.b:
            return 0.0
        B = np.array(self.b)
        iw = np.minimum(B[:, 2], q[2]) - np.maximum(B[:, 0], q[0])
        ih = np.minimum(B[:, 3], q[3]) - np.maximum(B[:, 1], q[1])
        return float((np.clip(iw, 0, None) * np.clip(ih, 0, None)).sum() / max((q[2] - q[0]) * (q[3] - q[1]), 1))

    def add(self, q):
        self.b.append(q)


def _wrap(t):
    if len(t) < 14 or " " not in t.strip() and "-" not in t:
        return [t]
    cuts = [i for i, c in enumerate(t) if c in " -"]
    k = min(cuts, key=lambda i: abs(i - len(t) / 2))
    return [t[:k + 1].strip(), t[k + 1:].strip()] if 2 < k < len(t) - 3 else [t]


def draw_topo(T, to_px, e, rng, px_m, boxes):
    """Plaques 'topo' (planimétrie), 'contour', 'hydro' + liste des textes [(chaîne, boîte)]."""
    M = {k: np.zeros((N, N), np.uint8) for k in ("topo", "contour", "hydro")}
    d50 = e["style"] == "detail50k"
    txt = []
    P = lambda L: [(q,) + tuple(r) for (q, *r) in ((to_px(x[0]), *x[1:]) for x in L) if clip_near(q)]
    # --- courbes : équidistance choisie pour rester lisible
    C = P(T.contours)
    if C and (d50 or rng.random() < 0.7):
        z = np.array([c[1] for c in C])
        inside = lambda q: ((q[1:] > 0) & (q[1:] < N)).all(1)          # longueur réellement dans le canevas
        ln = np.array([(np.hypot(*np.diff(c[0], axis=0).T) * inside(c[0])).sum() for c in C]) / SS
        want = rng.uniform(7.5, 15) if d50 else rng.uniform(8, 16)
        base = next((q for q in (1, 2.5, 5, 10, 20, 25, 50, 100, 200, 500, 1000) if len(np.unique(z)) < 2 or q >= np.diff(np.unique(z)).min() - 1e-6), 10)
        for k in (1, 2, 4, 5, 8, 10, 20, 40):
            eq = base * k
            on = np.abs(z / eq - np.round(z / eq)) < 1e-6
            if on.any() and CANVAS ** 2 / max(ln[on].sum(), 1) >= want:
                break
        w = rng.uniform(0.6, 0.95) * SS
        broken = d50 and rng.random() < 0.25
        for (xy, zz, _), o in zip(C, on):
            if not o:
                continue
            major = round(zz / eq) % 5 == 0
            if broken and not major:
                dashed(M["contour"], xy, w, 6 * SS, 2.5 * SS)
            else:
                line(M["contour"], xy, w * (1.5 if major else 1.0))
            if major and len(xy) > 30 and rng.random() < 0.55:
                i = int(rng.integers(8, len(xy) - 8))
                if 0 < xy[i][0] < N and 0 < xy[i][1] < N:
                    t = xy[i + 5] - xy[i - 5]
                    a = -math.degrees(math.atan2(t[1], t[0]))
                    a = a if rng.random() < 0.7 else a + 180
                    g = LT.word_bitmap(f"{zz:.0f}", "sansi" if rng.random() < .3 else "cond", rng.uniform(13, 16.5) * SS, a)
                    if g is not None:
                        x, y = xy[i]
                        r = max(g.shape) // 2 + SS
                        q = (x - r, y - r, x + r, y + r)
                        if boxes.overlap(q) < 0.05:
                            cv2.circle(M["contour"], (int(x), int(y)), int(r * 0.85), 0, -1)     # la courbe s'interrompt sous la cote
                            txt.append((f"{zz:.0f}", LT.stamp(M["contour"], g, x, y)))
                            boxes.add(q)
    # --- hydrographie
    H = M["hydro"]
    WC = (3.4, 2.6, 2.0, 1.45) if d50 else (2.6, 2.0, 1.4, 1.0)
    for xy, cls, perm in P(T.rivers):
        (line(H, xy, WC[cls] * SS) if perm else dashed(H, xy, WC[cls] * SS, 7 * SS, 3.5 * SS))
    for ring in T.water:
        q = to_px(ring)
        if clip_near(q) and len(q) > 3:
            line(H, q, 1.1 * SS, closed=True)
            tint = np.zeros_like(H)
            poly(tint, q, 70)
            np.maximum(H, tint, out=H)
    m = M["topo"]
    # --- végétation, haies, parcelles
    if d50:
        big, fence, wood_r = [w for w in T.woods if len(w) > 3], rng.uniform(0.5, 1.0), rng.uniform(0.85, 1.3) * SS
        for ring in big:
            q = to_px(ring)
            if clip_near(q) and np.ptp(q[:, 0]) * np.ptp(q[:, 1]) > (55 * SS) ** 2 and rng.random() < 0.5 * e["topo_dens"]:
                q = cv2.approxPolyDP(q.astype(np.float32)[:, None], 3.5 * SS, True)[:, 0]
                r = resample(np.vstack([q, q[:1]]), rng.uniform(5.5, 8.0) * SS)
                for p in (r if r is not None else []):
                    disc(m, *p, wood_r)
        for xy in T.hedges:
            q = to_px(xy)
            if clip_near(q) and len(q) > 1:
                if rng.random() < fence:                      # clôture : trait fin ponctué de poteaux
                    q = cv2.approxPolyDP(q.astype(np.float32)[:, None], 2.0 * SS, False)[:, 0]
                    line(m, q, 0.9 * SS)
                    rr = resample(q, rng.uniform(12, 24) * SS)
                    for p in (rr if rr is not None else []):
                        disc(m, *p, 1.35 * SS)
                else:
                    dashed(m, q, 1.0 * SS, 1.2 * SS, 4 * SS)
    # --- routes : bords communs, l'intérieur reste ouvert aux carrefours
    R = P(T.roads)
    wid = {0: 7.5, 1: 5.6, 2: 4.2} if d50 else {0: 3.6, 1: 2.4, 2: 1.4}
    case = rng.uniform(0.85, 1.2)
    outer, inner = np.zeros_like(m), np.zeros_like(m)
    for xy, cls in R:
        if cls <= 2 and (d50 or cls < 1):
            line(outer, xy, (wid[cls] + case) * SS)
        elif cls <= 2:
            line(m, xy, wid[cls] * SS)
        elif cls == 3:
            (line(m, xy, 1.05 * SS) if rng.random() < 0.6 else dashed(m, xy, 1.05 * SS, 6 * SS, 3 * SS))
        else:
            dashed(m, xy, 1.0 * SS, 3.5 * SS, 2.6 * SS)
    for xy, cls in R:
        if cls <= 2 and (d50 or cls < 1):
            line(inner, xy, (wid[cls] - case) * SS)
    np.maximum(m, np.where(inner > 0, 0, outer).astype(np.uint8), out=m)
    for xy in T.rail:
        q = to_px(xy)
        if clip_near(q):
            line(m, q, 1.5 * SS)
            r = resample(q, 11 * SS)
            for a, b in zip([] if r is None else r[:-1], [] if r is None else r[1:]):
                t = (b - a) / (np.hypot(*(b - a)) + 1e-6)
                nn = np.array([-t[1], t[0]]) * 3.2 * SS
                line(m, [a - nn, a + nn], 1.1 * SS)
    for xy in T.power:
        q = to_px(xy)
        if clip_near(q):
            line(m, q, 0.8 * SS)
            r = resample(q, 60 * SS)
            for p in (r if r is not None else []):
                disc(m, *p, 1.6 * SS)
    # --- talus le long des grands axes, numéros de route
    for xy, cls in R:
        if d50 and cls <= 1 and rng.random() < 0.10:
            r = resample(xy, 3.2 * SS)
            sd = rng.choice([-1, 1])
            for a, b in zip([] if r is None else r[:-1], [] if r is None else r[1:]):
                t = (b - a) / (np.hypot(*(b - a)) + 1e-6)
                nn = np.array([-t[1], t[0]]) * sd * SS
                line(m, [a + nn * 5, a + nn * rng.uniform(8, 11)], 0.8 * SS)
    seen = {}
    for xy, num in P(T.numbers):
        k_in = np.nonzero(((xy > 20 * SS) & (xy < N - 20 * SS)).all(1))[0]
        if len(k_in) < 3 or seen.get(num, 0) >= 2 or rng.random() < 0.6:
            continue
        i = int(k_in[len(k_in) // 2])
        t = xy[min(i + 1, len(xy) - 1)] - xy[max(i - 1, 0)]
        a = -math.degrees(math.atan2(t[1], t[0]))
        a = a - 180 if a > 90 else a + 180 if a < -90 else a
        g = LT.word_bitmap(num, "cond", rng.uniform(18, 22) * (1 if d50 else 0.7) * SS, a)
        t = np.array([-t[1], t[0]]) / (np.hypot(*t) + 1e-6)
        x, y = xy[i] + t * 13 * SS * rng.choice([-1, 1])
        q = (x - g.shape[1] / 2, y - g.shape[0] / 2, x + g.shape[1] / 2, y + g.shape[0] / 2)
        if boxes.overlap(q) < 0.05:
            LT.stamp(m, g, x, y)
            boxes.add(q)
            txt.append((num, q))
            seen[num] = seen.get(num, 0) + 1
    # --- petits symboles : arbres isolés, croix, points géodésiques, vergers
    if d50:
        for _ in range(int(rng.integers(0, 14))):
            x, y = rng.uniform(0, N, 2)
            s0 = rng.random()
            if s0 < 0.55:
                disc(m, x, y, rng.uniform(1.6, 3.0) * SS, t=max(1, int(0.9 * SS)))
            elif s0 < 0.75:
                line(m, [(x - 2.4 * SS, y), (x + 2.4 * SS, y)], SS)
                line(m, [(x, y - 4 * SS), (x, y + 4 * SS)], SS)
            else:
                h = 5.5 * SS
                line(m, [(x - h, y + h * 0.7), (x + h, y + h * 0.7), (x, y - h)], SS, closed=True)
                disc(m, x, y + h * 0.1, 0.8 * SS)
        for _ in range(int(rng.integers(0, 3)) if rng.random() < 0.7 else 0):
            c, a, st = rng.uniform(0, N, 2), rng.uniform(0, 1.5), rng.uniform(5.5, 8) * SS
            t, nn = np.array([math.cos(a), math.sin(a)]) * st, np.array([-math.sin(a), math.cos(a)]) * st
            tree = rng.uniform(0.9, 2.2)
            for i in range(int(rng.integers(3, 9))):
                for j in range(int(rng.integers(5, 14))):
                    disc(m, *(c + i * nn + j * t), tree * SS, t=-1 if tree < 1.4 else SS)
    # --- bâti, grossi comme sur une carte au 1/50 000
    # (généralisation : un bâti sur deux ou trois est gardé, espacé, réduit à un rectangle lisible)
    B, bmin, gap = [], rng.uniform(4.2, 6.2) * SS, rng.uniform(1.4, 2.6) * SS
    for ring in T.buildings:
        q = to_px(ring)
        if clip_near(q, m=20 * SS):
            c, (bw, bh), ba = cv2.minAreaRect(q.astype(np.float32))
            B.append((max(bw, bh), np.array(c), max(bw, bmin * 0.8), max(bh, bmin), ba, q))
    busy = np.zeros((N // SS + 1, N // SS + 1), np.uint8)
    for big, c, bw, bh, ba, q in sorted(B, key=lambda b: -b[0]):
        x, y = (c / SS).astype(int)
        if 0 <= x < busy.shape[1] and 0 <= y < busy.shape[0]:
            if busy[y, x]:
                continue
            cv2.fillPoly(busy, [np.round(cv2.boxPoints((tuple(c), (bw + 2 * gap, bh + 2 * gap), ba)) / SS).astype(np.int32)], 1)
        poly(m, q if big > 14 * SS else cv2.boxPoints((tuple(c), (bw, bh), ba)))
    # --- toponymes
    fam = [("cond", "condm", "timesi"), ("rcond", "rcond", "serifi"), ("semi", "semi", "timesi"), ("cond", "condm", "serifi")][int(rng.integers(4))]
    k = rng.uniform(0.88, 1.12)
    size = {1: 42, 2: 36, 3: 28, 4: 24.5, 5: 23, 6: 21.5} if d50 else {1: 27, 2: 23, 3: 19, 4: 16, 5: 14, 6: 13}
    names = sorted(T.names, key=lambda n: (n[4], n[3] != "town"))
    limit = int(rng.uniform(5, 17)) if d50 else int(rng.uniform(5, 16))
    placed = 0
    for t, X, Y, genre, imp in names:
        if placed >= limit:
            break
        x, y = to_px(np.array([[X, Y]]))[0]
        if not (-60 * SS < x < N + 60 * SS and -40 * SS < y < N + 40 * SS):
            continue
        fs = size[int(np.clip(imp, 1, 6))] * k * SS
        f, dst, deg = fam[1 if imp <= 3 else 0], m, 0.0
        if genre in ("place", "oro"):
            f, fs = fam[2], rng.uniform(21, 27) * (1 if d50 else 0.65) * k * SS
        if genre == "hydro":
            f, dst, fs, deg = "timesi" if fam[2] == "timesi" else "sansi", H, rng.uniform(17, 21) * (1 if d50 else 0.75) * SS, rng.uniform(-50, 50)
        lines = _wrap(t)
        G = [LT.word_bitmap(s, f, fs, deg if len(lines) == 1 else 0.0) for s in lines]
        G = [g for g in G if g is not None]
        if not G:
            continue
        W, Hh = max(g.shape[1] for g in G), sum(g.shape[0] for g in G) + (len(G) - 1) * 0.35 * fs
        best = None
        for _ in range(6):
            ox, oy = rng.normal(0, 0.25 * W + 4 * SS), rng.normal(0, 9 * SS)
            q = (x + ox - W / 2, y + oy - Hh / 2, x + ox + W / 2, y + oy + Hh / 2)
            o = boxes.overlap(q)
            if best is None or o < best[0]:
                best = (o, q)
        if best[0] > 0.12:
            continue
        q, yy = best[1], best[1][1]
        for g in G:
            LT.stamp(dst, g, (q[0] + q[2]) / 2, yy + g.shape[0] / 2)
            yy += g.shape[0] + 0.35 * fs
        boxes.add(q)
        txt.append((t, q))
        placed += 1
    # --- points cotés
    S = [(*to_px(np.array([[a, b]]))[0], z) for a, b, z in T.spots]
    if d50 and len(S) < 4 and C:
        for _ in range(int(rng.integers(5, 16))):
            xy, z, _m = C[int(rng.integers(len(C)))]
            S.append((*(xy[int(rng.integers(len(xy)))] + rng.normal(0, 12 * SS, 2)), z + int(rng.integers(1, 5))))
    for x, y, z in S:
        g = LT.word_bitmap(f"{max(z, 0):.0f}", fam[0], rng.uniform(17.5, 20.5) * (1 if d50 else 0.8) * SS)
        q = (x + 3 * SS, y - g.shape[0] / 2, x + 3 * SS + g.shape[1], y + g.shape[0] / 2)
        if boxes.overlap(q) < 0.05:
            disc(m, x, y, 1.3 * SS)
            LT.stamp(m, g, (q[0] + q[2]) / 2, y)
            boxes.add(q)
            txt.append((f"{max(z, 0):.0f}", q))
    # --- limites administratives, quadrillage
    if rng.random() < (0.25 if d50 else 0.35):
        xy = random_curve(rng, 0.05)
        dashed(m, xy, 1.3 * SS, 9 * SS, 4 * SS, dots=int(rng.integers(1, 3)))
    if rng.random() < 0.10:
        st = rng.uniform(150, 400) * SS
        for g in np.arange(rng.uniform(0, st), N, st):
            line(m, [(g, 0), (g, N)], 0.8 * SS)
            line(m, [(0, g), (N, g)], 0.8 * SS)
    return M, txt


def random_curve(rng, wiggle=0.12, step=6 * SS):
    side, p = rng.integers(4), rng.uniform(0, N)
    x, y, a = [(p, 0, np.pi / 2), (N, p, np.pi), (p, N, -np.pi / 2), (0, p, 0)][side]
    a += rng.uniform(-0.7, 0.7)
    out, da = [(x, y)], 0.0
    for _ in range(4 * N // step):
        da = 0.85 * da + rng.normal(0, wiggle)
        a += da * 0.3
        x, y = x + step * np.cos(a), y + step * np.sin(a)
        out.append((x, y))
        if not (-20 < x < N + 20 and -20 < y < N + 20):
            break
    return np.array(out)


# =====================================================================================
#  PLAQUE NOIRE : notations, pendages, sondages
# =====================================================================================
def place_labels(Uf, codes, e, rng, txt_m, lead_m, boxes, texts):
    """Notations au cœur des polygones, répétées dans les grands, avec trait de rappel pour les petits."""
    lab = cc_label(Uf, background=0, connectivity=1)
    n = int(lab.max())
    if not n or e["label_p"] <= 0:
        return
    bd = boundary(lab)
    bd[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    bd[:-1, :] |= lab[1:, :] != lab[:-1, :]
    # distance à la limite la plus proche ENTRE polygones (et non à la mer)
    dist = cv2.distanceTransform(((lab > 0) & ~bd).astype(np.uint8), cv2.DIST_L2, 5)
    mine = Boxes()
    every = rng.uniform(230, 480)
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        if rng.random() > e["label_p"]:
            continue
        M = lab[sl] == k
        D = np.where(M, dist[sl], 0)
        code = re.sub(r"\(.*?\)", "", str(codes.get(int(Uf[sl][M][0]), ""))).strip().rstrip("*")[:9]      # « j5-7(2) » : le (2) n'est jamais imprimé
        if not code or code.lower() in ("nan", "?", "none"):
            continue
        area, oy, ox = int(M.sum()), sl[0].start, sl[1].start
        for _ in range(1 + int(area / every ** 2)):
            fs = e["label_size"] * rng.uniform(0.9, 1.1) * SS
            g = LT.code_bitmap(code, e["label_font"], fs, e["digits"])
            if g is None or D.max() < 1.5:
                break
            hh, hw = g.shape[0] / 2 / SS, g.shape[1] / 2 / SS
            inside = D.max() > hh * 1.25
            if inside:
                cand = np.argwhere(D >= max(hh * 1.2, min(hw, 0.75 * D.max())))
                cand = cand[rng.choice(len(cand), min(12, len(cand)), replace=False)]
                target, shift = None, np.zeros(2)
            else:
                r = rng.random()
                py, px = np.unravel_index(np.argmax(D), D.shape)
                cand = np.array([[py, px]])
                target = (px + ox, py + oy)
                if r < 0.40 and area > 60:
                    a, L = rng.uniform(0, 2 * np.pi), rng.uniform(16, 48) + hw * 0.6
                    shift = np.array([math.sin(a) * L, math.cos(a) * L])
                elif r < 0.65 and area > 150:
                    shift, target = rng.normal(0, 3, 2), None
                else:
                    break
            best = None
            for c in cand:
                y, x = (c + shift + [oy + 0.5, ox + 0.5]) * SS
                q = (x - hw * SS - 4, y - hh * SS - 4, x + hw * SS + 4, y + hh * SS + 4)
                if mine.overlap(q) > 0:
                    continue
                s = boxes.overlap(q)
                if best is None or s < best[0]:
                    best = (s, x, y, q)
            if best is None:
                break
            _, x, y, q = best
            if target is not None:
                tx, ty = (target[0] + 0.5) * SS, (target[1] + 0.5) * SS
                line(lead_m, [(tx, ty), (min(max(tx, q[0]), q[2]), min(max(ty, q[1]), q[3]))], 1.2 * SS)
            LT.stamp(txt_m, g, x, y)
            mine.add(q)
            boxes.add(q)
            py, px = (target[1] - oy, target[0] - ox) if target is not None else (y / SS - oy, x / SS - ox)
            texts.append(("u", code, q, ((px + ox) * SS, (py + oy) * SS)))
            yy, xx = np.ogrid[:D.shape[0], :D.shape[1]]
            D = np.where((yy - py) ** 2 + (xx - px) ** 2 < (every * 0.8) ** 2, 0, D)
            if target is not None:
                break
    boxes.b += mine.b


def draw_points(pts, m, e, rng, boxes, texts):
    """Pendages, foliations, sondages, carrières. pts : [(x, y, genre, azimut°, pendage)] en px internes."""
    f = "cond" if rng.random() < 0.6 else "sans"
    fs = rng.uniform(14, 18) * SS
    k = rng.uniform(0.85, 1.15)
    for x, y, kind, az, dip in pts:
        if not (-20 * SS < x < N + 20 * SS and -20 * SS < y < N + 20 * SS):
            continue
        t = np.array([math.sin(math.radians(az)), -math.cos(math.radians(az))])
        nn = np.array([-t[1], t[0]])
        p, lab = np.array([x, y]), None
        if kind in ("dip", "foliation", "vertical", "horizontal"):
            L = 10.5 * k * SS
            line(m, [p - t * L, p + t * L], 1.7 * SS)
            if kind == "vertical":
                line(m, [p - nn * L * 0.4, p + nn * L * 0.4], 1.7 * SS)
            elif kind == "horizontal":
                line(m, [p - nn * L, p + nn * L], 1.7 * SS)
            else:
                if kind == "foliation":
                    poly(m, [p - t * L * 0.4, p + t * L * 0.4, p + nn * L * 0.55])
                else:
                    line(m, [p, p + nn * L * 0.5], 1.7 * SS)
                if 0 < dip <= 90:
                    lab = (f"{int(dip)}", p + nn * L * 1.25 + t * L * 0.3)
        elif kind == "borehole":
            disc(m, x, y, 2.6 * SS)
            if rng.random() < 0.5:
                disc(m, x, y, 5 * SS, t=max(1, int(1.2 * SS)))
            lab = (f"{rng.integers(1, 9)}-{rng.integers(1, 150)}", p + np.array([4, 13]) * SS)
        elif kind == "quarry":
            a = 5 * SS
            line(m, [p + [-a, -a], p + [a, a]], 1.6 * SS)
            line(m, [p + [-a, a], p + [a, -a]], 1.6 * SS)
        elif kind == "ring":
            disc(m, x, y, 4.2 * SS, t=max(1, int(1.3 * SS)))
        if lab is not None:
            g = LT.word_bitmap(lab[0], f, fs)
            q = (lab[1][0] - g.shape[1] / 2, lab[1][1] - g.shape[0] / 2, lab[1][0] + g.shape[1] / 2, lab[1][1] + g.shape[0] / 2)
            if boxes.overlap(q) < 0.25:
                LT.stamp(m, g, *lab[1])
                boxes.add(q)
                texts.append(("o", lab[0], q, None))


def random_points(rng, style):
    """Mesures structurales inventées quand la source n'en a pas : direction régionale cohérente, pendage bruité."""
    if rng.random() > (0.65 if style == "detail50k" else 0.25):
        return []
    az0, spread, out = rng.uniform(0, 180), rng.uniform(8, 35), []
    main = str(rng.choice(["dip", "dip", "foliation"]))
    for _ in range(int(rng.integers(1, 13))):
        k = main if rng.random() < 0.85 else str(rng.choice(["vertical", "horizontal"]))
        out.append((*rng.uniform(0, N, 2), k, az0 + rng.normal(0, spread) + 180 * (rng.random() < 0.3), int(rng.integers(1, 18)) * 5))
    for _ in range(int(rng.integers(0, 4))):
        out.append((*rng.uniform(0, N, 2), str(rng.choice(["borehole", "quarry", "ring"])), 0, 0))
    return out


# =====================================================================================
#  HABILLAGE PETITE ÉCHELLE : mer, isobathes, graticule, frontières, villes
# =====================================================================================
SEA_WORDS = ["PACIFIC OCEAN", "ATLANTIC OCEAN", "GULF", "BAY", "BASIN", "STRAIT", "INDIAN OCEAN", "CORAL SEA", "MER", "GOLFE",
             "SOUND", "CHANNEL", "TROUGH", "ABYSSAL PLAIN", "SEAMOUNTS", "RIDGE", "FRACTURE ZONE"]
LAND_WORDS = ["MOUNTAINS", "PLATEAU", "RANGE", "BASIN", "SHIELD", "PLAIN", "DESERT", "VALLEY", "HIGHLANDS", "MASSIF"]


def small_scale(land, e, rng, plates, boxes, texts, lang):
    """Remplit plates : 'blue_line', 'blue_text', 'line' (graticule, frontières), 'name' (textes noirs ou bruns)."""
    sea = 1 - land.mean()
    if sea > 0.08 and rng.random() < 0.8:                 # isobathes : parallèles à la côte, déformées
        s = SS * 4
        d = cv2.distanceTransform((~land[::s, ::s]).astype(np.uint8), cv2.DIST_L2, 5) if land.any() else np.zeros((N // s, N // s), np.float32)
        f = np.sqrt(d) + rng.uniform(0.5, 1.6) * PM.fractal_noise(*d.shape, rng, (14, 40))
        out = ~land[::s, ::s]
        for lev in np.quantile(f[out], np.sort(rng.uniform(0.1, 0.92, rng.integers(2, 7)))):
            dash = rng.random() < 0.15
            for c in find_contours(np.where(out, f, np.nan), lev):
                if len(c) > 14:
                    xy = c[:, ::-1] * s
                    dashed(plates["blue_line"], xy, 1.2 * SS, 14 * SS, 6 * SS) if dash else line(plates["blue_line"], xy, 1.25 * SS)
                    if len(c) > 60 and rng.random() < 0.25:
                        i = int(rng.integers(10, len(c) - 10))
                        t = xy[i + 6] - xy[i - 6]
                        g = LT.word_bitmap(str(int(rng.integers(1, 55)) * 100), "sans", 19 * SS, -math.degrees(math.atan2(t[1], t[0])))
                        cv2.circle(plates["blue_line"], (int(xy[i][0]), int(xy[i][1])), max(g.shape) // 2, 0, -1)
                        q = LT.stamp(plates["blue_text"], g, *xy[i])
                        texts.append(("o", "", q, None))
                        boxes.add(q)
    big = rng.random()
    if (sea > 0.25 and big < 0.6) or big < 0.14:
        m = (~land if sea > 0.25 else land)[::16, ::16]
        ys, xs = np.nonzero(m)
        if len(ys):
            k = int(rng.integers(len(ys)))
            w = str(rng.choice(SEA_WORDS if sea > 0.25 else LAND_WORDS))
            q = LT.spaced_text(plates["name" if rng.random() < 0.6 else "blue_text"], w, str(rng.choice(["timesi", "serifi", "sans"])),
                               rng.uniform(24, 44) * SS, xs[k] * 16, ys[k] * 16, rng.uniform(-80, 80), rng.uniform(4, 34) * SS, rng.uniform(-0.6, 0.6))
            if q:
                texts.append(("o", w, q, None))
                boxes.add(q)
    for _ in range(int(rng.choice([0, 0, 1, 1, 2]))):     # graticule
        a, b = rng.uniform(0, N, 2)
        p = [(a, 0), (b, N)] if rng.random() < 0.5 else [(0, a), (N, b)]
        line(plates["line"], p, rng.uniform(0.9, 1.5) * SS)
        if rng.random() < 0.4:
            t = rng.uniform(0.1, 0.9)
            c = np.array(p[0]) * (1 - t) + np.array(p[1]) * t + 9 * SS
            g = LT.word_bitmap(f"{rng.integers(0, 180)}°", "sans", rng.uniform(17, 26) * SS)
            q = LT.stamp(plates["name"], g, *c)
            texts.append(("o", "", q, None))
            boxes.add(q)
    if rng.random() < 0.3:                                # frontière
        dashed(plates["line"], random_curve(rng, 0.06), rng.uniform(1.4, 2.4) * SS, rng.uniform(8, 18) * SS, 5 * SS, dots=int(rng.integers(0, 3)))
    for _ in range(int(rng.integers(0, 4))):              # villes
        x, y = rng.uniform(0, N, 2)
        disc(plates["name"], x, y, 2.4 * SS, t=-1 if rng.random() < 0.5 else SS)
        g = LT.word_bitmap(LT.place_name(rng, lang), str(rng.choice(["sans", "cond", "sansi"])), rng.uniform(13, 19) * SS)
        q = (x + 5 * SS, y - g.shape[0], x + 5 * SS + g.shape[1], y)
        if boxes.overlap(q) < 0.05:
            LT.stamp(plates["name"], g, (q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
            boxes.add(q)
            texts.append(("o", "", q, None))


# =====================================================================================
#  RENDU
# =====================================================================================
def render(U, lines, base_rgb, codes, pref, rng, px_m, overrides=None, layers=False, topo=None, points=None, lang="en",
           world=None):
    """U : uid (N x N, px internes, marge comprise, 0 = mer / hors carte).
    lines : [(xs, ys, genre, supposée)] en px internes ; base_rgb / codes / pref : {uid: couleur, notation, figuré préféré}.
    topo : topo_base.Topo, avec world = (x0, y1) du coin haut-gauche du canevas (mètres). points : voir draw_points.
    Retourne (rgb TILE x TILE uint8, édition). layers=True ajoute '_plate' (même feuille sans encre au trait), '_ink' (une classe par
    pixel) et '_ink7' (7 masques binaires, cumulables) ; '_texts' est toujours présent."""
    overrides = dict(overrides or {})
    style = overrides.pop("style", None) or style_for(px_m)
    e = edition(rng, style)
    e.update(overrides)
    if e["palette"] == "mono":
        e["contacts"], e["c_none"] = True, 0.0
    seeds = {k: np.random.default_rng(int(rng.integers(1 << 31))) for k in ("col", "pat", "line", "topo", "text", "press", "scan", "paper")}
    # --- unités compactes
    uids = [int(u) for u in np.unique(U) if u > 0]
    lut = np.zeros(int(U.max()) + 1, np.int32)
    lut[uids] = np.arange(1, len(uids) + 1)
    V = lut[U]
    land = V > 0
    base = np.array([base_rgb[u] for u in uids], np.float32).reshape(-1, 3)
    col = unit_palette(base, uids, e, seeds["col"]) if uids else np.zeros((0, 3), np.float32)
    if e["compress"] > 0 and len(col):
        col = col * (1 - e["compress"]) + np.median(col, 0) * e["compress"]
    col = np.vstack([np.array(e["sea"], np.float32)[None], col])

    # --- 1. papier et teintes de fond tramées
    r = seeds["press"]
    st = PM.scan_settings(seeds["scan"], style, e["quality"])
    paper, tint = PM.paper_sheet(N, N, seeds["paper"], SS, age=e["age"])
    target = np.minimum(PM.unscan(col, st), 255 * tint)                  # une teinte imprimée n'est jamais plus claire que le papier
    a, res = PM.separate_cmy(target, tint)
    shift = [r.normal(0, e["misreg"], 2) * SS if e["contacts"] and e["palette"] != "mono" else np.zeros(2) for _ in range(3)]
    shift = [np.clip(s, -1.4 * SS, 1.4 * SS) for s in shift]
    knock = np.zeros((N, N), np.uint8)
    pats = {}                                             # encre -> masque des figurés
    R = seeds["pat"]
    objs = ndi.find_objects(V)
    for i, u in enumerate(uids):
        pf = pref.get(u) if pref else None
        p = e["pattern_p"] * (1.7 if pf else 1.0)
        rr = np.random.default_rng(int(R.integers(1 << 31)))
        if objs[i] is None:
            continue
        if e["pattern_p"] < 0.5 and (V[objs[i]] == i + 1).mean() < 0.25:      # alluvions en ruban : presque toujours unies
            p *= 0.25
        if e["pattern_p"] < 1 and rr.random() > p:
            continue
        kind = {"v": "vees", "cross": "plus", "dots": "dots"}.get(pf) if (pf and rr.random() < 0.55) else str(rr.choice(PATTERNS))
        if pf == "cross" and rr.random() < 0.6:
            kind = "crystals"
        sl = objs[i]
        g = pattern(kind, (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop), rr)
        g[V[sl] != i + 1] = 0
        L = float(col[i + 1].mean())
        if kind in ("dots", "discs", "circles", "crystals") and L < 235 and rr.random() < 0.40:
            np.maximum(knock[sl], g, out=knock[sl])       # figuré réservé en blanc dans la teinte
            continue
        ink = str(rr.choice(["red", "blue", "bistre", "brown", "black", "magenta", "violet", "green", "orange"],
                            p=[.20, .19, .17, .13, .08, .07, .06, .05, .05]))
        m = pats.setdefault(ink, np.zeros((N, N), np.uint8))
        np.maximum(m[sl], g, out=m[sl])
    refl = paper.copy()
    knockf = 1 - cv2.GaussianBlur(knock.astype(np.float32) / 255, (0, 0), 0.25 * SS) if knock.any() else None
    ang = np.radians(r.permutation([15.0, 75.0, 45.0])) + r.normal(0, 0.03)
    for k in range(3):
        c = a[:, k][V]
        c = c * (1 + 0.03 * PM.fractal_noise(N, N, r, (30 * SS, 90 * SS)))
        if knockf is not None:
            c = c * knockf
        if e["halftone"]:
            c = PM.halftone(c, e["lpi"] * SS, ang[k], tuple(r.uniform(0, 6.28, 2)))
        c = PM.shift_plate(c, *shift[k])
        refl *= 1 - c[..., None] * (1 - PM.CMY[k])
    refl *= res[V]
    mis = r.normal(0, e["misreg"] * 0.8, 2) * SS
    for ink, m in pats.items():
        c = PM.shift_plate(PM.press_line(m, r, SS), *mis)
        refl *= 1 - c[..., None] * (1 - PM.ink_rgb(ink, r))
    # --- estompage du relief
    if e["hillshade"] > 0:
        hr = seeds["paper"]
        z = TB.fractal_dem(200, hr, 1.0)
        z = cv2.resize(cv2.GaussianBlur(z, (0, 0), 1.0), (N, N), interpolation=cv2.INTER_CUBIC)
        gy, gx = np.gradient(z)
        sh = (gx + gy) / (np.percentile(np.abs(gx + gy), 95) + 1e-9)
        refl *= (1 - e["hillshade"] * np.clip(sh + 0.5, 0, 2.2))[..., None]
    plate = refl.copy() if layers else None

    # --- 2. fond topographique
    boxes, texts = Boxes(), []
    cls = {}                                              # classe d'encre -> liste de couvertures (px internes)
    if topo is not None and e["topo"]:
        m_px = px_m / SS
        x0, y1 = world
        to_px = lambda xy: np.stack([(xy[:, 0] - x0) / m_px, (y1 - xy[:, 1]) / m_px], 1)
        T, names = draw_topo(topo, to_px, e, seeds["topo"], px_m, boxes)
        texts += [("o", s, q, None) for s, q in names]
        inks = {"topo": e["topo_ink"], "contour": e["contour_ink"], "hydro": e["hydro_ink"]}
        mt = r.normal(0, e["misreg"], (2, 2)) * SS
        for k, m in T.items():
            c = PM.press_line(m, r, SS, gain=e["topo_gain"]) * e["topo_dens"] * (e["contour_dens"] if k == "contour" else 1)
            c = PM.shift_plate(c, *(mt[1] if k == "hydro" else mt[0]))
            refl *= 1 - c[..., None] * (1 - PM.ink_rgb(inks[k], r))
            cls.setdefault(6, []).append(c)
    # --- 3. habillage petite échelle
    if style != "detail50k":
        plates = {k: np.zeros((N, N), np.uint8) for k in ("blue_line", "blue_text", "line", "name")}
        small_scale(land, e, seeds["topo"], plates, boxes, texts, lang)
        if topo is not None and not e["topo"] and seeds["topo"].random() < 0.75:      # rivières seules
            m_px = px_m / SS
            for xy, c, _ in topo.rivers:
                q = np.stack([(xy[:, 0] - world[0]) / m_px, (world[1] - xy[:, 1]) / m_px], 1)
                if c <= 2 and clip_near(q):
                    line(plates["blue_line"], q, (1.9 if c < 2 else 1.2) * SS)
        for k, m in plates.items():
            if m.any():
                c = PM.shift_plate(PM.press_line(m, r, SS), *(r.normal(0, e["misreg"] * 0.6, 2) * SS))
                ink = {"blue_line": e["hydro_ink"] if e["hydro_ink"] != "bistre" else "cyan", "blue_text": "cyan",
                       "line": str(seeds["topo"].choice(["black", "black", "magenta", "violet"])), "name": "black"}[k]
                ink = PM.ink_rgb(ink, r)
                if style == "atlas" and k.startswith("blue"):              # planche numérique : le bleu est réservé, pas surimprimé
                    refl = refl * (1 - c[..., None]) + c[..., None] * ink
                else:
                    refl *= 1 - c[..., None] * (1 - ink)
                cls.setdefault(4 if k in ("blue_text", "name") else 5, []).append(c)

    # --- 4. plaque noire : référence géométrique, jamais décalée
    q = seeds["line"]
    contact, coast, e["_bare"] = contact_plates(V, land, target, e, q)
    fault = np.zeros((N, N), np.uint8)
    for xs, ys, kind, conc in lines:
        s = np.random.default_rng(int(abs(float(xs[0])) * 97 + abs(float(ys[0])) * 31) % (1 << 31))
        if kind == "generic" and s.random() < 0.10:
            kind = str(s.choice(["thrust", "normal"]))
        draw_fault(fault, np.stack([xs, ys], 1), kind, conc, e, s, 1 if s.random() < 0.5 else -1)
    txt, lead = np.zeros((N, N), np.uint8), np.zeros((N, N), np.uint8)
    Uf = U[SS // 2::SS, SS // 2::SS]
    pts = points if points is not None else random_points(seeds["text"], style)
    draw_points(pts, txt, e, seeds["text"], boxes, texts)
    place_labels(Uf, codes, e, seeds["text"], txt, lead, boxes, texts)
    np.maximum(txt, lead, out=txt)
    black = PM.ink_rgb("black", r)
    coast_m = None
    if coast.any():
        coast_m = line_from_ridge(coast, q.uniform(1.2, 2.2) * SS)
    for c_id, m, ink in ((1, contact, black), (2, coast_m, black if style == "detail50k" else PM.ink_rgb("blue", r)),
                         (3, fault, black if e["f_ink"] == "black" else PM.ink_rgb(e["f_ink"], r)), (4, txt, black)):
        if m is None or not m.any():
            continue
        c = PM.press_line(m, r, SS, gain=0.02)
        refl *= 1 - c[..., None] * (1 - ink)
        cls.setdefault(c_id, []).append(c)

    # --- 5. état de la feuille et scanner
    outs = [refl] + ([plate] if layers else [])
    if e["fold"]:
        light, wear = PM.fold_field(N, N, seeds["paper"], SS)
        outs = [(x * (1 - wear[..., None]) + paper * wear[..., None]) * light for x in outs]
    crop = slice(PAD, PAD + TILE)
    ims = [np.ascontiguousarray(PM.scan(x.astype(np.float32), SS, st)[crop, crop]) for x in outs]

    ed = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in e.items() if k != "palette_rgb"}
    ed.update({f"scan_{k}": (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in st.items() if k != "seed"})
    ed["topo_source"] = topo.origin if (topo is not None and e["topo"]) else "none"
    rec = []
    for k, s, b, t in texts:                              # px internes du canevas -> px de la tuile
        bb = [round(float(v) / SS - PAD, 1) for v in b]
        if bb[2] <= 0 or bb[3] <= 0 or bb[0] >= TILE or bb[1] >= TILE:
            continue
        cut = bb[0] < 0 or bb[1] < 0 or bb[2] > TILE or bb[3] > TILE
        d = {"k": k, "b": bb, "s": s}
        if cut:                                           # texte coupé par le bord : lisible en partie seulement
            d["cut"] = True
        if t is not None:
            d["t"] = [round(float(v) / SS - PAD, 1) for v in t]
        rec.append(d)
    ed["_texts"] = rec
    if layers:
        ink7 = np.zeros((7, TILE, TILE), np.uint8)
        for c_id, L in cls.items():
            m = np.maximum.reduce(L) if len(L) > 1 else L[0]
            ink7[c_id] = cv2.resize(m, (CANVAS, CANVAS), interpolation=cv2.INTER_AREA)[crop, crop] > 0.30
        ink7[0] = ink7[1:].max(0) == 0
        one = np.zeros((TILE, TILE), np.uint8)
        for c_id in reversed(PRIORITY):
            one[ink7[c_id] > 0] = c_id
        ed["_plate"], ed["_ink"], ed["_ink7"] = ims[1], one, ink7
    return ims[0], ed
