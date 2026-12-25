"""Modèle physique « impression offset -> papier -> scanner ».

Une carte géologique n'est pas une image RVB peinte : c'est une pile d'ENCRES translucides posées sur du papier, puis
numérisée. Chaque encre i a une couverture c_i(x, y) dans [0, 1] et une transmittance t_i (RVB) ; la réflectance vaut

        R = papier * prod_i (1 - c_i * (1 - t_i))

Une courbe de niveau bistre imprimée sur du vert est donc VERT FONCÉ, jamais bistre : c'est ce qui manquait à l'ancien
rendu, qui recouvrait les couleurs au lieu de les superposer.

Les constantes (encres, flou, accentuation, bruit) ont été mesurées sur de vrais scans BRGM 1/50 000 des départements
029 et 074. Le département 014 (test gelé) n'a pas servi au réglage.

Tout le calcul se fait à SS pixels internes par pixel final. Les repères de recalage portent sur les plaques de couleur et de
topographie : la plaque noire (contacts, failles) sert de référence et reste alignée au pixel sur la vérité terrain.
"""
import io

import cv2
import numpy as np
from PIL import Image

# Transmittance RVB des encres en aplat. Les traits fins paraissent plus clairs après le flou du scanner.
INKS = {
    "black": (0.20, 0.13, 0.13),
    "bistre": (0.52, 0.31, 0.27),
    "sepia": (0.36, 0.22, 0.21),                       # brun presque noir des coupures récentes
    "grey": (0.40, 0.38, 0.39),
    "orange": (0.80, 0.52, 0.36),
    "blue": (0.32, 0.31, 0.64),
    "cyan": (0.30, 0.72, 0.90),
    "red": (0.86, 0.20, 0.28),
    "magenta": (0.80, 0.12, 0.45),
    "green": (0.30, 0.55, 0.35),
    "brown": (0.66, 0.36, 0.16),
    "violet": (0.55, 0.40, 0.68),
}
# Primaires des teintes de fond (cyan, magenta, jaune offset, impuretés comprises).
CMY = np.array([(0.18, 0.60, 0.80), (0.82, 0.20, 0.42), (0.98, 0.87, 0.16)], np.float32)


def ink_rgb(name, rng, jitter=0.05):
    """Transmittance d'une encre, avec la variabilité d'une feuille à l'autre."""
    t = np.array(INKS[name], np.float32)
    return np.clip(t * (1 + rng.normal(0, jitter)) + rng.normal(0, jitter * 0.4, 3), 0.04, 0.97).astype(np.float32)


# ------------------------------------------------------------------ bruits
def fractal_noise(h, w, rng, scales=(2, 8, 32), weights=None):
    """Bruit multi-échelle centré, écart-type 1."""
    weights = weights or [1.0] * len(scales)
    k = 2 if min(scales) >= 3 and min(h, w) > 600 else 1          # les bruits lisses se calculent en demi-résolution
    H, W, out = (h + k - 1) // k, (w + k - 1) // k, 0
    for s, a in zip(scales, weights):
        n = rng.standard_normal((int(h / s) + 3, int(w / s) + 3), dtype=np.float32)
        out = out + a * cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
    q = out[::3, ::3]
    out = (out - float(q.mean())) / (float(q.std()) + 1e-6)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR) if k > 1 else out


# ------------------------------------------------------------------ teintes de fond : séparation CMJ + trame
def separate_cmy(rgb, paper):
    """Couvertures (N, 3) de cyan, magenta, jaune qui reproduisent `rgb` (N, 3, 0..255) sur ce papier, et le résidu
    multiplicatif (N, 3) des couleurs hors gamme (encre d'accompagnement), pour que la couleur moyenne reste exacte."""
    T = np.clip(np.asarray(rgb, np.float32) / 255 / paper, 0.02, 1.0)
    D = -np.log(T)
    K = -np.log(CMY)                                # densités des primaires
    a = np.clip(D @ np.linalg.inv(K), 0, 1)
    for _ in range(25):                             # moindres carrés projetés sur le vrai modèle produit
        f = 1 - a[:, :, None] * (1 - CMY[None])     # N, encre, canal
        P = f.prod(1)
        J = -(1 - CMY[None]) * (P[:, None] / f)
        r = (P - T)[:, None]
        g = (J * r).sum(-1)
        H = (J ** 2).sum(-1) + 0.05
        a = np.clip(a - 0.6 * g / H, 0, 1)
    P = (1 - a[:, :, None] * (1 - CMY[None])).prod(1)
    return a.astype(np.float32), (T / np.maximum(P, 1e-3)).astype(np.float32)


_LUT_N = 1024


def _screen_quantiles():
    u = (np.arange(400) + 0.5) / 400 * 2 * np.pi
    s = (np.cos(u)[:, None] + np.cos(u)[None]) / 4 + 0.5
    return np.quantile(s, np.linspace(0, 1, _LUT_N)).astype(np.float32)


_SCREEN_Q = _screen_quantiles()


def halftone(cov, period, angle, phase=(0.0, 0.0), soft=0.10, origin=(0, 0)):
    """Couverture moyenne `cov` -> points de trame d'une plaque. La moyenne locale reste égale à `cov`."""
    h, w = cov.shape
    c, s = np.cos(angle), np.sin(angle)
    x = np.arange(w, dtype=np.float32) + origin[1]
    y = np.arange(h, dtype=np.float32) + origin[0]
    k = 2 * np.pi / period
    # cos(a) + cos(b) avec a = k(xc + ys), b = k(-xs + yc) : produits séparables, donc très rapides
    ax, ay = np.exp(1j * (k * c * x + phase[0])).astype(np.complex64), np.exp(1j * k * s * y).astype(np.complex64)
    bx, by = np.exp(1j * (-k * s * x + phase[1])).astype(np.complex64), np.exp(1j * k * c * y).astype(np.complex64)
    f = (np.outer(ay, ax).real + np.outer(by, bx).real) * 0.25 + 0.5
    thr = _SCREEN_Q[np.clip((1 - cov) * (_LUT_N - 1), 0, _LUT_N - 1).astype(np.int32)]
    dots = np.clip((f - thr) / soft + 0.5, 0, 1)
    return np.where(cov < 0.01, 0, np.where(cov > 0.985, 1, dots)).astype(np.float32)


# ------------------------------------------------------------------ traits
def press_line(mask, rng, ss, gain=0.0, rough=0.10, mottle=0.06):
    """Un masque d'encre idéal (uint8 0..255) -> encre posée : bavure (gain de point), bords irréguliers, charge inégale."""
    m = mask.astype(np.float32) / 255
    if not m.any():
        return m
    h, w = m.shape
    m = cv2.GaussianBlur(m, (0, 0), 0.22 * ss)
    if rough > 0:
        m = m + rough * fractal_noise(h, w, rng, (0.45 * ss, 1.4 * ss)) * (4 * m * (1 - m))
    m = np.clip((m - (0.5 - gain)) * 3.2 + 0.5, 0, 1)
    if mottle > 0:
        m = m * np.clip(1 - mottle * np.abs(fractal_noise(h, w, rng, (3 * ss, 12 * ss))), 0.6, 1)
    return m


def shift_plate(m, dx, dy):
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return m
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(m, M, (m.shape[1], m.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ scanner
def scan_settings(rng, style="detail50k", quality=None):
    """Réglages d'une session de scan. quality : 'good' (archives BRGM / USGS), 'poor' (vieux PDF, photocopieur)."""
    q = quality or ("poor" if rng.random() < 0.08 else "good")
    s = dict(quality=q)
    if style == "atlas":                                    # planche numérique propre, comme GMNA
        s.update(sigma=rng.uniform(0.42, 0.75), usm=rng.uniform(0.0, 0.35), noise=rng.uniform(0.3, 1.6),
                 grain=rng.uniform(0.0, 0.006), streak=0.0, palette=0,
                 jpeg=int(rng.integers(82, 96)) if rng.random() < 0.85 else 0, chroma=rng.uniform(0, 0.15))
    else:
        s.update(sigma=rng.uniform(0.76, 1.08), usm=rng.uniform(0.20, 0.70), noise=rng.uniform(2.4, 4.6),
                 grain=rng.uniform(0.004, 0.013), streak=rng.uniform(0.0, 0.005),
                 palette=int(rng.integers(205, 257)) if rng.random() < (0.9 if style == "detail50k" else 0.6) else 0,
                 jpeg=int(rng.integers(84, 97)) if rng.random() < 0.35 else 0, chroma=rng.uniform(0, 0.30))
    if q == "poor":
        s.update(sigma=s["sigma"] + rng.uniform(0.15, 0.55), noise=s["noise"] + rng.uniform(1, 4),
                 jpeg=int(rng.integers(38, 72)), palette=0, chroma=s["chroma"] + rng.uniform(0, 0.4))
    s["decim"] = rng.uniform(1.3, 2.7) if rng.random() < {"detail50k": 0.88, "regional": 0.4}.get(style, 0.0) else 0.0
    s["gamma"] = float(np.exp(rng.normal(0, 0.05)))
    s["black"] = rng.uniform(0, 12)
    s["cast"] = tuple(np.exp(rng.normal(0, 0.012, 3)))
    s["seed"] = int(rng.integers(1 << 31))
    return s


def unscan(rgb, st):
    """Réflectance x 255 à imprimer pour que le scanner rende la couleur `rgb` (inverse de la réponse tonale de scan())."""
    a = (np.asarray(rgb, np.float32) - st["black"]) / (255 - st["black"])
    return 255 * np.clip(a / np.array(st["cast"], np.float32), 0.004, 1.03) ** (1 / st["gamma"])


def scan(refl, ss, st):
    """Réflectance interne (H*ss, W*ss, 3) dans [0, 1] -> scan uint8 (H, W, 3). Déterministe pour un même `st`, ce qui permet
    de numériser la carte et sa plaque de couleur dans des conditions strictement identiques."""
    rng = np.random.default_rng(st["seed"])
    H, W = refl.shape[0] // ss, refl.shape[1] // ss
    h, w = refl.shape[:2]
    a = cv2.GaussianBlur(refl, (0, 0), st["sigma"] * ss)
    if st["chroma"] > 0.02:                                 # aberration : les trois capteurs ne voient pas exactement le même point
        ang = rng.uniform(0, 2 * np.pi)
        for ch, k in ((0, 1), (2, -1)):
            a[..., ch] = shift_plate(a[..., ch], k * st["chroma"] * ss * np.cos(ang), k * st["chroma"] * ss * np.sin(ang))
    if st["decim"]:
        # serveur d'images : le scan, plus fin que la tuile, est décimé « au plus proche » sans moyenne -> bords légèrement crénelés
        q = ss / st["decim"]                                # pas du scan d'origine, en px internes
        iy, ix = [np.clip(np.round((np.floor((np.arange(m) + 0.5) * ss / q + o) + 0.5 - o) * q - 0.5), 0, m * ss - 1).astype(int)
                  for m, o in ((H, rng.random()), (W, rng.random()))]
        a = np.ascontiguousarray(a[iy][:, ix])
    else:
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    if st["usm"] > 0:
        a = a + st["usm"] * (a - cv2.GaussianBlur(a, (0, 0), 1.4))
    a = np.clip(a, 0, 1.03) ** st["gamma"] * np.array(st["cast"], np.float32)
    a = a * (255 - st["black"]) + st["black"]
    lum = fractal_noise(H, W, rng, (1.4, 3.0), (1.0, 0.55))[..., None]              # bruit corrélé sur 1-2 px, comme mesuré
    col = rng.standard_normal((H, W, 3), dtype=np.float32)
    a = a + st["noise"] * (0.8 * lum + 0.55 * cv2.GaussianBlur(col, (0, 0), 0.6))
    if st["streak"] > 0:                                    # gain propre à chaque cellule du capteur : bandes verticales
        g = rng.standard_normal(W, dtype=np.float32)
        a = a * (1 + st["streak"] * g[None, :, None])
    im = np.clip(a + 0.5, 0, 255).astype(np.uint8)
    if st["jpeg"]:
        b = io.BytesIO()
        Image.fromarray(im).save(b, "JPEG", quality=st["jpeg"], subsampling=0 if st["jpeg"] > 90 else 2)
        im = np.asarray(Image.open(b).convert("RGB"))
    if st["palette"]:                                       # livraison en 8 bits indexés (WMS BRGM, vieux TIFF)
        im = np.asarray(Image.fromarray(im).quantize(st["palette"], method=Image.Quantize.MEDIANCUT,
                                                     dither=Image.Dither.NONE).convert("RGB"))
    return np.ascontiguousarray(im)


# ------------------------------------------------------------------ papier et état de la feuille
def paper_sheet(h, w, rng, ss, tint=None, age=0.0):
    """Réflectance du papier (h, w, 3) : teinte, fibres, jaunissement, taches."""
    if tint is None:
        tint = np.array([rng.uniform(0.93, 0.99), rng.uniform(0.92, 0.98), rng.uniform(0.87, 0.965)], np.float32)
    tint = np.array(tint, np.float32)
    if age > 0:
        tint = tint * (1 - age * np.array([0.03, 0.09, 0.24], np.float32))
    p = np.ones((h, w, 1), np.float32)
    p += 0.0045 * fractal_noise(h, w, rng, (1.2 * ss, 5 * ss, 60 * ss), (0.7, 0.6, 1.0))[..., None]
    p = p * tint
    if age > 0.25:
        b = np.clip(fractal_noise(h, w, rng, (40 * ss, 110 * ss)) - 0.6, 0, 2)[..., None]
        p = p * (1 - age * 0.16 * b * np.array([0.35, 0.65, 1.0], np.float32))
    return p, tint


def fold_field(h, w, rng, ss):
    """Pli de la feuille : (éclairement h x w x 1, usure de l'encre h x w). L'encre écaillée laisse voir le papier."""
    light, wear = np.ones((h, w), np.float32), np.zeros((h, w), np.float32)
    yy, xx = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)[None]
    first = rng.random() < 0.5
    for vert in ([first] if rng.random() < 0.6 else [True, False]):
        t, slope = rng.uniform(0.12, 0.88) * (w if vert else h), rng.normal(0, 0.006)
        d = (xx - t - slope * yy) if vert else (yy - t - slope * xx)
        d = d / ss + 0.6 * fractal_noise(h, w, rng, (25 * ss,))
        wd = rng.uniform(1.0, 2.6)
        light *= 1 - rng.uniform(0.05, 0.22) * np.exp(-0.5 * (d / wd) ** 2) + rng.uniform(0.0, 0.05) * np.exp(-0.5 * ((d - 3 * wd) / (2 * wd)) ** 2)
        light *= 1 + rng.uniform(-0.03, 0.03) * np.tanh(d / 30)
        if rng.random() < 0.6:
            chips = np.clip((fractal_noise(h, w, rng, (0.9 * ss, 3 * ss)) + 0.4) * 1.5, 0, 1)
            wear = np.maximum(wear, rng.uniform(0.35, 0.9) * np.exp(-0.5 * (d / (0.6 * wd)) ** 2) * chips)
    return light[..., None], wear
