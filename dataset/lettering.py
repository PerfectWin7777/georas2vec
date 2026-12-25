"""Lettrage cartographique : polices libres embarquées (dataset/fonts), repli par caractère, exposants / indices des notations,
texte incliné, texte espacé le long d'un arc, et générateur de toponymes plausibles quand aucune base de noms n'est disponible."""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FD = Path(__file__).resolve().parent / "fonts"
FONTS = {
    "sans": "Arimo_400Regular.ttf", "sansi": "Arimo_400Regular_Italic.ttf",
    "cond": "ArchivoNarrow_400Regular.ttf", "condm": "ArchivoNarrow_500Medium.ttf", "condi": "ArchivoNarrow_400Regular_Italic.ttf",
    "rcond": "RobotoCondensed_400Regular.ttf", "semi": "BarlowSemiCondensed_500Medium.ttf", "geo": "Jost_400Regular.ttf",
    "serif": "OldStandardTT_400Regular.ttf", "serifi": "OldStandardTT_400Regular_Italic.ttf", "timesi": "Tinos_400Regular_Italic.ttf",
}


@lru_cache(maxsize=512)
def font(name, size):
    return ImageFont.truetype(str(FD / FONTS[name]), max(4, int(size)))


@lru_cache(maxsize=32)
def _cmap(name):
    # PIL ne donne pas la cmap : on compare au glyphe « absent »
    f = ImageFont.truetype(str(FD / FONTS[name]), 40)
    miss = bytes(f.getmask("\uffff"))
    return f, miss


@lru_cache(maxsize=4096)
def _has(name, ch):
    f, miss = _cmap(name)
    return ch == " " or bytes(f.getmask(ch)) != miss


def runs(text, name, size):
    """Découpe en morceaux (texte, police) : un caractère absent de la police (γ, ζ...) passe en Arimo."""
    out = []
    for ch in text:
        n = name if _has(name, ch) else "sans"
        if out and out[-1][1] == n:
            out[-1][0] += ch
        else:
            out.append([ch, n])
    return [(t, font(n, size)) for t, n in out]


def text_bitmap(parts, stretch=1.0):
    """parts : [(texte, police, décalage vertical)] -> bitmap L serré, ligne de base commune."""
    w = sum(f.getlength(t) for t, f, _ in parts)
    asc = max(f.getmetrics()[0] - dy for t, f, dy in parts)
    desc = max(f.getmetrics()[1] + dy for t, f, dy in parts)
    im = Image.new("L", (int(w) + 8, int(asc + desc) + 8), 0)
    d = ImageDraw.Draw(im)
    x = 4.0
    for t, f, dy in parts:
        d.text((x, 4 + asc + dy), t, font=f, fill=255, anchor="ls")
        x += f.getlength(t)
    a = np.asarray(im)
    ys, xs = np.nonzero(a)
    if not len(ys):
        return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if stretch != 1.0:
        a = cv2.resize(a, (max(1, int(a.shape[1] * stretch)), a.shape[0]), interpolation=cv2.INTER_AREA)
    return a


def rotate_bitmap(a, deg):
    if abs(deg) < 0.3:
        return a
    h, w = a.shape
    c, s = abs(math.cos(math.radians(deg))), abs(math.sin(math.radians(deg)))
    W, H = int(w * c + h * s) + 2, int(w * s + h * c) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    return cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)


def stamp(mask, a, cx, cy):
    """Pose un bitmap centré en (cx, cy) dans un masque uint8. Renvoie la boîte complète (même si elle sort du cadre)."""
    h, w = a.shape
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(mask.shape[1], x0 + w), min(mask.shape[0], y0 + h)
    if X1 > X0 and Y1 > Y0:
        s = mask[Y0:Y1, X0:X1]
        np.maximum(s, a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], out=s)
    return (x0, y0, x0 + w, y0 + h)


def word_bitmap(text, name, size, deg=0.0, stretch=1.0):
    a = text_bitmap([(t, f, 0) for t, f in runs(text, name, size)], stretch)
    return None if a is None else rotate_bitmap(a, deg)


def code_bitmap(code, name, size, digits="flat", deg=0.0):
    """Notation géologique : chiffres sur la ligne, plus petits, ou en indice selon l'édition ; ² ³ restent en exposant."""
    parts, i = [], 0
    while i < len(code):
        j = i
        low = code[i].isdigit() or (code[i] in "-," and i > 0)
        while j < len(code) and ((code[j].isdigit() or (code[j] in "-," and j > 0)) == low):
            j += 1
        t = code[i:j]
        if low and i > 0 and digits != "flat":
            k, dy = (0.72, 0.0) if digits == "small" else (0.66, 0.16 * size)
            parts += [(s, f, dy) for s, f in runs(t, name, size * k)]
        else:
            parts += [(s, f, 0) for s, f in runs(t, name, size)]
        i = j
    a = text_bitmap(parts)
    return None if a is None else rotate_bitmap(a, deg)


def spaced_text(mask, text, name, size, cx, cy, deg, gap, bend=0.0):
    """Grand nom espacé (massif, mer), lettres posées une à une sur un arc."""
    glyphs = [(c, word_bitmap(c, name, size) if c != " " else None) for c in text]
    adv = [(g.shape[1] if g is not None else size * 0.5) + gap for _, g in glyphs]
    L = sum(adv)
    s, boxes = -L / 2, []
    for (c, g), a in zip(glyphs, adv):
        if g is not None:
            u = s + a / 2
            th = math.radians(deg) + bend * u / max(L, 1)
            x = cx + u * math.cos(math.radians(deg)) + bend * u * u / max(L, 1) / 2 * -math.sin(math.radians(deg))
            y = cy + u * math.sin(math.radians(deg)) + bend * u * u / max(L, 1) / 2 * math.cos(math.radians(deg))
            boxes.append(stamp(mask, rotate_bitmap(g, -math.degrees(th)), x, y))
        s += a
    if not boxes:
        return None
    b = np.array(boxes)
    return (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())


# ------------------------------------------------------------------ toponymes de repli
_FR = dict(syl=["mon", "bel", "char", "vil", "ro", "che", "val", "ber", "mar", "tin", "gué", "lan", "bré", "cour", "fon", "sau",
                "vi", "la", "ri", "gny", "neu", "beau", "cha", "per", "lou", "ger", "cor", "bon", "pra", "lès"],
           end=["ville", "court", "ay", "ac", "ière", "erie", "ieux", "y", "ens", "elle", "igny", "ouse", "anges", "ette"],
           pre=["le ", "la ", "les ", "", "", "", "Bois de ", "Ferme de ", "Mt ", "Côte de ", "Pré ", "Moulin de ", "St-", "Rau de "])
_EN = dict(syl=["har", "wood", "stan", "ell", "clay", "bur", "nor", "ash", "cold", "red", "mil", "cot", "ben", "dun", "way",
                "fair", "green", "lee", "wal", "gran", "oak", "bear", "pine", "deer"],
           end=["ton", "ville", "field", "ford", "dale", "burg", "wood", "er", "son", "ley", "ridge"],
           pre=["", "", "", "Mount ", "Lake ", "Fort ", "Little ", "North ", "San ", "Big "],
           post=["", "", "", " Creek", " Mountain", " Peak", " Canyon", " Spring", " Ridge", " Wash", " Flat", " Well"])
_XX = dict(syl=["ka", "ri", "mo", "to", "be", "li", "sa", "na", "do", "ve", "la", "ma", "za", "gu", "el", "wa", "bu", "go", "ta",
                "ne", "ke", "an", "ru", "mi", "ho", "di", "shu", "me", "ge", "ye"],
           end=["", "", "la", "ra", "no", "ba", "ti", "wa", "ma"], pre=["", "", "", "Jebel ", "Wadi "])


_ES = dict(syl=["san", "mar", "cal", "ta", "ra", "cor", "que", "lla", "pam", "chi", "co", "rin", "tam", "ba", "gua", "ri", "mon", "te"],
           end=["o", "a", "illo", "ita", "ales", "ón", "al", "ero", "uca", "ama"],
           pre=["", "", "", "Cerro ", "Río ", "San ", "Santa ", "El ", "La ", "Qda. "])
_EU = dict(syl=["berg", "stein", "wal", "ober", "nie", "der", "hol", "vik", "dal", "mon", "ros", "al", "ta", "ver", "lin", "gra", "kir", "bru"],
           end=["en", "berg", "au", "dorf", "heim", "vik", "nes", "ano", "ica", "ov", "bach", "ello"],
           pre=["", "", "", "", "St. ", "Alt ", "Monte ", "Ober "])


def place_name(rng, lang="fr"):
    g = {"fr": _FR, "en": _EN, "es": _ES, "eu": _EU}.get(lang, _XX)
    w = "".join(rng.choice(g["syl"]) for _ in range(rng.integers(1, 3))) + rng.choice(g["end"])
    t = rng.choice(g["pre"]) + w.capitalize()
    return t + (rng.choice(g["post"]) if "post" in g else "")
