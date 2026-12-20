"""Augmentations v3 réalistes pour le Dataset v3 : fonds topographiques riches avec masque exact,
ombrage relief (hillshade), plis de carte, compression de contraste (couleurs proches), et failles fines BRGM.
"""
import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

try:
    from .topo_aug import topo_overlay, restyle_faults
except ImportError:
    from topo_aug import topo_overlay, restyle_faults


def topo_overlay_with_mask(rgb, rng=None, strength=None):
    """Superpose un fond topographique et retourne (rgb_aug, topo_mask_bool) pixel-exact."""
    rng = rng or random.Random()
    out = topo_overlay(rgb, rng=rng, strength=strength)
    mask = np.abs(out.astype(np.int16) - rgb.astype(np.int16)).sum(-1) > 18
    return out, mask


def add_hillshade(rgb, rng=None, strength=None):
    """Ajoute un ombrage topographique doux (hillshade) faisant varier L* à l'intérieur des unités."""
    rng = rng or random.Random()
    h, w = rgb.shape[:2]
    s = strength if strength is not None else rng.uniform(0.08, 0.22)
    z = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 1, (h // 16 + 2, w // 16 + 2))
    z = ndi.gaussian_filter(z, rng.uniform(1.5, 4.0))
    z = np.asarray(Image.fromarray(((z - z.min()) / (np.ptp(z) + 1e-9) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)
    gy, gx = np.gradient(z)
    az = rng.uniform(0, 2 * math.pi)
    shade = gx * math.cos(az) + gy * math.sin(az)
    shade = shade / (np.percentile(np.abs(shade), 95) + 1e-6)
    factor = np.clip(1.0 + s * np.clip(shade, -1.5, 1.5), 0.72, 1.25)[..., None]
    return np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def add_paper_fold(rgb, rng=None):
    """Simule un pli de carte papier (ombre fine + légère bande claire adjacente)."""
    rng = rng or random.Random()
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32)
    if rng.random() < 0.5:
        pos = rng.randint(int(w * 0.15), int(w * 0.85))
        d = np.arange(w, dtype=np.float32) - pos
        prof = 1.0 - rng.uniform(0.18, 0.35) * np.exp(-0.5 * (d / rng.uniform(1.2, 3.0)) ** 2)
        out *= prof[None, :, None]
    else:
        pos = rng.randint(int(h * 0.15), int(h * 0.85))
        d = np.arange(h, dtype=np.float32) - pos
        prof = 1.0 - rng.uniform(0.18, 0.35) * np.exp(-0.5 * (d / rng.uniform(1.2, 3.0)) ** 2)
        out *= prof[:, None, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def compress_unit_colors(rgb, rng=None, alpha=None):
    """Rapproche les teintes de la tuile vers la couleur moyenne (entraîne contre le piège 'mêmes couleurs')."""
    rng = rng or random.Random()
    a = alpha if alpha is not None else rng.uniform(0.35, 0.70)
    x = rgb.astype(np.float32)
    # préserve l'encre sombre (contacts, failles, texte), compresse seulement la saturation/écart des fonds clairs
    lum = x @ np.array([0.299, 0.587, 0.114], np.float32)
    bg = lum > 95
    if bg.sum() < 100:
        return rgb
    mu = np.median(x[bg], axis=0)
    out = x.copy()
    out[bg] = x[bg] * (1.0 - a) + mu * a
    return np.clip(out, 0, 255).astype(np.uint8)


def derive_multilabel_ink(rgb, inst, flt, topo_mask=None):
    """Déduit des cibles d'encre multi-étiquettes (7 x H x W float32) sur une tuile réelle + fond topo optionnel.

    Canaux : 0 none, 1 contact, 2 coastline, 3 fault, 4 text/other_dark, 5 other_line, 6 topographic.
    """
    H, W = inst.shape
    ink = np.zeros((7, H, W), dtype=np.float32)
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    # trait sombre fin local (différence avec fermeture morphologique locale)
    closed = ndi.grey_closing(lum, size=(7, 7))
    thin_dark = (closed - lum) > 18.0

    # frontières d'unités & côtes
    bd = np.zeros((H, W), bool)
    bd[:, 1:] |= inst[:, 1:] != inst[:, :-1]
    bd[1:, :] |= inst[1:, :] != inst[:-1, :]
    land = inst > 0
    coast = np.zeros((H, W), bool)
    coast[:, 1:] |= land[:, 1:] != land[:, :-1]
    coast[1:, :] |= land[1:, :] != land[:-1, :]
    contact = bd & ~coast

    near_flt = ndi.binary_dilation(flt > 0, iterations=2)
    near_contact = ndi.binary_dilation(contact, iterations=2)
    near_coast = ndi.binary_dilation(coast, iterations=2)

    ink[1] = (thin_dark & near_contact).astype(np.float32)
    ink[2] = (thin_dark & near_coast).astype(np.float32)
    ink[3] = (thin_dark & near_flt).astype(np.float32)
    if topo_mask is not None:
        ink[6] = topo_mask.astype(np.float32)
    else:
        ink[6] = 0.0
    other_dark = thin_dark & ~near_flt & ~near_contact & ~near_coast & (ink[6] == 0)
    ink[4] = other_dark.astype(np.float32)
    ink[0] = (ink[1:].max(axis=0) < 0.5).astype(np.float32)
    return ink
