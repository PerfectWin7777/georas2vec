"""Fond topographique d'une fenêtre : courbes de niveau, hydrographie, routes, bâti, végétation, toponymes.

Trois fournisseurs, du plus fidèle au plus autonome ; tous renvoient la même structure `Topo` (coordonnées métriques du CRS) :
  1. `ign`      France : vraies données BD TOPO + courbes de niveau de l'IGN (WFS Géoplateforme, Licence Ouverte 2.0) ;
  2. `terrain`  monde  : vrai relief (tuiles « terrarium », AWS Open Data) dont on déduit courbes et rivières ; routes et villages
                placés sur ce relief ;
  3. `fractal`  hors ligne : relief fractal incisé par son propre réseau de drainage, puis mêmes déductions que 2.
Les réponses réseau sont mises en cache (variable GEORAS_TOPO_CACHE, défaut ~/.cache/georas2vec/topo).
"""
import hashlib
import heapq
import http.client
import io
import json
import math
import os
import re
import pickle
import time
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.measure import find_contours

import lettering as LT

CACHE = Path(os.environ.get("GEORAS_TOPO_CACHE", Path.home() / ".cache" / "georas2vec" / "topo"))
UA = {"User-Agent": "Mozilla/5.0 (map renderer)"}


@dataclass
class Topo:
    origin: str = "none"
    lang: str = "fr"
    contours: list = field(default_factory=list)     # (xy, altitude, maîtresse)
    rivers: list = field(default_factory=list)       # (xy, classe 0 fleuve .. 3 ruisseau, permanent)
    water: list = field(default_factory=list)        # anneaux
    roads: list = field(default_factory=list)        # (xy, classe 0 autoroute, 1 principale, 2 locale, 3 chemin, 4 sentier)
    rail: list = field(default_factory=list)
    power: list = field(default_factory=list)
    buildings: list = field(default_factory=list)    # anneaux
    hedges: list = field(default_factory=list)       # lignes pointillées
    woods: list = field(default_factory=list)        # anneaux
    numbers: list = field(default_factory=list)      # (tracé, numéro de route)
    names: list = field(default_factory=list)        # (texte, x, y, genre, importance 1..6), genre in town/place/hydro/oro
    spots: list = field(default_factory=list)        # (x, y, z)


# seules les pannes réseau / réponses illisibles déclenchent un repli ; une erreur de code doit rester visible
NET_ERRORS = (OSError, http.client.HTTPException, json.JSONDecodeError)


class NoCoverage(Exception):
    """Fenêtre hors de la couverture du relief mondial."""


def _get(url, timeout=60, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def _cached(key, fn):
    p = CACHE / (hashlib.md5(key.encode()).hexdigest() + ".z")
    if p.exists():
        try:
            return pickle.loads(zlib.decompress(p.read_bytes()))
        except Exception:
            p.unlink(missing_ok=True)
    v = fn()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(zlib.compress(pickle.dumps(v), 6))
    os.replace(tmp, p)
    return v


# =====================================================================  1. IGN
WFS = "https://data.geopf.fr/wfs/ows?"
CELL = 4000
_LAYERS = {
    "contour": "ELEVATION.CONTOUR.LINE:courbe", "road": "BDTOPO_V3:troncon_de_route", "rail": "BDTOPO_V3:troncon_de_voie_ferree",
    "river": "BDTOPO_V3:troncon_hydrographique", "water": "BDTOPO_V3:surface_hydrographique", "bat": "BDTOPO_V3:batiment",
    "power": "BDTOPO_V3:ligne_electrique", "veg": "BDTOPO_V3:zone_de_vegetation", "town": "BDTOPO_V3:zone_d_habitation",
    "place": "BDTOPO_V3:lieu_dit_non_habite", "oro": "BDTOPO_V3:detail_orographique", "rivname": "BDTOPO_V3:cours_d_eau",
}
_KEEP = ("nature", "importance", "toponyme", "altitude", "persistance", "position_par_rapport_au_sol", "fictif", "classe_de_largeur",
         "importance_administrative", "cpx_numero")


def _wfs(layer, x0, y0, x1, y1, page=5000, max_pages=4):
    out = []
    for k in range(max_pages):
        q = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=layer, SRSNAME="EPSG:2154",
                 OUTPUTFORMAT="application/json", COUNT=page, STARTINDEX=k * page, BBOX=f"{x0},{y0},{x1},{y1},EPSG:2154")
        F = json.loads(_get(WFS + urllib.parse.urlencode(q)))["features"]
        for f in F:
            g = f.get("geometry") or {}
            t, c = g.get("type"), g.get("coordinates")
            if not c:
                continue
            if t == "Point":
                L = [np.asarray(c[:2], np.float64)[None]]
            elif t == "LineString":
                L = [np.asarray([p[:2] for p in c])]
            elif t == "MultiLineString":
                L = [np.asarray([p[:2] for p in l]) for l in c]
            elif t == "Polygon":
                L = [np.asarray([p[:2] for p in c[0]])]
            elif t == "MultiPolygon":
                L = [np.asarray([p[:2] for p in l[0]]) for l in c]
            else:
                continue
            out.append((f.get("id"), {k2: v for k2, v in f["properties"].items() if k2 in _KEEP and v is not None}, L))
        if len(F) < page:
            break
    return out


def _ign_cell(i, j):
    x0, y0 = i * CELL, j * CELL

    def load():
        with ThreadPoolExecutor(6) as ex:
            fut = {k: ex.submit(_wfs, v, x0, y0, x0 + CELL, y0 + CELL) for k, v in _LAYERS.items()}
            return {k: f.result() for k, f in fut.items()}
    return _cached(f"ign3_{i}_{j}", load)


def _axis(ring):
    """Axe d'un polygone allongé (haie) : la moitié de son contour, depuis l'extrémité la plus lointaine."""
    r = np.roll(ring[:-1], -int(np.argmax(np.hypot(*(ring[:-1] - ring[:-1].mean(0)).T))), 0)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
    return r[s <= s[-1] * 0.5]


def _carto(t):
    """Écriture des cartes : pas de « Commune de », Saint abrégé."""
    t = re.sub(r"^Commune (de la |de l'|des |du |de |d')", "", t)
    return re.sub(r"\bSainte(?=[- ])", "Ste", re.sub(r"\bSaint(?=[- ])", "St", t))


def _imp(p, d=5):
    try:
        return int(p.get("importance", d))
    except (TypeError, ValueError):
        return d


def ign(x0, y0, x1, y1):
    """Fond topographique réel (Lambert 93)."""
    T, seen = Topo("ign", "fr"), set()
    for i in range(int(x0 // CELL), int(x1 // CELL) + 1):
        for j in range(int(y0 // CELL), int(y1 // CELL) + 1):
            for lay, F in _ign_cell(i, j).items():
                for fid, p, L in F:
                    if fid in seen:
                        continue
                    seen.add(fid)
                    L = [l for l in L if l[:, 0].max() > x0 and l[:, 0].min() < x1 and l[:, 1].max() > y0 and l[:, 1].min() < y1]
                    if not L:
                        continue
                    nat = str(p.get("nature", ""))
                    if str(p.get("position_par_rapport_au_sol", "0")).startswith("-"):
                        continue
                    if lay == "contour":
                        z = float(p.get("altitude", 0) or 0)
                        T.contours += [(l, z, False) for l in L]
                    elif lay == "road":
                        im = _imp(p)
                        cls = (4 if "Sentier" in nat or "Escalier" in nat else 3 if "Chemin" in nat or "empierr" in nat else
                               0 if "autorou" in nat.lower() or "2 chauss" in nat else 1 if im <= 3 else 2)
                        T.roads += [(l, cls) for l in L]
                        if p.get("cpx_numero") and cls <= 2:
                            num = str(p["cpx_numero"]).split("/")[0]
                            T.numbers += [(l, num[0] + " " + num[1:]) for l in L if len(num) > 1]
                    elif lay == "rail":
                        T.rail += L
                    elif lay == "power":
                        T.power += L
                    elif lay == "river":
                        if not p.get("fictif"):
                            T.rivers += [(l, 3, p.get("persistance") != "Intermittent") for l in L]
                    elif lay == "water":
                        T.water += L
                    elif lay == "bat":
                        T.buildings += L
                    elif lay == "veg":
                        if nat == "Haie":
                            T.hedges += [_axis(l) for l in L if len(l) > 3]
                        else:
                            T.woods += L
                    elif lay in ("town", "place", "oro") and p.get("toponyme"):
                        c = L[0].mean(0)
                        T.names.append((_carto(p["toponyme"]), c[0], c[1], lay, _imp(p)))
                    elif lay == "rivname" and p.get("toponyme"):
                        l = max(L, key=len)
                        l = l[(l[:, 0] > x0) & (l[:, 0] < x1) & (l[:, 1] > y0) & (l[:, 1] < y1)]
                        if len(l):
                            c = l[len(l) // 2]
                            T.names.append((p["toponyme"], c[0], c[1], "hydro", _imp(p)))
    return T


# =====================================================================  2 et 3. RELIEF -> TOPOGRAPHIE
def _terrarium(z, x, y):
    def load():
        return _get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png", 30)
    a = np.asarray(Image.open(io.BytesIO(_cached(f"terr_{z}_{x}_{y}", load))).convert("RGB")).astype(np.float32)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def real_dem(crs, x0, y0, x1, y1, n):
    """Altitudes (n x n, ligne 0 au nord) de la fenêtre, depuis les tuiles mondiales."""
    from pyproj import Transformer
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y1, y0, n))
    lon, lat = tr.transform(X, Y)
    if not np.isfinite(lon).all() or abs(lat).max() > 84:
        raise NoCoverage("fenêtre hors couverture du relief")
    res = max((x1 - x0) / n, 5)
    z = int(np.clip(round(math.log2(156543 * math.cos(math.radians(float(lat.mean()))) / res)), 3, 13))
    N = 2 ** z * 256
    px, py = (lon + 180) / 360 * N, (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * N
    tx0, ty0, tx1, ty1 = int(px.min() // 256), int(py.min() // 256), int(px.max() // 256), int(py.max() // 256)
    if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 36:
        raise NoCoverage("trop de tuiles")
    M = np.vstack([np.hstack([_terrarium(z, tx % 2 ** z, ty) for tx in range(tx0, tx1 + 1)]) for ty in range(ty0, ty1 + 1)])
    return cv2.remap(M, (px - tx0 * 256).astype(np.float32), (py - ty0 * 256).astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def flow(z):
    """Accumulation D8 après comblement des cuvettes (priority-flood)."""
    return _flow(np.ascontiguousarray(z, np.float64))


try:
    from numba import njit
except ImportError:                                  # pragma: no cover
    def njit(f=None, **k):
        return f if f else (lambda g: g)


@njit(cache=True)
def _flow(z):
    h, w = z.shape
    done = np.zeros((h, w), np.bool_)
    parent = np.full(h * w, -1, np.int64)
    order = np.empty(h * w, np.int64)
    heap = [(0.0, np.int64(0))]
    heap.clear()
    for i in range(h):
        for j in range(w):
            if i == 0 or j == 0 or i == h - 1 or j == w - 1:
                heapq.heappush(heap, (z[i, j], np.int64(i * w + j)))
                done[i, j] = True
    n = 0
    while heap:
        zc, k = heapq.heappop(heap)
        order[n] = k
        n += 1
        i, j = k // w, k % w
        for di in range(-1, 2):
            for dj in range(-1, 2):
                a, b = i + di, j + dj
                if 0 <= a < h and 0 <= b < w and not done[a, b]:
                    done[a, b] = True
                    parent[a * w + b] = k
                    heapq.heappush(heap, (max(z[a, b], zc + 1e-6), np.int64(a * w + b)))
    acc = np.ones(h * w)
    for q in range(n - 1, -1, -1):
        k = order[q]
        if parent[k] >= 0:
            acc[parent[k]] += acc[k]
    return acc.reshape(h, w), parent


def fractal_dem(n, rng, relief):
    z = np.zeros((n, n), np.float32)
    for o in range(1, 6):
        g = rng.standard_normal((2 ** o + 3, 2 ** o + 3), dtype=np.float32)
        z += cv2.resize(g, (n, n), interpolation=cv2.INTER_CUBIC) * 0.52 ** o
    for k in (1.0, 0.6):                              # incision par les rivières : vallées ramifiées
        acc, _ = flow(z)
        z -= k * 0.05 * cv2.GaussianBlur(np.log1p(acc).astype(np.float32), (0, 0), 1.6) * z.std() * 4
    z = cv2.GaussianBlur(z, (0, 0), 1.0)
    return (z - z.min()) / (np.ptp(z) + 1e-9) * relief + rng.uniform(5, 800)


def _streams(z, thr, rng):
    # micro-relief à l'échelle de la pente locale : sans lui, le D8 trace de longues diagonales rectilignes sur les versants lisses
    g = float(np.median(np.hypot(*np.gradient(z)))) + 1e-6
    rough = sum(k * 0.45 * g * cv2.resize(rng.standard_normal((z.shape[0] // k + 2,) * 2, dtype=np.float32), z.shape[::-1],
                                          interpolation=cv2.INTER_CUBIC) for k in (3, 7, 15))
    acc, parent = flow(z + rough)
    # méandres : même champ de déplacement pour tous les tronçons, les confluences restent jointes
    warp = [sum(a * cv2.resize(rng.standard_normal((z.shape[0] // k + 2,) * 2, dtype=np.float32), z.shape[::-1], interpolation=cv2.INTER_CUBIC)
                for k, a in ((5, 0.9), (12, 1.8))) for _ in range(2)]
    h, w = z.shape
    on = (acc >= thr).ravel()
    kids = np.zeros(h * w, np.int32)
    for k in np.nonzero(on)[0]:
        if parent[k] >= 0:
            kids[parent[k]] += 1
    out, A = [], acc.ravel()
    for k in np.nonzero(on & (kids != 1))[0]:          # de chaque source / confluence vers l'aval
        path, c = [k], parent[k]
        while c >= 0:
            path.append(c)
            if kids[c] != 1:
                break
            c = parent[c]
        if len(path) >= 4:
            p = np.array(path)
            xy = np.stack([p % w, p // w], 1).astype(np.float64)
            s = cv2.GaussianBlur(xy.astype(np.float32), (1, 0), 0.01, sigmaY=2.0, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
            s[0], s[-1] = xy[0], xy[-1]
            s = s + np.stack([w_.ravel()[p] for w_ in warp], 1)
            out.append((s, float(A[p].mean())))
    return out


NICE = [2, 5, 10, 20, 25, 40, 50, 100, 200, 250, 500, 1000]


def from_dem(z, x0, y0, x1, y1, px, rng, lang, origin):
    """Courbes, rivières, puis culture (villages, routes, bâti, haies) posée sur le relief."""
    from skimage.graph import MCP_Geometric
    n = z.shape[0]
    sx, sy = (x1 - x0) / (n - 1), (y1 - y0) / (n - 1)
    W = lambda p: np.stack([x0 + p[:, 0] * sx, y1 - p[:, 1] * sy], 1)
    T = Topo(origin, lang)
    gy, gx = np.gradient(cv2.GaussianBlur(z, (0, 0), 1.5), sy, sx)
    slope = np.hypot(gx, gy)
    want = max(float(np.percentile(slope, 70)), 1e-4) * px * rng.uniform(7, 16)      # ~7 à 16 px entre deux courbes sur les versants
    eq = next((v for v in NICE if v >= want), NICE[-1])
    zs = cv2.GaussianBlur(z, (0, 0), 0.8)
    for lev in np.arange(math.ceil(zs.min() / eq) * eq, zs.max(), eq):
        for c in find_contours(zs, lev):
            if len(c) > 10:
                T.contours.append((W(c[:, ::-1]), float(lev), round(lev / eq) % 5 == 0))
    st = _streams(z, n * n / rng.uniform(90, 420), rng)
    for xy, a in st:
        T.rivers.append((W(xy), 1 if a > n * n / 12 else 2 if a > n * n / 45 else 3, a > n * n / 200))
    # villages : replats proches de l'eau
    nv = int(np.clip(rng.poisson(5 if px < 15 else 7), 1, 14))
    pot = -slope / (slope.mean() + 1e-9) + 0.7 * rng.standard_normal(slope.shape)
    v = []
    for _ in range(nv * 6):
        c = rng.integers(0, n, (60, 2))
        b = c[np.argmax(pot[c[:, 0], c[:, 1]])]
        if all(np.hypot(*(b - q)) > n / 9 for q in v):
            v.append(b)
        if len(v) >= nv:
            break
    cost = 1 + 25 * (slope / (np.percentile(slope, 90) + 1e-9)) ** 2
    for k in range(len(v)):
        near = sorted((q for q in range(len(v)) if q != k), key=lambda q: np.hypot(*(v[q] - v[k])))[:rng.integers(1, 3)]
        m = MCP_Geometric(cost)
        m.find_costs([tuple(v[k])], [tuple(v[q]) for q in near] or None)
        for r, q in enumerate(near):
            p = np.array(m.traceback(tuple(v[q])), np.float32)[:, ::-1]
            if len(p) > 6:
                s = cv2.GaussianBlur(p, (1, 0), 0.01, sigmaY=2.5, borderType=cv2.BORDER_REPLICATE)
                q = W(s.astype(np.float64))
                T.roads.append((q, int(rng.choice([1, 2, 2, 3] if px < 15 else [1, 1, 2]))))
                T.numbers.append((q, f"{rng.choice({'fr': ['D', 'D', 'N', 'C'], 'en': ['', 'SR', 'US']}.get(lang, ['', 'R', 'RN']))} {rng.integers(1, 700)}".strip()))
    for (i, j) in v:
        c = W(np.array([[j, i]], np.float64))[0]
        T.names.append((LT.place_name(rng, lang), c[0], c[1], "town", int(rng.integers(2, 6))))
        if px < 15:
            for _ in range(int(rng.integers(8, 90))):
                q = c + rng.normal(0, 26 * px, 2)
                a, bw, bh = rng.uniform(0, np.pi), rng.uniform(2, 5.5) * px, rng.uniform(2, 4) * px
                R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                T.buildings.append(np.array([[-bw, -bh], [bw, -bh], [bw, bh], [-bw, bh]]) / 2 @ R.T + q)
    if px < 15:
        for _ in range(int(rng.integers(0, 90))):
            q, a, L = [rng.uniform(x0, x1), rng.uniform(y0, y1)], rng.choice([0.3, 1.87]) + rng.normal(0, 0.15), rng.uniform(25, 110) * px
            T.hedges.append(np.array([q, [q[0] + L * math.cos(a), q[1] + L * math.sin(a)]]))
        for _ in range(int(rng.integers(2, 12))):
            T.roads.append((W(_wander(n, rng)), int(rng.choice([3, 3, 4]))))
        for _ in range(int(rng.integers(4, 22))):
            T.names.append((LT.place_name(rng, lang), rng.uniform(x0, x1), rng.uniform(y0, y1), "place", 5))
    else:
        for _ in range(int(rng.integers(1, 6))):
            T.names.append((LT.place_name(rng, lang), rng.uniform(x0, x1), rng.uniform(y0, y1), "oro", 3))
    for xy, a in sorted(st, key=lambda s: -s[1])[:3]:
        c = W(xy)[len(xy) // 2]
        T.names.append((LT.place_name(rng, lang), c[0], c[1], "hydro", 4))
    for _ in range(int(rng.integers(2, 12))):
        i, j = rng.integers(3, n - 3, 2)
        T.spots.append((x0 + j * sx, y1 - i * sy, float(z[i, j])))
    return T


def _wander(n, rng):
    p, a = rng.uniform(0, n, 2), rng.uniform(0, 2 * np.pi)
    out, da = [p], 0.0
    for _ in range(int(rng.integers(20, 90))):
        da = 0.8 * da + rng.normal(0, 0.12)
        a += da
        p = p + 2.2 * np.array([np.cos(a), np.sin(a)])
        out.append(p)
    return np.array(out)


def language(continent, crs):
    if "2154" in str(crs):
        return "fr"
    return "en" if continent in ("North America", "NorthAmerica", "Oceania") else {"SouthAmerica": "es", "South America": "es", "Europe": "eu"}.get(continent, "xx")


def get_topo(crs, x0, y0, x1, y1, px, rng, continent="", online=True):
    """Meilleur fond disponible pour la fenêtre. Une panne réseau ne bloque jamais la génération : repli sur le relief fractal."""
    lang = language(continent, crs)
    if online:
        try:
            if "2154" in str(crs) and px < 15:
                T = ign(x0, y0, x1, y1)
                if len(T.contours) + len(T.roads) > 3:
                    return T
        except NET_ERRORS:
            pass
        try:
            n = 300
            z = real_dem(crs, x0, y0, x1, y1, n)
            if np.ptp(z) > 3:
                return from_dem(z, x0, y0, x1, y1, px, rng, lang, "terrain")
        except (NoCoverage, *NET_ERRORS):
            pass
    n = 300
    relief = (x1 - x0) * float(np.exp(rng.uniform(np.log(0.01), np.log(0.18))))
    return from_dem(fractal_dem(n, rng, relief), x0, y0, x1, y1, px, rng, lang, "fractal")
