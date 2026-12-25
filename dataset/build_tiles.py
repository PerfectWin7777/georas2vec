# =====================================================================================
#  GEORAS2VEC : sources vectorielles -> tuiles (scan réaliste, instances, failles)
#  - tuiles RÉELLES  : scan GMNA + vecteurs USGS alignés
#  - tuiles SYNTHÉTIQUES : la carte est imprimée encre par encre à partir des polygones puis scannée
#    (map_renderer.py ; encres, trame et scanner : print_model.py ; fond topographique : topo_base.py ;
#    lettres : lettering.py). Mesure de ressemblance avec de vrais scans : verify_realism.py.
#  Vérité terrain commune :
#    inst   : uint16, 0 = pas de polygone (mer / hors carte), 1..N = composantes connexes
#             d'une MÊME unité (deux polygones voisins de la même unité = une seule instance,
#             car aucune limite n'est visible entre eux sur la carte)
#    faults : uint8 {0,1}, tracé des failles (1 px)
# =====================================================================================
import io, json, re, sys, zlib, colorsys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from shapely.validation import make_valid
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from skimage.measure import label as cc_label
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import map_renderer as MR
import topo_base as TB
from map_renderer import CANVAS, N, PAD, SS, TILE      # tuile 512 px, marge 40 px, rendu interne x4


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


# ------------------------------------------------------------------ couleurs (charte chronostratigraphique CGMW/ICS)
AGE_COLORS = [
    (r"holocene|recent", (254, 242, 224)), (r"pleistocene", (255, 242, 174)), (r"quaternary|kvart", (249, 249, 127)),
    (r"pliocene", (255, 255, 153)), (r"miocene", (255, 255, 0)), (r"neogene", (255, 230, 25)),
    (r"oligocene", (254, 192, 122)), (r"pal(a)?eocene", (253, 167, 95)), (r"eocene", (253, 180, 108)),
    (r"pal(a)?eogene", (253, 154, 82)), (r"tertiary", (255, 200, 60)), (r"c(a)?enozoic", (242, 249, 29)),
    (r"cretaceous", (127, 198, 78)), (r"jurassic", (52, 178, 201)), (r"triassic", (129, 43, 146)),
    (r"mesozoic", (103, 197, 202)), (r"permian", (240, 64, 40)),
    (r"carboniferous|pennsylvanian|mississippian", (103, 165, 153)), (r"devonian", (203, 140, 55)),
    (r"silurian", (179, 225, 182)), (r"ordovician", (0, 146, 112)), (r"cambrian", (127, 160, 86)),
    (r"pal(a)?eozoic", (153, 192, 141)),
    (r"ediacaran|cryogenian|tonian|neoproterozoic|late proterozoic", (254, 179, 66)),
    (r"mesoproterozoic|middle proterozoic", (253, 180, 98)),
    (r"pal(a)?eoproterozoic|early proterozoic", (247, 67, 112)), (r"proterozoic", (247, 53, 99)),
    (r"archean|archaean", (240, 4, 127)), (r"precambrian", (247, 67, 112)),
]
LITHO_COLORS = [  # quand l'âge est inconnu (ex. GEO-LiM) : carte lithologique
    (r"water|lake", (190, 225, 245)), (r"\bice\b|glacier", (236, 246, 252)), (r"peat", (170, 140, 100)),
    (r"gypsum|evaporite", (250, 200, 230)), (r"pure carbonate", (140, 195, 235)),
    (r"carbonate|limestone|dolom", (175, 215, 225)), (r"sandstone", (250, 222, 150)),
    (r"claystone|shale|mudstone|clay", (215, 195, 160)), (r"acid|granit|felsic", (240, 120, 140)),
    (r"intermediate", (235, 160, 180)), (r"mafic|basalt", (90, 150, 100)),
    (r"metamorph|schist|gneiss", (190, 160, 215)), (r"alluvi|sediment", (255, 240, 170)),
]
PLUTONIC = re.compile(r"plutonic|intrusive|granit|tonalit|diorit|gabbro|syenit|monzon|batholith|granodior|pluton", re.I)
VOLCANIC = re.compile(r"volcanic|basalt|andesit|rhyolit|tuff|lava|ignimbr|trachy|pyroclast", re.I)
METAMORPH = re.compile(r"metamorph|schist|gneiss|crystalline|quartzite|marble|migmat|amphibolit|slate|phyllit", re.I)
UNCONSOL = re.compile(r"alluvi|unconsolidated|sand dune|colluv|aeolian|eolian|surficial|regolith|playa|dune", re.I)


def _match(table, text):
    t = (text or "").lower()
    for pat, rgb in table:
        if re.search(pat, t):
            return np.array(rgb, np.float32)
    return None


def _mix(a, b, w):
    return a * (1 - w) + np.asarray(b, np.float32) * w


def base_color(age, lith):
    """Couleur de légende 'officielle' d'une unité : âge (charte CGMW), modulée par la lithologie."""
    age = age if isinstance(age, str) else ""
    lith = lith if isinstance(lith, str) else ""
    c = _match(AGE_COLORS, age)
    if c is None:
        c = _match(LITHO_COLORS, lith)
    if c is None:
        h = (_seed(age, lith) % 1000) / 1000
        c = np.array(colorsys.hsv_to_rgb(h, 0.45, 0.9), np.float32) * 255
    if re.search(r"\bice\b|glacier", lith, re.I):
        return np.array((236, 246, 252), np.float32)
    if PLUTONIC.search(lith):
        c = _mix(c, (232, 50, 110), 0.5)
    elif METAMORPH.search(lith):
        c = _mix(c, (165, 120, 185), 0.35)
    return c


def pattern_pref(lith):
    lith = lith if isinstance(lith, str) else ""
    if VOLCANIC.search(lith):
        return "v"
    if UNCONSOL.search(lith):
        return "dots"
    if PLUTONIC.search(lith):
        return "cross"
    return None


# =====================================================================================
#  SOURCES
# =====================================================================================
class Source:
    """Unités (polygones + uid), table des unités, failles, CRS métrique, plage d'échelles."""

    def __init__(self, name, continent, units, tab, faults, px_range, min_land=0.55):
        self.name, self.continent = name, continent
        self.units, self.tab, self.faults = units, tab, faults
        self.px_range, self.min_land = px_range, min_land
        self.crs = units.crs
        _ = units.sindex
        if faults is not None and len(faults):
            _ = faults.sindex
        self.lut_rgb = np.zeros((int(tab.index.max()) + 1, 3), np.float32)
        for uid, r in tab.iterrows():
            self.lut_rgb[uid] = r.rgb
        self.codes = tab["code"].to_dict()
        self.pref = tab["pref"].to_dict()

    points = None       # GeoDataFrame optionnel (kind, az, dip) : pendages, sondages, carrières

    def points_px(self, x0, y1, w, m):
        """Mesures structurales réelles de la fenêtre en px internes, ou None si la source n'en a pas."""
        if self.points is None:
            return None
        p = self.points.cx[x0:x0 + w, y1 - w:y1]
        return [((g.x - x0) / m, (y1 - g.y) / m, k, float(a), int(d)) for g, k, a, d in zip(p.geometry, p.kind, p.az, p.dip)]

    def unit_meta(self, uid):
        r = self.tab.loc[uid]
        return {"unit": str(r.code), "age": str(r.age or ""), "lithology": str(r.lith or "")[:120]}


def _clean(g, crs, simplify_m=0.0):
    g = g[g.geometry.notnull() & ~g.geometry.is_empty].to_crs(crs)
    g["geometry"] = g.geometry.apply(lambda x: x if x.is_valid else make_valid(x))
    if simplify_m:
        g["geometry"] = g.geometry.simplify(simplify_m, preserve_topology=True)
    g = g[~g.geometry.is_empty & g.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
    return g.reset_index(drop=True)


def _read(path, **kw):
    for mode in ("fix", "ignore"):
        try:
            return gpd.read_file(path, on_invalid=mode, **kw)
        except Exception:
            pass
    return gpd.read_file(path, **kw)


def printed_code(code, sgmc=""):
    """Étiquette telle qu'imprimée sur une carte, et non telle que codée dans la base de données.

    Dans les bases USGS, « @ », « & », « _ » ou un « ? » isolé sont des touches de police : Trias, Pennsylvanien,
    Cambrien... SGMC_LABEL donne l'équivalent en clair (« @Pcs » -> « TRPcs;0 » -> « TRPcs »).
    Les suffixes « _h », « .ml » (Australie) et les « * » (GMNA) sont des notes de base, jamais imprimées."""
    code = str(code).strip()
    if sgmc and re.search(r"[^A-Za-z0-9]", code):
        code = re.sub("CA", "Є", str(sgmc).split(";")[0].replace("PA", "IP"))
    code = re.sub(r"[*;]+", "", code)
    code = re.sub(r"(_[a-z]*|\.[a-z]{1,2}_?)$", "", code)
    return "" if code.lower() in ("none", "nan", "playa", "?") else code


def build_units(g, key, code, age, lith, order=None):
    """Attribue un uid par unité (clé) et construit la table des unités."""
    g = g.copy()
    g["_key"] = g[key].astype(str).fillna("?")
    keys = pd.Index(sorted(g["_key"].unique()))
    g["uid"] = keys.get_indexer(g["_key"]) + 1
    g["order"] = order if order is not None else 0
    first = g.drop_duplicates("uid").set_index("uid").sort_index()
    tab = pd.DataFrame(index=first.index)
    tab["code"] = (first[code] if code in first else first["_key"]).fillna("").astype(str).map(printed_code).str.slice(0, 10)
    tab["age"] = (first[age] if isinstance(age, str) else age(first)).fillna("").astype(str)
    tab["lith"] = (first[lith] if isinstance(lith, str) else lith(first)).fillna("").astype(str)
    tab["rgb"] = [base_color(a, l) for a, l in zip(tab.age, tab.lith)]
    tab["pref"] = [pattern_pref(l) for l in tab.lith]
    return g[["uid", "order", "geometry"]], tab


def load_gmna(units_shp, faults_shp, crs):
    u = _clean(_read(units_shp), crs)
    agef = lambda d: d["MIN_AGE"].fillna("").astype(str) + " / " + d["MAX_AGE"].fillna("").astype(str)
    lithf = lambda d: d["ROCKTYPE"].fillna("").astype(str) + " " + d["LITHOLOGY"].fillna("").astype(str)
    units, tab = build_units(u, "UNIT_ABBRE", "UNIT_ABBRE", agef, lithf)
    f = _read(faults_shp).to_crs(crs)
    f = f[f.geometry.notnull()].reset_index(drop=True)
    f["kind"] = "generic"
    f["concealed"] = False
    return Source("GMNA", "North America", units, tab, f[["kind", "concealed", "geometry"]], (300, 600))


def load_geolim(gpkg, simplify_m=40):
    g = _clean(gpd.read_file(gpkg), "EPSG:3035", simplify_m)
    abbr = {"mix carbonate rocks": "Cm", "sandstone": "Ss", "claystone": "Cl", "pure carbonate rocks": "Cp",
            "acid rocks": "γ", "mafic rocks": "β", "peat": "Pt", "water": "", "metamorphic rocks": "M",
            "intermediate rocks": "δ", "gypsum evaporite": "Ev"}
    g["code"] = g["litho_irpi"].map(abbr).fillna("?")
    units, tab = build_units(g, "litho_irpi", "code", lambda d: pd.Series("", index=d.index), "litho_irpi")
    return Source("GEO-LiM", "Europe", units, tab, None, (90, 420))


def load_ethiopia(shp, simplify_m=40):
    g = _clean(_read(shp), "EPSG:32637", simplify_m)
    agef = lambda d: (d["ODD2_od"].fillna("").astype(str) + " " + d["UTVAR2_od"].fillna("").astype(str) + " "
                      + d["ERA2_od"].fillna("").astype(str) + " " + d["ERA1_do"].fillna("").astype(str))
    lithf = lambda d: d["HOR_TYP"].fillna("").astype(str) + " " + d["HOR_KARTO"].fillna("").astype(str)
    g["code"] = g["legend_loo"].fillna(g["IDX"]).astype(str)
    units, tab = build_units(g, "N_LEG_ID", "code", agef, lithf)
    return Source("UNESCO-Ethiopia", "Africa", units, tab, None, (90, 420))


GA_LAYERS = ["Pre_Neoproterozoic", "Neoproterozoic", "Paleozoic", "Mesozoic", "Cenozoic"]  # du plus vieux au plus jeune


def load_australia(folder, simplify_m=60):
    """Couches par ère EMPILÉES : on dessine la plus jeune par-dessus (ordre de peinture)."""
    folder = Path(folder)
    parts, flts = [], []
    for i, era in enumerate(GA_LAYERS):
        p = folder / f"{era}GeologicalUnitPolygons1M.shp"
        if p.exists():
            g = _clean(_read(p, columns=["MAPSYMBOL", "PLOTSYMBOL", "GEOLHIST", "LITHOLOGY"]), "EPSG:3577", simplify_m)
            g["order"] = i
            parts.append(g)
        q = folder / f"{era}ShearDisplacementLines1M.shp"
        if q.exists():
            f = _read(q, columns=["EXPOSURE", "MVTTYPE"]).to_crs("EPSG:3577")
            f["geometry"] = f.geometry.simplify(simplify_m)
            flts.append(f)
    g = pd.concat(parts, ignore_index=True)
    units, tab = build_units(g, "MAPSYMBOL", "MAPSYMBOL", "GEOLHIST", "LITHOLOGY", order=g["order"].values)
    f = pd.concat(flts, ignore_index=True)
    f = f[f.geometry.notnull() & ~f.geometry.is_empty].reset_index(drop=True)
    mv = f["MVTTYPE"].fillna("").str.lower()
    f["kind"] = np.where(mv.str.contains("thrust|reverse"), "thrust", np.where(mv.str.contains("normal"), "normal", "generic"))
    f["concealed"] = f["EXPOSURE"].fillna("").str.lower().str.contains("conceal|inferred|buried")
    return Source("GA-Australia", "Oceania", units, tab, gpd.GeoDataFrame(f[["kind", "concealed"]], geometry=f.geometry, crs=f.crs),
                  (100, 450))


# Codes de lignes des cartes d'état USGS OF 2005-1305 (métadonnées CAmetadata.txt)
ARC_FAULT = {4, 5, 10, 11, 30, 31, 32, 52, 53, 57, 58, 87, 88, 89, 90, 91, 92, 100, 109, 113, 114, 115, 116}
ARC_THRUST, ARC_NORMAL = {10, 11, 53}, {4, 5, 52}
ARC_CONCEALED = {32, 52, 53, 57, 58, 90, 92, 100, 115, 116}


def load_usgs_state(poly_shp, arc_shp, name, simplify_m=30):
    g = _clean(_read(poly_shp), "EPSG:5070", simplify_m)
    g = g[~g["ORIG_LABEL"].astype(str).str.lower().isin(["water", "h2o"])].reset_index(drop=True)
    # Californie et Nevada : leurs étiquettes sont déjà en clair, un « ? » y est un vrai doute du géologue
    clear = name in ("USGS-California", "USGS-Nevada") or "SGMC_LABEL" not in g
    g["print"] = [printed_code(c, "" if clear else s) for c, s in zip(g.ORIG_LABEL, g.ORIG_LABEL if clear else g.SGMC_LABEL)]
    units, tab = build_units(g, "ORIG_LABEL", "print", "UNIT_AGE",
                             lambda d: d["ROCKTYPE1"].fillna("").astype(str) + " " + d["ROCKTYPE2"].fillna("").astype(str))
    a = _read(arc_shp, columns=["ARC_CODE"]).to_crs("EPSG:5070")
    a = a[a["ARC_CODE"].isin(ARC_FAULT)].reset_index(drop=True)
    a["kind"] = np.where(a.ARC_CODE.isin(ARC_THRUST), "thrust", np.where(a.ARC_CODE.isin(ARC_NORMAL), "normal", "generic"))
    a["concealed"] = a.ARC_CODE.isin(ARC_CONCEALED)
    return Source(name, "North America", units, tab, a[["kind", "concealed", "geometry"]], (80, 380), min_land=0.8)


# =====================================================================================
#  RASTERISATION D'UNE FENÊTRE
# =====================================================================================
def raster_units(src, x0, y1, px, n):
    """Carte des uid (n x n) d'une fenêtre ; ordre de peinture respecté (jeune par-dessus)."""
    tr = from_origin(x0, y1, px, px)
    win = box(x0, y1 - n * px, x0 + n * px, y1)
    idx = src.units.sindex.query(win, predicate="intersects")
    if len(idx) == 0:
        return np.zeros((n, n), np.int32), win
    sel = src.units.iloc[idx]
    if sel["order"].nunique() > 1:
        sel = sel.sort_values("order", kind="stable")
    U = rasterize(zip(sel.geometry.values, sel.uid.values), out_shape=(n, n), transform=tr, fill=0, dtype="int32")
    return U, win


def fault_lines_px(src, win, x0, y1, px, rng=None):
    """Failles de la fenêtre en coordonnées pixel (à l'échelle px)."""
    out = []
    if src.faults is None or not len(src.faults):
        return out
    f = src.faults.iloc[src.faults.sindex.query(win.buffer(px * 4), predicate="intersects")]
    for geom, kind, conc in zip(f.geometry.values, f["kind"].values, f["concealed"].values):
        geom = geom.intersection(win.buffer(px * 4))
        for line in getattr(geom, "geoms", [geom]):
            if line.geom_type != "LineString" or line.length < px:
                continue
            xy = np.asarray(line.coords)[:, :2]
            out.append(((xy[:, 0] - x0) / px, (y1 - xy[:, 1]) / px, kind, bool(conc)))
    return out


MMU_AREA, MMU_RAD = 40, 1.5   # unité minimale de cartographie (px de la tuile finale) : aire et demi-épaisseur


def generalize(U, s=1, min_area=MMU_AREA, min_rad=MMU_RAD, passes=3):
    """Généralisation cartographique : tout polygone (composante connexe d'une même valeur) trop petit
    ou trop fin pour être visible sous les traits de contour est absorbé par ses voisins (pixel le plus proche).
    s = pixels internes par pixel final (rendu sur-échantillonné)."""
    U = np.asarray(U)
    for _ in range(passes):
        lab = cc_label(U, background=-1, connectivity=1)
        n = int(lab.max())
        if n <= 1:
            break
        area = np.bincount(lab.ravel(), minlength=n + 1)
        b = np.zeros(lab.shape, bool)
        d = lab[:, 1:] != lab[:, :-1]
        b[:, 1:] |= d; b[:, :-1] |= d
        d = lab[1:, :] != lab[:-1, :]
        b[1:, :] |= d; b[:-1, :] |= d
        dist = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        core = np.bincount(lab[dist >= min_rad * s], minlength=n + 1) > 0     # le polygone contient un disque de rayon min_rad
        small = (area < min_area * s * s) | ~core
        small[0] = False
        rm = small[lab]
        if not rm.any() or rm.all():
            break
        _, near = cv2.distanceTransformWithLabels(rm.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        val = np.zeros(int(near.max()) + 1, U.dtype)
        val[near[~rm]] = U[~rm]
        U = np.where(rm, val[near], U)
    return U


def instances(U):
    """Composantes connexes d'une même unité -> instances (0 = vide)."""
    inst = cc_label(U, background=0, connectivity=1).astype(np.int32)
    return inst


def faults_gt(lines, scale=1.0, n=TILE):
    img = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(img)
    for xs, ys, _, _ in lines:
        pts = list(zip(xs * scale, ys * scale))
        if len(pts) > 1:
            d.line(pts, fill=1, width=1)
    return np.asarray(img, np.uint8)


# =====================================================================================
#  RENDU : voir map_renderer.py (plaques d'encre, fond topographique, papier, scanner)
# =====================================================================================
def render_map(src, U, lines, rng, px_m, overrides=None, layers=False, window=None, topo="auto"):
    """U : uid (N x N px internes, marge PAD comprise) ; lines : failles dans le même repère. Retourne (rgb TILE x TILE, édition).
    window = (x0, y1) du coin haut-gauche du canevas en mètres : sert à chercher le vrai fond topographique de l'endroit.
    overrides : force des choix d'édition (style, palette='mono', contacts=False, topo, hillshade, age, fold, quality...).
    topo : 'auto', 'offline' (jamais de réseau), None, ou un topo_base.Topo déjà prêt."""
    uids = [int(u) for u in np.unique(U) if u > 0]
    style = (overrides or {}).get("style") or MR.style_for(px_m)
    points = None
    if window is not None:
        x0, y1 = window
        w = MR.CANVAS * px_m
        if topo in ("auto", "offline"):
            t_rng = np.random.default_rng(int(rng.integers(1 << 31)))
            topo = None if style == "atlas" and rng.random() < 0.5 else TB.get_topo(
                src.crs, x0, y1 - w, x0 + w, y1, px_m, t_rng, src.continent, online=topo == "auto")
        points = src.points_px(x0, y1, w, px_m / SS)
    else:
        topo = None
    lang = TB.language(src.continent, src.crs)
    return MR.render(U, lines, {u: src.lut_rgb[u] for u in uids}, src.codes, src.pref, rng, px_m, overrides, layers,
                     topo=topo, points=points, lang=lang, world=window)


# =====================================================================================
#  ÉCHANTILLONNAGE SPATIAL (split train / val / test par blocs géographiques)
# =====================================================================================
class BlockSplit:
    def __init__(self, src, block_m, seed, val=0.1, test=0.1, min_land=0.3):
        x0, y0, x1, y1 = src.units.total_bounds
        self.x0, self.y0, self.b = x0, y0, block_m
        nx, ny = int(np.ceil((x1 - x0) / block_m)), int(np.ceil((y1 - y0) / block_m))
        rng = np.random.default_rng(seed)
        # part de terre de chaque bloc, sur un masque grossier (5 km)
        cell = 5000.0
        k = int(round(block_m / cell))
        mask = rasterize(((g, 1) for g in src.units.geometry.values), out_shape=(ny * k, nx * k),
                         transform=from_origin(x0, y0 + ny * block_m, cell, cell), fill=0, dtype="uint8")
        frac = mask.reshape(ny, k, nx, k).mean(axis=(1, 3))[::-1]      # ligne 0 = sud
        land = [(i, j) for i in range(nx) for j in range(ny) if frac[j, i] >= min_land]
        order = rng.permutation(len(land))
        n_val, n_test = max(1, round(val * len(land))), max(1, round(test * len(land)))
        self.split = {}
        for k, o in enumerate(order):
            self.split[land[o]] = "validation" if k < n_val else ("test" if k < n_val + n_test else "train")
        self.blocks = {s: [b for b, v in self.split.items() if v == s] for s in ("train", "validation", "test")}

    def window_split(self, x0, y0, x1, y1):
        i0, i1 = int((x0 - self.x0) // self.b), int((x1 - self.x0) // self.b)
        j0, j1 = int((y0 - self.y0) // self.b), int((y1 - self.y0) // self.b)
        s = {self.split.get((i, j), "none") for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)}
        s.discard("none")
        return s.pop() if len(s) == 1 else None


def tile_from_window(src, x0, y1, px, rng, overrides=None, layers=False, topo="auto", check=None):
    """Rend la tuile dont le coin haut-gauche est (x0, y1), résolution px (m). Vérité et image viennent du même tableau U.
    check(Uf) -> False : fenêtre refusée avant le rendu (rend None)."""
    cx0, cy1 = x0 - PAD * px, y1 + PAD * px
    U, win = raster_units(src, cx0, cy1, px / SS, N)
    U = generalize(U, SS)
    U_ds = U[SS // 2::SS, SS // 2::SS]
    Uf = generalize(U_ds, 1)       # le sous-échantillonnage peut couper des isthmes fins -> on aligne U avant le rendu
    diff = U_ds != Uf
    if diff.any():
        U = np.where(np.kron(diff, np.ones((SS, SS), bool)), np.kron(Uf, np.ones((SS, SS), Uf.dtype)), U)
    Uf = Uf[PAD:PAD + TILE, PAD:PAD + TILE]
    if check is not None and not check(Uf):
        return None
    lines = fault_lines_px(src, win, cx0, cy1, px / SS)
    rgb, ed = render_map(src, U, lines, rng, px, overrides, layers, window=(cx0, cy1), topo=topo)
    flt = faults_gt(lines, 1 / SS, CANVAS)[PAD:PAD + TILE, PAD:PAD + TILE]
    texts = ed.pop("_texts", [])
    meta = {"bounds": [x0, y1 - TILE * px, x0 + TILE * px, y1], "px_size_m": px, "edition": ed, "texts": texts}
    return rgb, instances(Uf), Uf, flt, meta


def synth_tile(src, bs, split, rng, max_tries=60, overrides=None, layers=False, topo="auto"):
    """Tire une fenêtre entièrement contenue dans des blocs du split demandé, et la rend."""
    lo, hi = src.px_range

    def check(Uf):
        nu = len(np.unique(Uf[Uf > 0]))
        return (Uf > 0).mean() >= src.min_land and nu >= 2 and not (nu < 4 and rng.random() < 0.6)

    for _ in range(max_tries):
        hi_eff = min(hi, 0.9 * bs.b / TILE)          # la fenêtre doit pouvoir tenir dans un bloc
        px = float(np.exp(rng.uniform(np.log(min(lo, hi_eff)), np.log(hi_eff))))
        ext = TILE * px
        bi, bj = bs.blocks[split][rng.integers(len(bs.blocks[split]))]
        if rng.random() < 0.5:                        # entièrement dans le bloc tiré
            x0 = bs.x0 + bi * bs.b + rng.random() * (bs.b - ext)
            y1 = bs.y0 + bj * bs.b + ext + rng.random() * (bs.b - ext)
        else:                                         # libre (peut déborder sur des blocs du même split)
            cx = bs.x0 + (bi + rng.random()) * bs.b
            cy = bs.y0 + (bj + rng.random()) * bs.b
            x0, y1 = cx - rng.uniform(0.1, 0.9) * ext, cy + rng.uniform(0.1, 0.9) * ext
        if bs.window_split(x0, y1 - ext, x0 + ext, y1) != split:
            continue
        res = tile_from_window(src, x0, y1, px, rng, overrides, layers, topo, check)
        if res is not None:
            return res
    return None


def inst_units(src, inst, Uf):
    """Pour chaque instance : son unité (code, âge, lithologie)."""
    n = int(inst.max())
    if n == 0:
        return {}
    uid = ndi.maximum(Uf, inst, np.arange(1, n + 1)).astype(int)
    return {str(i + 1): src.unit_meta(u) for i, u in enumerate(uid)}


# =====================================================================================
#  ENCODAGE (format publiable : PNG dans Parquet)
# =====================================================================================
def png_bytes(arr, mode=None):
    buf = io.BytesIO()
    if arr.dtype == np.uint16 or mode == "I;16":
        Image.fromarray(arr.astype(np.uint16)).save(buf, "PNG", optimize=False)
    else:
        Image.fromarray(arr).save(buf, "PNG", optimize=False)
    return buf.getvalue()


def make_record(tid, source, continent, kind, split, crs, rgb, inst, flt, meta, units):
    if inst.max() > 65535:
        raise ValueError("trop d'instances")
    return {
        "id": tid, "source": source, "continent": continent, "kind": kind, "split": split,
        "image": {"bytes": png_bytes(rgb), "path": f"{tid}.png"},
        "instances": {"bytes": png_bytes(inst.astype(np.uint16)), "path": f"{tid}_inst.png"},
        "faults": {"bytes": png_bytes((flt > 0).astype(np.uint8) * 255), "path": f"{tid}_faults.png"},
        "n_instances": int(inst.max()),
        "land_fraction": float((inst > 0).mean()),
        "fault_pixels": int((flt > 0).sum()),
        "px_size_m": float(meta["px_size_m"]),
        "crs": str(crs),
        "bounds": [float(v) for v in meta["bounds"]],
        "units": json.dumps(units, ensure_ascii=False),
        "render": json.dumps(meta.get("edition", {}), ensure_ascii=False),
        "texts": json.dumps(meta.get("texts", []), ensure_ascii=False),
    }


# =====================================================================================
#  CONSTRUCTION DU DATASET UNIQUE (réel + synthétique, 4 continents) -> Parquet
# =====================================================================================
import os, time, multiprocessing as mp
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from rasterio.windows import Window

SPLITS = ("train", "validation", "test")
_IMG = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
_FIELDS = [("id", pa.string()), ("source", pa.string()), ("continent", pa.string()), ("kind", pa.string()),
           ("split", pa.string()), ("image", _IMG), ("instances", _IMG), ("faults", _IMG),
           ("n_instances", pa.int32()), ("land_fraction", pa.float32()), ("fault_pixels", pa.int32()),
           ("px_size_m", pa.float32()), ("crs", pa.string()), ("bounds", pa.list_(pa.float64())),
           ("units", pa.string()), ("render", pa.string()), ("texts", pa.string())]


def arrow_schema():
    """Schéma Parquet + métadonnées 'huggingface' (le viewer HF affiche alors les images)."""
    try:
        from datasets import Features, Value, Image as HFImage, Sequence
        f = Features({"id": Value("string"), "source": Value("string"), "continent": Value("string"),
                      "kind": Value("string"), "split": Value("string"), "image": HFImage(),
                      "instances": HFImage(), "faults": HFImage(), "n_instances": Value("int32"),
                      "land_fraction": Value("float32"), "fault_pixels": Value("int32"),
                      "px_size_m": Value("float32"), "crs": Value("string"), "bounds": Sequence(Value("float64")),
                      "units": Value("string"), "render": Value("string"), "texts": Value("string")})
        return f.arrow_schema
    except Exception as ex:
        print("datasets indisponible, schéma sans métadonnées HF :", ex)
        return pa.schema(_FIELDS)


class ShardWriter:
    def __init__(self, out_dir, shard_rows=500):
        self.dir = Path(out_dir) / "data"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.schema, self.n = arrow_schema(), shard_rows
        from collections import defaultdict
        self.buf, self.k, self.count = defaultdict(list), defaultdict(int), defaultdict(int)
        self.index = []

    def add(self, rec):
        s = rec["split"]
        self.buf[s].append(rec)
        self.count[s] += 1
        self.index.append({k: rec[k] for k in ("id", "source", "continent", "kind", "split", "n_instances",
                                                "land_fraction", "fault_pixels", "px_size_m")})
        if len(self.buf[s]) >= self.n:
            self.flush(s)

    def flush(self, s):
        if not self.buf[s]:
            return
        cols = {name: [r[name] for r in self.buf[s]] for name in self.schema.names}
        tbl = pa.Table.from_pydict(cols, schema=self.schema)
        pq.write_table(tbl, self.dir / f"{s}-{self.k[s]:05d}.parquet", compression="zstd")
        self.k[s] += 1
        self.buf[s] = []

    def close(self):
        for s in list(self.buf):
            self.flush(s)
        df = pd.DataFrame(self.index)
        df.to_csv(self.dir.parent / "index.csv", index=False)
        return df


def real_tiles(raster_path, src, bs, name, writer, easy_frac=0.2, min_cover=0.5, seed=0):
    """Tuiles réelles (scan + vecteurs alignés), grille sans recouvrement, split par blocs géographiques."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    with rasterio.open(raster_path) as s:
        cands = []
        for r in range(0, s.height - TILE + 1, TILE):
            for c in range(0, s.width - TILE + 1, TILE):
                win = Window(c, r, TILE, TILE)
                x0, y0, x1, y1 = rasterio.windows.bounds(win, s.transform)
                split = bs.window_split(x0, y0, x1, y1)
                if split is None:
                    continue
                rgb = np.transpose(s.read([1, 2, 3], window=win), (1, 2, 0))
                if rgb.mean() > 248 or rgb.mean() < 5:
                    continue
                tr = rasterio.windows.transform(win, s.transform)
                U, w = raster_units(src, tr.c, tr.f, tr.a, TILE)
                if (U > 0).mean() < min_cover:
                    continue
                nu = len(np.unique(U[U > 0]))
                lines = fault_lines_px(src, w, tr.c, tr.f, tr.a)
                nf = int(faults_gt(lines, 1.0).sum())
                cands.append((r, c, split, nu >= 3 or nf > 30))
        rich = [k for k in cands if k[3]]
        easy = [k for k in cands if not k[3]]
        n_easy = min(len(easy), int(round(easy_frac / (1 - easy_frac) * len(rich))))
        easy = [easy[i] for i in rng.choice(len(easy), n_easy, replace=False)] if n_easy else []
        n = {sp: 0 for sp in SPLITS}
        for r, c, split, _ in rich + easy:
            win = Window(c, r, TILE, TILE)
            tr = rasterio.windows.transform(win, s.transform)
            rgb = np.ascontiguousarray(np.transpose(s.read([1, 2, 3], window=win), (1, 2, 0)))
            U, w = raster_units(src, tr.c, tr.f, tr.a, TILE)
            U = generalize(U, 1)
            lines = fault_lines_px(src, w, tr.c, tr.f, tr.a)
            inst, flt = instances(U), faults_gt(lines, 1.0)
            meta = {"bounds": list(rasterio.windows.bounds(win, s.transform)), "px_size_m": abs(tr.a),
                    "edition": {"raster": Path(raster_path).name, "row": r, "col": c}}
            writer.add(make_record(f"{name}_r{r}_c{c}", src.name, src.continent, "real", split, src.crs,
                                   rgb, inst, flt, meta, inst_units(src, inst, U)))
            n[split] += 1
    print(f"  {name} : {sum(n.values())} tuiles réelles {n} en {time.time() - t0:.0f} s", flush=True)
    return n


_SOURCES, _SPLITTERS = {}, {}


def _synth_job(job):
    name, split, i, seed = job
    src, bs = _SOURCES[name], _SPLITTERS[name]
    rng = np.random.default_rng(seed)
    for _ in range(30):
        res = synth_tile(src, bs, split, rng)
        if res is not None:
            rgb, inst, Uf, flt, meta = res
            tid = f"{src.name}_synth_{split}_{i:05d}"
            return make_record(tid, src.name, src.continent, "synthetic", split, src.crs, rgb, inst, flt, meta,
                               inst_units(src, inst, Uf))
    return None


def build_synthetic(sources, splitters, counts, writer, val=0.1, test=0.1, seed=2026, workers=None):
    _SOURCES.update(sources)
    _SPLITTERS.update(splitters)
    jobs = []
    for name, n in counts.items():
        if name not in sources:
            continue
        per = {"validation": int(round(n * val)), "test": int(round(n * test))}
        per["train"] = n - per["validation"] - per["test"]
        for split, k in per.items():
            jobs += [(name, split, i, _seed(seed, name, split, i)) for i in range(k)]
    np.random.default_rng(seed).shuffle(jobs)
    workers = workers or os.cpu_count()
    t0, done, fail = time.time(), 0, 0
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for rec in pool.imap_unordered(_synth_job, jobs, chunksize=4):
            if rec is None:
                fail += 1
                continue
            writer.add(rec)
            done += 1
            if done % 250 == 0:
                el = time.time() - t0
                print(f"  synthétique : {done}/{len(jobs)}  ({el:.0f} s, reste ~{el / done * (len(jobs) - done):.0f} s)", flush=True)
    print(f"  synthétique terminé : {done} tuiles, {fail} échecs, {time.time() - t0:.0f} s", flush=True)


def decode(rec):
    """Ligne Parquet -> (rgb uint8 HxWx3, inst int32 HxW, faults uint8 HxW {0,1}). Utilisé à l'entraînement."""
    rgb = np.asarray(Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB"))
    inst = np.asarray(Image.open(io.BytesIO(rec["instances"]["bytes"]))).astype(np.int32)
    flt = (np.asarray(Image.open(io.BytesIO(rec["faults"]["bytes"]))) > 0).astype(np.uint8)
    return rgb, inst, flt
