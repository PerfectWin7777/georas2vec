"""Reconstruction complète du jeu v4 : toutes les cartes synthétiques sont redessinées depuis les vecteurs d'origine
(`fetch_sources.py`), les vrais scans sont repris à l'octet près. Rien n'est jamais écrit sur la branche `main`.

Étapes (chacune reprend où elle s'est arrêtée ; `--part k/n` partage le travail entre machines) :

    python dataset/rebuild_v4.py protect                 # emprises val/test à ne jamais toucher -> protected_eval.json
    python dataset/rebuild_v4.py synth --split eval      # val + test synthétiques, puis `protect` à nouveau
    python dataset/rebuild_v4.py synth --split train --part 0/4
    python dataset/rebuild_v4.py reals                   # vrais scans + leurs copies dégradées
    python dataset/rebuild_v4.py merge                   # mélange, data/*.parquet, index.csv
    python dataset/rebuild_v4.py check                   # contrôle indépendant du résultat
Sur un petit disque : `synth` et `reals` avec `--push --drop-local`, puis `merge --remote --passes 4` et `check --remote`.
"""
import argparse
import collections
import hashlib
import io
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / d) for d in ("dataset", "training", "georas2vec")]

import build_tiles as G  # noqa: E402
import build_v3 as B3  # noqa: E402
import build_v3_mini as BM  # noqa: E402
import build_v4_global as V4  # noqa: E402
import fetch_sources as FS  # noqa: E402

REPO, BASE_REV, BRANCH = "PerfectWin/georas2vec-v4", "f2d57883", "regen"
SPLITS = ("train", "validation", "test")
SEED = 2026
PER_FILE = 1000                                          # tuiles par fichier final
PROTECTED = Path(__file__).with_name("protected_eval.json")
# 009 et 034 sont entièrement couverts par des tuiles val/test de GEO-LiM : la garde anti-fuite y refuse tout, 066 et 004 les remplacent
BRGM = dict(BM.BRGM_SPLITS, train=["029", "021", "063", "073", "066", "004", "088", "024"])

# source -> (tuiles train, validation, test) : mêmes effectifs que le v4 précédent, copies remplacées par de nouvelles éditions
QUOTA = {"GMNA": (1440, 60, 60), "GA-Australia": (3840, 162, 162), "GEO-LiM": (3030, 130, 130), "USGS-California": (2160, 90, 90),
         "USGS-Nevada": (2040, 85, 85), "USGS-AZ": (480, 20, 20), "USGS-UT": (480, 20, 20), "USGS-ID": (480, 20, 20),
         "USGS-CO": (480, 20, 20), "UNESCO-Ethiopia": (1830, 80, 80),
         **{f"BRGM-{d}": (300, 0, 0) for d in BRGM["train"]}, "BRGM-050": (0, 100, 0), "BRGM-014": (0, 0, 100)}
BLOCK = {"GMNA": 600e3, "GA-Australia": 300e3, "GEO-LiM": 250e3, "UNESCO-Ethiopia": 200e3}            # USGS : 150 km
MACRO_QUOTA = {"Africa": (1702, 113, 136), "Asia": (1221, 0, 82), "Europe": (2814, 75, 128), "NorthAmerica": (4402, 644, 23),
               "Oceania": (3142, 0, 508), "SouthAmerica": (1898, 0, 0)}


# ------------------------------------------------------------------------------------------------ anti-fuite
_TF = {}


def _tf(a, b):
    if (a, b) not in _TF:
        _TF[a, b] = Transformer.from_crs(a, b, always_xy=True)
    return _TF[a, b]


def grid_points(b, n=9):
    x, y = np.meshgrid(np.linspace(b[0], b[2], n), np.linspace(b[1], b[3], n))
    return x.ravel(), y.ravel()


class Guard:
    """Emprises de validation / test. `free(crs, bounds)` est faux dès qu'une fenêtre en touche une, quelle que soit la projection :
    points de la fenêtre dans l'emprise, ou points de l'emprise dans la fenêtre."""

    def __init__(self, windows):
        self.by, self.back = collections.defaultdict(list), {}
        for w in windows:
            self.by[w["crs"]].append(w["bounds"])
        self.by = {c: np.array(b, float) for c, b in self.by.items()}
        P = [_tf(c, "EPSG:4326").transform(*map(np.array, zip(*[grid_points(x) for x in b]))) for c, b in self.by.items()]
        self.lon = np.concatenate([p[0] for p in P]) if P else np.zeros((0, 81))
        self.lat = np.concatenate([p[1] for p in P]) if P else np.zeros((0, 81))

    def hits(self, crs, b):
        lon, lat = _tf(crs, "EPSG:4326").transform(*grid_points(b))
        n = 0
        for c, B in self.by.items():
            x, y = _tf("EPSG:4326", c).transform(lon, lat)
            n += int(((x[None] > B[:, :1]) & (x[None] < B[:, 2:3]) & (y[None] > B[:, 1:2]) & (y[None] < B[:, 3:])).any(1).sum())
        if crs not in self.back:
            self.back[crs] = _tf("EPSG:4326", crs).transform(self.lon, self.lat)
        x, y = self.back[crs]
        return n + int(((x > b[0]) & (x < b[2]) & (y > b[1]) & (y < b[3])).any(1).sum())

    def free(self, crs, b):
        return self.hits(crs, b) == 0


class GuardedSplit:
    """Découpage spatial d'origine, qui refuse en plus toute fenêtre d'entraînement touchant une emprise protégée."""

    def __init__(self, bs, crs, guard):
        self.bs, self.crs, self.guard = bs, crs, guard
        self.x0, self.y0, self.b, self.blocks = bs.x0, bs.y0, bs.b, bs.blocks

    def window_split(self, *b):
        s = self.bs.window_split(*b)
        return None if s == "train" and not self.guard.free(self.crs, b) else s


def load_guard():
    return Guard(json.loads(PROTECTED.read_text())["windows"])


# ------------------------------------------------------------------------------------------------ sources vectorielles
def load_source(name, folder):
    """Source prête à l'emploi, gardée sur disque après la première lecture (l'Australie met 2 min 30 à se charger)."""
    p = Path(folder) / f"_{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = _load_source(name, folder)
    tmp = p.with_suffix(f".{os.getpid()}")
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(p)
    return out


def _load_source(name, folder):
    """(Source, découpage) ; la graine `_seed(2026, nom)` redonne exactement les blocs du jeu v1."""
    def shp(d, pattern):
        found = sorted(Path(d).rglob(pattern))
        if not found:
            raise FileNotFoundError(f"{name} : aucun {pattern} dans {d}")
        return found[0]
    if name.startswith("BRGM-"):
        dep = name[5:]
        d = FS.unpack(f"GEO050K_HARM_{dep}.zip", folder)
        raw = d.parent
        src = BM.load_brgm_source(dep, str(raw))
        return src, BM._FixedSplit(src, next(s for s, v in BRGM.items() if dep in v))
    if name == "GMNA":
        d = FS.unpack("gmna_shapefiles.zip", folder)
        src = G.load_gmna(shp(d, "Geologic_units.shp"), shp(d, "Faults.shp"), FS.load_manifest()["gmna_shapefiles.zip"]["crs"])
    elif name == "GA-Australia":
        src = G.load_australia(shp(FS.unpack("ga_149179_shapefiles.zip", folder), "CenozoicGeologicalUnitPolygons1M.shp").parent)
    elif name == "GEO-LiM":
        src = G.load_geolim(FS.fetch("geolim_3035_V2.gpkg", folder))
    elif name == "UNESCO-Ethiopia":
        src = G.load_ethiopia(shp(FS.unpack("eth_geo_1_1m.zip", folder), "*.shp"))
    else:
        st = {"USGS-California": "CA", "USGS-Nevada": "NV"}.get(name, name[-2:])
        d = FS.unpack(f"usgs_{st}geol_dd.zip", folder)
        src = G.load_usgs_state(shp(d, "*geol*poly*.shp"), shp(d, "*geol*arc*.shp"), name)
        src.px_range = (45.0, 380.0)
    return src, G.BlockSplit(src, BLOCK.get(name, 150e3), G._seed(SEED, name))


_CTX = {}


def vector_job(job):
    name, split, i = job
    src, bs = _CTX["src"], _CTX["bs"]
    for retry in range(6):
        rng = np.random.default_rng([G._seed(SEED, "rebuild_v4", name, split, i), retry])
        td = B3.make_synth_v3_tile(src, bs, split, rng, max_tries=25, min_inst=2, max_inst=350)
        if td is not None:
            return B3.make_v3_record(f"syn4_{name}_{split}_{i:05d}", "BRGM-50k-synth" if name.startswith("BRGM") else name, src.continent,
                                     "synthetic", split, str(src.crs), td)
    return None


# ------------------------------------------------------------------------------------------------ Macrostrat
def macro_tiles(cont, split):
    """Tuiles MVT du continent dont le bloc z=5 appartient au split, dans un ordre fixe et mélangé."""
    out = {}
    for reg, c, z, lon0, lat0, lon1, lat1 in V4.MACROSTRAT_REGIONS:
        if c != cont:
            continue
        x0, y1 = V4.lonlat_to_tile(lon0, lat0, z)
        x1, y0 = V4.lonlat_to_tile(lon1, lat1, z)
        for x in range(min(x0, x1), max(x0, x1) + 1):
            for y in range(min(y0, y1), max(y0, y1) + 1):
                if V4.macro_block_split(z, x, y) == split:
                    out.setdefault((z, x, y), reg)
    return sorted(((r, cont, *k) for k, r in out.items()), key=lambda t: hashlib.md5(repr(t).encode()).hexdigest())


def fetch_mvt(z, x, y, cache):
    p = Path(cache) / f"{z}_{x}_{y}.mvt"
    if p.exists():
        return p.read_bytes()
    err = None
    for k in range(5):
        try:
            req = urllib.request.Request(f"https://tiles.macrostrat.org/carto/{z}/{x}/{y}.mvt", headers={"User-Agent": "georas2vec-dataset/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                raw = r.read()
            tmp = p.with_suffix(f".{os.getpid()}")
            tmp.write_bytes(raw)
            tmp.replace(p)
            return raw
        except OSError as e:
            err = e
            time.sleep(1.5 * 2 ** k)
    raise RuntimeError(f"Macrostrat {z}/{x}/{y} : {err}")


def macro_job(job):
    (reg, cont, z, x, y), ed, split = job
    raw = fetch_mvt(z, x, y, _CTX["mvt"])
    if len(raw) < 200:
        return []
    guard = _CTX.get("guard")
    accept = (lambda *b: guard.free("EPSG:3857", b)) if split == "train" else None
    return V4.render_macrostrat_mvt(raw, reg, cont, z, x, y, n_crops=4, seed=G._seed(SEED, "macro4", z, x, y, ed) & 0x7FFFFFFF,
                                    accept=accept, tag=f"_e{ed}")


# ------------------------------------------------------------------------------------------------ écriture reprenable
class Store:
    """Dossier local + branche HF `regen` : un fichier déjà présent d'un côté ou de l'autre n'est pas refait."""

    def __init__(self, out, push, drop=False):
        self.out, self.push, self.drop, self.there = Path(out), push, drop, set()
        self.out.mkdir(parents=True, exist_ok=True)
        if push:
            assert BRANCH != "main"
            from huggingface_hub import HfApi
            self.api = HfApi(token=FS.token())
            self.api.create_branch(REPO, branch=BRANCH, revision=BASE_REV, repo_type="dataset", exist_ok=True)
            self.there = set(self.api.list_repo_files(REPO, repo_type="dataset", revision=BRANCH))

    def has(self, name):
        return (self.out / name).exists() or f"parts/{name}" in self.there

    def save(self, name, recs):
        p = self.out / name
        B3.write_v3_shard(recs, str(p))
        if self.push:
            for k in range(6):
                try:
                    self.api.upload_file(path_or_fileobj=str(p), path_in_repo=f"parts/{name}", repo_id=REPO, repo_type="dataset", revision=BRANCH)
                    break
                except Exception:                        # plusieurs machines poussent sur la même branche : on réessaie
                    if k == 5:
                        raise
                    time.sleep(random.uniform(2, 6) * (k + 1))
        size = p.stat().st_size
        if self.push and self.drop:                         # on n'efface la copie locale que si HF annonce la même taille
            info = self.api.get_paths_info(REPO, [f"parts/{name}"], repo_type="dataset", revision=BRANCH)
            assert info and info[0].size == size, f"envoi incomplet : {name}"
            p.unlink()
            self.there.add(f"parts/{name}")
        print(f"  [ÉCRIT] {name} : {len(recs)} tuiles, {size / 1e6:.0f} Mo", flush=True)


def run_synth(a):
    k, n = map(int, a.part.split("/"))
    store, ctx = Store(a.out, a.push, a.drop_local), mp.get_context("fork")
    splits = ("train",) if a.split == "train" else ("validation", "test")
    if a.split == "train":
        doc = json.loads(PROTECTED.read_text())
        assert doc["synthetic_eval"], "relancer `protect` après avoir généré validation et test"
        _CTX["guard"] = Guard(doc["windows"])
    only = set(filter(None, a.sources.split(",")))
    lim = a.limit or 10 ** 9
    for name, quota in QUOTA.items():
        if only and name not in only:
            continue
        todo = []
        for split in splits:
            ids = [i for i in range(min(lim, quota[SPLITS.index(split)])) if i % n == k]
            for c in range(0, len(ids), 250):
                f = f"syn_{name}_{split}_p{k}of{n}_{c // 250:02d}.parquet"
                if ids[c:c + 250] and not store.has(f):
                    todo.append((f, split, ids[c:c + 250]))
        if not todo:
            continue
        t0 = time.time()
        try:
            src, bs = load_source(name, a.sources_dir)
        except RuntimeError as err:
            print(f"[MANQUE] {name} : {err}", flush=True)
            continue
        _CTX["src"], _CTX["bs"] = src, GuardedSplit(bs, str(src.crs), _CTX["guard"]) if "guard" in _CTX else bs
        print(f"[SOURCE] {name} chargée en {time.time() - t0:.0f} s", flush=True)
        for f, split, ids in todo:
            t0 = time.time()
            with ctx.Pool(a.workers) as pool:
                recs = list(pool.imap_unordered(vector_job, [(name, split, i) for i in ids], chunksize=2))
            good = sorted((r for r in recs if r), key=lambda r: r["id"])
            print(f"[{name}/{split}] {len(good)}/{len(ids)} tuiles, {(time.time() - t0) / len(ids):.2f} s/tuile", flush=True)
            if good:
                store.save(f, good)
    if only and "Macrostrat" not in only:
        return
    _CTX["mvt"] = str(Path(a.sources_dir) / "mvt")
    Path(_CTX["mvt"]).mkdir(parents=True, exist_ok=True)
    for cont, quota in MACRO_QUOTA.items():
        for split in splits:
            q = min(lim, quota[SPLITS.index(split)])
            want = q // n + (k < q % n)
            f0 = f"syn_macro-{cont}_{split}_p{k}of{n}"
            if not want or store.has(f0 + "_00.parquet"):
                continue
            tiles = macro_tiles(cont, split)[k::n]
            jobs, recs, t0, bad = ((t, ed, split) for ed in range(6) for t in tiles), [], time.time(), 0
            with ctx.Pool(a.workers) as pool:
                while len(recs) < want:
                    batch = [j for _, j in zip(range(a.workers * 4), jobs)]
                    if not batch:
                        break
                    for res in [pool.apply_async(macro_job, (j,)) for j in batch]:
                        try:
                            recs += res.get(600)
                        except Exception as err:
                            bad += 1
                            print(f"  [MACRO] {type(err).__name__} {str(err)[:200]}", flush=True)
            recs = recs[:want]
            print(f"[Macrostrat/{cont}/{split}] {len(recs)}/{want} tuiles, {bad} erreurs, {(time.time() - t0) / max(1, len(recs)):.2f} s/tuile", flush=True)
            for c in reversed(range(0, len(recs), 500)):               # le fichier _00, témoin de fin, est écrit en dernier
                store.save(f"{f0}_{c // 500:02d}.parquet", recs[c:c + 500])


# ------------------------------------------------------------------------------------------------ vrais scans
def _raw(v):
    return v["bytes"] if isinstance(v, dict) else v


def main_files():
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi(token=FS.token()).list_repo_files(REPO, repo_type="dataset", revision=BASE_REV) if f.endswith(".parquet"))


def iter_main(cols=None):
    from huggingface_hub import hf_hub_download
    for f in main_files():
        p = hf_hub_download(REPO, f, repo_type="dataset", revision=BASE_REV, token=FS.token(), local_dir="/tmp/georas_v4_main")
        for b in pq.ParquetFile(p).iter_batches(batch_size=64, columns=cols):
            yield from b.to_pylist()
        os.remove(p)


def v1_meta():
    """id v1 -> (bounds, crs, taille du pixel) ; le v4 les avait perdus."""
    from huggingface_hub import HfFileSystem
    fs, out = HfFileSystem(token=FS.token()), {}
    for p in fs.glob("datasets/PerfectWin/georas2vec/data/*.parquet"):
        with fs.open(p, block_size=2 ** 18) as h:
            for r in pq.ParquetFile(h).read(columns=["id", "bounds", "crs", "px_size_m"]).to_pylist():
                out[r["id"]] = (r["bounds"], r["crs"], r["px_size_m"])
    return out


def fix_meta(r, v1):
    """Restaure emprise, projection et taille de pixel d'une ligne qui les a perdues."""
    key = r["id"][5:] if r["id"].startswith("hfv1_") else r["id"]
    if (not r.get("bounds") or not any(r["bounds"]) or not r.get("px_size_m")) and key in v1:
        r["bounds"], r["crs"], r["px_size_m"] = v1[key]
    return r


def run_reals(a):
    """Originaux repris à l'octet près ; encre et métadonnées complétées ; copies dégradées refaites avec leurs étiquettes exactes."""
    store, v1, buf, cnt = Store(a.out, a.push, a.drop_local), v1_meta(), collections.defaultdict(list), collections.Counter()
    ctx = mp.get_context("fork")

    def flush(kind, force=False):
        while len(buf[kind]) >= 500 or (force and buf[kind]):
            store.save(f"real_{kind}_{cnt[kind]:03d}.parquet", buf[kind][:500])
            del buf[kind][:500]
            cnt[kind] += 1

    idx = pd.read_csv(io.BytesIO(_hub_bytes("index.csv", BASE_REV)))
    copied = {i.split("_v4aug")[0] for i in idx[(idx.kind == "real") & idx.id.str.contains("_v4aug")].id}
    with ctx.Pool(a.workers) as pool:
        pending = []
        for r in iter_main():
            if r["kind"] != "real" or "_v4aug" in r["id"]:
                continue
            r = fix_meta(r, v1)
            if r.get("ink") is None:
                rgb, inst, flt = (np.asarray(Image.open(io.BytesIO(_raw(r[c])))) for c in ("image", "instances", "faults"))
                ink = V4.A3.derive_multilabel_ink(rgb[..., :3], inst.astype(np.int32), (flt > 0).astype(np.uint8), topo_mask=None)
                r["ink"] = {"bytes": G.png_bytes(B3.pack_ink_bitmask(ink)), "path": f"{r['id']}_ink.png"}
            buf[r["split"]].append(r)
            flush(r["split"])
            if r["id"] in copied:
                pending.append((r, pool.apply_async(V4._augment_existing_row, ((r, 2, G._seed(SEED, "aug4", r["id"])),))))
            if len(pending) >= 200:
                _drain(pending, buf, flush)
        _drain(pending, buf, flush)
    for kind in list(buf):
        flush(kind, True)
    print("[RÉELS] fichiers :", dict(cnt), flush=True)


def _drain(pending, buf, flush):
    for base, res in pending:
        for c in res.get(600):
            c["bounds"], c["crs"], c["units"] = base["bounds"], base["crs"], base["units"]
            buf["copies"].append(c)
    pending.clear()
    flush("copies")


def _hub_bytes(name, rev):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=rev, token=FS.token())).read_bytes()


# ------------------------------------------------------------------------------------------------ emprises protégées
def run_protect(a):
    """Vrais scans val/test + banc gelé v3_mini + val/test synthétiques neufs (s'ils existent dans --out)."""
    v1, win, lost = v1_meta(), [], []
    from huggingface_hub import HfFileSystem
    fs, cols = HfFileSystem(token=FS.token()), ["id", "kind", "split", "bounds", "crs", "px_size_m"]
    for f in main_files():
        if not f.startswith(("data/validation", "data/test")):
            continue
        with fs.open(f"datasets/{REPO}@{BASE_REV}/{f}", block_size=2 ** 18) as h:
            rows = pq.ParquetFile(h).read(columns=cols).to_pylist()
        for r in rows:
            frozen = not r["id"].startswith(("hfv1_", "macro_"))
            if r["kind"] == "real" or frozen:                     # le banc gelé garde ses anciennes tuiles : elles restent protégées
                r = fix_meta(r, v1)
                (win if any(r["bounds"]) else lost).append(dict(id=r["id"], split=r["split"], crs=r["crs"], bounds=[round(v, 1) for v in r["bounds"]]))
    n0 = len(win)
    for p in sorted(Path(a.out).glob("syn_*.parquet")):
        if "_validation_" in p.name or "_test_" in p.name:
            for r in pq.read_table(p, columns=cols).to_pylist():
                win.append(dict(id=r["id"], split=r["split"], crs=r["crs"], bounds=[round(v, 1) for v in r["bounds"]]))
    assert not lost, f"{len(lost)} tuiles d'évaluation sans emprise : {lost[:3]}"
    PROTECTED.write_text(json.dumps({"synthetic_eval": len(win) - n0, "windows": win}, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"[PROTÉGÉ] {n0} emprises réelles ou gelées + {len(win) - n0} synthétiques", flush=True)


# ------------------------------------------------------------------------------------------------ fusion
def _pull(name, tmp):
    """Télécharge un fichier de la branche de travail et contrôle sa taille."""
    from huggingface_hub import HfApi, hf_hub_download
    for k in range(6):
        try:
            p = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=BRANCH, token=FS.token(), local_dir=tmp))
            size = HfApi(token=FS.token()).get_paths_info(REPO, [name], repo_type="dataset", revision=BRANCH)[0].size
            if p.stat().st_size == size:
                return p
            p.unlink()
        except Exception:
            if k == 5:
                raise
        time.sleep(random.uniform(2, 6) * (k + 1))
    raise RuntimeError(f"téléchargement incomplet : {name}")


def remote_files(prefix):
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi(token=FS.token()).list_repo_files(REPO, repo_type="dataset", revision=BRANCH)
                  if f.startswith(prefix) and f.endswith(".parquet"))


def _remote_splits(name):
    from huggingface_hub import HfFileSystem
    with HfFileSystem(token=FS.token()).open(f"datasets/{REPO}@{BRANCH}/{name}", block_size=2 ** 18) as h:
        return pq.ParquetFile(h).read(columns=["split"])["split"].to_pylist()


def iter_files(names, tmp, ahead=3):
    """Fichiers distants un par un, dans l'ordre, avec `ahead` téléchargements d'avance ; chacun est effacé après usage."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(ahead) as ex:
        queue, rest = collections.deque(), iter(names)
        for f in [x for _, x in zip(range(ahead), rest)]:
            queue.append(ex.submit(_pull, f, tmp))
        while queue:
            p = queue.popleft().result()
            yield p
            p.unlink()
            f = next(rest, None)
            if f:
                queue.append(ex.submit(_pull, f, tmp))


def _push_final(p, name):
    from huggingface_hub import HfApi
    api = HfApi(token=FS.token())
    assert BRANCH != "main"
    for k in range(6):
        try:
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"final/{name}", repo_id=REPO, repo_type="dataset", revision=BRANCH)
            break
        except Exception:
            if k == 5:
                raise
            time.sleep(random.uniform(2, 6) * (k + 1))
    info = api.get_paths_info(REPO, [f"final/{name}"], repo_type="dataset", revision=BRANCH)
    assert info and info[0].size == Path(p).stat().st_size, f"envoi incomplet : {name}"


def run_merge(a):
    """Mélange global en mémoire bornée : chaque ligne part au hasard dans un des fichiers finaux.
    Avec --remote, les parts sont lues sur HF et les fichiers finaux envoyés dans `final/` ; --passes N relit les parts N fois et n'écrit
    à chaque passage qu'un N-ième des fichiers finaux, pour tenir sur un petit disque. Le tirage est le même quel que soit N."""
    import pyarrow as pa
    out, tmp = Path(a.final) / "data", Path(a.final) / "_tmp"
    out.mkdir(parents=True, exist_ok=True)
    names = remote_files("parts/") if a.remote else sorted(Path(a.out).glob("*.parquet"))
    count = collections.Counter()
    if a.remote:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            for x in ex.map(_remote_splits, names):
                count.update(x)
    else:
        for p in names:
            count.update(pq.read_table(p, columns=["split"])["split"].to_pylist())
    n = {s: max(1, round(c / PER_FILE)) for s, c in count.items()}
    print(f"[FUSION] {len(names)} parts, {dict(count)} tuiles -> {n} fichiers", flush=True)
    for turn in range(a.passes):
        done = Path(a.final) / f"_pass{turn}of{a.passes}.ok"
        if a.remote and done.exists():
            continue
        rng, shuf, W, buf, rows = np.random.default_rng(SEED), np.random.default_rng([SEED, turn]), {}, collections.defaultdict(list), []
        seen, twins = set(), 0

        def flush(key):
            if key not in W:
                W[key] = pq.ParquetWriter(out / f"{key[0]}-{key[1]:05d}.parquet", B3.V3_ARROW_SCHEMA, compression="zstd")
            t = pa.concat_tables(buf.pop(key))
            W[key].write_table(t.take(pa.array(shuf.permutation(len(t)))))

        for p in (iter_files(names, tmp) if a.remote else names):
            for b in pq.ParquetFile(p).iter_batches(batch_size=100):
                t = pa.Table.from_batches([b]).cast(B3.V3_ARROW_SCHEMA)
                keep = []                                       # deux régions Macrostrat voisines peuvent rendre la même tuile
                for i, (kind, im) in enumerate(zip(t["kind"].to_pylist(), t["image"].to_pylist())):
                    h = hashlib.sha256(im["bytes"]).digest()
                    if kind == "real" or h not in seen:
                        keep.append(i)
                    seen.add(h)
                twins += len(t) - len(keep)
                t = t.take(pa.array(keep, pa.int64()))
                rows.append(t.select(["id", "source", "continent", "kind", "split", "regime", "has_fault_gt", "n_instances", "land_fraction", "fault_pixels", "px_size_m"]).to_pandas())
                for i, s in enumerate(t["split"].to_pylist()):
                    key = (s, int(rng.integers(n[s])))
                    if key[1] % a.passes != turn:
                        continue
                    buf[key].append(t.slice(i, 1).combine_chunks())
                    if len(buf[key]) >= 40:
                        flush(key)
        for key in list(buf):
            flush(key)
        for w in W.values():
            w.close()
        if a.remote:
            for key in W:
                p = out / f"{key[0]}-{key[1]:05d}.parquet"
                _push_final(p, f"data/{p.name}")
                p.unlink()
            done.write_text("ok")
        print(f"[FUSION] passage {turn + 1}/{a.passes} : {len(W)} fichiers écrits", flush=True)
    if rows:
        idx = pd.concat(rows, ignore_index=True)
        idx.to_csv(Path(a.final) / "index.csv", index=False)
        if a.remote:
            _push_final(Path(a.final) / "index.csv", "index.csv")
        print(idx.groupby(["kind", "split"]).size().to_string(), flush=True)
        print(f"[FUSION] {twins} tuiles synthétiques identiques retirées", flush=True)


# ------------------------------------------------------------------------------------------------ contrôle
def _check_remote(name):
    """Contrôle le fichier tel qu'il est publié : téléchargé, lu, effacé."""
    p = _pull(name, _CTX["tmp"])
    try:
        return _check_file(str(p))
    finally:
        p.unlink()


def _check_file(p):
    from scipy import ndimage as ndi
    out = []
    pf = pq.ParquetFile(p)
    assert pf.schema_arrow.equals(B3.V3_ARROW_SCHEMA), f"schéma différent : {p}"
    for b in pf.iter_batches(batch_size=64):
        for r in b.to_pylist():
            im, t, f = (np.asarray(Image.open(io.BytesIO(r[c]["bytes"]))) for c in ("image", "instances", "faults"))
            ink = B3.unpack_ink_bitmask(np.asarray(Image.open(io.BytesIO(r["ink"]["bytes"])))) > 0 if r["ink"] else None
            e = []
            if im.shape != (512, 512, 3) or t.shape != (512, 512) or f.shape != (512, 512):
                e.append("dimensions")
            if im.std() < 3:
                e.append("image vide")
            if t.max() != r["n_instances"] or t.max() < 1:
                e.append("instances")
            if int((f > 0).sum()) != r["fault_pixels"]:
                e.append("failles")
            if ink is None:
                e.append("encre absente")
            if not r["px_size_m"] > 0:
                e.append("taille de pixel")
            if not any(r["bounds"]):
                e.append("emprise")
            cp = fp = np.nan
            if r["kind"] == "synthetic":
                if r["plate"] is None:
                    e.append("plaque absente")
                if not r["id"].startswith(("syn4_", "macro_")) or (r["id"].startswith("macro_") and "_e" not in r["id"]):
                    e.append("ancienne tuile synthétique")
                if ink is not None:
                    d = np.zeros((512, 512), bool)
                    d[:, 1:] |= t[:, 1:] != t[:, :-1]
                    d[1:] |= t[1:] != t[:-1]
                    if ink[1].any() and d.any():
                        cp = float(np.percentile(ndi.distance_transform_edt(~d)[ink[1]], 99))
                    if ink[3].any() and f.any():
                        fp = float(np.percentile(ndi.distance_transform_edt(f == 0)[ink[3]], 95))
            out.append(dict(id=r["id"], source=r["source"], kind=r["kind"], split=r["split"], crs=r["crs"], bounds=r["bounds"], err=";".join(e),
                            sha=hashlib.sha256(r["image"]["bytes"]).hexdigest(), contact=cp, faille=fp))
    return out


def run_check(a):
    if a.remote:
        _CTX["tmp"], files, job = str(Path(a.final) / "_tmp"), remote_files("final/data/"), _check_remote
        assert files, "aucun fichier dans final/data/"
    else:
        files, job = sorted(Path(a.final, "data").glob("*.parquet")) or sorted(Path(a.out).glob("*.parquet")), _check_file
    with mp.get_context("fork").Pool(a.workers) as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, map(str, files)) for r in x])
    rep = {"tuiles": len(d), "par_type": {f"{k[0]}/{k[1]}": int(v) for k, v in d.groupby(["kind", "split"]).size().items()},
           "anomalies": d[d.err != ""].err.value_counts().to_dict(), "ids_en_double": int(d.id.duplicated().sum()),
           "images_en_double": int(d.sha.duplicated().sum()), "contact_p99_max_px": float(d.contact.max()), "contact_p99_median_px": float(d.contact.median()),
           "faille_p95_max_px": float(d.faille.max()), "faille_p95_median_px": float(d.faille.median())}
    ev = d[d.split != "train"]
    g = Guard(ev[["crs", "bounds"]].to_dict("records") + json.loads(PROTECTED.read_text())["windows"])
    syn = d[(d.kind == "synthetic") & (d.split == "train")]
    bad = [i for i, c, b in zip(syn.id, syn.crs, syn.bounds) if not g.free(c, b)]
    rep["train_synth_touchant_val_test"], rep["exemples_fuite"] = len(bad), bad[:5]
    if a.compare_main:
        real = d[(d.kind == "real") & ~d.id.str.contains("_v4aug")].set_index("id").sha.to_dict()
        ref = {r["id"]: hashlib.sha256(_raw(r["image"])).hexdigest() for r in iter_main(["id", "kind", "image"]) if r["kind"] == "real" and "_v4aug" not in r["id"]}
        rep["vrais_scans"] = {"attendus": len(ref), "identiques": sum(real.get(k) == v for k, v in ref.items()), "manquants": len(set(ref) - set(real))}
    Path(a.final).mkdir(parents=True, exist_ok=True)
    d.drop(columns=["sha"]).to_csv(Path(a.final) / "check_tiles.csv", index=False)
    (Path(a.final) / "check_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["protect", "synth", "reals", "merge", "check"])
    ap.add_argument("--split", choices=["eval", "train"], default="train")
    ap.add_argument("--part", default="0/1", help="k/n : cette machine fait la part k sur n")
    ap.add_argument("--sources", default="", help="noms séparés par des virgules (défaut : toutes, Macrostrat compris)")
    ap.add_argument("--limit", type=int, default=0, help="essai : au plus N tuiles par source et par split")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--sources-dir", default="/tmp/georas_sources")
    ap.add_argument("--out", default="/tmp/rebuild_v4/parts")
    ap.add_argument("--final", default="/tmp/rebuild_v4/final")
    ap.add_argument("--push", action="store_true", help=f"envoie chaque fichier dans parts/ sur la branche HF `{BRANCH}`")
    ap.add_argument("--drop-local", action="store_true", help="avec --push : efface la copie locale une fois l'envoi vérifié")
    ap.add_argument("--compare-main", action="store_true", help="check : compare l'empreinte des vrais scans à celle de main")
    ap.add_argument("--remote", action="store_true", help="merge / check : lit et écrit sur la branche de travail HF au lieu du disque")
    ap.add_argument("--passes", type=int, default=1, help="merge : nombre de relectures des parts (moins de disque)")
    a = ap.parse_args()
    {"protect": run_protect, "synth": run_synth, "reals": run_reals, "merge": run_merge, "check": run_check}[a.step](a)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    import cv2
    cv2.setNumThreads(1)
    main()
