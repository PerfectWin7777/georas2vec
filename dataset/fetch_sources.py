"""Vecteurs d'origine du générateur : téléchargement vérifié, avec archive de secours.

Chaque fichier est décrit une fois dans `sources.json` (adresse officielle, licence, empreinte SHA-256). `fetch(nom)` le prend
dans le cache local, sinon dans l'archive privée Hugging Face, sinon chez l'éditeur ; l'empreinte est contrôlée dans tous les cas.

    python dataset/fetch_sources.py --dir /tmp/sources            # tout télécharger et vérifier
    python dataset/fetch_sources.py --dir /tmp/sources --archive  # et compléter l'archive HF
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

MANIFEST = Path(__file__).with_name("sources.json")
ARCHIVE = "PerfectWin/georas2vec-sources"


def token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN") or None


def load_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _from_archive(name, dst):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(ARCHIVE, f"files/{name}", repo_type="dataset", token=token(), local_dir=str(dst.parent / "_hf"))
    shutil.move(p, dst)


def _from_url(url, dst, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "georas2vec-dataset/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def fetch(name, folder, archive=True):
    """Chemin local de `name`, vérifié. Lève une erreur si aucune source ne donne le bon fichier."""
    meta, folder = load_manifest()[name], Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    dst, want, errors = folder / name, meta.get("sha256"), []
    if dst.exists() and (not want or sha256(dst) == want):
        return dst
    tmp = folder / (name + ".part")
    ways = ([("archive HF", lambda: _from_archive(name, tmp))] if archive else []) + \
           ([(meta["url"], lambda: _from_url(meta["url"], tmp))] if meta.get("url") else [])
    for label, get in ways:
        try:
            get()
            if want and sha256(tmp) != want:
                raise ValueError("empreinte SHA-256 différente de celle du manifeste")
            tmp.replace(dst)
            return dst
        except Exception as err:                         # source suivante ; toutes les erreurs sont rendues à la fin
            errors.append(f"{label} : {type(err).__name__} {str(err)[:160]}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{name} introuvable\n  " + "\n  ".join(errors) + f"\n  {meta.get('note', '')}")


def unpack(name, folder):
    """Dossier contenant l'archive zip `name` décompressée (une seule fois)."""
    p = fetch(name, folder)
    out = p.with_suffix("")
    if not (out / ".ok").exists():
        with zipfile.ZipFile(p) as z:
            z.extractall(out)
        (out / ".ok").touch()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/georas_sources")
    ap.add_argument("--archive", action="store_true", help="envoie dans l'archive HF privée ce qui n'y est pas encore")
    ap.add_argument("--record", action="store_true", help="écrit taille et SHA-256 dans sources.json quand ils manquent")
    a = ap.parse_args()
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ok = []
    for name, m in doc["files"].items():
        try:
            p = fetch(name, a.dir)
        except RuntimeError as err:
            print("MANQUE", err, flush=True)
            continue
        if a.record and not m.get("sha256"):
            m["sha256"], m["bytes"] = sha256(p), p.stat().st_size
        ok.append(name)
        print("OK", name, p.stat().st_size, flush=True)
    if a.record:
        MANIFEST.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.archive:
        from huggingface_hub import HfApi
        api = HfApi(token=token())
        api.create_repo(ARCHIVE, repo_type="dataset", private=True, exist_ok=True)
        there = set(api.list_repo_files(ARCHIVE, repo_type="dataset"))
        for name in ok:
            if f"files/{name}" not in there:
                api.upload_file(path_or_fileobj=str(Path(a.dir) / name), path_in_repo=f"files/{name}", repo_id=ARCHIVE, repo_type="dataset")
                print("ARCHIVE", name, flush=True)
        api.upload_file(path_or_fileobj=str(MANIFEST), path_in_repo="sources.json", repo_id=ARCHIVE, repo_type="dataset")


if __name__ == "__main__":
    main()
