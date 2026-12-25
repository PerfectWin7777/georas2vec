"""Lanceur & récupérateur REST API Kaggle pour la preuve GPU GeoRas2Vec v2.1 vs v0.8.

Sécurité :
  - Lit `KAGGLE_KEY` depuis l'environnement sans JAMAIS l'afficher.
  - Utilise l'authentification `Authorization: Bearer $KAGGLE_KEY`.

Usage :
  python3 scripts/push_kaggle_proof.py push
  python3 scripts/push_kaggle_proof.py status
  python3 scripts/push_kaggle_proof.py download --out-dir /home/antigravity/georas_work/kaggle_proof_v21
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "kaggle_proof_v21.py"
DEFAULT_USER = "tonywinter"
KERNEL_SLUG = "georas2vec-v21-proof"
BASE_URL = "https://www.kaggle.com/api/v1"


def get_auth():
    key = os.environ.get("KAGGLE_KEY", "")
    if not key:
        raise SystemExit("KAGGLE_KEY missing from environment.")
    user = os.environ.get("KAGGLE_USERNAME") or os.environ.get("KAGGLE_USER_NAME") or DEFAULT_USER
    return user, {"Authorization": f"Bearer {key}", "User-Agent": "georas2vec/1.0"}


def api_request(method, url, headers, payload=None):
    data = None
    req_headers = dict(headers)
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
        req_headers["Accept"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def cmd_push():
    user, headers = get_auth()
    code_text = SCRIPT_PATH.read_text(encoding="utf-8")
    payload = {
        "slug": f"{user}/{KERNEL_SLUG}",
        "newTitle": KERNEL_SLUG,
        "text": code_text,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableInternet": True,
        "dockerImagePinningType": "latest",
        "datasetDataSources": [f"{user}/georas2vec-v3-mini"],
    }
    status, body = api_request("POST", f"{BASE_URL}/kernels/push", headers, payload)
    print(f"HTTP {status}")
    print(body)
    if status >= 400:
        raise SystemExit(1)


def cmd_status():
    user, headers = get_auth()
    url = f"{BASE_URL}/kernels/status?userName={user}&kernelSlug={KERNEL_SLUG}"
    status, body = api_request("GET", url, headers)
    print(f"HTTP {status}")
    print(body)
    if status >= 400:
        raise SystemExit(1)


def cmd_download(out_dir):
    user, headers = get_auth()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/kernels/output?userName={user}&kernelSlug={KERNEL_SLUG}"
    status, body = api_request("GET", url, headers)
    print(f"HTTP {status}")
    if status >= 400:
        print(body)
        raise SystemExit(1)
    data = json.loads(body)
    files = data.get("files") or []
    log_text = data.get("log")
    if log_text:
        (out / "kaggle_stdout.log").write_text(str(log_text), encoding="utf-8")
        print(f"Saved kaggle_stdout.log ({len(str(log_text))} chars)")
    for f in files:
        fname = f.get("fileName") or f.get("name")
        dl_url = f.get("url")
        if not fname or not dl_url:
            continue
        dest = out / Path(fname).name
        with urllib.request.urlopen(dl_url, timeout=120) as r:
            dest.write_bytes(r.read())
        print(f"Downloaded {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    if not files:
        print("No output files returned yet.")
        print(body[:1000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("push")
    sub.add_parser("status")
    dl = sub.add_parser("download")
    dl.add_argument("--out-dir", default="/home/antigravity/georas_work/kaggle_proof_v21")
    args = ap.parse_args()
    if args.cmd == "push":
        cmd_push()
    elif args.cmd == "status":
        cmd_status()
    elif args.cmd == "download":
        cmd_download(args.out_dir)


if __name__ == "__main__":
    main()
