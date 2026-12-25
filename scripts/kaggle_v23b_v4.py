"""Kernel Kaggle autonome pour entraîner GeoRas2Vec / Rix v2.3b (référence) sur Dataset v4 main (54 270 tuiles, 31,6 % réels).

- Warm-start depuis `v2.2-proof/best_fp16.pt`, `--no-unit-embed` (45,27 M params, appariement `raw_ink_masked_median` à 0 param).
- Échantillonnage stratifié strict : 50 % vrais scans propres (25 % BRGM 50 dépts + 25 % GMNA) / 50 % Dataset v4 global.
- Validation stratifiée incluant obligatoirement BRGM Manche 050 + GMNA + 6 continents.
- Évaluation finale sur le banc de test gelé `v3_mini` (367 tuiles dont 110 vrais scans BRGM 014 + GMNA) + 120 stress.
- Upload des résultats sous `PerfectWin/georas2vec-model/v2.3b/` (ne touche JAMAIS `best_fp16.pt` v0.8 ni `v2.2-proof/`).
"""

import os
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path("/kaggle/working")
REPO_DIR = Path("/tmp/georas2vec")
DATA_DIR = Path("/tmp/v4_data")
LOG_PATH = WORK_DIR / "run.log"


def _load_hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN") or ""
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        sc = UserSecretsClient()
        for name in ("HF_TOKEN", "HUGGING_FACE_WRITE_TOKEN"):
            try:
                v = sc.get_secret(name)
                if v:
                    return v
            except Exception:
                pass
    except Exception:
        pass
    return ""


def run_cmd(cmd, env=None, cwd=None, log_fh=None, check=True):
    header = f"\n$ {' '.join(cmd)}\n"
    print(header, end="", flush=True)
    if log_fh is not None:
        log_fh.write(header)
        log_fh.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if log_fh is not None:
            log_fh.write(line)
            log_fh.flush()
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    return rc


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    env = os.environ.copy()
    tok = _load_hf_token()
    if tok:
        env["HF_TOKEN"] = tok

    with open(LOG_PATH, "w", encoding="utf-8") as log_fh:
        def log(msg):
            print(msg, flush=True)
            log_fh.write(msg + "\n")
            log_fh.flush()

        log("=== [BOOT] GeoRas2Vec / Rix v2.3b Reference Training on Dataset v4 main (Kaggle T4) ===")
        log(f"HF_TOKEN={'SET' if tok else 'MISSING (required for private PerfectWin/georas2vec-v4)'}")
        run_cmd(["date", "-u"], env=env, log_fh=log_fh, check=False)
        run_cmd(["nvidia-smi"], env=env, log_fh=log_fh, check=False)
        run_cmd(["df", "-h", "/tmp", "/kaggle/working"], env=env, log_fh=log_fh, check=False)

        log("\n=== [1/3] Installation des dépendances ===")
        run_cmd(
            [
                sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
                "segmentation-models-pytorch", "timm", "numba", "pyproj",
                "rasterio", "geopandas", "shapely", "pyarrow", "scikit-image",
                "scikit-learn", "pandas", "Pillow", "huggingface_hub", "scipy",
                "matplotlib", "psutil",
            ],
            env=env, log_fh=log_fh,
        )

        log("\n=== [2/3] Clone dépôt (branche dev) ===")
        if REPO_DIR.exists():
            run_cmd(["rm", "-rf", str(REPO_DIR)], env=env, log_fh=log_fh)
        run_cmd(
            ["git", "clone", "--depth", "1", "-b", "dev", "https://github.com/PerfectWin7777/georas2vec.git", str(REPO_DIR)],
            env=env, log_fh=log_fh,
        )

        v3_test_dir = Path("/kaggle/input/georas2vec-v3-mini")
        if not v3_test_dir.exists() or not list(v3_test_dir.glob("test-*.parquet")):
            raise RuntimeError(
                "ERREUR FATALE : /kaggle/input/georas2vec-v3-mini (test gelé 367 tuiles) est absent ! "
                "Attacher le dataset Kaggle `tonywinter/georas2vec-v3-mini` au kernel pour garder des scores "
                "strictement comparables à v2.2 (ne jamais basculer silencieusement sur les 1 852 tuiles de v4)."
            )

        hf_subdir = os.environ.get("HF_SUBDIR", "v2.3b")  # v2.3b = référence sur v4 main ; v2.3c = second run sur v4 regen
        log(f"\n=== [3/3] Entraînement {hf_subdir} (6 000 pas, 50% réel / 50% v4, --no-unit-embed, test gelé 367 tuiles) ===")
        cmd = [
            sys.executable, "-u", "training/train_v23_v4.py",
            "--hf-dataset", "PerfectWin/georas2vec-v4",
            "--data-dir", str(DATA_DIR),
            "--out-dir", str(WORK_DIR),
            "--init-ckpt-repo", "PerfectWin/georas2vec-model",
            "--init-ckpt-file", "v2.2-proof/best_fp16.pt",
            "--steps", "6000",
            "--eval-every", "1500",
            "--log-every", "100",
            "--batch", "4",
            "--grad-accum", "2",
            "--crop", "448",
            "--lr", "1.2e-4",
            "--no-unit-embed",
            "--max-real-anchor", "4000",
            "--shards-per-pool", "6",
            "--rotate-every", "600",
            "--val-max", "120",
            "--v3-test-dir", str(v3_test_dir),
            "--push-hf", "PerfectWin/georas2vec-model",
            "--hf-subdir", hf_subdir,
        ]

        run_cmd(cmd, env=env, cwd=REPO_DIR, log_fh=log_fh)
        log(f"\n=== [DONE] {hf_subdir} terminé en {(time.time()-t0)/60.0:.1f} min ===")


if __name__ == "__main__":
    main()
