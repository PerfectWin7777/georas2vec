"""Script autonome pour le test de preuve GPU GeoRas2Vec v2.1 vs v0.8 sur Kaggle (T4/P100).

100 % public / sans aucun secret requis à l'intérieur de Kaggle :
  - Clone https://github.com/PerfectWin7777/georas2vec.git (PUBLIC)
  - Génère le Mini-Dataset v3 (3 398 tuiles) dans /tmp/georas2vec_v3_mini
  - Télécharge v0.8 best_fp16.pt depuis PerfectWin/georas2vec-model (PUBLIC)
  - Lance le duel complet v0.8 vs v2.1 (warm-start, AMP FP16, EMA, 4 500 pas, 367 tuiles test + 120 stress)
  - Ne garde dans /kaggle/working/ que les livrables légers :
    best_fp16.pt, comparison_v08_vs_v21.csv, v08_test_metrics.csv,
    v21_test_metrics.csv, history.csv, metrics.json, run.log.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp")
REPO_DIR = TMP_DIR / "georas2vec"
RAW_DIR = TMP_DIR / "raw_sources"
DATA_DIR = TMP_DIR / "georas2vec_v3_mini"
LOG_PATH = WORK_DIR / "run.log"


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
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(LOG_PATH, "w", encoding="utf-8") as log_fh:
        def log(msg):
            line = f"{msg}\n"
            print(line, end="", flush=True)
            log_fh.write(line)
            log_fh.flush()

        log("=== [BOOT] GeoRas2Vec v2.1 vs v0.8 GPU Proof (Kaggle) ===")
        run_cmd(["date", "-u"], log_fh=log_fh, check=False)
        run_cmd(["nvidia-smi"], log_fh=log_fh, check=False)
        run_cmd(["df", "-h", "/tmp", "/kaggle/working"], log_fh=log_fh, check=False)

        log("\n=== [1/3] Installation des dépendances Python/SIG ===")
        run_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-cache-dir",
                "segmentation-models-pytorch",
                "timm",
                "numba",
                "rasterio",
                "geopandas",
                "shapely",
                "pyarrow",
                "scikit-image",
                "scikit-learn",
                "pandas",
                "Pillow",
                "huggingface_hub",
                "scipy",
            ],
            log_fh=log_fh,
        )
        run_cmd(
            [
                sys.executable,
                "-c",
                "import torch, os; print('TORCH:', torch.__version__, 'CUDA:', torch.cuda.is_available(), "
                "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'CPUs:', os.cpu_count())",
            ],
            log_fh=log_fh,
        )

        if REPO_DIR.exists():
            shutil.rmtree(REPO_DIR)
        run_cmd(
            ["git", "clone", "--depth", "1", "-b", "dev", "https://github.com/PerfectWin7777/georas2vec.git", str(REPO_DIR)],
            log_fh=log_fh,
        )

        cpu_n = os.cpu_count() or 2
        workers = str(max(2, min(4, cpu_n)))
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_FAST_PARQUET"] = "1"

        # Détecte si le Mini-Dataset v3 est déjà monté via Kaggle Datasets (évite les pannes BRGM/USGS et gagne ~15 min)
        mounted_candidates = [
            Path("/kaggle/input/georas2vec-v3-mini"),
            Path("/kaggle/input/datasets/tonywinter/georas2vec-v3-mini"),
        ]
        data_dir_use = None
        for cand in mounted_candidates:
            if cand.exists() and list(cand.glob("train-*.parquet")):
                data_dir_use = cand
                break

        if data_dir_use is not None:
            log(f"\n=== [2/3] Mini-Dataset v3 déjà monté sur Kaggle -> {data_dir_use} ===")
            for p in sorted(data_dir_use.glob("*.parquet")):
                log(f"  - {p.name} ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            data_dir_use = DATA_DIR
            log(f"\n=== [2/3] Génération Mini-Dataset v3 (3 398 tuiles, workers={workers}) dans {DATA_DIR} ===")
            run_cmd(
                [
                    sys.executable,
                    "-u",
                    "dataset/build_v3_mini.py",
                    "--raw-dir",
                    str(RAW_DIR),
                    "--out-dir",
                    str(DATA_DIR),
                    "--stage",
                    "all",
                    "--usgs-train",
                    "160",
                    "--usgs-eval",
                    "20",
                    "--workers",
                    workers,
                ],
                env=env,
                cwd=REPO_DIR,
                log_fh=log_fh,
            )
            shutil.rmtree(RAW_DIR, ignore_errors=True)

        log("\n=== [3/3] Duel complet GPU GeoRas2Vec v0.8 vs v2.1 (warm-start, batch=4x2=8, crop=448) ===")
        run_cmd(
            [
                sys.executable,
                "-u",
                "training/run_gpu_proof_v21.py",
                "--data-dir",
                str(data_dir_use),
                "--out-dir",
                str(WORK_DIR),
                "--sep-steps",
                "800",
                "--steps",
                "4500",
                "--unfreeze-step",
                "3150",
                "--eval-every",
                "900",
                "--log-every",
                "100",
                "--save-every",
                "0",
                "--val-max",
                "96",
                "--batch",
                "4",
                "--grad-accum",
                "2",
                "--crop",
                "448",
                "--lr",
                "2.5e-4",
                "--push-hf",
                "",
            ],
            env=env,
            cwd=REPO_DIR,
            log_fh=log_fh,
        )

        # Nettoyage des gros checkpoints intermédiaires dans /kaggle/working
        for heavy in ("sep_done.pt", "best.pt", "last_state.pt"):
            hp = WORK_DIR / heavy
            if hp.exists():
                hp.unlink()
                log(f"[CLEAN] Supprimé {heavy}")

        # Copie optionnelle du rapport QC du Mini-Dataset v3
        qc_p = data_dir_use / "qc_report.json"
        if qc_p.exists():
            shutil.copy2(qc_p, WORK_DIR / "qc_report_v3_mini.json")

        elapsed_min = (time.time() - t0) / 60.0
        log(f"\n=== [DONE] Preuve GPU Kaggle terminée avec succès en {elapsed_min:.1f} min ===")
        log("Fichiers dans /kaggle/working:")
        for p in sorted(WORK_DIR.iterdir()):
            if p.is_file():
                log(f"  - {p.name} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
