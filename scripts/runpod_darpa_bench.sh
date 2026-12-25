#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# GeoRas2Vec v2.2 vs v0.8 vs DARPA/USGS (Goldman & Graham Lederer 2025)
# Benchmark GPU autonome sur RunPod avec auto-terminaison garantie.
# ==============================================================================

REPO_DIR="/workspace/georas2vec"
OUT_DIR="/workspace/darpa_out"
DATA_V3="/workspace/v3_test"
DARPA_DIR="/workspace/darpa_data"
CKPT_DIR="/workspace/ckpts"
LOG_FILE="${OUT_DIR}/run.log"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-2400}"

mkdir -p "$OUT_DIR" "$DATA_V3" "$DARPA_DIR" "$CKPT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [BOOT-DARPA] GeoRas2Vec v2.2 vs v0.8 vs DARPA/USGS Benchmark ==="
echo "POD_ID=${RUNPOD_POD_ID:-unknown} | MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}"
date -u
nvidia-smi || true

upload_log_to_hf() {
    python3 - <<'PY' || true
import os
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN")
if tok and os.path.exists("/workspace/darpa_out/run.log"):
    HfApi(token=tok).upload_file(
        path_or_fileobj="/workspace/darpa_out/run.log",
        path_in_repo="darpa-benchmark/run.log",
        repo_id="PerfectWin/georas2vec-model",
        repo_type="model",
    )
PY
}

terminate_self() {
    local code=$?
    echo "=== [SHUTDOWN-DARPA] exit_code=${code} at $(date -u) ==="
    upload_log_to_hf
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
        echo "[SELF-TERMINATE] Terminating pod ${RUNPOD_POD_ID} via RunPod GraphQL API..."
        python3 - <<'PY' || true
import json, os, urllib.request
pod_id = os.environ["RUNPOD_POD_ID"]
api_key = os.environ["RUNPOD_API_KEY"]
payload = json.dumps({
    "query": "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
    "variables": {"input": {"podId": pod_id}},
}).encode("utf-8")
req = urllib.request.Request(
    "https://api.runpod.io/graphql",
    data=payload,
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"},
)
try:
    with urllib.request.urlopen(req, timeout=20) as r:
        print("[SELF-TERMINATE] HTTP", r.status, r.read().decode("utf-8", "replace")[:200])
except Exception as e:
    print("[SELF-TERMINATE] API call error:", e)
PY
    fi
    if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
        runpodctl remove pod "${RUNPOD_POD_ID}" || true
    fi
    exit "$code"
}
trap terminate_self EXIT

(
    sleep "${MAX_RUNTIME_SEC}"
    echo "[WATCHDOG] Timeout ${MAX_RUNTIME_SEC}s reached — forcing shutdown!"
    kill -TERM $$ 2>/dev/null || true
) &
WATCHDOG_PID=$!

echo "=== [1/4] Installation des dépendances Python ==="
pip install -q --no-cache-dir \
    segmentation-models-pytorch timm numba rasterio geopandas shapely pyarrow scikit-image \
    scikit-learn pandas Pillow huggingface_hub scipy matplotlib opencv-python-headless

python3 -c "import torch; print('TORCH:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); assert torch.cuda.is_available(), 'FATAL: CUDA NOT AVAILABLE'"

echo "=== [2/4] Téléchargement checkpoints v0.8 + v2.2 (HF) & test-00000.parquet (Kaggle) ==="
python3 - <<'PY'
import os, urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download

tok = os.environ["HF_TOKEN"]
ck_dir = Path("/workspace/ckpts")
p08 = hf_hub_download("PerfectWin/georas2vec-model", "best_fp16.pt", token=tok, local_dir=str(ck_dir / "v08"))
p22 = hf_hub_download("PerfectWin/georas2vec-model", "v2.2-proof/best_fp16.pt", token=tok, local_dir=str(ck_dir / "v22"))
print(f"[HF] v0.8={p08} ({os.path.getsize(p08)/1e6:.1f} MB)")
print(f"[HF] v2.2={p22} ({os.path.getsize(p22)/1e6:.1f} MB)")

# Kaggle test-00000.parquet (178 MB)
kkey = os.environ["KAGGLE_KEY"]
url = "https://www.kaggle.com/api/v1/datasets/download/tonywinter/georas2vec-v3-mini/test-00000.parquet"
dst = Path("/workspace/v3_test/test-00000.parquet")
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {kkey}", "User-Agent": "georas2vec/1.0"})
with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
    while True:
        ch = r.read(1024 * 1024)
        if not ch:
            break
        f.write(ch)
print(f"[KAGGLE] test-00000.parquet ({dst.stat().st_size/1e6:.1f} MB)")
PY

echo "=== [3/4] Tentative téléchargement DARPA AI4CMA test_data2.zip (USGS ScienceBase US) ==="
python3 - <<'PY' || true
import urllib.request, zipfile
from pathlib import Path

url = "https://www.sciencebase.gov/catalog/file/get/64c14e71d34e70357a329912?f=__disk__bc%2Fc7%2F4f%2Fbcc74f5cb34e969d50d933108495e4b0019abafd"
dst = Path("/workspace/darpa_data/test_data2.zip")
try:
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    })
    with urllib.request.urlopen(req, timeout=90) as r, open(dst, "wb") as f:
        while True:
            ch = r.read(1024 * 1024)
            if not ch:
                break
            f.write(ch)
    print(f"[USGS] Downloaded test_data2.zip ({dst.stat().st_size/1e6:.2f} MB), is_zip={zipfile.is_zipfile(dst)}")
    if zipfile.is_zipfile(dst):
        with zipfile.ZipFile(dst) as zf:
            zf.extractall("/workspace/darpa_data/extracted")
            names = [n for n in zf.namelist() if not n.endswith("/")]
            print(f"[USGS] Extracted {len(names)} files. Sample:", names[:15])
except Exception as e:
    print(f"[USGS] test_data2.zip download skipped/failed: {e}")
PY

echo "=== [4/4] Exécution du benchmark équitable DARPA/USGS & DIGMAPPER ==="
cd "$REPO_DIR"
python3 -u eval/benchmark_darpa_usgs.py \
    --v08-ckpt /workspace/ckpts/v08/best_fp16.pt \
    --v22-ckpt /workspace/ckpts/v22/v2.2-proof/best_fp16.pt \
    --v3-dir "$DATA_V3" \
    --darpa-dir /workspace/darpa_data/extracted \
    --out-dir "$OUT_DIR"

echo "=== Upload des résultats vers Hugging Face (darpa-benchmark/) ==="
python3 - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
out = Path("/workspace/darpa_out")
for p in sorted(out.glob("*")):
    if p.is_file() and p.suffix in (".csv", ".json", ".log"):
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"darpa-benchmark/{p.name}",
            repo_id="PerfectWin/georas2vec-model",
            repo_type="model",
        )
        print(f"[HF] Uploaded darpa-benchmark/{p.name} ({p.stat().st_size/1e3:.1f} KB)")
PY

kill "$WATCHDOG_PID" 2>/dev/null || true
echo "=== [DONE-DARPA] Benchmark terminé — auto-suppression imminente ==="
