#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Construction autonome du Dataset Global GeoRas2Vec v4 (~62 000 tuiles, 6 continents)
# Upload progressif shard par shard vers Hugging Face (PerfectWin/georas2vec-v4)
# Auto-suppression garantie du pod RunPod dès la fin (succès ou erreur).
# ==============================================================================

REPO_DIR="/workspace/georas2vec"
OUT_DIR="/workspace/v4_global"
V3_DIR="/workspace/v3_mini"
LOG_FILE="${OUT_DIR}/build_v4.log"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-7200}"

mkdir -p "$OUT_DIR" "$V3_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [BOOT-V4] Construction Dataset Global GeoRas2Vec v4 (x10, 6 continents) ==="
echo "POD_ID=${RUNPOD_POD_ID:-unknown} | CPUs=$(nproc) | MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}"
date -u
df -h /workspace /tmp || true

upload_log_to_hf() {
    python3 - <<'PY' || true
import os
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN")
if tok and os.path.exists("/workspace/v4_global/build_v4.log"):
    api = HfApi(token=tok)
    api.create_repo("PerfectWin/georas2vec-v4", repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj="/workspace/v4_global/build_v4.log",
        path_in_repo="build_v4.log",
        repo_id="PerfectWin/georas2vec-v4",
        repo_type="dataset",
    )
PY
}

terminate_self() {
    local code=$?
    echo "=== [SHUTDOWN-V4] exit_code=${code} at $(date -u) ==="
    upload_log_to_hf
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
        echo "[SELF-TERMINATE] Terminating pod ${RUNPOD_POD_ID}..."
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

# Heartbeat log uploader every 3 min so we can monitor progress live on HF
(
    while true; do
        sleep 180
        upload_log_to_hf >/dev/null 2>&1 || true
    done
) &
HB_PID=$!

echo "=== [1/3] Installation des dépendances Python ==="
pip install -q --no-cache-dir \
    mapbox-vector-tile pyarrow pandas Pillow scipy scikit-image \
    opencv-python-headless huggingface_hub matplotlib geopandas shapely rasterio

echo "=== [2/3] Téléchargement Mini-Dataset v3 depuis Kaggle (1.62 GB) ==="
python3 - <<'PY'
import os, urllib.request
from pathlib import Path

kkey = os.environ["KAGGLE_KEY"]
v3_dir = Path("/workspace/v3_mini")
files = [
    "train-00000.parquet", "train-00001.parquet", "train-00002.parquet",
    "train-00003.parquet", "train-00004.parquet", "train-00005.parquet",
    "validation-00000.parquet", "test-00000.parquet",
]
for fn in files:
    dst = v3_dir / fn
    url = f"https://www.kaggle.com/api/v1/datasets/download/tonywinter/georas2vec-v3-mini/{fn}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {kkey}", "User-Agent": "georas2vec/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
        while True:
            ch = r.read(1024 * 1024)
            if not ch:
                break
            f.write(ch)
    print(f"[KAGGLE] {fn} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
PY

echo "=== [3/3] Génération Dataset v4 Global (~62 000 tuiles, 6 continents) + Push HF ==="
WORKERS=$(python3 -c "import os; print(min(16, max(4, (os.cpu_count() or 8) - 2)))")
echo "Using WORKERS=${WORKERS}"
cd "$REPO_DIR"
python3 -u dataset/build_v4_global.py \
    --out-dir "$OUT_DIR" \
    --v3-dir "$V3_DIR" \
    --macrostrat-tiles 36000 \
    --hf-aug-copies 2 \
    --v3-aug-copies 2 \
    --workers "$WORKERS" \
    --push-hf PerfectWin/georas2vec-v4

kill "$HB_PID" "$WATCHDOG_PID" 2>/dev/null || true
echo "=== [DONE-V4] Dataset v4 Global construit et uploadé sur HF — auto-suppression imminente ==="
