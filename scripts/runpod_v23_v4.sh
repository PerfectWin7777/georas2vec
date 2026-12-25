#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# GeoRas2Vec / Rix v2.3 (UnitEmbedHead + Dataset v4 Global 43 040 tuiles)
# Entraînement & Évaluation GPU autonome sur RunPod avec auto-terminaison garantie.
# ==============================================================================

REPO_DIR="/workspace/georas2vec"
OUT_DIR="/workspace/v23_out"
DATA_V4="/workspace/v4_data"
DATA_V3="/workspace/v3_mini"
LOG_FILE="${OUT_DIR}/run.log"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-5400}"

mkdir -p "$OUT_DIR" "$DATA_V4" "$DATA_V3"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [BOOT-V23] GeoRas2Vec / Rix v2.3 on Dataset v4 Global ==="
echo "POD_ID=${RUNPOD_POD_ID:-unknown} | MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}"
date -u
nvidia-smi || true
df -h / /workspace

export KAGGLE_USERNAME="${KAGGLE_USERNAME:-${KAGGLE_USER_NAME:-tonywinter}}"

upload_log_to_hf() {
    python3 - <<'PY' || true
import os
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN")
if tok and os.path.exists("/workspace/v23_out/run.log"):
    HfApi(token=tok).upload_file(
        path_or_fileobj="/workspace/v23_out/run.log",
        path_in_repo="v2.3/run.log",
        repo_id="PerfectWin/georas2vec-model",
        repo_type="model",
    )
PY
}

terminate_self() {
    local code=$?
    echo "=== [SHUTDOWN-V23] exit_code=${code} at $(date -u) ==="
    upload_log_to_hf
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
        echo "[SELF-TERMINATE] Terminating pod ${RUNPOD_POD_ID} via RunPod GraphQL API..."
        python3 - <<'PY' || true
import json, os, urllib.request
pod_id = os.environ["RUNPOD_POD_ID"]
api_key = os.environ["RUNPOD_API_KEY"]
q = {"query": f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}'}
req = urllib.request.Request(
    "https://api.runpod.io/graphql",
    data=json.dumps(q).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "arkheox/1"},
)
try:
    print("[SELF-TERMINATE] response:", urllib.request.urlopen(req, timeout=20).read().decode())
except Exception as e:
    print("[SELF-TERMINATE] err:", e)
PY
    fi
}
trap terminate_self EXIT

# Watchdog indépendant pour garantir l'arrêt même en cas de blocage réseau
(
    sleep "$MAX_RUNTIME_SEC"
    echo "[WATCHDOG] MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC} atteint -> arrêt forcé"
    kill -TERM $$ 2>/dev/null || true
) &
WATCHDOG_PID=$!

echo "=== [1/4] Dépendances Python/SIG ==="
apt-get update -qq && apt-get install -y -qq --no-install-recommends unzip libgl1 libglib2.0-0 >/dev/null 2>&1 || true
pip install -q --no-cache-dir \
  segmentation-models-pytorch timm numba rasterio geopandas shapely pyarrow scikit-image scikit-learn pandas Pillow huggingface_hub scipy kaggle opencv-python-headless matplotlib psutil

cd "$REPO_DIR"

echo "=== [2/4] Téléchargement du banc de test gelé v3_mini (367 tuiles) ==="
if [[ "${KAGGLE_KEY:-}" == KGAT_* ]]; then
  export KAGGLE_API_TOKEN="$KAGGLE_KEY"
  unset KAGGLE_KEY
fi
if [ -n "${KAGGLE_API_TOKEN:-}" ] || [ -n "${KAGGLE_KEY:-}" ]; then
  kaggle datasets download -d tonywinter/georas2vec-v3-mini -p "$DATA_V3" --unzip || echo "[WARN] Kaggle download skipped, using v4 test shards"
  ls -lh "$DATA_V3" || true
fi

echo "=== [3/4] Entraînement & Évaluation GeoRas2Vec v2.3 (6000 pas, warm-start v2.2 -> Dataset v4) ==="
python3 -u training/train_v23_v4.py \
  --hf-dataset PerfectWin/georas2vec-v4 \
  --data-dir "$DATA_V4" \
  --v3-test-dir "$DATA_V3" \
  --out-dir "$OUT_DIR" \
  --steps 6000 \
  --eval-every 1500 \
  --log-every 100 \
  --batch 4 \
  --grad-accum 2 \
  --crop 448 \
  --lr 1.2e-4 \
  --fault-pos-weight 16.0 \
  --w-fault 0.80 \
  --w-unit-emb 0.25 \
  --shards-per-pool 6 \
  --rotate-every 600 \
  --val-max 120 \
  --push-hf PerfectWin/georas2vec-model \
  --hf-subdir v2.3

kill "$WATCHDOG_PID" 2>/dev/null || true
echo "=== [4/4] DONE GeoRas2Vec v2.3 terminé avec succès ==="
date -u
