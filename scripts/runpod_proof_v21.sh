#!/usr/bin/env bash
# Script autonome auto-destructible pour le test de preuve GPU GeoRas2Vec v2.1 sur RunPod.
# Sécurités intégrées :
#   1. `trap terminate_self EXIT INT TERM` -> upload logs/résultats + suppression définitive du pod.
#   2. Watchdog indépendant (2h15 = 8100s max par défaut) -> suppression forcée quoi qu'il arrive.
#   3. Ne touche JAMAIS à Cloudflare R2 ni au `best_fp16.pt` racine sur Hugging Face.
set -euo pipefail

export PYTHONUNBUFFERED=1
LOG_FILE="/workspace/run.log"
LOCK_FILE="/workspace/.terminating"
REPO_DIR="/workspace/georas2vec"
DATA_DIR="/workspace/georas2vec_v3_mini"
RAW_DIR="/workspace/raw_sources"
OUT_DIR="/workspace/proof_out"
MAX_SEC="${MAX_RUNTIME_SEC:-8100}"
WATCHDOG_PID=""
HEARTBEAT_PID=""

mkdir -p "$OUT_DIR" "$DATA_DIR" "$RAW_DIR"
exec >> "$LOG_FILE" 2>&1

echo "=== [BOOT] GeoRas2Vec v2.1 GPU Proof (pod=${RUNPOD_POD_ID:-unknown}, max=${MAX_SEC}s) ==="
date -u

upload_logs_and_partials() {
  python3 - <<'PY' || true
import os
from pathlib import Path
token = os.environ.get("HF_TOKEN")
if not token:
    print("[HF-EXIT] HF_TOKEN missing, skipping log upload", flush=True)
    raise SystemExit(0)
try:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    repo_id = "PerfectWin/georas2vec-model"
    subdir = "v2.1-proof"
    log_p = Path("/workspace/run.log")
    if log_p.exists() and log_p.stat().st_size > 0:
        api.upload_file(path_or_fileobj=str(log_p), path_in_repo=f"{subdir}/run.log", repo_id=repo_id, repo_type="model")
        print("[HF-SYNC] Uploaded run.log", flush=True)
    out = Path("/workspace/proof_out")
    for fn in ["history.csv", "v08_test_metrics.csv", "v21_test_metrics.csv", "comparison_v08_vs_v21.csv", "metrics.json"]:
        fp = out / fn
        if fp.exists():
            api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"{subdir}/{fn}", repo_id=repo_id, repo_type="model")
            print(f"[HF-SYNC] Uploaded {fn}", flush=True)
except Exception as e:
    print(f"[HF-SYNC] Non-fatal upload error: {e}", flush=True)
PY
}

terminate_self() {
  local rc=$?
  if [ -f "$LOCK_FILE" ]; then
    return
  fi
  touch "$LOCK_FILE"
  if [ -n "${HEARTBEAT_PID:-}" ]; then
    kill "$HEARTBEAT_PID" 2>/dev/null || true
  fi
  if [ -n "${WATCHDOG_PID:-}" ]; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
  echo "=== [SHUTDOWN] exit_code=${rc} at $(date -u) ==="
  upload_logs_and_partials || true

  # 1) Suppression définitive via API GraphQL RunPod (3 essais, backoff 2s)
  if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    python3 - <<'PY' || true
import json, os, time, urllib.request
key = os.environ.get("RUNPOD_API_KEY", "")
pid = os.environ.get("RUNPOD_POD_ID", "")
if not key or not pid:
    raise SystemExit(0)
query = 'mutation($id: String!) { podTerminate(input: {podId: $id}) }'
body = json.dumps({"query": query, "variables": {"id": pid}}).encode("utf-8")
for attempt in range(1, 4):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            resp = r.read().decode("utf-8", "replace")
            print(f"[TERMINATE] attempt {attempt}/3 GraphQL HTTP {r.status} for pod {pid}: {resp[:200]}", flush=True)
            if r.status == 200 and '"errors"' not in resp:
                break
    except Exception as e:
        print(f"[TERMINATE] attempt {attempt}/3 GraphQL error: {e}", flush=True)
    if attempt < 3:
        time.sleep(2)
PY
  fi

  # 2) Secours via runpodctl si présent dans l'image
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl remove pod "$RUNPOD_POD_ID" || true
  fi
}

trap terminate_self EXIT INT TERM

# Heartbeat initial immédiat vers HF avant la grosse installation pip
pip install -q --no-cache-dir huggingface_hub || true
upload_logs_and_partials || true

# Heartbeat périodique (toutes les 300s) pour observabilité en direct sur HF
(
  trap - EXIT INT TERM
  while true; do
    sleep 300
    upload_logs_and_partials || true
  done
) &
HEARTBEAT_PID=$!

# Watchdog indépendant (coupe-circuit financier strict)
(
  trap - EXIT INT TERM
  sleep "$MAX_SEC"
  echo "=== [WATCHDOG] Limite de ${MAX_SEC}s atteinte -> arrêt forcé du pod ==="
  terminate_self
) &
WATCHDOG_PID=$!

echo "=== [1/4] Installation des dépendances Python/SIG ==="
pip install -q --no-cache-dir \
  segmentation-models-pytorch timm numba rasterio geopandas shapely pyarrow \
  scikit-image scikit-learn pandas Pillow huggingface_hub scipy

python3 -c "import torch; print('TORCH:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('CPU count:', __import__('os').cpu_count())"
upload_logs_and_partials || true

cd "$REPO_DIR"
WORKERS=$(python3 -c "import os; print(max(2, min(8, os.cpu_count() or 2)))")

echo "=== [2/4] Génération Mini-Dataset v3 (3 398 tuiles, workers=${WORKERS}, HF_FAST_PARQUET=1) ==="
HF_FAST_PARQUET=1 python3 dataset/build_v3_mini.py \
  --raw-dir "$RAW_DIR" \
  --out-dir "$DATA_DIR" \
  --stage all \
  --usgs-train 160 \
  --usgs-eval 20 \
  --workers "$WORKERS"
upload_logs_and_partials || true

echo "=== [3/4] Upload des 8 shards Parquet v3 vers PerfectWin/georas2vec-v3-mini ==="
python3 - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi

token = os.environ.get("HF_TOKEN")
assert token, "HF_TOKEN manquant"
api = HfApi(token=token)
repo_id = "PerfectWin/georas2vec-v3-mini"
out = Path("/workspace/georas2vec_v3_mini")
api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
files = (
    ["index.csv", "qc_report.json"]
    + sorted(p.name for p in out.glob("train-*.parquet"))
    + sorted(p.name for p in out.glob("validation-*.parquet"))
    + sorted(p.name for p in out.glob("test-*.parquet"))
)
for fn in files:
    fp = out / fn
    api.upload_file(path_or_fileobj=str(fp), path_in_repo=fn, repo_id=repo_id, repo_type="dataset")
    print(f"[HF-DATA] Uploaded {fn} ({fp.stat().st_size/1e6:.1f} MB)", flush=True)
print("[HF-DATA] Mini-Dataset v3 entièrement publié sur HF !", flush=True)
PY
upload_logs_and_partials || true

echo "=== [4/4] Test de preuve GPU GeoRas2Vec v2.1 vs v0.8 ==="
python3 training/run_gpu_proof_v21.py \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --sep-steps 800 \
  --steps 4500 \
  --unfreeze-step 3150 \
  --eval-every 900 \
  --batch 8 \
  --crop 448 \
  --push-hf PerfectWin/georas2vec-model \
  --hf-subdir v2.1-proof

kill "$HEARTBEAT_PID" "$WATCHDOG_PID" 2>/dev/null || true
echo "=== [DONE] Succès complet — auto-suppression imminente via trap EXIT ==="
