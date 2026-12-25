#!/usr/bin/env bash
# Fine-tuning autonome GeoRas2Vec v2.2 depuis v2.1 sur RunPod GPU (auto-destructible).
# Sécurités prouvées par le selftest :
#   1. RunPod Secrets (HF_TOKEN, RP_API_KEY, KAGGLE_KEY)
#   2. trap terminate_self EXIT INT TERM (upload logs + podTerminate 4 essais + runpodctl)
#   3. Watchdog indépendant (MAX_RUNTIME_SEC=3600s par défaut)
#   4. Écrit UNIQUEMENT dans PerfectWin/georas2vec-model/v2.2-proof/ (jamais best_fp16.pt racine, 0 octet R2).
set -euo pipefail

export PYTHONUNBUFFERED=1
LOG_FILE="/workspace/run.log"
LOCK_FILE="/workspace/.terminating"
REPO_DIR="/workspace/georas2vec"
DATA_DIR="/workspace/georas2vec_v3_mini"
V21_DIR="/workspace/v21_init"
OUT_DIR="/workspace/v22_out"
MAX_SEC="${MAX_RUNTIME_SEC:-3600}"
WATCHDOG_PID=""
HEARTBEAT_PID=""

mkdir -p "$OUT_DIR" "$DATA_DIR" "$V21_DIR"
exec >> "$LOG_FILE" 2>&1

echo "=== [BOOT-V22] GeoRas2Vec v2.2 GPU Fine-Tuning (pod=${RUNPOD_POD_ID:-unknown}, max=${MAX_SEC}s) ==="
date -u

upload_logs_and_partials() {
  python3 - <<'PY' || true
import os
from pathlib import Path
token = os.environ.get("HF_TOKEN", "")
if not token or token.startswith("{{"):
    raise SystemExit(0)
try:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    repo_id = "PerfectWin/georas2vec-model"
    subdir = "v2.2-proof"
    log_p = Path("/workspace/run.log")
    if log_p.exists() and log_p.stat().st_size > 0:
        api.upload_file(path_or_fileobj=str(log_p), path_in_repo=f"{subdir}/run.log", repo_id=repo_id, repo_type="model")
    out = Path("/workspace/v22_out")
    for fn in ["history.csv", "v08_test_metrics.csv", "v21_test_metrics.csv", "v22_calibrated_test_metrics.csv", "comparison_v08_vs_v21.csv", "metrics.json"]:
        fp = out / fn
        if fp.exists():
            api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"{subdir}/{fn}", repo_id=repo_id, repo_type="model")
except Exception as e:
    print(f"[HF-SYNC] Non-fatal error: {e}", flush=True)
PY
}

terminate_self() {
  local rc=$?
  if [ -f "$LOCK_FILE" ]; then
    return
  fi
  touch "$LOCK_FILE"
  [ -n "${HEARTBEAT_PID:-}" ] && kill "$HEARTBEAT_PID" 2>/dev/null || true
  [ -n "${WATCHDOG_PID:-}" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  echo "=== [SHUTDOWN-V22] exit_code=${rc} at $(date -u) ==="
  upload_logs_and_partials || true

  if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    python3 - <<'PY' || true
import json, os, time, urllib.request
key = os.environ.get("RUNPOD_API_KEY", "")
pid = os.environ.get("RUNPOD_POD_ID", "")
if not key or not pid or key.startswith("{{"):
    raise SystemExit(0)
body = json.dumps({
    "query": "mutation($id: String!) { podTerminate(input: {podId: $id}) }",
    "variables": {"id": pid},
}).encode("utf-8")
for attempt in range(1, 5):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            resp = r.read().decode("utf-8", "replace")
            print(f"[TERMINATE] attempt {attempt}/4 HTTP {r.status}: {resp[:150]}", flush=True)
            if r.status == 200 and '"errors"' not in resp:
                break
    except Exception as e:
        print(f"[TERMINATE] attempt {attempt}/4 err: {e}", flush=True)
    time.sleep(2)
PY
  fi
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl remove pod "$RUNPOD_POD_ID" || true
  fi
}

trap terminate_self EXIT INT TERM

# Heartbeat initial immédiat
pip install -q --no-cache-dir huggingface_hub || true
upload_logs_and_partials || true

(
  trap - EXIT INT TERM
  while true; do
    sleep 180
    upload_logs_and_partials || true
  done
) &
HEARTBEAT_PID=$!

(
  trap - EXIT INT TERM
  sleep "$MAX_SEC"
  echo "=== [WATCHDOG] Limite ${MAX_SEC}s atteinte -> podTerminate ==="
  terminate_self
) &
WATCHDOG_PID=$!

echo "=== [1/3] Installation des dépendances Python/SIG ==="
pip install -q --no-cache-dir \
  segmentation-models-pytorch timm numba rasterio geopandas shapely pyarrow \
  scikit-image scikit-learn pandas Pillow huggingface_hub scipy matplotlib

python3 -c "import torch, os; print('TORCH:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'CPUs:', os.cpu_count()); assert torch.cuda.is_available(), 'CUDA unavailable on this host!'"
upload_logs_and_partials || true

echo "=== [2/3] Téléchargement direct Mini-Dataset v3 + checkpoint v2.1 via Kaggle REST API ==="
python3 - <<'PY'
import json, os, shutil, urllib.request
from pathlib import Path

kkey = os.environ["KAGGLE_KEY"]
headers = {"Authorization": f"Bearer {kkey}", "User-Agent": "georas2vec/1.0"}
data_dir = Path("/workspace/georas2vec_v3_mini")
v21_dir = Path("/workspace/v21_init")

# 1. Liste et téléchargement direct des fichiers de tonywinter/georas2vec-v3-mini
req = urllib.request.Request("https://www.kaggle.com/api/v1/datasets/list/tonywinter/georas2vec-v3-mini", headers=headers)
with urllib.request.urlopen(req, timeout=30) as r:
    files = json.loads(r.read().decode()).get("datasetFiles") or []
assert files, "No files found in tonywinter/georas2vec-v3-mini"
for f in files:
    name = f["name"]
    url = f"https://www.kaggle.com/api/v1/datasets/download/tonywinter/georas2vec-v3-mini/{name}"
    dst = data_dir / name
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as r, open(dst, "wb") as out:
        shutil.copyfileobj(r, out, length=1 << 20)
    print(f"[KAGGLE-DATA] {name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)

# 2. Téléchargement direct de best_fp16.pt (v2.1) depuis le kernel tonywinter/georas2vec-v21-proof
req2 = urllib.request.Request(
    "https://www.kaggle.com/api/v1/kernels/output?userName=tonywinter&kernelSlug=georas2vec-v21-proof",
    headers=headers,
)
with urllib.request.urlopen(req2, timeout=30) as r:
    kfiles = json.loads(r.read().decode()).get("files") or []
got = False
for f in kfiles:
    fn = f.get("fileName") or f.get("name") or ""
    if fn.endswith("best_fp16.pt") and f.get("url"):
        dst = v21_dir / "best_fp16.pt"
        with urllib.request.urlopen(f["url"], timeout=180) as r, open(dst, "wb") as out:
            shutil.copyfileobj(r, out, length=1 << 20)
        print(f"[KAGGLE-V21] best_fp16.pt ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        got = True
        break
assert got, "best_fp16.pt not found in Kaggle kernel output!"
PY
upload_logs_and_partials || true

echo "=== [3/3] Fine-tuning GeoRas2Vec v2.2 (2500 pas, real_fault_boost=2.5, pos_weight=12.0, calibration val) ==="
cd "$REPO_DIR"
python3 -u training/run_gpu_proof_v21.py \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --init-v21-ckpt "$V21_DIR/best_fp16.pt" \
  --v08-csv "$REPO_DIR/docs/results_v21_proof/v08_test_metrics.csv" \
  --steps 2500 \
  --unfreeze-step 1500 \
  --eval-every 500 \
  --log-every 100 \
  --save-every 0 \
  --val-max 96 \
  --batch 8 \
  --crop 448 \
  --lr 1.2e-4 \
  --real-fault-boost 2.5 \
  --fault-pos-weight 12.0 \
  --push-hf PerfectWin/georas2vec-model \
  --hf-subdir v2.2-proof

kill "$HEARTBEAT_PID" "$WATCHDOG_PID" 2>/dev/null || true
echo "=== [DONE-V22] Succès complet — auto-suppression imminente via trap EXIT ==="
