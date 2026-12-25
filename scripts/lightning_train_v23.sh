#!/usr/bin/env bash
set -euo pipefail

echo "=== [BOOT] GeoRas2Vec / Rix v2.3 GPU Training on Dataset v4 Global ==="
date -u
nvidia-smi || true
df -h / /tmp

export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_WRITE_TOKEN:-}}"
export KAGGLE_USERNAME="${KAGGLE_USERNAME:-${KAGGLE_USER_NAME:-}}"
export KAGGLE_KEY="${KAGGLE_KEY:-${KAGGLE_API_TOKEN:-}}"

if [ -z "$HF_TOKEN" ]; then
  echo "[ERR] HF_TOKEN / HUGGING_FACE_WRITE_TOKEN manquant !"
  exit 1
fi
echo "[OK] Secrets présents (HF_TOKEN=set, KAGGLE=$([ -n "$KAGGLE_KEY" ] && echo set || echo missing))"

echo "=== [1/4] Installation des dépendances Python/SIG ==="
apt-get update -qq && apt-get install -y -qq --no-install-recommends git unzip libgl1 libglib2.0-0 >/dev/null 2>&1 || true
pip install -q --no-cache-dir \
  segmentation-models-pytorch timm numba rasterio geopandas shapely pyarrow scikit-image scikit-learn pandas Pillow huggingface_hub scipy kaggle opencv-python-headless

echo "=== [2/4] Clone du dépôt (branche dev) ==="
rm -rf /tmp/georas2vec
git clone --depth 1 -b dev https://github.com/PerfectWin7777/georas2vec.git /tmp/georas2vec
cd /tmp/georas2vec

echo "=== [3/4] Téléchargement du banc de test gelé v3_mini (367 tuiles) ==="
mkdir -p /tmp/v3_mini
if [ -n "$KAGGLE_USERNAME" ] && [ -n "$KAGGLE_KEY" ]; then
  kaggle datasets download -d tonywinter/georas2vec-v3-mini -p /tmp/v3_mini --unzip
fi

echo "=== [4/4] Entraînement & Évaluation GeoRas2Vec v2.3 (warm-start v2.2 -> Dataset v4 Global) ==="
STEPS="${V23_STEPS:-6000}"
EVAL_EVERY="${V23_EVAL_EVERY:-1500}"
python3 -u training/train_v23_v4.py \
  --hf-dataset PerfectWin/georas2vec-v4 \
  --data-dir /tmp/v4_data \
  --v3-test-dir /tmp/v3_mini \
  --out-dir /tmp/v23_out \
  --steps "$STEPS" \
  --eval-every "$EVAL_EVERY" \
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

echo "=== [DONE] GeoRas2Vec v2.3 terminé et uploadé sur Hugging Face ==="
date -u
