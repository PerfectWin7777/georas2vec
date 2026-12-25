#!/usr/bin/env bash
set -euo pipefail

echo "=== [BOOT] GeoRas2Vec / Rix Dataset v4 Global Builder (Lightning AI CPU) ==="
date -u
nproc
df -h / /tmp

export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_WRITE_TOKEN:-}}"
export KAGGLE_USERNAME="${KAGGLE_USERNAME:-${KAGGLE_USER_NAME:-}}"
export KAGGLE_KEY="${KAGGLE_KEY:-${KAGGLE_API_TOKEN:-}}"

if [ -z "$HF_TOKEN" ]; then
  echo "[ERR] HF_TOKEN / HUGGING_FACE_WRITE_TOKEN manquant !"
  exit 1
fi
echo "[OK] Secrets présents (HF_TOKEN=set, KAGGLE=$([ -n "$KAGGLE_KEY" ] && echo set || echo missing))"

# ATTENTION : NE PAS lancer ce script tel quel sur main de PerfectWin/georas2vec-v4
# (il écraserait les shards contenant les 17 148 vrais scans). Utiliser dataset/regen_v4_synthetic.py
# vers la branche HF "regen".
echo "=== [1/4] Installation des dépendances système & Python ==="
apt-get update -qq && apt-get install -y -qq --no-install-recommends git unzip libgl1 libglib2.0-0 >/dev/null
pip install -q --no-cache-dir \
  opencv-python-headless mapbox-vector-tile numpy pandas pyarrow Pillow scipy scikit-image rasterio geopandas matplotlib huggingface_hub kaggle shapely numba pyproj

echo "=== [2/4] Clone du dépôt (branche dev) ==="
rm -rf /tmp/georas2vec
git clone --depth 1 -b dev https://github.com/PerfectWin7777/georas2vec.git /tmp/georas2vec
cd /tmp/georas2vec

echo "=== [3/4] Téléchargement du pilier v3_mini depuis Kaggle (tonywinter/georas2vec-v3-mini) ==="
mkdir -p /tmp/v3_mini
if [ -n "$KAGGLE_USERNAME" ] && [ -n "$KAGGLE_KEY" ]; then
  kaggle datasets download -d tonywinter/georas2vec-v3-mini -p /tmp/v3_mini --unzip
  ls -lh /tmp/v3_mini
else
  echo "[WARN] Credentials Kaggle absents : pilier v3_mini ignoré"
fi

echo "=== [4/4] Génération & upload progressif Dataset v4 Global -> PerfectWin/georas2vec-v4 ==="
python3 -u dataset/build_v4_global.py \
  --out-dir /tmp/v4_global \
  --v3-dir /tmp/v3_mini \
  --macrostrat-tiles 36000 \
  --hf-aug-copies 2 \
  --v3-aug-copies 2 \
  --workers 8 \
  --push-hf PerfectWin/georas2vec-v4

echo "=== [DONE] Dataset v4 Global généré et poussé sur Hugging Face (PerfectWin/georas2vec-v4) ==="
date -u
