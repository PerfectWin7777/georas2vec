#!/usr/bin/env bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_WRITE_TOKEN:-}}"
echo "=== [BOOT] Pilot 200 tuiles (nouveau moteur encre-par-encre -> branche HF regen) ==="
date -u
nproc
apt-get update -qq && apt-get install -y -qq --no-install-recommends git unzip libgl1 libglib2.0-0 >/dev/null
pip install -q --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -q --no-cache-dir \
  segmentation-models-pytorch opencv-python-headless mapbox-vector-tile numpy pandas pyarrow Pillow scipy scikit-image rasterio geopandas huggingface_hub shapely numba pyproj
rm -rf /tmp/georas2vec
git clone --depth 1 -b dev https://github.com/PerfectWin7777/georas2vec.git /tmp/georas2vec
cd /tmp/georas2vec
python3 -u dataset/regen_v4_synthetic.py \
  --mode pilot200 \
  --out-dir /tmp/regen_pilot200 \
  --workers 4 \
  --push-hf PerfectWin/georas2vec-v4 \
  --hf-branch regen
echo "=== [DONE] Pilot 200 tuiles terminé ==="
date -u
