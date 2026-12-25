#!/usr/bin/env bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_WRITE_TOKEN:-}}"
python3 -m pip install -q --no-cache-dir pandas pyarrow Pillow huggingface_hub
git clone --depth 1 -b dev https://github.com/PerfectWin7777/georas2vec.git /tmp/georas2vec
python3 -u /tmp/georas2vec/dataset/merge_brgm_into_v4.py \
  --v4-repo PerfectWin/georas2vec-v4 \
  --staging-repo PerfectWin/georas2vec-real-brgm \
  --delete-staging
