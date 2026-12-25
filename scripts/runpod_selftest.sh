#!/usr/bin/env bash
# Test de 3 minutes max pour prouver que le pod RunPod :
#   1. Reçoit bien les vrais secrets RunPod (HF_TOKEN, RUNPOD_API_KEY, KAGGLE_KEY)
#   2. Peut écrire sur Hugging Face (PerfectWin/georas2vec-model/v2.2-proof/selftest.log)
#   3. Peut accéder au dataset Kaggle (tonywinter/georas2vec-v3-mini)
#   4. S'AUTO-DÉTRUIT tout seul via GraphQL podTerminate sans intervention externe.
set -euo pipefail

export PYTHONUNBUFFERED=1
LOG="/workspace/selftest.log"
mkdir -p /workspace
exec >> "$LOG" 2>&1

echo "=== [SELFTEST-BOOT] pod=${RUNPOD_POD_ID:-unknown} at $(date -u) ==="

terminate_self() {
  local rc=$?
  echo "=== [SELFTEST-SHUTDOWN] rc=${rc} at $(date -u) ==="
  python3 - <<'PY' || true
import json, os, time, urllib.request
tok = os.environ.get("HF_TOKEN", "")
if tok and not tok.startswith("{{"):
    try:
        from huggingface_hub import HfApi
        HfApi(token=tok).upload_file(
            path_or_fileobj="/workspace/selftest.log",
            path_in_repo="v2.2-proof/selftest.log",
            repo_id="PerfectWin/georas2vec-model",
            repo_type="model",
        )
        print("[HF-UPLOAD] selftest.log uploaded", flush=True)
    except Exception as e:
        print(f"[HF-UPLOAD] err: {e}", flush=True)

key = os.environ.get("RUNPOD_API_KEY", "")
pid = os.environ.get("RUNPOD_POD_ID", "")
if key and pid and not key.startswith("{{"):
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
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl remove pod "$RUNPOD_POD_ID" || true
  fi
}

trap terminate_self EXIT INT TERM

# Watchdog strict 150s (2 min 30 max)
(
  trap - EXIT INT TERM
  sleep 150
  echo "=== [SELFTEST-WATCHDOG] 150s atteint -> podTerminate ==="
  terminate_self
) &
WD_PID=$!

pip install -q --no-cache-dir huggingface_hub

python3 - <<'PY'
import json, os, urllib.request

# 1. Test HF_TOKEN (whoami + write selftest.log)
hf = os.environ.get("HF_TOKEN", "")
assert hf and not hf.startswith("{{"), "HF_TOKEN not substituted by RunPod Secrets"
req = urllib.request.Request("https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {hf}"})
with urllib.request.urlopen(req, timeout=15) as r:
    who = json.loads(r.read().decode())
print(f"[HF-OK] user={who.get('name')} role={who.get('auth',{}).get('accessToken',{}).get('role')}", flush=True)

# 2. Test KAGGLE_KEY (dataset view)
kg = os.environ.get("KAGGLE_KEY", "")
assert kg and not kg.startswith("{{"), "KAGGLE_KEY not substituted by RunPod Secrets"
req = urllib.request.Request(
    "https://www.kaggle.com/api/v1/datasets/view/tonywinter/georas2vec-v3-mini",
    headers={"Authorization": f"Bearer {kg}", "User-Agent": "georas2vec/1.0"},
)
with urllib.request.urlopen(req, timeout=15) as r:
    ds = json.loads(r.read().decode())
print(f"[KAGGLE-OK] dataset={ds.get('ref')} totalBytes={ds.get('totalBytes')}", flush=True)

# 3. Test RUNPOD_API_KEY (GraphQL myself)
rp = os.environ.get("RUNPOD_API_KEY", "")
pid = os.environ.get("RUNPOD_POD_ID", "")
assert rp and not rp.startswith("{{"), "RUNPOD_API_KEY not substituted by RunPod Secrets"
req = urllib.request.Request(
    "https://api.runpod.io/graphql",
    data=json.dumps({"query": "{ myself { id clientBalance } }"}).encode(),
    headers={"Authorization": f"Bearer {rp}", "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
)
with urllib.request.urlopen(req, timeout=15) as r:
    me = json.loads(r.read().decode())
assert "errors" not in me and me.get("data", {}).get("myself", {}).get("id"), f"Bad RunPod auth: {me}"
print(f"[RUNPOD-OK] pod_id={pid} balance={me['data']['myself']['clientBalance']:.4f}", flush=True)

# 4. Upload selftest.log BEFORE self-termination
from huggingface_hub import HfApi
HfApi(token=hf).upload_file(
    path_or_fileobj="/workspace/selftest.log",
    path_in_repo="v2.2-proof/selftest.log",
    repo_id="PerfectWin/georas2vec-model",
    repo_type="model",
)
print("[SELFTEST-ALL-OK] Tous les secrets validés -> auto-destruction dans 5s !", flush=True)
PY

sleep 5
kill "$WD_PID" 2>/dev/null || true
echo "=== [SELFTEST-DONE] Sortie normale -> trap EXIT va supprimer le pod ==="
