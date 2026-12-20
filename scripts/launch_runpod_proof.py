"""Lanceur sécurisé d'un pod RunPod auto-destructible pour le test de preuve GeoRas2Vec v2.1.

Sécurité :
  - Lit `RUNPOD_API_KEY` et `HF_TOKEN` depuis l'environnement sans JAMAIS les afficher.
  - Les transmet uniquement via le champ chiffré `env` de RunPod.
  - `volumeInGb=0` (aucun coût de stockage résiduel après suppression automatique).
  - Coupe-circuit strict intégré (`MAX_RUNTIME_SEC=8100`, soit 2h15 max ≈ 0,36–0,50 $).
"""
import argparse
import base64
import json
import os
import sys
import urllib.request

GPU_CANDIDATES = [
    ("NVIDIA RTX A5000", "COMMUNITY", 0.16),
    ("NVIDIA RTX A4500", "COMMUNITY", 0.19),
    ("NVIDIA RTX 4000 Ada Generation", "COMMUNITY", 0.20),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY", 0.22),
    ("NVIDIA RTX A5000", "SECURE", 0.27),
]

PRIMARY_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
PRIMARY_CUDA_VERSIONS = ["12.4", "12.5", "12.6", "12.7", "12.8"]
FALLBACK_IMAGE = "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime"

BOOT_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail

terminate_on_err() {
  local rc=$?
  echo "[BOOT-ERR] rc=${rc} — attempting podTerminate" >&2
  python3 - <<'PY' || true
import json, os, time, urllib.request
key = os.environ.get("RUNPOD_API_KEY", "")
pid = os.environ.get("RUNPOD_POD_ID", "")
if not key or not pid:
    raise SystemExit(0)
body = json.dumps({
    "query": "mutation($id: String!) { podTerminate(input: {podId: $id}) }",
    "variables": {"id": pid},
}).encode("utf-8")
for attempt in range(1, 4):
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            if r.status == 200:
                break
    except Exception:
        pass
    time.sleep(2)
PY
  exit "$rc"
}
trap terminate_on_err ERR

mkdir -p /workspace
if ! command -v git >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq git ca-certificates
fi
rm -rf /workspace/georas2vec
git clone --depth 1 https://github.com/PerfectWin7777/georas2vec.git /workspace/georas2vec
exec bash /workspace/georas2vec/scripts/runpod_proof_v21.sh
"""

MUTATION = """
mutation($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    costPerHr
    machine { gpuDisplayName }
  }
}
"""


def try_deploy(rp_key, env_list, docker_args, image_name, allowed_cuda):
    errors = []
    for gpu_id, cloud_type, est_price in GPU_CANDIDATES:
        inp = {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": 0,
            "containerDiskInGb": 45,
            "minVcpuCount": 4,
            "minMemoryInGb": 16,
            "gpuTypeId": gpu_id,
            "name": "georas2vec-v21-proof",
            "imageName": image_name,
            "dockerArgs": docker_args,
            "env": env_list,
        }
        if allowed_cuda:
            inp["allowedCudaVersions"] = allowed_cuda
        req = urllib.request.Request(
            "https://api.runpod.io/graphql",
            data=json.dumps({"query": MUTATION, "variables": {"input": inp}}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {rp_key}",
                "User-Agent": "Mozilla/5.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            errors.append(f"{gpu_id} ({cloud_type}, {image_name}): HTTP/network error: {e}")
            continue

        if resp.get("errors"):
            msg = "; ".join(str(er.get("message", er)) for er in resp["errors"])
            errors.append(f"{gpu_id} ({cloud_type}, {image_name}): {msg}")
            continue

        pod = (resp.get("data") or {}).get("podFindAndDeployOnDemand")
        if pod and pod.get("id"):
            cost = float(pod.get("costPerHr") or est_price)
            return {
                "pod_id": pod["id"],
                "name": pod["name"],
                "status": pod["desiredStatus"],
                "gpu_type": gpu_id,
                "cloud_type": cloud_type,
                "image": image_name,
                "allowed_cuda": allowed_cuda,
                "cost_per_hr": cost,
                "max_cap_2h15_usd": round(cost * 2.25, 2),
                "console_url": "https://www.runpod.io/console/pods",
            }, errors

        errors.append(f"{gpu_id} ({cloud_type}, {image_name}): empty pod response")
    return None, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        choices=["auto", "primary", "fallback"],
        default="auto",
        help="Image profile: primary (runpod CUDA 12.4), fallback (pytorch CUDA 12.1), or auto.",
    )
    args = parser.parse_args()

    rp_key = os.environ.get("RUNPOD_API_KEY")
    hf_tok = os.environ.get("HF_TOKEN")
    if not rp_key or not hf_tok:
        raise SystemExit("RUNPOD_API_KEY and HF_TOKEN must be set in environment.")

    boot_b64 = base64.b64encode(BOOT_SCRIPT.encode("utf-8")).decode("ascii")
    docker_args = 'bash -c "echo $BOOT_B64 | base64 -d > /tmp/boot.sh && bash /tmp/boot.sh"'
    env_list = [
        {"key": "HF_TOKEN", "value": hf_tok},
        {"key": "RUNPOD_API_KEY", "value": rp_key},
        {"key": "MAX_RUNTIME_SEC", "value": "8100"},
        {"key": "BOOT_B64", "value": boot_b64},
    ]

    profiles = []
    if args.image in ("auto", "primary"):
        profiles.append((PRIMARY_IMAGE, PRIMARY_CUDA_VERSIONS))
    if args.image in ("auto", "fallback"):
        profiles.append((FALLBACK_IMAGE, None))

    all_errors = []
    for img, cuda_vers in profiles:
        result, errs = try_deploy(rp_key, env_list, docker_args, img, cuda_vers)
        all_errors.extend(errs)
        if result:
            print(json.dumps(result, indent=2))
            return

    print("FAILED to deploy on all GPU candidates:", file=sys.stderr)
    for err in all_errors:
        print("  -", err, file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
