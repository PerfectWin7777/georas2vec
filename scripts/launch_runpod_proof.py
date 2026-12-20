"""Lanceur sécurisé d'un pod RunPod auto-destructible pour le test de preuve GeoRas2Vec v2.1.

Sécurité :
  - Lit `RUNPOD_API_KEY` et `HF_TOKEN` depuis l'environnement sans JAMAIS les afficher.
  - Les transmet uniquement via le champ chiffré `env` de RunPod.
  - `volumeInGb=0` (aucun coût de stockage résiduel après suppression automatique).
  - Coupe-circuit strict intégré (`MAX_RUNTIME_SEC=7200`, soit 2h00 max).
  - Évite l'hôte Community `NVIDIA RTX A4500` instable en priorisant Secure Cloud / RTX 4090.
"""
import argparse
import json
import os
import sys
import urllib.request

GPU_CANDIDATES = [
    ("NVIDIA RTX A4500", "SECURE", 0.25),
    ("NVIDIA RTX A5000", "SECURE", 0.27),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 0.28),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY", 0.34),
    ("NVIDIA A40", "COMMUNITY", 0.35),
]

PRIMARY_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
PRIMARY_CUDA_VERSIONS = ["12.4", "12.5", "12.6", "12.7", "12.8"]
PRIMARY_DOCKER_ARGS = (
    'bash -c "mkdir -p /workspace && rm -rf /workspace/georas2vec '
    '&& git clone --depth 1 https://github.com/PerfectWin7777/georas2vec.git /workspace/georas2vec '
    '&& bash /workspace/georas2vec/scripts/runpod_proof_v21.sh"'
)

FALLBACK_IMAGE = "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime"
FALLBACK_DOCKER_ARGS = (
    'bash -c "apt-get update -qq && apt-get install -y -qq git ca-certificates '
    '&& mkdir -p /workspace && rm -rf /workspace/georas2vec '
    '&& git clone --depth 1 https://github.com/PerfectWin7777/georas2vec.git /workspace/georas2vec '
    '&& bash /workspace/georas2vec/scripts/runpod_proof_v21.sh"'
)

MUTATION = """
mutation($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    costPerHr
    machine { gpuDisplayName podHostId }
  }
}
"""


def try_deploy(rp_key, env_list, image_name, allowed_cuda, docker_args):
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
            machine = pod.get("machine") or {}
            return {
                "pod_id": pod["id"],
                "name": pod["name"],
                "status": pod["desiredStatus"],
                "gpu_type": gpu_id,
                "cloud_type": cloud_type,
                "host_id": machine.get("podHostId"),
                "image": image_name,
                "allowed_cuda": allowed_cuda,
                "cost_per_hr": cost,
                "max_cap_2h00_usd": round(cost * 2.0, 2),
                "console_url": "https://www.runpod.io/console/pods",
            }, errors

        errors.append(f"{gpu_id} ({cloud_type}, {image_name}): empty pod response")
    return None, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        choices=["auto", "primary", "fallback"],
        default="primary",
        help="Image profile: primary (runpod CUDA 12.4), fallback (pytorch CUDA 12.1), or auto.",
    )
    args = parser.parse_args()

    rp_key = os.environ.get("RUNPOD_API_KEY")
    hf_tok = os.environ.get("HF_TOKEN")
    if not rp_key or not hf_tok:
        raise SystemExit("RUNPOD_API_KEY and HF_TOKEN must be set in environment.")

    env_list = [
        {"key": "HF_TOKEN", "value": hf_tok},
        {"key": "RUNPOD_API_KEY", "value": rp_key},
        {"key": "MAX_RUNTIME_SEC", "value": "7200"},
    ]

    profiles = []
    if args.image in ("auto", "primary"):
        profiles.append((PRIMARY_IMAGE, PRIMARY_CUDA_VERSIONS, PRIMARY_DOCKER_ARGS))
    if args.image in ("auto", "fallback"):
        profiles.append((FALLBACK_IMAGE, None, FALLBACK_DOCKER_ARGS))

    all_errors = []
    for img, cuda_vers, dargs in profiles:
        result, errs = try_deploy(rp_key, env_list, img, cuda_vers, dargs)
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
