"""Lanceur sécurisé d'un pod RunPod auto-destructible pour le test de preuve GeoRas2Vec v2.1.

Sécurité :
  - Lit `RUNPOD_API_KEY` et `HF_TOKEN` depuis l'environnement sans JAMAIS les afficher.
  - Les transmet uniquement via le champ chiffré `env` de RunPod.
  - `volumeInGb=0` (aucun coût de stockage résiduel après suppression automatique).
  - Coupe-circuit strict intégré (`MAX_RUNTIME_SEC=8100`, soit 2h15 max ≈ 0,36–0,50 $).
"""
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


def main():
    rp_key = os.environ.get("RUNPOD_API_KEY")
    hf_tok = os.environ.get("HF_TOKEN")
    if not rp_key or not hf_tok:
        raise SystemExit("RUNPOD_API_KEY and HF_TOKEN must be set in environment.")

    docker_args = (
        "bash -lc 'git clone --depth 1 https://github.com/PerfectWin7777/georas2vec.git /workspace/georas2vec "
        "&& bash /workspace/georas2vec/scripts/runpod_proof_v21.sh'"
    )
    env_list = [
        {"key": "HF_TOKEN", "value": hf_tok},
        {"key": "RUNPOD_API_KEY", "value": rp_key},
        {"key": "MAX_RUNTIME_SEC", "value": "8100"},
    ]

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
            "imageName": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
            "dockerArgs": docker_args,
            "env": env_list,
        }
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
            errors.append(f"{gpu_id} ({cloud_type}): HTTP/network error: {e}")
            continue

        if resp.get("errors"):
            msg = "; ".join(str(er.get("message", er)) for er in resp["errors"])
            errors.append(f"{gpu_id} ({cloud_type}): {msg}")
            continue

        pod = (resp.get("data") or {}).get("podFindAndDeployOnDemand")
        if pod and pod.get("id"):
            cost = float(pod.get("costPerHr") or est_price)
            print(json.dumps({
                "pod_id": pod["id"],
                "name": pod["name"],
                "status": pod["desiredStatus"],
                "gpu_type": gpu_id,
                "cloud_type": cloud_type,
                "cost_per_hr": cost,
                "max_cap_2h15_usd": round(cost * 2.25, 2),
                "console_url": "https://www.runpod.io/console/pods",
            }, indent=2))
            return

        errors.append(f"{gpu_id} ({cloud_type}): empty pod response")

    print("FAILED to deploy on all GPU candidates:", file=sys.stderr)
    for err in errors:
        print("  -", err, file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
