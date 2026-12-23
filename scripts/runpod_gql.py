"""RunPod GraphQL helpers: balance, prices, SSH address, GPU check and pod termination."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from runpod_launch import ssh  # noqa: E402
from runpod_watch import env, log  # noqa: E402


def gql(query: str, variables: dict | None = None) -> dict:
    key = env()["RUNPOD_API_KEY"]
    payload: dict = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "TTMC/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    if data.get("errors"):
        raise RuntimeError(str(data["errors"][0].get("message", data["errors"])))
    return data["data"]


def get_balance_and_pods() -> tuple[float, list[dict]]:
    d = gql(
        "{ myself { clientBalance pods { id name costPerHr desiredStatus "
        "runtime { ports { ip isIpPublic privatePort publicPort type } } } } }"
    )["myself"]
    return float(d["clientBalance"]), list(d["pods"] or [])


def ssh_target_gql(pod_id: str) -> tuple[str, int]:
    _, pods = get_balance_and_pods()
    p = next((x for x in pods if x["id"] == pod_id), None)
    if not p:
        raise RuntimeError(f"pod {pod_id} not found")
    rt = p.get("runtime") or {}
    for port in rt.get("ports") or []:
        if int(port.get("privatePort", 0)) == 22 and port.get("ip") and port.get("publicPort"):
            return str(port["ip"]), int(port["publicPort"])
    raise RuntimeError("SSH port not ready yet")


def terminate_pod_gql(pod_id: str) -> None:
    try:
        gql(f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}')
    except Exception as e:  # noqa: BLE001
        log(f"Warning terminating {pod_id}: {e}")


def gpu_works_gql(pod_id: str) -> tuple[bool, str, int]:
    for attempt in range(18):
        try:
            ip, port = ssh_target_gql(pod_id)
            out = ssh(
                ip,
                port,
                "python3 -c \"import torch; x = torch.randn(2048, 2048, device='cuda'); "
                "print(torch.cuda.get_device_name(0), round(float((x @ x).std()), 2))\"",
                timeout=45,
            )
            log(f"GPU check OK: {out.strip().splitlines()[-1]}")
            return True, ip, port
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "CUDA" in msg and "Traceback" in msg:
                log(f"GPU check failed: {msg[-240:]}")
                return False, "", 0
            if attempt % 2 == 0:
                log(f"  waiting for SSH on pod {pod_id}... ({msg[-180:]})")
            time.sleep(10)
    return False, "", 0


def gpu_prices() -> dict[str, float]:
    r = gql("query { gpuTypes { id communityPrice securePrice } }")
    out = {}
    for g in r["gpuTypes"]:
        out[f"COMMUNITY:{g['id']}"] = float(g.get("communityPrice") or 0)
        out[f"SECURE:{g['id']}"] = float(g.get("securePrice") or 0)
    return out
