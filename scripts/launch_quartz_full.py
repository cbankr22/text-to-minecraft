"""Launch / watch / fetch / status / sheets / kill for Full Quartz 64^3 Training (pod_quartz_full.sh).

Features:
  - Hard balance check before creating pod (refuses to launch if guard worst-case > balance - $1.00).
  - Reuses all 1,756 Gate 1 builds + existing hole-filled builds64.bin (14,400 Objaverse + 2,663 Obsidian).
  - Detached WMI watcher backs up teacher builds incrementally every ~90 min during generation so
    nothing can be lost if a pod stops early, then fetches all weights + evals + renders sheets +
    terminates the pod automatically on DONE.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runpod_gql import (  # noqa: E402
    get_balance_and_pods, gpu_prices, gpu_works_gql, ssh_target_gql, terminate_pod_gql,
)
from runpod_launch import SSH, opts, send, ssh  # noqa: E402
from runpod_watch import runpodctl, use_pod  # noqa: E402

IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
PW = "/root/w"
ASSETS = ROOT / "assets" / "quartz"
QF = ROOT / "data" / "quartz_full"
QR = ROOT / "data" / "quartz_refine"
EVAL = ROOT / "data" / "quartz2" / "eval"
RUNS = ROOT / "data" / "runs" / "quartz_full"

SPECS_4GPU = [
    "COMMUNITY:NVIDIA RTX A6000",
    "COMMUNITY:NVIDIA GeForce RTX 4090",
    "COMMUNITY:NVIDIA A40",
    "SECURE:NVIDIA A40",
    "SECURE:NVIDIA RTX A6000",
]


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    QF.mkdir(parents=True, exist_ok=True)
    with open(QF / "watch.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_bundles() -> tuple[Path, Path]:
    up = QF / "upload"
    up.mkdir(parents=True, exist_ok=True)
    code_tar = up / "qf_code.tar.gz"
    skip = lambda ti: None if ("__pycache__" in ti.name or "/.git" in ti.name or ti.name.endswith(".git")) else ti  # noqa: E731
    with tarfile.open(code_tar, "w:gz") as tar:
        tar.add(ROOT / "ttmc", arcname="ttmc", filter=skip)
        for name in ("prep_quartz_s1.py", "train_quartz_s1.py", "append_quartz_refine_data.py",
                     "train_quartz_refine.py", "eval_quartz_refine.py", "quartz_teacher.py",
                     "teacher_blocks.py", "quartz_eval.py"):
            tar.add(ROOT / "scripts" / name, arcname=f"scripts/{name}")
        tar.add(ROOT / "data" / "teacher" / "TRELLIS", arcname="TRELLIS", filter=skip)
        prompts = up / "prompts_36k.jsonl"
        prompts.write_bytes(gzip.decompress((ASSETS / "prompts_36k.jsonl.gz").read_bytes()))
        tar.add(prompts, arcname="data/quartz_full/prompts_36k.jsonl")
        tar.add(QF / "obj50k" / "meta.json", arcname="data/quartz_full/obj50k/meta.json")
        tar.add(ASSETS / "eval_prompts.txt", arcname="data/cobble2/eval_prompts.txt")
        for name in ("prompts.json", "prompts_novel.json"):
            tar.add(ASSETS / name, arcname=f"data/quartz2/eval/{name}")
        for tag in ("cobble", "c2a", "c2b", "g0_L25_tok", "ttL_full"):
            d = EVAL / tag
            if d.exists():
                tar.add(d, arcname=f"data/quartz2/eval/{tag}")

    g1_tar = up / "g1_blocks.tar"
    g1_dir = ROOT / "data" / "cobble2" / "result" / "g1" / "teacher" / "blocks"
    if g1_dir.exists():
        with tarfile.open(g1_tar, "w") as tar:
            tar.add(g1_dir, arcname="blocks")
    return code_tar, g1_tar


def create_pod(specs: list[str], count: int, max_price: float, guard_h: int, bal: float) -> tuple[str, float, str, int]:
    prices = gpu_prices()
    for spec in specs:
        cloud, gpu = spec.split(":", 1)
        est = prices.get(spec, 0.0) * count
        if not est or est > max_price:
            print(f"{spec} x{count}: ${est:.2f}/h over ${max_price:.2f}/h cap or unlisted, skipping", flush=True)
            continue
        if est * guard_h > bal - 0.50:
            print(f"{spec} x{count}: guard max ${est*guard_h:.2f} exceeds balance ${bal:.2f}, skipping", flush=True)
            continue
        cmd = [
            "pod", "create", "--name", "quartz_full", "--cloud-type", cloud, "--gpu-id", gpu,
            "--gpu-count", str(count), "--image", IMAGE, "--container-disk-in-gb", "120",
            "--volume-in-gb", "10", "--volume-mount-path", "/workspace", "--ports", "22/tcp",
            "--min-cuda-version", "12.4",
        ]
        if cloud == "COMMUNITY":
            cmd.append("--public-ip")
        try:
            raw = runpodctl(*cmd)
            res = json.loads(raw) if raw.strip().startswith("{") else {}
        except Exception as e:  # noqa: BLE001
            print(f"{spec} x{count}: {str(e)[:180]}", flush=True)
            continue
        time.sleep(3)
        _, pods = get_balance_and_pods()
        pod = next((p for p in pods if p["id"] == res.get("id")), None) or next(
            (p for p in pods if p.get("name") == "quartz_full"), None
        )
        if not pod:
            print(f"{spec} x{count}: pod did not appear", flush=True)
            continue
        pid, price = str(pod["id"]), float(pod.get("costPerHr") or est)
        if price * guard_h > bal - 0.50:
            print(f"{spec} x{count}: actual ${price:.2f}/h * {guard_h}h exceeds safe cap; terminating", flush=True)
            terminate_pod_gql(pid)
            continue
        use_pod(pid)
        print(f"created {spec} x{count} pod {pid} at ${price:.2f}/h (guard {guard_h}h max ${price*guard_h:.2f})", flush=True)
        ok, ip, port = gpu_works_gql(pid)
        if ok:
            return pid, price, ip, port
        print(f"pod {pid} failed GPU/SSH check; terminating", flush=True)
        terminate_pod_gql(pid)
        time.sleep(4)
    raise SystemExit("No pod under the price/balance cap is available right now.")


def start_detached(args_: list[str]) -> None:
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    cmdline = subprocess.list2cmdline([str(py), str(Path(__file__).resolve()), *args_])
    ps = (
        f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
        f"@{{CommandLine='{cmdline}'; CurrentDirectory='{ROOT}'}}; $r.ProcessId"
    )
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
    log(f"watcher started via WMI, pid {out.stdout.strip()} {out.stderr.strip()[:200]}")


def cmd_launch(a) -> None:
    bal, pods = get_balance_and_pods()
    running_pods = [p for p in pods if p.get("desiredStatus") == "RUNNING"]
    expected_h = 0.5 + (a.gen_h if "gen" in a.stages else 0.0) + (a.train_h if "train" in a.stages else 0.0) + 0.5
    guard_h = a.guard_h or math.ceil(expected_h + 1.5)
    print(f"RunPod balance: ${bal:.2f} | running pods: {len(running_pods)} (total pods: {len(pods)})", flush=True)
    print(f"Plan: {a.gpus} GPUs | stages='{a.stages}' | expected ~{expected_h:.1f}h | guard {guard_h}h | max ${guard_h * a.max_price:.2f} at ${a.max_price:.2f}/h cap", flush=True)

    uploads = {
        ROOT / "data/runs/flow_big/best.pt": "flow_big_best.pt",
        ROOT / "data/runs/vqvae32b/last.pt": "vqvae32b_last.pt",
        QF / "obj50k/codes.npy": "obj50k_codes.npy",
        QR / "builds64.bin": "builds64.bin",
        QR / "index.npy": "index.npy",
        QR / "meta.json": "meta.json",
    }
    missing = [str(p) for p in uploads if not p.exists()]
    if missing:
        raise SystemExit(f"Missing uploads: {missing}")

    code_tar, g1_tar = build_bundles()
    if g1_tar.exists():
        uploads[g1_tar] = "g1_blocks.tar"
    tot_gb = (code_tar.stat().st_size + sum(p.stat().st_size for p in uploads)) / 1e9
    print(f"Staged bundles: code={code_tar.stat().st_size/1e6:.1f} MB | total upload={tot_gb:.2f} GB", flush=True)

    prices = gpu_prices()
    for spec in (a.specs or SPECS_4GPU):
        est = prices.get(spec, 0.0) * a.gpus
        print(f"  candidate {spec:35s} x{a.gpus}: ${est:.2f}/h -> exp ${est*expected_h:.2f} / guard ${est*guard_h:.2f}", flush=True)

    if a.dry_run:
        print("DRY RUN OK — nothing created or spent.", flush=True)
        return
    viable = [
        spec for spec in (a.specs or SPECS_4GPU)
        if 0 < prices.get(spec, 0.0) * a.gpus <= a.max_price
        and prices.get(spec, 0.0) * a.gpus * guard_h <= bal - 0.50
    ]
    if not viable:
        raise SystemExit(
            f"Balance ${bal:.2f} cannot cover any candidate under ${a.max_price:.2f}/h for {guard_h}h guard; "
            f"top up or adjust --max-price / --gen-h / --train-h first."
        )

    pod, price, ip, port = create_pod(a.specs or SPECS_4GPU, a.gpus, a.max_price, guard_h, bal)
    t_start = time.time()
    log(f"POD_ID={pod} ${price:.2f}/h gpus={a.gpus} guard={guard_h}h ssh root@{ip} -p {port}")
    ssh(ip, port, f"mkdir -p {PW}/up")
    send(ip, port, code_tar, f"{PW}/up/qf_code.tar.gz", parts=4)
    for local, name in uploads.items():
        parts = 4 if local.stat().st_size > 20_000_000 else 1
        send(ip, port, local, f"{PW}/up/{name}", parts=parts)
    send(ip, port, ROOT / "scripts" / "pod_quartz_full.sh", f"{PW}/pod_quartz_full.sh", parts=1)
    ssh(ip, port, f"sed -i 's/\\r$//' {PW}/pod_quartz_full.sh")

    env = {
        "GUARD_H": str(guard_h),
        "STAGES": a.stages,
        "GEN_H": f"{a.gen_h:g}",
        "TRAIN_H": f"{a.train_h:g}",
        "GEN_STEPS": str(a.gen_steps),
    }
    launch = (
        f"python3 -c 'import json, os, subprocess; "
        f"env = dict(os.environ, **json.loads({json.dumps(json.dumps(env))})); "
        f"subprocess.Popen([\"bash\", \"{PW}/pod_quartz_full.sh\"], cwd=\"{PW}\", env=env, "
        f"stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        f"start_new_session=True, close_fds=True); print(\"DETACHED OK\")'"
    )
    print(ssh(ip, port, launch).strip(), flush=True)
    deadline = t_start + (guard_h - 0.25) * 3600
    start_detached(["watch", pod, "--deadline", str(int(deadline))])
    log(f"launched; watcher deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline))}")


def pull(ip: str, port: int, remote: str, local: Path, timeout: int = 3600) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".part")
    with open(tmp, "wb") as fh:
        subprocess.run([SSH, *opts(port), f"root@{ip}", f"cat {remote}"], stdout=fh, stdin=subprocess.DEVNULL,
                       check=True, timeout=timeout)
    tmp.replace(local)


def backup_blocks_snapshot(ip: str, port: int) -> None:
    """Create a quick snapshot tar of teacher/blocks on pod and pull home so progress is never lost."""
    n = ssh(ip, port, f"ls {PW}/teacher/blocks 2>/dev/null | wc -l", timeout=60).strip()
    if not n.isdigit() or int(n) < 2000:
        return
    ssh(ip, port, f"tar -cf {PW}/blocks_snap.tar -C {PW}/teacher blocks 2>/dev/null", timeout=300)
    dst = QF / "teacher_blocks.tar"
    pull(ip, port, f"{PW}/blocks_snap.tar", dst, timeout=1200)
    ssh(ip, port, f"rm -f {PW}/blocks_snap.tar", timeout=30)
    log(f"hourly backup synced {n} 64^3 builds -> {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")


def unpack(tarf: Path) -> int:
    res = QF / "result"
    with tarfile.open(tarf) as t:
        t.extractall(res, filter="data")
    n = 0
    ev = res / "code" / "data" / "quartz2" / "eval"
    if ev.exists():
        for d in sorted(ev.glob("qf_*")):
            if d.is_dir():
                shutil.copytree(d, EVAL / d.name, dirs_exist_ok=True)
                n += 1
    return n


def cmd_fetch(a) -> None:
    ip, port = ssh_target_gql(a.pod)
    ssh(ip, port, f"cd {PW} && [ -f DONE ] || (rm -f result.tar && tar -cf result.tar full.log *.log "
                  f"runs/*/log.jsonl runs/*/samples_*.png runs/*/preview_*.png teacher/speed_*.json "
                  f"code/data/quartz2/eval/qf_* 2>/dev/null; true)", timeout=600)
    tarf = QF / "result.tar"
    pull(ip, port, f"{PW}/result.tar", tarf)
    log(f"fetched result.tar ({tarf.stat().st_size/1e6:.1f} MB), {unpack(tarf)} eval dirs")
    # Fetch teacher_blocks.tar
    try:
        ssh(ip, port, f"[ -f {PW}/teacher_blocks.tar ] || tar -cf {PW}/teacher_blocks.tar -C {PW}/teacher blocks", timeout=300)
        pull(ip, port, f"{PW}/teacher_blocks.tar", QF / "teacher_blocks.tar", timeout=1800)
        log(f"fetched teacher_blocks.tar ({(QF / 'teacher_blocks.tar').stat().st_size/1e6:.1f} MB)")
    except Exception as e:  # noqa: BLE001
        log(f"teacher_blocks.tar not fetched: {str(e)[:120]}")
    # Fetch all 4 slim EMA weights
    for arm in ("s1_a", "s1_b", "s2_a", "s2_b"):
        try:
            pull(ip, port, f"{PW}/runs/{arm}/slim.pt", RUNS / f"{arm}.pt")
            log(f"fetched {arm}.pt ({(RUNS / f'{arm}.pt').stat().st_size/1e6:.1f} MB)")
        except Exception as e:  # noqa: BLE001
            log(f"{arm}.pt not fetched: {str(e)[:100]}")


def cmd_sheets(_a) -> None:
    from eval_quartz_refine import render_sheet
    out = QF / "sheets"
    main8 = ["a_medieval_stone_castle_with_towers", "a_windmill", "a_pirate_ship", "a_dragon",
             "a_ferris_wheel", "a_steam_locomotive", "a_giraffe", "a_small_cottage_with_a_red_roof"]
    novel8 = ["a_cathedral", "a_gas_station", "a_tugboat", "a_gorilla",
              "a_forklift", "a_bicycle", "a_fire_truck", "a_water_tower"]
    render_sheet(EVAL, main8, ["cobble", "qf_s1_a", "qf_s2_a_qf_s1_a_s1", "qf_s2_b_qf_s1_a_s1", "ttL_full"],
                 out / "full_main_s1a.png")
    render_sheet(EVAL, main8, ["cobble", "qf_s1_b", "qf_s2_a_qf_s1_b_s1", "qf_s2_b_qf_s1_b_s1", "ttL_full"],
                 out / "full_main_s1b.png")
    render_sheet(EVAL, novel8, ["cobble", "qf_s2_a_qf_s1_a_s1", "qf_s2_b_qf_s1_a_s1", "qf_s2_b_qf_s1_b_s1", "g0_L25"],
                 out / "full_novel.png")
    render_sheet(EVAL, main8, ["g0_L25_tok", "qf_s2_a_g0_L25_tok_s1", "qf_s2_b_g0_L25_tok_s1", "ttL_full"],
                 out / "full_ceiling.png")
    log(f"rendered final sheets in {out}")


def pod_state(pod: str) -> str:
    _, pods = get_balance_and_pods()
    p = next((p for p in pods if p["id"] == pod), None)
    return str(p.get("desiredStatus", "?")) if p else "gone"


def cmd_watch(a) -> None:
    log(f"watch {a.pod} until {time.strftime('%Y-%m-%d %H:%M', time.localtime(a.deadline))}")
    last_backup = time.time()
    fails = 0
    while True:
        try:
            if pod_state(a.pod) == "gone":
                log("pod is gone; watcher exits")
                return
            ip, port = ssh_target_gql(a.pod)
            marks = ssh(ip, port, f"ls {PW}/DONE {PW}/gen.done 2>/dev/null; true", timeout=120)
            fails = 0
            # Hourly backup during generation phase before gen.done
            if f"{PW}/gen.done" not in marks and (time.time() - last_backup) > 5400:
                try:
                    backup_blocks_snapshot(ip, port)
                except Exception as be:  # noqa: BLE001
                    log(f"backup snapshot warning: {str(be)[:140]}")
                last_backup = time.time()
            if f"{PW}/DONE" in marks or time.time() > a.deadline:
                log("DONE" if f"{PW}/DONE" in marks else "deadline reached: fetching what exists")
                for attempt in range(3):
                    try:
                        cmd_fetch(argparse.Namespace(pod=a.pod))
                        break
                    except Exception as e:  # noqa: BLE001
                        log(f"fetch attempt {attempt+1} failed: {str(e)[:200]}")
                        time.sleep(60)
                terminate_pod_gql(a.pod)
                bal, pods = get_balance_and_pods()
                log(f"terminated {a.pod}; balance ${bal:.2f}, active pods {[p['id'] for p in pods]}")
                try:
                    cmd_sheets(None)
                except Exception as se:  # noqa: BLE001
                    log(f"sheets warning: {str(se)[:160]}")
                return
        except Exception as e:  # noqa: BLE001
            fails += 1
            log(f"watch error {fails}: {str(e)[:200]}")
            if fails >= 6 and time.time() > a.deadline:
                terminate_pod_gql(a.pod)
                log("terminated after repeated errors past deadline")
                return
        time.sleep(300)


def cmd_status(a) -> None:
    ip, port = ssh_target_gql(a.pod)
    out = ssh(ip, port, (
        f"cd {PW}; ls DONE *.done 2>/dev/null | tr '\\n' ' '; echo; grep -a '^== ' full.log | tail -n 6; "
        "echo \"blocks: $(ls teacher/blocks 2>/dev/null | wc -l)\"; "
        "for f in gen_*.log; do [ -f $f ] && echo \"$f: $(grep -a 's/build' $f | tail -n 1)\"; done; "
        "for f in train_*.log; do [ -f $f ] && echo \"$f: $(grep -aE '^step |^EVAL' $f | tail -n 2 | tr '\\n' ' ')\"; done; "
        "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\\n' ' '"
    ), timeout=120)
    sys.stdout.write(out.encode("ascii", "replace").decode() + "\n")


def cmd_kill(a) -> None:
    terminate_pod_gql(a.pod)
    bal, pods = get_balance_and_pods()
    log(f"terminated {a.pod}; balance ${bal:.2f}, active pods {[p['id'] for p in pods]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("launch")
    l.add_argument("--gpus", type=int, default=4)
    l.add_argument("--max-price", type=float, default=2.45, help="whole-pod $/h cap (4x Secure A40 = $2.36/h)")
    l.add_argument("--stages", default="smoke gen prep train eval")
    l.add_argument("--gen-h", type=float, default=10.5)
    l.add_argument("--train-h", type=float, default=5.5)
    l.add_argument("--guard-h", type=int, default=18)
    l.add_argument("--gen-steps", type=int, default=12)
    l.add_argument("--dry-run", action="store_true")
    l.add_argument("specs", nargs="*")
    w = sub.add_parser("watch")
    w.add_argument("pod")
    w.add_argument("--deadline", type=float, required=True)
    sub.add_parser("sheets")
    for name in ("fetch", "status", "kill"):
        sub.add_parser(name).add_argument("pod")
    a = ap.parse_args()
    {"launch": cmd_launch, "watch": cmd_watch, "fetch": cmd_fetch, "status": cmd_status,
     "sheets": cmd_sheets, "kill": cmd_kill}[a.cmd](a)


if __name__ == "__main__":
    main()
