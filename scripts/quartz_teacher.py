"""Quartz training data: TRELLIS-text builds converted to Minecraft blocks.

Pod side (code dir = cwd, TRELLIS/ and data/runs/vqvae32b/ inside it):
  teacher   prompts -> <out>/blocks/<name>.npz (64-grid Minecraft blocks + prompt), one shard per GPU, resumable.
            Shape (SS flow) and colors (SLat flow -> Gaussians) from TRELLIS-text, Gaussians -> blocks with
            Obsidian's converter (teacher_blocks.gaussians_to_grid) in a CPU pool.
  tokcheck  blocks dirs -> eval dumps at 32^3: <tag> (Cobble's downsampler) and <tag>_tok (also through Cobble's
            tokenizer: encode -> decode), so a sheet shows what a 32^3 student could reproduce at best.
Local side:
  slim-obj  a random slice of data/codes32b (codes + meta) for the Objaverse half of the fine-tune mix.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(HERE))
C0 = 0.28209479177387814            # SH degree-0 constant (Gaussian color = 0.5 + C0 * f_dc)
SEED_BASE = 2_000_000


def load_rows(path: Path) -> list[dict]:
    """jsonl rows {id, caption} (training prompts) or a json list [{prompt, slug}] (eval prompts)."""
    if path.suffix == ".jsonl":
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        return [{"name": f"{int(r['id']):06d}", "seed": SEED_BASE + int(r["id"]), "caption": r["caption"]} for r in rows]
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [{"name": r["slug"], "seed": SEED_BASE + i, "caption": r["prompt"]} for i, r in enumerate(rows)]


def to32(blocks: np.ndarray) -> np.ndarray:
    """64-grid build -> grounded, centered 64^3 cube -> Cobble's 2x downsample (same as its training data)."""
    from ttmc.downsample import down2
    y, z, x = blocks.shape
    box = np.zeros((64, 64, 64), np.uint8)
    oz, ox = (64 - z) // 2, (64 - x) // 2
    box[: min(y, 64), oz: oz + z, ox: ox + x] = blocks[:64]
    return down2(box)


# ------------------------------------------------------------------------------------------------- teacher (pod)
def load_trellis_text(size: str):
    code = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(code / "TRELLIS"))
    o3d = types.ModuleType("open3d")
    o3d.geometry = types.SimpleNamespace(TriangleMesh=object)
    sys.modules.setdefault("open3d", o3d)
    for name in ("kaolin", "kaolin.utils", "kaolin.utils.testing"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["kaolin.utils.testing"].check_tensor = lambda *a, **k: True
    from trellis.pipelines import TrellisTextTo3DPipeline
    pipe = TrellisTextTo3DPipeline.from_pretrained(f"microsoft/TRELLIS-text-{size}")
    pipe.cuda()
    return pipe


def convert(path: str, name: str, caption: str, seed: int, xyz, rgb, op) -> tuple[str, int]:
    """Worker: Gaussians -> 64-grid blocks (Obsidian's converter), saved next to the prompt."""
    from teacher_blocks import gaussians_to_grid
    try:
        grid = gaussians_to_grid(xyz.astype(np.float32), rgb, op.astype(np.float32), 64,
                                 min_weight=0.6, materials=10, ref=None)
    except Exception:  # noqa: BLE001  (empty or degenerate outputs)
        return name, -1
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, blocks=grid, prompt=caption, seed=seed)
    Path(tmp).replace(path)
    return name, int((grid > 0).sum())


def cmd_teacher(args) -> None:
    rows = [r for f in args.prompts for r in load_rows(f)][args.shard::args.nshards]
    if args.limit:
        rows = rows[: args.limit]
    out = args.out / "blocks"
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / f"{r['name']}.npz").exists()]
    print(f"[{args.tag}] {len(rows)} rows, {len(rows) - len(todo)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    pool = ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"))  # no CUDA in workers
    import torch

    t0 = time.time()
    pipe = load_trellis_text(args.size)
    flow, dec = pipe.models["sparse_structure_flow_model"], pipe.models["sparse_structure_decoder"]
    slat_flow, gs_dec = pipe.models["slat_flow_model"], pipe.models["slat_decoder_gs"]
    ss_params = {**pipe.sparse_structure_sampler_params, **({"steps": args.steps} if args.steps else {})}
    slat_params = {**pipe.slat_sampler_params, **({"steps": args.steps} if args.steps else {})}
    std = torch.tensor(pipe.slat_normalization["std"])[None].cuda()
    mean = torch.tensor(pipe.slat_normalization["mean"])[None].cuda()
    from trellis.modules import sparse as sp
    print(f"[{args.tag}] TRELLIS-text-{args.size} loaded in {time.time() - t0:.0f}s | ss {ss_params} | "
          f"slat {slat_params}", flush=True)

    deadline = time.time() + args.max_hours * 3600 if args.max_hours else float("inf")
    pending, n_done, n_bad, t1 = [], 0, 0, time.time()
    for b0 in range(0, len(todo), args.batch):
        if time.time() > deadline:
            print(f"[{args.tag}] time budget reached after {n_done} builds", flush=True)
            break
        batch = todo[b0: b0 + args.batch]
        # shape stage batched (proven at batch 8 in the pilot); color stage one build at a time (big builds like the
        # castle have ~50k active voxels, and a failure then costs one build instead of the shard)
        with torch.no_grad():
            g = [torch.Generator().manual_seed(r["seed"]) for r in batch]
            noise = torch.stack([torch.randn(flow.in_channels, *[flow.resolution] * 3, generator=gi) for gi in g]).cuda()
            cond = pipe.get_cond([r["caption"] for r in batch])
            z = pipe.sparse_structure_sampler.sample(flow, noise, **cond, **ss_params, verbose=False).samples
            occ = dec(z) > 0
        for i, r in enumerate(batch):
            try:
                with torch.no_grad():
                    coords = torch.argwhere(occ[i:i + 1])[:, [0, 2, 3, 4]].int()
                    if coords.shape[0] == 0:
                        n_bad += 1
                        continue
                    ci = {k: (v[i:i + 1] if v.shape[0] == len(batch) else v) for k, v in cond.items()}
                    gs = torch.Generator(device="cuda").manual_seed(r["seed"])
                    noise_s = sp.SparseTensor(feats=torch.randn(coords.shape[0], slat_flow.in_channels, device="cuda",
                                                                generator=gs), coords=coords)
                    slat = pipe.slat_sampler.sample(slat_flow, noise_s, **ci, **slat_params, verbose=False).samples
                    gg = gs_dec(slat * std + mean)[0]
                    xyz = gg.get_xyz.float().cpu().numpy()
                    rgb = ((0.5 + C0 * gg._features_dc[:, 0, :].float()).clamp(0, 1).cpu().numpy() * 255
                           ).astype(np.uint8)
                    op = gg.get_opacity.float().cpu().numpy()[:, 0]
            except RuntimeError as e:                    # e.g. CUDA OOM on a huge build: skip it, keep the shard alive
                print(f"[{args.tag}] skipped {r['name']}: {str(e)[:120]}", flush=True)
                torch.cuda.empty_cache()
                n_bad += 1
                continue
            pending.append(pool.submit(convert, str(out / f"{r['name']}.npz"), r["name"], r["caption"], r["seed"],
                                       xyz, rgb, op))
        while len(pending) > args.workers * 4:            # keep RAM bounded
            nm, nb = pending.pop(0).result()
            n_done += 1
            n_bad += nb < 0
        if (b0 // args.batch) % args.log_every == 0:
            rate = (time.time() - t1) / max(b0 + len(batch), 1)
            print(f"[{args.tag}] {b0 + len(batch)}/{len(todo)} ({rate:.2f} s/build, "
                  f"ETA {(len(todo) - b0 - len(batch)) * rate / 60:.0f} min, bad {n_bad}) {batch[0]['caption'][:50]!r}",
                  flush=True)
    for f in pending:
        nm, nb = f.result()
        n_done += 1
        n_bad += nb < 0
    pool.shutdown()
    el = time.time() - t1
    n_files = len(list(out.glob("*.npz")))
    print(f"[{args.tag}] DONE {n_done} new builds in {el / 60:.1f} min ({el / max(n_done, 1):.2f} s/build), "
          f"bad {n_bad}, files {n_files}", flush=True)
    (args.out / f"speed_{args.tag}.json").write_text(json.dumps(
        {"size": args.size, "steps": args.steps, "batch": args.batch, "builds": n_done, "seconds": el,
         "s_per_build": el / max(n_done, 1), "bad": n_bad}))


# ------------------------------------------------------------------------------------------------ tokcheck (pod)
def cmd_tokcheck(args) -> None:
    import torch
    from ttmc.vqvae import load_tokenizer
    tok = load_tokenizer(args.tokenizer)
    for d, tag in zip(args.dirs, args.tags):
        files = sorted(Path(d).glob("*.npz"))
        grids = [to32(np.load(f)["blocks"]) for f in files]
        names = [f.stem.removesuffix("__s0") for f in files]
        (args.out / tag).mkdir(parents=True, exist_ok=True)
        (args.out / f"{tag}_tok").mkdir(parents=True, exist_ok=True)
        agree, solid = [], []
        for i in range(0, len(grids), 16):
            x = torch.from_numpy(np.stack(grids[i:i + 16]).astype(np.int64)).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                q, _ = tok.encode(x)
                rec = tok.decode(q).argmax(1)
            for n, g, r in zip(names[i:i + 16], grids[i:i + 16], rec.cpu().numpy().astype(np.uint8)):
                np.savez_compressed(args.out / tag / f"{n}__s0.npz", blocks=g)
                np.savez_compressed(args.out / f"{tag}_tok" / f"{n}__s0.npz", blocks=r)
                s = g > 0
                inter, union = (s & (r > 0)).sum(), (s | (r > 0)).sum()
                agree.append(inter / max(union, 1))
                solid.append((g[s] == r[s]).mean() if s.any() else 0.0)
        print(f"[tokcheck] {tag}: {len(grids)} builds, occupancy IoU {np.mean(agree):.3f}, "
              f"block match on solid {np.mean(solid):.3f}", flush=True)


# ---------------------------------------------------------------------------------------------- slim-obj (local)
def cmd_slim_obj(args) -> None:
    meta = json.loads((args.src / "meta.json").read_text())
    codes = np.load(args.src / "codes.npy", mmap_mode="r")
    val = np.array(meta["val"])
    rng = np.random.default_rng(0)
    tr = rng.choice(np.nonzero(~val)[0], args.n_train, replace=False)
    va = rng.choice(np.nonzero(val)[0], min(args.n_val, int(val.sum())), replace=False)
    rows = np.sort(np.concatenate([tr, va]))
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "codes.npy", np.ascontiguousarray(codes[rows]))
    slim = {"uids": [meta["uids"][i] for i in rows], "captions": [meta["captions"][i] for i in rows],
            "short": [meta["short"][i] for i in rows] if meta.get("short") else [[] for _ in rows],
            "val": [bool(val[i]) for i in rows], "codebook": meta["codebook"],
            "tokenizer": "data/runs/vqvae32b/last.pt"}
    (args.out / "meta.json").write_text(json.dumps(slim))
    print(f"{len(rows)} rows ({len(tr)} train, {len(va)} val) -> {args.out} "
          f"({(args.out / 'codes.npy').stat().st_size / 1e6:.0f} MB); tokenizer was {meta['tokenizer']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teacher")
    t.add_argument("--prompts", type=Path, nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--size", default="large", choices=["base", "large", "xlarge"])
    t.add_argument("--steps", type=int, default=0, help="sampler steps for both stages (0 = TRELLIS default 25)")
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--shard", type=int, default=0)
    t.add_argument("--nshards", type=int, default=1)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--max-hours", type=float, default=0, help="stop starting new batches after this long")
    t.add_argument("--log-every", type=int, default=25)
    t.add_argument("--tag", default="teacher")
    k = sub.add_parser("tokcheck")
    k.add_argument("--dirs", nargs="+", required=True)
    k.add_argument("--tags", nargs="+", required=True)
    k.add_argument("--out", type=Path, required=True, help="eval dir (dumps land in <out>/<tag>[_tok])")
    k.add_argument("--tokenizer", default="data/runs/vqvae32b/last.pt")
    s = sub.add_parser("slim-obj")
    s.add_argument("--src", type=Path, default=Path("data/codes32b"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n-train", type=int, default=40000)
    s.add_argument("--n-val", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "tokcheck" and len(a.dirs) != len(a.tags):
        raise SystemExit("--dirs and --tags must pair up")
    {"teacher": cmd_teacher, "tokcheck": cmd_tokcheck, "slim-obj": cmd_slim_obj}[a.cmd](a)


if __name__ == "__main__":
    main()
