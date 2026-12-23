"""Prepare Stage 1 Flow DiT dataset on-pod: encode all generated 64^3 TRELLIS builds with vqvae32b
and concatenate cleanly with the 50k Objaverse slice (NO row duplication; train_quartz_s1 samples by ratio).

Runs on-pod after 4-GPU teacher generation (~2-3 min for 36k builds using fp32/bf16 auto-benchmark).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.downsample import down2  # noqa: E402
from ttmc.vqvae import load_tokenizer  # noqa: E402

NOVEL_WORDS = (
    "cathedral", "gas station", "tugboat", "gorilla", "forklift", "bicycle", "fire truck",
    "water tower", "hovercraft", "bathtub", "washing machine", "blimp", "wheelbarrow",
    "sailboat", "refrigerator", "satellite", "desk lamp", "stone archway", "drone",
    "skull", "armadillo", "bookshelf", "pineapple", "totem pole", "trumpet", "umbrella",
    "hippo", "jellyfish", "lobster", "cow", "fire hydrant", "banana",
)


def is_excluded(prompt: str, exact_eval: set[str]) -> bool:
    low = prompt.strip().lower()
    if not low or low in exact_eval:
        return True
    padded = f" {re.sub(r'[^a-z0-9 ]+', ' ', low)} "
    for w in NOVEL_WORDS:
        if f" {w} " in padded or f" {w}s " in padded:
            return True
    return False


def cube64(grid: np.ndarray) -> np.ndarray:
    out = np.zeros((64, 64, 64), dtype=np.uint8)
    h, l, w = grid.shape
    h2, l2, w2 = min(h, 64), min(l, 64), min(w, 64)
    z0, x0 = (64 - l2) // 2, (64 - w2) // 2
    out[:h2, z0 : z0 + l2, x0 : x0 + w2] = grid[:h2, :l2, :w2]
    return out


def orientations(b: np.ndarray) -> np.ndarray:
    out = []
    for k in range(4):
        r = np.rot90(b, k, axes=(1, 2))
        out += [r, r[:, :, ::-1]]
    return np.ascontiguousarray(np.stack(out))


def _load_and_filter(args_t: tuple[str, set[str]]) -> tuple[np.ndarray, str, str] | tuple[None, str, str]:
    path_str, exact_eval = args_t
    p = Path(path_str)
    try:
        z = np.load(p)
        prompt = str(z["prompt"]).strip()
        if is_excluded(prompt, exact_eval):
            return None, "excluded", p.stem
        g = z["blocks"].astype(np.uint8)
        n = int((g > 0).sum())
        if n < 400:
            return None, "too_few", p.stem
        if max(g.shape) < 36:
            return None, "too_small", p.stem
        lab, k = ndimage.label(g > 0, structure=np.ones((3, 3, 3), dtype=bool))
        if k > 1 and int(np.bincount(lab.ravel())[1:].max()) < 0.8 * n:
            return None, "fragmented", p.stem
        return down2(cube64(g)), prompt, p.stem
    except Exception:
        return None, "load_err", p.stem


def pick_tok_dtype(tok, dev: str) -> torch.dtype:
    x = torch.randint(0, 150, (16, 32, 32, 32), device=dev)
    best_dt, best_t = torch.float32, float("inf")
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        with torch.no_grad():
            for _ in range(2):
                with torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    tok.encode(x)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(6):
                with torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    tok.encode(x)
            torch.cuda.synchronize()
            el = time.time() - t0
            print(f"[tok bench] {name}: {el/6*1000:.1f} ms/batch", flush=True)
            if el < best_t:
                best_t, best_dt = el, dt
    return best_dt


def is_val(prompt: str) -> bool:
    return int(hashlib.md5(prompt.encode("utf-8")).hexdigest(), 16) % 25 == 0  # 4% val


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, nargs="+", required=True, help="dirs containing blocks/*.npz")
    ap.add_argument("--objaverse", type=Path, required=True, help="dir with codes.npy + meta.json")
    ap.add_argument("--exclude", type=Path, default=ROOT / "assets/quartz/eval_prompts.txt")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "data/runs/vqvae32b/last.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-stems", type=Path, default=None, help="optional JSON list/dict of allowed stems")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    allow_stems: set[str] | None = None
    if args.allow_stems is not None:
        raw_allow = json.loads(args.allow_stems.read_text(encoding="utf-8"))
        allow_stems = set(raw_allow["keep"] if isinstance(raw_allow, dict) else raw_allow)
        print(f"[prep_s1] filtering to {len(allow_stems)} allowed stems from {args.allow_stems}", flush=True)
    exact_eval = {
        l.strip().lower()
        for l in args.exclude.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    # Deduplicate by filename stem across teacher dirs (e.g. g1_init + new gen)
    by_stem: dict[str, Path] = {}
    for d in args.teacher:
        bdir = d / "blocks" if (d / "blocks").exists() else d
        for f in sorted(bdir.glob("*.npz")):
            if allow_stems is not None and f.stem not in allow_stems:
                continue
            by_stem[f.stem] = f
    files = [by_stem[k] for k in sorted(by_stem)]
    print(f"[prep_s1] scanning {len(files)} teacher .npz files with {args.workers} workers...", flush=True)

    grids, prompts, stems, dropped = [], [], [], {}
    if args.workers > 1 and len(files) >= 32:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for g, info, stem in pool.map(_load_and_filter, [(str(f), exact_eval) for f in files], chunksize=32):
                if g is None:
                    dropped[info] = dropped.get(info, 0) + 1
                else:
                    grids.append(g)
                    prompts.append(info)
                    stems.append(stem)
    else:
        for f in files:
            g, info, stem = _load_and_filter((str(f), exact_eval))
            if g is None:
                dropped[info] = dropped.get(info, 0) + 1
            else:
                grids.append(g)
                prompts.append(info)
                stems.append(stem)
    print(f"[prep_s1] kept {len(grids)}/{len(files)} teacher builds (dropped={dropped}) in {time.time() - t0:.1f}s", flush=True)

    dev = "cuda"
    tok = load_tokenizer(args.tokenizer, device=dev)
    tok.requires_grad_(False)
    tok_dt = pick_tok_dtype(tok, dev)

    n_t = len(grids)
    t_codes = np.zeros((n_t, 8, 512), dtype=np.uint16)
    t_enc = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=tok_dt, enabled=(tok_dt != torch.float32)):
        for i in range(0, n_t, 16):
            batch = np.concatenate([orientations(g) for g in grids[i : i + 16]])
            _, idx = tok.encode(torch.from_numpy(batch.astype(np.int64)).to(dev))
            t_codes[i : i + 16] = idx.view(-1, 8, 512).cpu().numpy().astype(np.uint16)
            if i > 0 and i % 4000 == 0:
                print(f"[prep_s1] encoded {i}/{n_t} ({time.time() - t_enc:.1f}s)", flush=True)
    print(f"[prep_s1] encoded all {n_t} teacher builds in {time.time() - t_enc:.1f}s", flush=True)

    meta_o = json.loads((args.objaverse / "meta.json").read_text(encoding="utf-8"))
    o_codes = np.load(args.objaverse / "codes.npy", mmap_mode="r")
    n_o = len(meta_o["uids"])

    args.out.mkdir(parents=True, exist_ok=True)
    # Write concatenated memmap without blowing RAM
    out_codes = np.lib.format.open_memmap(
        args.out / "codes.npy", mode="w+", dtype=np.uint16, shape=(n_o + n_t, 8, 512)
    )
    for i in range(0, n_o, 8192):
        end = min(i + 8192, n_o)
        out_codes[i:end] = o_codes[i:end]
    if n_t > 0:
        out_codes[n_o:] = t_codes
    out_codes.flush()
    del out_codes

    t_val = [is_val(p) for p in prompts]
    meta = {
        "uids": [f"o_{u}" for u in meta_o["uids"]] + [f"t_{s}" for s in stems],
        "captions": list(meta_o["captions"]) + prompts,
        "short": list(meta_o.get("short") or [[] for _ in range(n_o)]) + [[p] for p in prompts],
        "val": [bool(v) for v in meta_o["val"]] + t_val,
        "source": ["objaverse"] * n_o + ["teacher"] * n_t,
        "codebook": meta_o["codebook"],
        "tokenizer": str(args.tokenizer),
    }
    (args.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    n_t_tr = sum(1 for v in t_val if not v)
    n_t_va = sum(1 for v in t_val if v)
    n_o_tr = sum(1 for v in meta_o["val"] if not v)
    n_o_va = sum(1 for v in meta_o["val"] if v)
    print(
        f"[prep_s1] DONE -> {args.out}: total={n_o + n_t} | "
        f"objaverse={n_o_tr}tr/{n_o_va}va | teacher={n_t_tr}tr/{n_t_va}va ({time.time() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
