"""Fast parallel append of newly generated 64^3 TRELLIS-text builds onto an existing builds64.bin pack.

Avoids re-packing the 14,400 hole-filled Objaverse 64^3 + 2,663 Obsidian 64^3 builds on the pod:
copies base builds64.bin, skips already-present UIDs, and appends all new leak-free builds in ~20s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

NOVEL_WORDS = (
    "cathedral", "gas station", "tugboat", "gorilla", "forklift", "bicycle", "fire truck",
    "water tower", "hovercraft", "bathtub", "washing machine", "blimp", "wheelbarrow",
    "sailboat", "refrigerator", "satellite", "desk lamp", "stone archway", "drone",
    "skull", "armadillo", "bookshelf", "pineapple", "totem pole", "trumpet", "umbrella",
    "hippo", "jellyfish", "lobster", "cow", "fire hydrant", "banana",
)


def is_excluded(caption: str, exact_eval: set[str]) -> bool:
    low = caption.strip().lower()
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


def pack_grid64(grid: np.ndarray) -> bytes:
    ys, zs, xs = np.nonzero(grid > 0)
    blks = grid[ys, zs, xs].astype(np.uint32)
    packed = (ys.astype(np.uint32) << 20) | (zs.astype(np.uint32) << 14) | (xs.astype(np.uint32) << 8) | blks
    return zlib.compress(packed.tobytes(), level=4)


def is_val_str(s: str) -> bool:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16) % 25 == 0


def _proc_one(args_t: tuple[str, set[str]]) -> tuple[bytes, str, str, bool] | None:
    path_str, exact_eval = args_t
    p = Path(path_str)
    try:
        z = np.load(p)
        cap = str(z["prompt"]).strip()
        if is_excluded(cap, exact_eval):
            return None
        g = cube64(z["blocks"].astype(np.uint8))
        occ = g > 0
        n = int(occ.sum())
        if n < 400 or n > 150000:
            return None
        ys, zs, xs = np.nonzero(occ)
        if max(int(ys.max() - ys.min() + 1), int(zs.max() - zs.min() + 1), int(xs.max() - xs.min() + 1)) < 36:
            return None
        if int(ys.max() - ys.min() + 1) < 8:
            return None
        lab, k = ndimage.label(occ, structure=np.ones((3, 3, 3), dtype=bool))
        if k > 1 and int(np.bincount(lab.ravel())[1:].max()) < 0.8 * n:
            return None
        return (pack_grid64(g), f"g1_{p.stem}", cap, is_val_str(cap))
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="existing data/quartz_refine dir")
    ap.add_argument("--teacher", type=Path, nargs="+", required=True, help="dirs with blocks/*.npz")
    ap.add_argument("--exclude", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-stems", type=Path, default=None, help="optional JSON list/dict of allowed stems")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    allow_stems: set[str] | None = None
    if args.allow_stems is not None:
        raw_allow = json.loads(args.allow_stems.read_text(encoding="utf-8"))
        allow_stems = set(raw_allow["keep"] if isinstance(raw_allow, dict) else raw_allow)
        print(f"[append_s2] filtering new teacher builds to {len(allow_stems)} allowed stems", flush=True)
    exact_eval = {
        l.strip().lower()
        for l in args.exclude.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    meta = json.loads((args.base / "meta.json").read_text(encoding="utf-8"))
    offsets = np.load(args.base / "index.npy").tolist()
    existing = set(meta["uids"])

    dst_bin = args.out / "builds64.bin"
    if (args.base / "builds64.bin").resolve() != dst_bin.resolve():
        shutil.copy2(args.base / "builds64.bin", dst_bin)

    cand = []
    seen_stems = set()
    for d in args.teacher:
        bdir = d / "blocks" if (d / "blocks").exists() else d
        for f in sorted(bdir.glob("*.npz")):
            if allow_stems is not None and f.stem not in allow_stems:
                continue
            uid = f"g1_{f.stem}"
            if uid in existing or f.stem in seen_stems:
                continue
            seen_stems.add(f.stem)
            cand.append((str(f), exact_eval))

    print(f"[append_s2] base={len(existing)} builds | appending from {len(cand)} new teacher files...", flush=True)
    added = 0
    with open(dst_bin, "ab") as fh:
        if args.workers > 1 and len(cand) >= 32:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for res in pool.map(_proc_one, cand, chunksize=32):
                    if res is None:
                        continue
                    blob, uid, cap, is_v = res
                    off = fh.tell()
                    fh.write(blob)
                    offsets.append([off, len(blob)])
                    meta["uids"].append(uid)
                    meta["captions"].append(cap)
                    meta["short"].append([cap])
                    meta["tier"].append(1)
                    meta["val"].append(bool(is_v))
                    meta["source"].append("trellis_text")
                    added += 1
        else:
            for item in cand:
                res = _proc_one(item)
                if res is None:
                    continue
                blob, uid, cap, is_v = res
                off = fh.tell()
                fh.write(blob)
                offsets.append([off, len(blob)])
                meta["uids"].append(uid)
                meta["captions"].append(cap)
                meta["short"].append([cap])
                meta["tier"].append(1)
                meta["val"].append(bool(is_v))
                meta["source"].append("trellis_text")
                added += 1

    np.save(args.out / "index.npy", np.array(offsets, dtype=np.int64))
    (args.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    n_t = sum(1 for t, v in zip(meta["tier"], meta["val"]) if t == 1 and not v)
    n_o = sum(1 for t, v in zip(meta["tier"], meta["val"]) if t == 0 and not v)
    print(
        f"[append_s2] DONE: +{added} new builds -> total={len(offsets)} "
        f"(train trellis64={n_t}, obj64={n_o}) | {dst_bin.stat().st_size/1e6:.1f} MB in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
