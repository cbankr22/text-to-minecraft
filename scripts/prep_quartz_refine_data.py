"""Pack all local 64^3 Minecraft block builds into a compact, leak-free dataset for QuartzRefiner64.

Combines three local sources (all converted to native Minecraft (Y, Z, X) 64^3 uint8 block IDs 0..149):
  1. g1_teacher (tier=1 'trellis64'): data/cobble2/result/g1/teacher/blocks/*.npz (TRELLIS-text-large)
  2. q2_teacher (tier=1 'trellis64'): data/quartz2/teacher/ (Obsidian 64^3 RGB -> nearest OKLab blocks)
  3. vox64      (tier=0 'obj64'):     data/objaverse/vox64/*.npz (CC0/CC-BY matched to codes32b,
                                      sealed interior cavities filled via 6-connected binary_fill_holes)

Outputs to --out (default data/quartz_refine):
  - builds64.bin : concatenated zlib-compressed uint32 arrays ((y<<20)|(z<<14)|(x<<8)|blk)
  - index.npy    : (N, 2) int64 [byte_offset, byte_length]
  - meta.json    : captions, short, tier (0=obj64, 1=trellis64), val, source, uid
  - sanity.png   : visual sanity sheet (4 g1_teacher, 4 q2_teacher, 4 hole-filled vox64)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.render import contact_sheet, render_iso  # noqa: E402
from ttmc.voxelize import block_vocab, nearest_blocks  # noqa: E402

NOVEL_WORDS = (
    "cathedral", "gas station", "tugboat", "gorilla", "forklift", "bicycle", "fire truck",
    "water tower", "hovercraft", "bathtub", "washing machine", "blimp", "wheelbarrow",
    "sailboat", "refrigerator", "satellite", "desk lamp", "stone archway", "drone",
    "skull", "armadillo", "bookshelf", "pineapple", "totem pole", "trumpet", "umbrella",
    "hippo", "jellyfish", "lobster", "cow", "fire hydrant", "banana",
)


def trellis_to_mc_grounded(D: np.ndarray, occ: np.ndarray | None = None) -> np.ndarray:
    """Convert TRELLIS (X, Y, Z) [or (X, Y, Z, C)] -> Minecraft (Y, Z, X) [or (Y, Z, X, C)] grounded at y=0."""
    if D.ndim == 3:
        g = np.ascontiguousarray(np.flip(D.transpose(2, 1, 0), axis=1))
    elif D.ndim == 4:
        g = np.ascontiguousarray(np.flip(D.transpose(2, 1, 0, 3), axis=1))
    else:
        raise ValueError(f"Expected 3D or 4D array, got shape {D.shape}")

    if occ is not None:
        m = np.flip(occ.transpose(2, 1, 0), axis=1) > 0
    else:
        m = (g > 0).any(axis=-1) if g.ndim == 4 else (g > 0)
    if not m.any():
        return g
    y_min = int(np.nonzero(m)[0].min())
    if y_min == 0:
        return g
    out = np.zeros_like(g)
    out[: g.shape[0] - y_min] = g[y_min:]
    return out


def is_excluded(caption: str, exact_eval: set[str]) -> bool:
    low = caption.strip().lower()
    if not low or low in exact_eval:
        return True
    # Word-boundary-safe check for multi-word and single-word novel subjects
    padded = f" {low} "
    for w in NOVEL_WORDS:
        if f" {w} " in padded or f" {w}s " in padded or low.endswith(f" {w}") or low.startswith(f"{w} "):
            return True
    return False


def cube64(grid: np.ndarray) -> np.ndarray:
    """Pad/crop grounded (H, L, W) Minecraft (Y, Z, X) grid into centered (64, 64, 64) uint8."""
    out = np.zeros((64, 64, 64), dtype=np.uint8)
    h, l, w = grid.shape
    h2, l2, w2 = min(h, 64), min(l, 64), min(w, 64)
    z0, x0 = (64 - l2) // 2, (64 - w2) // 2
    out[:h2, z0 : z0 + l2, x0 : x0 + w2] = grid[:h2, :l2, :w2]
    return out


def keep_64(grid: np.ndarray, min_occ: int = 500, max_occ: int = 120000, min_extent: int = 36) -> bool:
    occ = grid > 0
    n = int(occ.sum())
    if n < min_occ or n > max_occ:
        return False
    ys, zs, xs = np.nonzero(occ)
    ext = max(int(ys.max() - ys.min() + 1), int(zs.max() - zs.min() + 1), int(xs.max() - xs.min() + 1))
    if ext < min_extent:
        return False
    # Reject flat pancakes / ground slabs
    if int(ys.max() - ys.min() + 1) < 8:
        return False
    lab, k = ndimage.label(occ, structure=np.ones((3, 3, 3), dtype=bool))
    if k > 1 and int(np.bincount(lab.ravel())[1:].max()) < 0.8 * n:
        return False
    return True


def fill_sealed_holes(grid: np.ndarray) -> np.ndarray:
    """Fill completely sealed hollow mesh interiors (6-connected) using nearest surface block.
    Leaves open cavities (mugs, chairs, archways, windows, doorways) untouched.
    """
    occ = grid > 0
    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    filled = ndimage.binary_fill_holes(padded)[1:-1, 1:-1, 1:-1]
    new_int = filled & (~occ)
    if not new_int.any():
        return grid
    _, inds = ndimage.distance_transform_edt(~occ, return_indices=True)
    out = grid.copy()
    ny, nz, nx = np.nonzero(new_int)
    sy, sz, sx = inds[0, ny, nz, nx], inds[1, ny, nz, nx], inds[2, ny, nz, nx]
    out[ny, nz, nx] = grid[sy, sz, sx]
    return out


def pack_grid64(grid: np.ndarray) -> bytes:
    """Losslessly pack (64,64,64) uint8 -> zlib-compressed uint32 sparse array."""
    ys, zs, xs = np.nonzero(grid > 0)
    blks = grid[ys, zs, xs].astype(np.uint32)
    packed = (ys.astype(np.uint32) << 20) | (zs.astype(np.uint32) << 14) | (xs.astype(np.uint32) << 8) | blks
    return zlib.compress(packed.tobytes(), level=4)


def unpack_grid64(blob: bytes) -> np.ndarray:
    arr = np.frombuffer(zlib.decompress(blob), dtype=np.uint32)
    grid = np.zeros((64, 64, 64), dtype=np.uint8)
    if arr.size:
        y = (arr >> 20) & 63
        z = (arr >> 14) & 63
        x = (arr >> 8) & 63
        b = (arr & 255).astype(np.uint8)
        grid[y, z, x] = b
    return grid


def is_val_str(s: str) -> bool:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16) % 20 == 0


def _proc_vox64(args_tuple: tuple[str, str, str, list[str], bool]) -> tuple[bytes, str, str, list[str], bool] | None:
    path_str, uid, cap, sh, is_v = args_tuple
    try:
        g = np.load(path_str)["blocks"].astype(np.uint8)
    except Exception:
        return None
    if g.shape != (64, 64, 64):
        return None
    if not keep_64(g, min_occ=1200, max_occ=90000, min_extent=36):
        return None
    g = fill_sealed_holes(g)
    return (pack_grid64(g), f"obj_{uid}", cap, sh, is_v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "quartz_refine")
    ap.add_argument("--max-obj", type=int, default=14000, help="max Objaverse vox64 train builds to include")
    ap.add_argument("--max-obj-val", type=int, default=400, help="max Objaverse vox64 val builds")
    ap.add_argument("--exclude", type=Path, default=ROOT / "assets" / "quartz" / "eval_prompts.txt")
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    exact_eval = {
        l.strip().lower()
        for l in args.exclude.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    bin_path = args.out / "builds64.bin"
    offsets: list[tuple[int, int]] = []
    meta = {"uids": [], "captions": [], "short": [], "tier": [], "val": [], "source": []}
    sanity: dict[str, list[tuple[np.ndarray, str]]] = {"g1": [], "q2": [], "obj64": []}

    def write_item(fh, grid: np.ndarray, uid: str, cap: str, short: list[str], tier: int, val: bool, src: str):
        blob = pack_grid64(grid)
        off = fh.tell()
        fh.write(blob)
        offsets.append((off, len(blob)))
        meta["uids"].append(uid)
        meta["captions"].append(cap)
        meta["short"].append(short)
        meta["tier"].append(tier)
        meta["val"].append(bool(val))
        meta["source"].append(src)
        if len(sanity[src]) < 4 and not val:
            sanity[src].append((grid.copy(), f"{src}: {cap[:32]}"))

    with open(bin_path, "wb") as fh:
        # 1. g1_teacher (TRELLIS-text-large 64^3 native Minecraft blocks)
        g1_dir = ROOT / "data" / "cobble2" / "result" / "g1" / "teacher" / "blocks"
        n_g1 = 0
        for f in sorted(g1_dir.glob("*.npz")):
            z = np.load(f)
            cap = str(z["prompt"]).strip()
            if is_excluded(cap, exact_eval):
                continue
            g = cube64(z["blocks"].astype(np.uint8))
            if not keep_64(g, min_occ=400, max_occ=150000, min_extent=36):
                continue
            write_item(fh, g, f"g1_{f.stem}", cap, [cap], 1, is_val_str(cap), "g1")
            n_g1 += 1
        print(f"[g1] packed {n_g1} TRELLIS-text 64^3 builds ({time.time() - t0:.1f}s)", flush=True)

        # 2. q2_teacher (Obsidian 64^3 RGB -> OKLab nearest Minecraft blocks, TRELLIS -> MC grounded)
        q2_dir = ROOT / "data" / "quartz2" / "teacher"
        q2_rows = [json.loads(l) for l in open(q2_dir / "meta.jsonl", encoding="utf-8") if l.strip()]
        q2_coords = np.load(q2_dir / "col_coords.npy", mmap_mode="r")
        q2_offs = np.load(q2_dir / "col_offsets.npy", mmap_mode="r")
        q2_rgb = np.load(q2_dir / "col_rgb.npy", mmap_mode="r")
        n_q2 = 0
        for i, r in enumerate(q2_rows):
            cap = str(r.get("caption") or "").strip()
            if is_excluded(cap, exact_eval):
                continue
            s0, s1 = int(q2_offs[i]), int(q2_offs[i + 1])
            if s1 - s0 < 400:
                continue
            cc = np.array(q2_coords[s0:s1], dtype=np.int64)
            rgb = np.array(q2_rgb[s0:s1], dtype=np.float64)
            blks = nearest_blocks(rgb)
            D = np.zeros((64, 64, 64), dtype=np.uint8)
            D[cc[:, 0], cc[:, 1], cc[:, 2]] = blks
            g = trellis_to_mc_grounded(D)
            if not keep_64(g, min_occ=400, max_occ=150000, min_extent=36):
                continue
            is_v = (r.get("split") == "val") or is_val_str(cap)
            write_item(fh, g, f"q2_{r.get('uid', i)}", cap, [cap], 1, is_v, "q2")
            n_q2 += 1
        print(f"[q2] packed {n_q2} Obsidian 64^3 builds ({time.time() - t0:.1f}s)", flush=True)

        # 3. Curated vox64 Objaverse (CC0/CC-BY matched to codes32b, sealed interiors filled)
        meta32 = json.loads((ROOT / "data" / "codes32b" / "meta.json").read_text(encoding="utf-8"))
        uid_to_i = {u: idx for idx, u in enumerate(meta32["uids"])}
        v64_dir = ROOT / "data" / "objaverse" / "vox64"
        cand = [f.name[:-4] for f in os.scandir(v64_dir) if f.name.endswith(".npz") and f.name[:-4] in uid_to_i]
        rng = np.random.default_rng(42)
        rng.shuffle(cand)

        n_obj_tr, n_obj_va = 0, 0
        # Pre-filter candidate metadata in main process, then parallelize 64^3 hole-fill + zlib across 4 workers
        tasks_tr, tasks_va = [], []
        for uid in cand:
            idx = uid_to_i[uid]
            is_v = bool(meta32["val"][idx])
            if is_v and len(tasks_va) >= int(args.max_obj_val * 1.6):
                continue
            if (not is_v) and len(tasks_tr) >= int(args.max_obj * 1.6):
                continue
            cap = str(meta32["captions"][idx]).strip()
            if is_excluded(cap, exact_eval):
                continue
            sh = meta32["short"][idx] if meta32.get("short") else []
            item = (str(v64_dir / f"{uid}.npz"), uid, cap, sh if isinstance(sh, list) else [], is_v)
            (tasks_va if is_v else tasks_tr).append(item)
            if len(tasks_tr) >= int(args.max_obj * 1.6) and len(tasks_va) >= int(args.max_obj_val * 1.6):
                break
        tasks = tasks_va + tasks_tr
        print(f"[obj64] queued {len(tasks_tr)} train + {len(tasks_va)} val candidates across 4 workers", flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for res in pool.map(_proc_vox64, tasks, chunksize=32):
                if res is None:
                    continue
                blob, uid_s, cap, sh, is_v = res
                if is_v and n_obj_va >= args.max_obj_val:
                    continue
                if (not is_v) and n_obj_tr >= args.max_obj:
                    continue
                off = fh.tell()
                fh.write(blob)
                offsets.append((off, len(blob)))
                meta["uids"].append(uid_s)
                meta["captions"].append(cap)
                meta["short"].append(sh)
                meta["tier"].append(0)
                meta["val"].append(bool(is_v))
                meta["source"].append("obj64")
                if len(sanity["obj64"]) < 4 and not is_v:
                    sanity["obj64"].append((unpack_grid64(blob), f"obj64: {cap[:32]}"))
                if is_v:
                    n_obj_va += 1
                else:
                    n_obj_tr += 1
                if (n_obj_tr + n_obj_va) % 2000 == 0:
                    print(f"[obj64] {n_obj_tr} train, {n_obj_va} val ({time.time() - t0:.1f}s)", flush=True)
                if n_obj_tr >= args.max_obj and n_obj_va >= args.max_obj_val:
                    break

    np.save(args.out / "index.npy", np.array(offsets, dtype=np.int64))
    (args.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # Roundtrip sanity check + visual sanity sheet
    _, vrgb = block_vocab()
    tiles = []
    for src in ("g1", "q2", "obj64"):
        for g, label in sanity[src]:
            # Verify pack/unpack bit-exactness
            assert np.array_equal(unpack_grid64(pack_grid64(g)), g), "Pack/unpack mismatch!"
            tiles.append(([render_iso(vrgb[g].astype(np.uint8), g > 0, 260)], label))
    contact_sheet(tiles, cols=4).save(args.out / "sanity.png")

    total_mb = bin_path.stat().st_size / 1e6
    n_tr = sum(1 for v in meta["val"] if not v)
    n_va = sum(1 for v in meta["val"] if v)
    print(
        f"DONE: {len(offsets)} builds ({n_tr} train, {n_va} val) | g1={n_g1}, q2={n_q2}, "
        f"obj64={n_obj_tr}+{n_obj_va} | {total_mb:.1f} MB in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
