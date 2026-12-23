"""Teacher pipeline, stage B: raw TRELLIS Gaussians (teacher_gen.py) -> Minecraft blocks.

For every <out>/raw/*.npz: bin the Gaussians into a grid whose longest side is --size
blocks, color each cell by the opacity-weighted mean color, snap to the nearest block
(OKLab, same as the Objaverse pipeline), drop specks, then write
    <out>/blocks/<id>.npz         grid (Y, Z, X) uint8 tokens, prompt
    <out>/schem/<id>.schem        for WorldEdit / Litematica
    <out>/render/<id>.png         textured render (local Minecraft jar textures)
    data/showcase/builds/t-<id>.bin   cube grid for `/ttmc load t-<id>` in the mod
and a gallery sheet <out>/gallery_<size>.png (+ 1.0 model side by side when available).

    .venv/Scripts/python scripts/teacher_blocks.py --out data/teacher/run1 --size 64
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.cwd()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))      # run from the project root: use its live ttmc package
from ttmc.cleanup import remove_specks  # noqa: E402
from ttmc.schem import write_schem  # noqa: E402
from ttmc.voxelize import block_vocab, nearest_blocks  # noqa: E402


# Blocks that read as odd or noisy when they show up as single pixels of a build.
SKIP_BLOCKS = {"sponge", "slime_block", "crying_obsidian", "gilded_blackstone", "glowstone",
               "sea_lantern", "shroomlight", "honeycomb_block", "dried_kelp_block", "melon",
               "pumpkin", "hay_block", "bone_block", "soul_sand", "netherrack", "nether_wart_block",
               "warped_wart_block", "redstone_block", "emerald_block", "diamond_block", "lapis_block",
               "resin_block", "resin_bricks", "amethyst_block", "crimson_planks", "warped_planks",
               "dripstone_block", "mud", "gravel", "coarse_dirt", "sand", "red_sand", "clay",
               "pale_moss_block", "end_stone", "end_stone_bricks", "purpur_block", "obsidian",
               "netherite_block", "coal_block", "iron_block", "copper_block", "exposed_copper",
               "weathered_copper", "oxidized_copper", "tuff", "calcite", "podzol", "mud_bricks",
               "packed_mud", "nether_bricks", "red_nether_bricks", "blue_ice", "ice", "packed_ice"}


def oklab(rgb: np.ndarray) -> np.ndarray:
    from ttmc.voxelize import srgb_to_oklab
    return srgb_to_oklab(rgb)


def from_oklab(lab: np.ndarray) -> np.ndarray:
    from ttmc.block_colors import linear_to_srgb
    m2i = np.linalg.inv(np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                  [1.9779984951, -2.4285922050, 0.4505937099],
                                  [0.0259040371, 0.7827717662, -0.8086757660]]))
    m1i = np.linalg.inv(np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                                  [0.2119034982, 0.6806995451, 0.1073969566],
                                  [0.0883024619, 0.2817188376, 0.6299787005]]))
    lms = (lab @ m2i.T) ** 3
    return np.clip(linear_to_srgb(np.clip(lms @ m1i.T, 0, 1)), 0, 255)


def match_colors(col: np.ndarray, ref: np.ndarray, strength: float = 0.8) -> np.ndarray:
    """Pull the build's colors toward the input image's colors: match lightness mean/std and
    the mean chroma in OKLab. TRELLIS colors come out darker and duller than its input."""
    a, b = oklab(col), oklab(ref)
    out = a.copy()
    out[:, 0] = (a[:, 0] - a[:, 0].mean()) / (a[:, 0].std() + 1e-6) * b[:, 0].std() + b[:, 0].mean()
    ca, cb = np.linalg.norm(a[:, 1:], axis=1).mean(), np.linalg.norm(b[:, 1:], axis=1).mean()
    out[:, 1:] *= np.clip(cb / (ca + 1e-6), 1.0, 2.0)
    return from_oklab((1 - strength) * a + strength * out)


def quantize_colors(cells: np.ndarray, col: np.ndarray, shape: tuple, k: int = 10,
                    seed: int = 0) -> np.ndarray:
    """cells: flat indices of occupied cells, col: their (N,3) sRGB 0-255. Smooth each cell's
    color with its occupied neighbours (removes baked shading noise), cluster in OKLab into
    k materials, give each material the nearest allowed block. Returns (N,) tokens."""
    from scipy.cluster.vq import kmeans2
    from scipy import ndimage
    names, vrgb = block_vocab()
    occ = np.zeros(np.prod(shape), bool)
    occ[cells] = True
    occ = occ.reshape(shape)
    acc = np.zeros(shape + (3,))
    acc.reshape(-1, 3)[cells] = col
    kern = np.ones((3, 3, 3))
    num = np.stack([ndimage.convolve(acc[..., c], kern, mode="constant") for c in range(3)], -1)
    den = ndimage.convolve(occ.astype(float), kern, mode="constant")
    smooth = 0.5 * col + 0.5 * (num.reshape(-1, 3)[cells] / np.maximum(den.reshape(-1)[cells, None], 1))
    lab = oklab(smooth)
    k = min(k, len(np.unique(np.round(lab, 2), axis=0)))
    centers, label = kmeans2(lab, k, minit="++", seed=seed)
    allowed = np.array([i for i, n in enumerate(names) if i > 0 and n.split(":")[1] not in SKIP_BLOCKS])
    vlab = oklab(vrgb[allowed])
    d = ((centers[:, None, :] - vlab[None]) ** 2).sum(-1)
    return allowed[d.argmin(1)][label].astype(np.uint8)


def gaussians_to_grid(xyz: np.ndarray, rgb: np.ndarray, op: np.ndarray, size: int,
                      min_op: float = 0.1, min_weight: float = 0.6, materials: int = 10,
                      ref: np.ndarray | None = None) -> np.ndarray:
    """TRELLIS is z-up, right-handed. Grid is (Y, Z, X), Y up: X = x, Y = z, Z = -y."""
    keep = op >= min_op
    xyz, rgb, op = xyz[keep].astype(np.float64), rgb[keep].astype(np.float64), op[keep].astype(np.float64)
    p = np.stack([xyz[:, 2], -xyz[:, 1], xyz[:, 0]], 1)            # (Y, Z, X)
    lo, hi = np.percentile(p, 0.2, axis=0), np.percentile(p, 99.8, axis=0)
    scale = (size - 1e-3) / (hi - lo).max()
    ext = np.minimum(np.ceil((hi - lo) * scale).astype(int), size)
    idx = np.floor((p - lo) * scale).astype(int)
    ok = np.all((idx >= 0) & (idx < ext), 1)
    idx, rgb, op = idx[ok], rgb[ok], op[ok]
    flat = np.ravel_multi_index(idx.T, ext)
    w = np.bincount(flat, op, minlength=np.prod(ext))
    occ = w >= min_weight
    # Color only from Gaussians visible from outside: TRELLIS learned from renders, so
    # Gaussians inside the shell are never supervised and are often dark. Find the exterior
    # air at 2x resolution by flood fill and keep Gaussians in fine cells touching it.
    from scipy import ndimage
    f_ext = ext * 2
    f_idx = np.minimum(np.floor((p[ok] - lo) * scale * 2).astype(int), f_ext - 1)
    f_flat = np.ravel_multi_index(f_idx.T, f_ext)
    f_occ = (np.bincount(f_flat, op, minlength=np.prod(f_ext)) >= 0.3).reshape(f_ext)
    air = np.pad(~f_occ, 1, constant_values=True)
    lab, _ = ndimage.label(air)
    outside = (lab == lab[0, 0, 0])[1:-1, 1:-1, 1:-1]
    visible = (f_occ & ndimage.binary_dilation(outside)).ravel()[f_flat]
    wv = np.where(visible, op, 0.0)
    wsum = np.bincount(flat, wv, minlength=np.prod(ext))
    colv = np.stack([np.bincount(flat, wv * rgb[:, c], minlength=np.prod(ext)) for c in range(3)], 1)
    cola = np.stack([np.bincount(flat, op * rgb[:, c], minlength=np.prod(ext)) for c in range(3)], 1)
    has_v = wsum > 1e-6
    col = np.where(has_v[:, None], colv / np.maximum(wsum, 1e-9)[:, None] * w[:, None], cola)
    grid = np.zeros(np.prod(ext), np.uint8)
    cells = np.nonzero(occ)[0]
    cell_rgb = col[occ] / w[occ, None]
    if ref is not None and len(ref) > 100:
        cell_rgb = match_colors(cell_rgb, ref)
    if materials > 0:
        grid[cells] = quantize_colors(cells, cell_rgb, tuple(ext), k=materials)
    else:
        grid[cells] = nearest_blocks(cell_rgb)
    grid = remove_specks(grid.reshape(ext))
    if materials > 0:
        from ttmc.cleanup import smooth_colors
        grid = smooth_colors(grid)
    ys, zs, xs = np.nonzero(grid)
    return grid[ys.min():ys.max() + 1, zs.min():zs.max() + 1, xs.min():xs.max() + 1]


def cube(grid: np.ndarray) -> np.ndarray:
    """Pad to an n^3 cube for the mod: grounded at y=0, centered in x/z."""
    n = max(grid.shape)
    out = np.zeros((n, n, n), np.uint8)
    h, l, w = grid.shape
    z0, x0 = (n - l) // 2, (n - w) // 2
    out[:h, z0:z0 + l, x0:x0 + w] = grid
    return out


def font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def sheet(rows: list[tuple[str, list[Image.Image]]], heads: list[str], tile: int) -> Image.Image:
    bg, fg, dim = (22, 24, 29), (235, 235, 235), (150, 155, 165)
    cols = max(len(r[1]) for r in rows)
    lab_w, top = 260, 40
    im = Image.new("RGB", (lab_w + cols * tile, top + len(rows) * tile), bg)
    d = ImageDraw.Draw(im)
    for c, h in enumerate(heads):
        d.text((lab_w + c * tile + tile // 2, 12), h, fill=fg, font=font(18), anchor="ma")
    for r, (label, tiles) in enumerate(rows):
        y = top + r * tile
        d.text((12, y + tile // 2), label, fill=dim, font=font(18), anchor="lm")
        for c, t in enumerate(tiles):
            if t is not None:
                im.paste(t.convert("RGB").resize((tile, tile)), (lab_w + c * tile, y))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--min-weight", type=float, default=0.6)
    ap.add_argument("--materials", type=int, default=10, help="palette size; 0 = raw nearest block")
    ap.add_argument("--no-match", dest="match", action="store_false",
                    help="don't match build colors to the input image")
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. _raw")
    ap.add_argument("--no-mod", action="store_true", help="don't write data/showcase/builds/t-*.bin")
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--data-only", action="store_true",
                    help="only blocks/*.npz (skip existing ones): no schem, renders, mod files, gallery")
    args = ap.parse_args()

    from ttmc.textured import Textures, render
    tex = Textures()
    names, _ = block_vocab()
    for sub in ("blocks", "schem", "render"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    mod_dir = ROOT / "data" / "showcase" / "builds"

    by_prompt: dict[str, list[tuple[str, Image.Image]]] = {}
    raws = sorted((args.out / "raw").glob("*.npz"))
    for i, f in enumerate(raws):
        z = np.load(f)
        prompt = str(z["prompt"])
        bid = f"{f.stem}_{args.size}{args.tag}"
        if args.data_only and (args.out / "blocks" / f"{bid}.npz").exists():
            continue
        ref = None
        prep = args.out / "prep" / (f.stem + ".png")
        if args.match and prep.exists():
            px = np.asarray(Image.open(prep).convert("RGB"), np.float64).reshape(-1, 3)
            px = px[px.sum(1) > 40]                         # prep images are on black
            ref = px[np.random.default_rng(0).choice(len(px), min(len(px), 20000), replace=False)]
        grid = gaussians_to_grid(z["xyz"], z["rgb"], z["opacity"].astype(np.float32), args.size,
                                 min_weight=args.min_weight, materials=args.materials, ref=ref)
        np.savez_compressed(args.out / "blocks" / f"{bid}.npz", blocks=grid, prompt=prompt)
        if args.data_only:
            if i % 50 == 0:
                print(f"{i + 1}/{len(raws)} {bid}", flush=True)
            continue
        write_schem(grid, names, args.out / "schem" / f"{bid}.schem")
        if not args.no_mod and mod_dir.exists():
            (mod_dir / f"t-{bid}.bin").write_bytes(cube(grid).tobytes())
        used = np.unique(grid)
        lut = np.zeros(256, np.int64)
        lut[used] = np.arange(len(used))
        img = render(lut[grid], [names[t] for t in used], grid > 0, tex, size=512)
        img.save(args.out / "render" / f"{bid}.png")
        by_prompt.setdefault(prompt, []).append((bid, img))
        print(f"{i + 1}/{len(raws)} {bid} {grid.shape} {int((grid > 0).sum())} blocks", flush=True)

    if args.data_only:
        print("DONE")
        return
    # gallery: input image | teacher builds | best 1.0 build (if the prompt was in the showcase)
    old = {}
    idx_path = ROOT / "data" / "showcase" / "index.json"
    if idx_path.exists():
        for r in json.loads(idx_path.read_text()):
            if r["prompt"] not in old or r["clip"] > old[r["prompt"]]["clip"]:
                old[r["prompt"]] = r
    rows = []
    for prompt, items in by_prompt.items():
        tiles = []
        for bid, img in items:
            src = args.out / "prep" / (bid.removesuffix(args.tag).rsplit("_", 1)[0] + ".png")
            tiles += [Image.open(src) if src.exists() else None, img]
        if prompt in old:
            g = np.frombuffer((ROOT / "data" / "showcase" / "builds" / f"{old[prompt]['id']}.bin")
                              .read_bytes(), np.uint8)
            n = round(len(g) ** (1 / 3))
            g = g.reshape(n, n, n)
            used = np.unique(g)
            lut = np.zeros(256, np.int64)
            lut[used] = np.arange(len(used))
            tiles.append(render(lut[g], [names[t] for t in used], g > 0, tex, size=512))
        rows.append((prompt, tiles))
    k = max(len(v) for v in by_prompt.values())
    heads = sum([["teacher input", f"teacher build ({args.size})"] for _ in range(k)], []) + ["TTMC 1.0 (best of 12)"]
    sheet(rows, heads, args.tile).save(args.out / f"gallery_{args.size}{args.tag}.png")
    print("gallery:", args.out / f"gallery_{args.size}{args.tag}.png")


if __name__ == "__main__":
    main()
