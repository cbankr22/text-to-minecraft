"""TRELLIS Gaussians -> Minecraft blocks for Obsidian (colour-faithful converter, 16-128 blocks).

The earlier converters matched each voxel to the nearest block by plain colour distance, so bright red roofs
became orange wool and shadows baked into the TRELLIS colours became different materials. This one:

  1. voxelizes on TRELLIS's own 64-cell lattice near size 64, and by surface coverage at smaller sizes;
  2. takes each voxel's dominant visible colour instead of an average across an edge;
  3. removes most of the baked directional light, after matching lightness to the concept image (hue never moves);
  4. picks blocks with a hue-aware distance that also avoids noisy textures;
  5. prunes to a small palette by cost, so rare but distinct colours (windows, stripes, gems) survive;
  6. labels the surface as a whole, so a material only changes where the colour really changes.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.cluster.vq import kmeans2

from obsidian_hd import MATERIAL_SHAPES, _apply_stairs_and_slabs, _detect_emissive_voxels, encode_qbin
from obsidian_hd import oklab_to_srgb, srgb_to_oklab

NATIVE = 64  # TRELLIS sparse-structure resolution over [-0.5, 0.5]
BLOCKS_JSON = Path(__file__).resolve().parents[1] / "ttmc" / "blocks.json"

# Blocks that look wrong as building material whatever their average colour (light sources are added separately).
SKIP_BLOCKS = {
    "sponge", "slime_block", "crying_obsidian", "gilded_blackstone", "glowstone", "sea_lantern", "shroomlight",
    "honeycomb_block", "dried_kelp_block", "melon", "pumpkin", "hay_block", "bone_block", "resin_block",
    "amethyst_block", "end_stone", "end_stone_bricks", "redstone_block", "emerald_block", "diamond_block",
    "iron_block", "podzol", "mud", "clay", "sand", "red_sand", "gravel", "soul_sand", "netherrack",
    "nether_wart_block", "warped_wart_block", "ice", "coal_block", "netherite_block",
}
EMISSIVE = {
    1: "minecraft:shroomlight", 2: "minecraft:ochre_froglight",
    3: "minecraft:sea_lantern", 4: "minecraft:pearlescent_froglight",
}
HUE_WEIGHT = 7.0
CHROMA_WEIGHT = 1.5
TONE_STRENGTH = 0.8
NEIGHBOURS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])


@lru_cache(maxsize=1)
def _texture_noise() -> dict[str, float]:
    return {b["name"]: float(b["detail"]) for b in json.loads(BLOCKS_JSON.read_text(encoding="utf-8"))["blocks"]}


def _shape_colour_ok(names: list[str], lab: np.ndarray) -> set[str]:
    """Blocks whose stairs/slabs are really the same colour, so shaping never changes the material's look."""
    ids = {n.split(":")[1]: i for i, n in enumerate(names) if i}
    ok = set()
    for block, (stairs, _) in MATERIAL_SHAPES.items():
        stem = stairs.split(":")[1].removesuffix("_stairs").replace("smooth_quartz", "quartz").replace("cut_copper", "copper")
        full = next((c for c in (stem, stem + "s", stem + "_planks", stem + "_block") if c in ids), None)
        if block in ids and full and np.linalg.norm(lab[ids[block]] - lab[ids[full]]) < 0.06:
            ok.add("minecraft:" + block)
    return ok


def _block_cost(colour: np.ndarray, blocks: np.ndarray, noise: np.ndarray, light_weight: float) -> np.ndarray:
    """(n, 3) OKLab x (m, 3) OKLab -> cost where a hue error matters far more than a brightness error."""
    c1 = np.hypot(colour[:, 1], colour[:, 2])[:, None]
    c2 = np.hypot(blocks[:, 1], blocks[:, 2])[None]
    d_chroma2 = (c1 - c2) ** 2
    d_ab2 = ((colour[:, None, 1:] - blocks[None, :, 1:]) ** 2).sum(-1)
    faded = 1.5 * np.maximum(c1 - c2, 0) ** 2  # a coloured part turning grey reads as wrong, a richer one does not
    d_light2 = (colour[:, None, 0] - blocks[None, :, 0]) ** 2
    return (light_weight * d_light2 + CHROMA_WEIGHT * d_chroma2 + faded + HUE_WEIGHT * np.maximum(d_ab2 - d_chroma2, 0)
            + (0.0012 * np.maximum(noise - 9.0, 0)) ** 2)


def _occupancy(p: np.ndarray, op: np.ndarray, scale: float, dims: np.ndarray) -> np.ndarray:
    """Solid voxels. `p` is (Y, Z, X) relative to the lattice origin, in units of the TRELLIS cube."""
    if scale > 0.9 * NATIVE:
        cells = np.ravel_multi_index(np.minimum((p * scale).astype(int), dims - 1).T, dims)
        need = 0.6 if scale <= NATIVE + 1 else max(0.08, 0.55 * (NATIVE / scale) ** 2.2)
        return (np.bincount(cells, op, minlength=int(np.prod(dims))) >= need).reshape(dims)
    # Smaller than native: count the native surface cells inside each voxel and require a fair share of a flat crossing.
    nat_dims = np.maximum(np.ceil(dims * NATIVE / scale).astype(int), 1)
    cells = np.ravel_multi_index(np.minimum((p * NATIVE).astype(int), nat_dims - 1).T, nat_dims)
    nat = np.nonzero(np.bincount(cells, op, minlength=int(np.prod(nat_dims))) >= 0.6)[0]
    centre = np.stack(np.unravel_index(nat, nat_dims), 1) + 0.5
    # split each native cell in 2x2x2 so non-integer ratios share it fairly between voxels
    corner = np.array([(a, b, c) for a in (-.25, .25) for b in (-.25, .25) for c in (-.25, .25)])
    pts = (centre[:, None] + corner[None]).reshape(-1, 3) * scale / NATIVE
    cells = np.ravel_multi_index(np.minimum(pts.astype(int), dims - 1).T, dims)
    share = np.bincount(cells, minlength=int(np.prod(dims))) / 8.0
    return (share >= 0.30 * (NATIVE / scale) ** 2).reshape(dims)


def _remove_specks(occ: np.ndarray, min_size: int) -> np.ndarray:
    lab, k = ndimage.label(occ, structure=np.ones((3, 3, 3), dtype=bool))
    if k <= 1:
        return occ
    n = np.bincount(lab.ravel())
    n[0] = 0
    return ((n >= min_size) | (n >= n.max() * 0.2))[lab] & occ


def gaussians_to_blocks(
    xyz: np.ndarray,
    rgb: np.ndarray,
    op: np.ndarray,
    names: list[str],
    vrgb: np.ndarray,
    size: int = 64,
    ref: np.ndarray | None = None,
    allow_blocks: set[str] | None = None,
    materials: int = 16,
    relight: float = 0.8,
) -> dict:
    """Return the cropped (Y, Z, X) id grid plus the voxel colours and 2x occupancy used for lights and stairs."""
    keep = op >= 0.1
    xyz, rgb, op = xyz[keep].astype(np.float64), rgb[keep].astype(np.float64), op[keep].astype(np.float64)
    if len(xyz) < 16:
        raise RuntimeError("TRELLIS produced too few visible Gaussians")
    p = np.stack([xyz[:, 2], -xyz[:, 1], xyz[:, 0]], axis=1)
    lo, hi = np.percentile(p, 0.2, axis=0), np.percentile(p, 99.8, axis=0)
    scale = size / max(float((hi - lo).max()), 1e-6)
    if size <= NATIVE and scale > 0.94 * NATIVE:
        # Near native size: keep TRELLIS's own lattice (never stretch it by a few percent).
        scale = float(NATIVE)
        lo = np.floor((lo + 0.5) * NATIVE) / NATIVE - 0.5
    dims = np.clip(np.ceil((hi - lo) * scale - 1e-6).astype(int), 1, size)
    q = p - lo
    ok = np.all((q >= 0) & (q * scale < dims), axis=1)
    q, rgb, op = q[ok], rgb[ok], op[ok]
    n_cells = int(np.prod(dims))
    occ = _remove_specks(_occupancy(q, op, scale, dims), max(3, round(8 * (size / 64) ** 2)))
    if not occ.any():
        raise RuntimeError("Obsidian produced an empty build")

    # Colour comes only from Gaussians that touch outside air, checked on a fine grid.
    fine = max(2.0 * scale, NATIVE)
    f_dims = np.ceil(dims * fine / scale).astype(int)
    f_cell = np.ravel_multi_index(np.minimum((q * fine).astype(int), f_dims - 1).T, f_dims)
    f_need = 0.3 if fine <= 2 * NATIVE + 1 else 0.3 * (2 * NATIVE / fine) ** 2.2
    f_occ = (np.bincount(f_cell, op, minlength=int(np.prod(f_dims))) >= f_need).reshape(f_dims)
    air, _ = ndimage.label(np.pad(~f_occ, 1, constant_values=True))
    outside = (air == air[0, 0, 0])[1:-1, 1:-1, 1:-1]
    seen = (f_occ & ndimage.binary_dilation(outside)).ravel()[f_cell]

    cell = np.ravel_multi_index(np.minimum((q * scale).astype(int), dims - 1).T, dims)
    lab = srgb_to_oklab(rgb)
    weight = op * np.where(seen, 1.0, 1e-3) * (0.1 + lab[:, 0])

    def cell_mean(w: np.ndarray) -> np.ndarray:
        total = np.bincount(cell, w, minlength=n_cells)
        return np.stack([np.bincount(cell, w * lab[:, k], minlength=n_cells) for k in range(3)], 1) / np.maximum(total, 1e-12)[:, None]

    # Dominant colour: average, then re-average only the Gaussians close to it.
    mean = cell_mean(weight)
    for _ in range(3):
        mean = cell_mean(weight * (np.exp(-((lab - mean[cell]) ** 2).sum(1) / (2 * 0.08**2)) + 1e-9))
    has = np.bincount(cell, weight, minlength=n_cells) > 0
    lone = occ & ~has.reshape(dims)
    vox = np.nonzero(occ.ravel())[0]
    if lone.any():
        near = ndimage.distance_transform_edt(~has.reshape(dims), return_distances=False, return_indices=True)
        mean = mean[np.ravel_multi_index(near.reshape(3, -1), dims)]
    c = mean[vox].copy()
    raw = c.copy()
    at = np.stack(np.unravel_index(vox, dims), 1)
    index = np.full(np.array(dims) + 2, -1)
    index[tuple((at + 1).T)] = np.arange(len(vox))
    nb = np.stack([index[tuple((at + 1 + o).T)] for o in NEIGHBOURS], 1)
    nb_ok = nb >= 0

    # Smooth within a surface; a colour edge stops it.
    for _ in range(4 if size > 40 else 2):
        d = (c[:, None] - c[nb]) * np.array([0.6, 1.6, 1.6])
        g = np.exp(-(d**2).sum(-1) / (2 * 0.035**2)) * nb_ok
        c = (c + (g[..., None] * c[nb]).sum(1)) / (1 + g.sum(1))[:, None]

    # TRELLIS renders darker than its concept image, so follow the image's lightness curve. Only lightness is
    # matched; chroma follows it by the same ratio, so hue never moves.
    before = c[:, 0].copy()
    if ref is not None and len(ref) > 100:
        marks = np.array([5, 25, 50, 75, 95])
        have = np.maximum.accumulate(np.percentile(before, marks) + np.arange(5) * 1e-4)
        want = np.percentile(srgb_to_oklab(np.asarray(ref, float))[:, 0], marks)
        lift = np.interp(before, have, np.clip(want - have, -0.05, 0.30))
        c[:, 0] = np.clip(before + TONE_STRENGTH * lift, 0.02, 0.99)
        c[:, 1:] *= np.clip(c[:, 0] / np.maximum(before, 0.05), 0.9, 1.6)[:, None]
    gain = np.clip(c[:, 0] / np.maximum(before, 0.05), 0.9, 1.6)[:, None]

    # Fit lightness against surface direction inside each colour group and remove most of what direction explains.
    if len(c) >= 200:
        soft = ndimage.gaussian_filter(occ.astype(float), max(1.0, 1.6 * scale / NATIVE))
        normal = -np.stack(np.gradient(soft), -1)[tuple(at.T)] if min(dims) > 1 else np.zeros((len(c), 3))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        y, z, x = normal.T
        basis = np.stack([y, z, x, y * z, y * x, z * x, y * y - 1 / 3, z * z - x * x], 1)
        _, group = kmeans2(c[:, 1:], 8, minit="++", seed=0)
        centre = np.array([np.median(c[group == k, 0]) if (group == k).any() else 0.0 for k in range(8)])
        ridge = np.eye(8) * np.sqrt(0.02 * len(c))
        coef, *_ = np.linalg.lstsq(np.vstack([basis, ridge]), np.r_[c[:, 0] - centre[group], np.zeros(8)], rcond=None)
        shade = basis @ coef
        c[:, 0] = np.clip(c[:, 0] - relight * (shade - np.percentile(shade, 70)), 0.02, 0.99)

    # Over-segment colours, map them to blocks, then drop the blocks that cost least to lose.
    noise_of = _texture_noise()
    allowed = np.array([
        i for i, n in enumerate(names)
        if i and (n.split(":")[1] in allow_blocks if allow_blocks else n.split(":")[1] not in SKIP_BLOCKS)
    ])
    all_lab = srgb_to_oklab(vrgb.astype(np.float64))
    v = all_lab[allowed]
    noise = np.array([noise_of.get(names[i], 10.0) for i in allowed])
    feat = c * np.array([0.8, 2.0, 2.0])
    pick = np.random.default_rng(0).choice(len(feat), min(8000, len(feat)), replace=False)
    centres, _ = kmeans2(feat[pick], min(40, max(2, len(pick) // 8)), minit="++", seed=0, iter=20)
    seg = ((feat[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
    used, seg = np.unique(seg, return_inverse=True)
    count = np.bincount(seg)
    tone = np.stack([np.r_[np.percentile(c[seg == k, 0], 55), np.median(c[seg == k, 1:], 0)] for k in range(len(used))])
    cost = _block_cost(tone, v, noise, 1.0)
    active = list(np.unique(cost.argmin(1)))
    importance = np.sqrt(count)
    while len(active) > 2:
        m = cost[:, active]
        order = np.argsort(m, 1)
        row = np.arange(len(m))
        extra = (m[row, order[:, 1]] - m[row, order[:, 0]]) * importance
        loss = np.bincount(order[:, 0], extra, minlength=len(active))
        j = int(loss.argmin())
        if len(active) <= materials and loss[j] > 4e-4 * np.sqrt(len(c)):
            break
        active.pop(j)

    # Label the whole surface: neighbours of similar colour pull each other to the same block.
    active = np.array(active)
    unary = _block_cost(c, v[active], noise[active], 0.6)
    d = (c[:, None] - c[nb]) * np.array([0.5, 1.5, 1.5])
    pull = np.exp(-(d**2).sum(-1) / (2 * 0.06**2)) * nb_ok / np.maximum(nb_ok.sum(1), 1)[:, None]
    label = unary.argmin(1)
    for it in range(10):
        vote = np.stack([(pull * (label[nb] == k)).sum(1) for k in range(len(active))], 1)
        new = (unary - 0.02 * vote).argmin(1)
        turn = (np.arange(len(label)) + it) % 2 == 0
        label = np.where(turn, new, label)

    grid = np.zeros(n_cells, dtype=np.uint8)
    grid[vox] = allowed[active[label]]
    grid = grid.reshape(dims)
    colour = np.zeros((n_cells, 3))
    colour[vox] = oklab_to_srgb(raw * gain)
    colour = colour.reshape(*dims, 3)

    half = None
    if 2 * scale <= 1.15 * NATIVE:  # finer than this the 2x grid is noise, not shape
        half = _occupancy(q, op, 2 * scale, 2 * dims)
    lo_i = at[grid[tuple(at.T)] > 0].min(0)
    hi_i = at.max(0) + 1
    box = tuple(slice(a, b) for a, b in zip(lo_i, hi_i))
    return {
        "grid": grid[box], "colour": colour[box], "lab": all_lab,
        "lattice": (lo + lo_i / scale, scale),
        "half": None if half is None else half[tuple(slice(2 * a, 2 * b) for a, b in zip(lo_i, hi_i))],
    }


def gaussians_to_cube(xyz, rgb, op, names, vrgb, size: int = 64, ref: np.ndarray | None = None) -> np.ndarray:
    """Full blocks only, grounded and centred in a (size, size, size) uint8 cube (the legacy `bin` format)."""
    g = gaussians_to_blocks(xyz, rgb, op, names, vrgb, size=size, ref=ref)["grid"]
    out = np.zeros((size, size, size), dtype=np.uint8)
    h, l, w = g.shape
    z0, x0 = (size - l) // 2, (size - w) // 2
    out[:h, z0:z0 + l, x0:x0 + w] = g
    return out


def gaussians_to_qbin(
    xyz, rgb, op, names, vrgb,
    size: int = 64,
    ref: np.ndarray | None = None,
    allow_blocks: set[str] | None = None,
    enable_emissive: bool = True,
    enable_smoothing: bool = True,
    max_light_share: float = 0.04,
) -> tuple[bytes, np.ndarray, list[str], dict]:
    """Blocks plus lights, stairs and slabs. Same return value as obsidian_hd.gaussians_to_hd_qbin."""
    res = gaussians_to_blocks(xyz, rgb, op, names, vrgb, size=size, ref=ref, allow_blocks=allow_blocks)
    ids = res["grid"]
    occ = ids > 0
    used = np.unique(ids[occ])
    palette = ["minecraft:air"] + [names[i] for i in used]
    remap = np.zeros(len(names), dtype=np.uint16)
    remap[used] = np.arange(1, len(used) + 1)
    states = remap[ids]

    lights = np.zeros(ids.shape, dtype=np.int8)
    if enable_emissive:
        cool = allow_blocks is None or bool(allow_blocks & {"blue_ice", "packed_ice", "light_blue_concrete", "prismarine"})
        lights = _detect_emissive_voxels(occ, res["colour"], res["colour"], allow_cool=cool)
        # A light has to stand out from darker surroundings; pale trim and gold ornaments do not glow.
        light = np.where(occ, srgb_to_oklab(res["colour"])[..., 0], 0.0)
        around = ndimage.uniform_filter(light, 7) / np.maximum(ndimage.uniform_filter(occ.astype(float), 7), 1e-4)
        lights[around > 0.62] = 0
        budget = int(max_light_share * occ.sum())
        if (lights > 0).sum() > budget:
            lab = srgb_to_oklab(res["colour"])
            glow = np.where(lights > 0, lab[..., 0] + np.hypot(lab[..., 1], lab[..., 2]), -1.0)
            lights[glow < np.partition(glow.ravel(), -budget - 1)[-budget - 1]] = 0
        for code, block in EMISSIVE.items():
            if (lights == code).any():
                palette.append(block)
                states[lights == code] = len(palette) - 1

    shaped = {"stairs": 0, "slabs": 0}
    if enable_smoothing:
        same = _shape_colour_ok(names, res["lab"])
        frozen = np.isin(states, [i for i, n in enumerate(palette) if i and n not in same])
        # A solid 2x grid switches the sub-voxel rules off and leaves only clean 45-degree steps.
        half = res["half"] if res["half"] is not None else np.repeat(np.repeat(np.repeat(occ, 2, 0), 2, 1), 2, 2)
        states, palette, shaped = _apply_stairs_and_slabs(states, palette, half, (lights + frozen).astype(np.int8))

    raw = encode_qbin(states, palette)
    return raw, states, palette, {
        "dims": [int(states.shape[2]), int(states.shape[0]), int(states.shape[1])],
        "blocks": int((states > 0).sum()), "palette_size": len(palette) - 1, "base_materials": len(used),
        "lights": int((lights > 0).sum()), "stairs": shaped["stairs"], "slabs": shaped["slabs"], "qbin_bytes": len(raw),
    }
