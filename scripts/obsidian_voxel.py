"""TRELLIS Gaussians -> Minecraft blocks for Obsidian (16-128 blocks).

TRELLIS places its surface far more precisely than one block, so placement and colour are solved separately:

  1. rebuild the solid object on a fine lattice (about four cells per block) and close it, so walls have an inside;
  2. fit every block with the piece that matches that solid best: full block, slab, stair or corner stair.
     The lattice offset is chosen to line up with the model's flat faces, and parts thinner than half a block
     (flag poles, railings, windmill blades) are kept instead of being averaged away;
  3. split each surface colour into a material (hue and saturation) and a lightness. Slow lightness changes are baked
     light and are flattened; fast ones are tiles, planks and window bars and are kept;
  4. match blocks by material first and lightness second, so a shadow becomes a darker shade, not another colour.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from obsidian_hd import MATERIAL_SHAPES, _detect_emissive_voxels, encode_qbin
from obsidian_hd import oklab_to_srgb, srgb_to_oklab

BLOCKS_JSON = Path(__file__).resolve().parents[1] / "ttmc" / "blocks.json"

# Blocks that look wrong as building material whatever their average colour (light sources are added separately).
SKIP_BLOCKS = {
    "sponge", "slime_block", "crying_obsidian", "gilded_blackstone", "glowstone", "sea_lantern", "shroomlight",
    "honeycomb_block", "dried_kelp_block", "melon", "pumpkin", "hay_block", "bone_block", "resin_block",
    "amethyst_block", "end_stone", "end_stone_bricks", "redstone_block", "emerald_block", "diamond_block",
    "iron_block", "podzol", "mud", "clay", "sand", "red_sand", "gravel", "soul_sand", "netherrack",
    "nether_wart_block", "warped_wart_block", "ice", "coal_block", "netherite_block",
}
# Blocks people read as pink or neon: only for colours that really are.
LOUD_BLOCKS = {"cherry_planks", "pink_wool", "pink_concrete", "magenta_wool", "magenta_concrete", "lime_wool", "lime_concrete"}
EMISSIVE = {
    1: "minecraft:shroomlight", 2: "minecraft:ochre_froglight",
    3: "minecraft:sea_lantern", 4: "minecraft:pearlescent_froglight",
}
HUE_WEIGHT = 14.0
SATURATION_WEIGHT = 5.0
LIGHT_WEIGHT = 0.8
TONE_STRENGTH = 0.6
AIR, FULL = 0, 1
CORNERS = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])  # (y, z, x) halves of a block
NEIGHBOURS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])


def _pieces() -> tuple[list[str], np.ndarray]:
    """Every shape a block can take, as (name suffix, which of its eight corners are solid)."""
    side = {
        "north": lambda z, x: z == 0, "south": lambda z, x: z == 1,
        "west": lambda z, x: x == 0, "east": lambda z, x: x == 1,
    }
    left = {"north": "west", "west": "south", "south": "east", "east": "north"}
    pieces = [("air", lambda y, z, x: False), ("full", lambda y, z, x: True),
              ("slab[type=bottom]", lambda y, z, x: y == 0), ("slab[type=top]", lambda y, z, x: y == 1)]
    for half, base in (("bottom", 0), ("top", 1)):
        for f in side:
            back, turn = side[f], side[left[f]]
            pieces += [
                (f"stairs[facing={f},half={half},shape=straight]",
                 lambda y, z, x, back=back, base=base: y == base or back(z, x)),
                (f"stairs[facing={f},half={half},shape=outer_left]",
                 lambda y, z, x, back=back, turn=turn, base=base: y == base or (back(z, x) and turn(z, x))),
                (f"stairs[facing={f},half={half},shape=inner_left]",
                 lambda y, z, x, back=back, turn=turn, base=base: y == base or back(z, x) or turn(z, x)),
            ]
    return [n for n, _ in pieces], np.array([[bool(solid(*c)) for c in CORNERS] for _, solid in pieces])


PIECES, PIECE_SOLID = _pieces()
_EDGE = [(i, j) for i in range(8) for j in range(i) if np.abs(CORNERS[i] - CORNERS[j]).sum() == 1]
PIECE_FACES = np.array([sum(s[i] != s[j] for i, j in _EDGE) for s in PIECE_SOLID], dtype=np.float32)


@lru_cache(maxsize=1)
def _texture_noise() -> dict[str, float]:
    return {b["name"]: float(b["detail"]) for b in json.loads(BLOCKS_JSON.read_text(encoding="utf-8"))["blocks"]}


def _shapeable(names: list[str], lab: np.ndarray) -> set[int]:
    """Blocks whose stairs and slabs are the same colour, so shaping never changes the material's look."""
    ids = {n.split(":")[1]: i for i, n in enumerate(names) if i}
    ok = set()
    for block, (stairs, slab) in MATERIAL_SHAPES.items():
        stem = stairs.split(":")[1].removesuffix("_stairs").replace("smooth_quartz", "quartz").replace("cut_copper", "copper")
        full = next((c for c in (stem, stem + "s", stem + "_planks", stem + "_block") if c in ids), None)
        if block in ids and full and "[" not in slab and np.linalg.norm(lab[ids[block]] - lab[ids[full]]) < 0.06:
            ok.add(ids[block])
    return ok


# ---------------------------------------------------------------- shape


def _enclosed(solid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each empty cell, how many of 26 directions run into the object, and whether only its underside is open."""
    hits = np.zeros(solid.shape, dtype=np.uint8)
    above = np.zeros(solid.shape, dtype=np.uint8)
    for v in NEIGHBOURS:
        seen, step = solid.copy(), 1
        while step < max(solid.shape):  # each pass doubles the distance looked along v
            src, dst = [], []
            for a, n in zip(v * step, solid.shape):
                a = int(np.clip(a, -n, n))
                src.append(slice(max(a, 0), n + min(a, 0)))
                dst.append(slice(max(-a, 0), n - max(a, 0)))
            moved = np.zeros_like(seen)
            moved[tuple(dst)] = seen[tuple(src)]
            seen |= moved
            step *= 2
        hits += seen
        if v[0] >= 0:
            above += seen
    hits[solid] = 0
    return hits, (above >= 16) & ~solid  # 17 directions are level or upward


def _join_loose_parts(solid: np.ndarray, reach: float) -> np.ndarray:
    """Bridge short gaps (a broken windmill blade) with a thin line; drop crumbs too small to matter."""
    lab, n = ndimage.label(solid, np.ones((3, 3, 3)))
    if n <= 1:
        return solid
    count = np.bincount(lab.ravel())
    count[0] = 0
    small = 60 * (solid.shape[0] / 256) ** 3
    main = lab == count.argmax()
    out = main.copy()
    boxes = ndimage.find_objects(lab)
    todo = [k for k in np.argsort(-count)[1:] if count[k] >= small][:40]
    for _ in range(3):  # a part may only be reachable through another one
        if not todo:
            break
        skin = np.argwhere(out & ~ndimage.binary_erosion(out))
        tree = cKDTree(skin)
        left = []
        for k in todo:
            at = np.argwhere(lab[boxes[k - 1]] == k) + [s.start for s in boxes[k - 1]]
            d, near = tree.query(at, distance_upper_bound=reach)
            a = at[d.argmin()]
            if not np.isfinite(d.min()):
                left.append(k)
                continue
            b = skin[near[d.argmin()]]
            line = np.round(a + np.linspace(0, 1, int(2 * d.min()) + 2)[:, None] * (b - a)).astype(int)
            for o in CORNERS:
                out[tuple(np.minimum(line + o, np.array(out.shape) - 1).T)] = True
            out[tuple(at.T)] = True
        if len(left) == len(todo):
            break
        todo = left
    for k in todo:  # far away but sizeable: a real separate object
        if count[k] > 0.02 * count.max():
            out |= lab == k
    return out


def _solid(p: np.ndarray, op: np.ndarray, cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Fine solid of a model inside the unit cube, and how enclosed each empty (half resolution) cell is."""
    r = cells / 256
    index = np.ravel_multi_index(np.clip((p * cells).astype(int), 0, cells - 1).T, (cells,) * 3)
    dens = np.bincount(index, op, minlength=cells**3).reshape((cells,) * 3).astype(np.float32)
    dens = ndimage.gaussian_filter(dens, 0.8 * r) * r**3
    shell = dens > 0.35 * np.percentile(dens[dens > 0.02], 60)
    shell = _join_loose_parts(shell, 14 * r)
    h = cells // 2
    hits, hollow_base = _enclosed(shell.reshape(h, 2, h, 2, h, 2).any((1, 3, 5)))
    inside = (hits >= 23) | hollow_base
    hits[inside] = 26
    return shell | inside.repeat(2, 0).repeat(2, 1).repeat(2, 2), hits


def _corner_grid(shape_id: np.ndarray) -> np.ndarray:
    """(H, L, W) piece ids -> solid grid with two cells per block."""
    out = np.zeros(tuple(2 * n for n in shape_id.shape), dtype=bool)
    for k, (a, b, c) in enumerate(CORNERS):
        out[a::2, b::2, c::2] = PIECE_SOLID[shape_id][..., k]
    return out


def _fit_pieces(solid: np.ndarray, size: int, shaped: bool = True, soften: float = 0.85, area_weight: float = 0.18) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Best piece for every block. Returns (piece ids, best full-or-air ids, origin in the unit cube, blocks per cube)."""
    cells = solid.shape[0]
    where = np.nonzero(solid)
    lo, hi = np.array([w.min() for w in where]), np.array([w.max() + 1 for w in where])
    span = (hi - lo).max()
    scale = size * cells / span
    half = span / size / 2  # fine cells per half block
    width = int(np.clip(round(1.25 * half) + 1, 3, 9))
    mask = solid[tuple(slice(a, b) for a, b in zip(lo, hi))].astype(np.uint8)
    mask = np.pad(mask, width)
    core = ndimage.minimum_filter(mask, width)
    core = ndimage.maximum_filter(core, width, origin=0 if width % 2 else -1)
    pts = np.argwhere(mask)
    thin = core[tuple(pts.T)] == 0
    pts = pts + 0.5 - width
    volume = 1 / half**3
    pieces = PIECE_SOLID if shaped else PIECE_SOLID[:2]
    solid_t = pieces.T.astype(np.float32)
    extra = np.full(len(pieces), 0.45, np.float32)
    extra[:2] = 0
    extra[2:4] = 0.3

    def unary(shift: np.ndarray, dims: np.ndarray) -> np.ndarray:
        cell = np.minimum(((pts / half) + 2 * shift).astype(int), 2 * dims - 1)
        flat = np.ravel_multi_index(cell.T, 2 * dims)
        n = int(np.prod(2 * dims))
        every = np.bincount(flat, minlength=n) * volume
        slim = np.bincount(flat[thin], minlength=n) * volume
        fill = np.minimum(every - slim + 3.2 * slim, 1).reshape(2 * dims)
        fill[0] = np.maximum(fill[0], fill[1])  # stand on the ground
        care = np.where((slim > 0.5 * every) & (slim > 0.12), 3.0, 1.0).reshape(2 * dims)
        if soften:  # half-filled corners follow their surroundings, so bumpy walls come out flat
            unsure = np.where(care > 1, 0.0, 1 - np.abs(2 * fill - 1))
            fill = fill + unsure * (ndimage.gaussian_filter(fill, soften, mode="nearest") - fill)
        fill, care = (np.stack([g[a::2, b::2, c::2] for a, b, c in CORNERS], -1).astype(np.float32) for g in (fill, care))
        return (care * fill).sum(-1)[..., None] + (care * (1 - 2 * fill)) @ solid_t + extra, (care > 1).any(-1)

    # Slide the lattice until flat faces meet block edges. An axis that already fills `size` cannot move.
    base = np.ceil((hi - lo) / span * size - 1e-6).astype(int)
    shift = np.zeros(3)
    for ax in range(3):
        if base[ax] >= size:
            continue
        steps = np.arange(8) / 8
        score = []
        for s in steps:
            trial = shift.copy()
            trial[ax] = s
            score.append(unary(trial, np.minimum(base + 1, size))[0].min(-1).sum())
        shift[ax] = steps[int(np.argmin(score))]
    dims = np.minimum(np.ceil((hi - lo) / span * size + shift - 1e-6).astype(int), size)
    cost, slim = unary(shift, dims)
    pull = np.where(slim, 0.0, area_weight)[..., None]

    # Small preference for less exposed area, so flat faces stay flat. Thin parts are nearly all edge, so not there.
    label = cost.argmin(-1)
    odd = np.indices(label.shape).sum(0) % 2
    for it in range(8):
        g = np.pad(_corner_grid(label), 1)
        g[0] = g[1]
        near = np.zeros(label.shape + (8,), np.float32)
        for k, c in enumerate(CORNERS):
            for ax in range(3):
                start = 1 + c
                start[ax] += 1 if c[ax] else -1
                near[..., k] += g[tuple(slice(s, s + 2 * n - 1, 2) for s, n in zip(start, label.shape))]
        area = near.sum(-1)[..., None] + (3 - 2 * near) @ solid_t + PIECE_FACES[: len(pieces)]
        total = cost + pull * area
        new = total.argmin(-1)
        turn = (new != label) & (odd == it % 2)
        label = np.where(turn, new, label)
        if it and not turn.any():
            break
    parts, n = ndimage.label(_corner_grid(label), np.ones((3, 3, 3)))
    if n > 1:
        count = np.bincount(parts.ravel())
        count[0] = 0
        keep = ((count >= 24) | (count > 0.1 * count.max()))[parts]
        kept = np.zeros(label.shape, bool)
        for a, b, c in CORNERS:
            kept |= keep[a::2, b::2, c::2]
        label[~kept] = AIR
    # Lean towards full: an extra half block is less visible than a hole in a wing or a wall.
    plain = np.where(label > FULL, total[..., FULL] < total[..., AIR] + 1.5, label)
    return label.astype(np.uint8), plain.astype(np.uint8), lo / cells - shift / scale, float(scale)


# --------------------------------------------------------------- colour


def _material_cost(tone: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Hue and saturation mismatch between (n, 3) materials and (m, 3) blocks, ignoring how bright either is."""
    light = np.maximum(tone[:, None, 0], 0.25)
    want = tone[:, None, 1:] / light[..., None] * 0.6
    have = blocks[None, :, 1:] / np.maximum(blocks[None, :, :1], 0.25) * 0.6
    cw, ch = np.linalg.norm(want, axis=-1), np.linalg.norm(have, axis=-1)
    sat = (cw - ch) ** 2
    hue = np.maximum(((want - have) ** 2).sum(-1) - sat, 0)
    grey = 1.5 * np.maximum(cw - ch, 0) ** 2  # a coloured part turning grey reads as wrong, a richer one does not
    turn = np.abs(np.angle((want[..., 1] + 1j * want[..., 0]) * np.conj(have[..., 1] + 1j * have[..., 0])))
    named = np.clip((np.degrees(turn) - 10) / 16, 0, 1) * np.clip(np.minimum(cw, ch) / 0.03 - 0.5, 0, 1)
    lost = np.clip((0.65 - ch / np.maximum(cw, 1e-6)) / 0.35, 0, 1) * np.clip(cw / 0.03 - 1, 0, 1)
    # Crossing into another colour name (tan to pink, blue to grey) costs more than any small distance does.
    return HUE_WEIGHT * hue + SATURATION_WEIGHT * sat + grey + 0.04 * (named + lost)


def _without_direction(light: np.ndarray, ab: np.ndarray, occ: np.ndarray, at: np.ndarray, scale: float) -> np.ndarray:
    """Remove most of the lightness that surface direction alone explains, inside groups of similar colour."""
    if len(light) < 200 or min(occ.shape) < 2:
        return light
    soft = ndimage.gaussian_filter(occ.astype(float), max(1.0, scale / 40))
    normal = -np.stack(np.gradient(soft), -1)[tuple(at.T)]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    y, z, x = normal.T
    basis = np.stack([y, z, x, y * z, y * x, z * x, y * y - 1 / 3, z * z - x * x], 1)
    _, group = kmeans2(ab, 8, minit="++", seed=0)
    centre = np.array([np.median(light[group == k]) if (group == k).any() else 0.0 for k in range(8)])
    ridge = np.eye(8) * np.sqrt(0.02 * len(light))
    coef, *_ = np.linalg.lstsq(np.vstack([basis, ridge]), np.r_[light - centre[group], np.zeros(8)], rcond=None)
    shade = basis @ coef
    return np.clip(light - 0.8 * (shade - np.percentile(shade, 70)), 0.02, 0.99)


def gaussians_to_blocks(
    xyz: np.ndarray,
    rgb: np.ndarray,
    op: np.ndarray,
    names: list[str],
    vrgb: np.ndarray,
    size: int = 64,
    ref: np.ndarray | None = None,
    allow_blocks: set[str] | None = None,
    materials: int = 28,
    shaped: bool = False,
) -> dict:
    """Return cropped (Y, Z, X) grids: block ids, piece ids (index into PIECES) and the colour each block stands for."""
    keep = op >= 0.1
    xyz, rgb, op = xyz[keep].astype(np.float64), rgb[keep].astype(np.float64), op[keep].astype(np.float64)
    if len(xyz) < 16:
        raise RuntimeError("TRELLIS produced too few visible Gaussians")
    p = np.stack([xyz[:, 2], -xyz[:, 1], xyz[:, 0]], axis=1) + 0.5
    lo, hi = np.percentile(p, 0.1, axis=0), np.percentile(p, 99.9, axis=0)
    ok = np.all((p >= lo - 0.01) & (p <= hi + 0.01) & (p >= 0) & (p < 1), axis=1)
    p, rgb, op = p[ok], rgb[ok], op[ok]
    cells = 256 if size <= 64 else 384 if size <= 96 else 512
    solid, hits = _solid(p, op, cells)
    piece, plain, origin, scale = _fit_pieces(solid, size, shaped)
    if not (piece > 0).any():
        raise RuntimeError("Obsidian produced an empty build")
    dims = np.array(piece.shape)

    # Only Gaussians next to open air are seen.
    open_air = ndimage.binary_dilation((hits <= 19) & ~solid[::2, ::2, ::2], np.ones((3, 3, 3)))
    seen = open_air[tuple((p * cells / 2).astype(int).T)]
    del solid, hits, open_air
    q = np.floor((p - origin) * scale).astype(int)
    ok = np.all((q >= 0) & (q < dims), axis=1)
    cell = np.ravel_multi_index(q[ok].T, dims)
    lab = srgb_to_oklab(rgb[ok])
    weight = op[ok] * np.where(seen[ok], 1.0, 1e-3) * (0.05 + lab[:, 0]) ** 1.5  # dark ones mostly sit under the surface
    n_cells = int(np.prod(dims))

    # Hollow out what nobody sees: keep blocks with surface in them or right behind an open face.
    occ = piece > 0
    has = (np.bincount(cell, weight, minlength=n_cells) > 0).reshape(dims)
    outside, _ = ndimage.label(np.pad(piece != FULL, 1, constant_values=True))
    outside = (outside == outside[0, 0, 0])[1:-1, 1:-1, 1:-1]
    face = occ & ndimage.binary_dilation(outside, np.ones((3, 3, 3)))
    face[0] |= occ[0]
    piece = np.where(face, piece, AIR).astype(np.uint8)
    occ = piece > 0

    def cell_mean(w: np.ndarray) -> np.ndarray:
        total = np.bincount(cell, w, minlength=n_cells)
        return np.stack([np.bincount(cell, w * lab[:, k], minlength=n_cells) for k in range(3)], 1) / np.maximum(total, 1e-12)[:, None]

    # Dominant colour: average, then re-average only the Gaussians close to it.
    mean = cell_mean(weight)
    for _ in range(3):
        mean = cell_mean(weight * (np.exp(-((lab - mean[cell]) ** 2).sum(1) / (2 * 0.08**2)) + 1e-9))
    if (occ & ~has).any():
        near = ndimage.distance_transform_edt(~has, return_distances=False, return_indices=True)
        mean = mean[np.ravel_multi_index(near.reshape(3, -1), dims)]
    vox = np.nonzero(occ.ravel())[0]
    c = mean[vox].copy()
    at = np.stack(np.unravel_index(vox, dims), 1)
    index = np.full(dims + 2, -1)
    index[tuple((at + 1).T)] = np.arange(len(vox))
    nb = np.stack([index[tuple((at + 1 + o).T)] for o in NEIGHBOURS], 1)
    nb_ok = nb >= 0

    # TRELLIS renders darker than its concept image, so follow the image's lightness curve. Hue never moves.
    before = c[:, 0].copy()
    if ref is not None and len(ref) > 100:
        marks = np.array([5, 25, 50, 75, 95])
        have = np.maximum.accumulate(np.percentile(before, marks) + np.arange(5) * 1e-4)
        want = np.percentile(srgb_to_oklab(np.asarray(ref, float))[:, 0], marks)
        lift = np.interp(before, have, np.clip(want - have, -0.05, 0.30))
        c[:, 0] = np.clip(before + TONE_STRENGTH * lift, 0.02, 0.99)
    c[:, 1:] *= np.clip(c[:, 0] / np.maximum(before, 0.05), 0.9, 2.0)[:, None]
    shown = c.copy()

    # Smooth hue and saturation inside each colour region.
    ab = c[:, 1:] / np.maximum(c[:, :1], 0.25) * 0.6
    for _ in range(3):
        d = ((ab[:, None] - ab[nb]) ** 2).sum(-1)
        g = np.exp(-d / (2 * 0.04**2)) * nb_ok
        ab = (ab + (g[..., None] * ab[nb]).sum(1)) / (1 + g.sum(1))[:, None]
    grey = np.exp(-((np.linalg.norm(ab, axis=1) / 0.035) ** 2))  # lightness tells greys apart, not colours
    # Lightness: flatten slow changes (baked light), keep fast ones (tiles, planks, bars).
    light = _without_direction(c[:, 0], ab, occ, at, scale)
    slow = light.copy()
    alike = np.exp(-((ab[:, None] - ab[nb]) ** 2).sum(-1) / (2 * 0.04**2)) * nb_ok
    alike *= np.exp(-((light[:, None] - light[nb]) ** 2) / (2 * 0.2**2))
    for _ in range(max(3, round(size / 8))):
        slow = (slow + (alike * slow[nb]).sum(1)) / (1 + alike.sum(1))
    # Materials: groups of similar hue and saturation (`seg`).
    pick = np.random.default_rng(0).choice(len(c), min(8000, len(c)), replace=False)

    def groups_of(feat: np.ndarray, k: int) -> np.ndarray:
        centres, _ = kmeans2(feat[pick], min(k, max(2, len(pick) // 8)), minit="++", seed=0, iter=20)
        return np.unique(((feat[:, None] - centres[None]) ** 2).sum(-1).argmin(1), return_inverse=True)[1]

    seg = groups_of(np.c_[ab * 6, slow * 0.3], 48)
    k = seg.max() + 1
    middle = np.array([np.median(slow[seg == j]) for j in range(k)])[seg]
    flat = slow + 0.35 * (middle - slow) + 1.1 * (light - slow)
    flat = np.clip(flat, 0.05, 0.98)
    tone = np.stack([np.r_[np.median(flat[seg == j]), np.median(ab[seg == j], 0)] for j in range(k)])
    tone[:, 1:] *= np.maximum(tone[:, :1], 0.25) / 0.6

    # Blocks: material first, lightness second.
    noise_of = _texture_noise()
    allowed = np.array([
        i for i, n in enumerate(names)
        if i and (n.split(":")[1] in allow_blocks if allow_blocks else n.split(":")[1] not in SKIP_BLOCKS)
    ])
    all_lab = srgb_to_oklab(vrgb.astype(np.float64))
    v = all_lab[allowed]
    noise = (0.0012 * np.maximum(np.array([noise_of.get(names[i], 10.0) for i in allowed]) - 9.0, 0)) ** 2
    can_shape = np.isin(allowed, list(_shapeable(names, all_lab)))
    part = piece[tuple(at.T)] > FULL
    if part.any() and not can_shape.any():
        piece[piece > FULL], part = FULL, np.zeros(len(at), bool)
    loud = np.isin(allowed, [i for i, n in enumerate(names) if n.split(":")[1] in LOUD_BLOCKS])
    match = _material_cost(tone, v)
    match[:, loud] = 4 * match[:, loud] + 0.008
    cost = match[seg] + noise + LIGHT_WEIGHT * (flat[:, None] - v[None, :, 0]) ** 2
    if part.any():
        # No stair or slab comes close to this colour (blue, bright green): use the best full-or-empty fit instead.
        clash = part & (cost[:, can_shape].min(1) > cost.min(1) + 0.012)
        piece[tuple(at[clash].T)] = plain[tuple(at[clash].T)]
        part &= ~clash
        cost[part[:, None] & ~can_shape[None]] += 10.0
        # A material that is often shaped (a roof, a trim) uses one block family for its full blocks too.
        often = np.bincount(seg, part, minlength=k) / np.bincount(seg)
        cost[:, ~can_shape] += np.clip(0.06 * often, 0, 0.012)[seg, None]

    # Drop blocks that are hardly needed. Every shaped block must keep a shapeable material.
    groups = seg * 2 + part
    _, groups = np.unique(groups * 12 + np.clip((flat * 12).astype(int), 0, 11), return_inverse=True)
    size_of = np.bincount(groups)
    table = np.stack([np.bincount(groups, cost[:, j], minlength=len(size_of)) for j in range(len(allowed))], 1) / size_of[:, None]
    active = list(np.unique(table.argmin(1)))
    importance = np.sqrt(size_of)
    while len(active) > 2:
        m = table[:, active]
        order = np.argsort(m, 1)
        row = np.arange(len(m))
        extra = (m[row, order[:, 1]] - m[row, order[:, 0]]) * importance
        loss = np.bincount(order[:, 0], extra, minlength=len(active))
        j = int(loss.argmin())
        if len(active) <= materials and loss[j] > 3e-4 * np.sqrt(len(c)):
            break
        active.pop(j)
    active = np.array(active)
    unary = cost[:, active]

    # Neighbours of the same colour pull lightly towards the same block, which removes speckle but keeps lines.
    d = (np.c_[flat, ab][:, None] - np.c_[flat, ab][nb]) * np.array([0.8, 1.5, 1.5])
    pull = np.exp(-(d**2).sum(-1) / (2 * 0.04**2)) * nb_ok / np.maximum(nb_ok.sum(1), 1)[:, None]
    label = unary.argmin(1)
    for it in range(8):
        vote = np.stack([(pull * (label[nb] == j)).sum(1) for j in range(len(active))], 1)
        new = (unary - 0.012 * vote).argmin(1)
        label = np.where((np.arange(len(label)) + it) % 2 == 0, new, label)

    grid = np.zeros(n_cells, dtype=np.uint8)
    grid[vox] = allowed[active[label]]
    grid = np.where(piece > 0, grid.reshape(dims), 0).astype(np.uint8)
    colour = np.zeros((n_cells, 3))
    colour[vox] = oklab_to_srgb(shown)
    colour = colour.reshape(*dims, 3)
    box = tuple(slice(a, b) for a, b in zip(at.min(0), at.max(0) + 1))
    return {
        "grid": grid[box], "piece": piece[box], "colour": colour[box],
        "lattice": (origin - 0.5 + at.min(0) / scale, scale),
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
    res = gaussians_to_blocks(xyz, rgb, op, names, vrgb, size=size, ref=ref, allow_blocks=allow_blocks, shaped=enable_smoothing)
    ids, piece = res["grid"], res["piece"]
    occ = ids > 0

    lights = np.zeros(ids.shape, dtype=np.int8)
    if enable_emissive:
        cool = allow_blocks is None or bool(allow_blocks & {"blue_ice", "packed_ice", "light_blue_concrete", "prismarine"})
        lights = _detect_emissive_voxels(occ, res["colour"], res["colour"], allow_cool=cool)
        lights[piece != FULL] = 0
        # A light has to stand out from darker surroundings; pale trim and gold ornaments do not glow.
        light = np.where(occ, srgb_to_oklab(res["colour"])[..., 0], 0.0)
        around = ndimage.uniform_filter(light, 7) / np.maximum(ndimage.uniform_filter(occ.astype(float), 7), 1e-4)
        lights[around > 0.62] = 0
        budget = int(max_light_share * occ.sum())
        if (lights > 0).sum() > budget:
            lab = srgb_to_oklab(res["colour"])
            glow = np.where(lights > 0, lab[..., 0] + np.hypot(lab[..., 1], lab[..., 2]), -1.0)
            lights[glow < np.partition(glow.ravel(), -budget - 1)[-budget - 1]] = 0

    # One palette entry per (block, piece) pair in use.
    key = ids.astype(np.int32) * len(PIECES) + piece
    key[lights > 0] = -lights[lights > 0].astype(np.int32)
    key[~occ] = 0
    used = np.unique(key[key != 0])
    palette = ["minecraft:air"]
    for code in used:
        if code < 0:
            palette.append(EMISSIVE[-int(code)])
            continue
        name, shape = names[code // len(PIECES)], PIECES[code % len(PIECES)]
        if shape != "full":
            stairs, slab = MATERIAL_SHAPES[name.split(":")[1]]
            name = (stairs if shape.startswith("stairs") else slab) + shape[shape.index("["):]
        palette.append(name)
    states = np.where(key != 0, np.searchsorted(used, key) + 1, 0).astype(np.uint16)

    raw = encode_qbin(states, palette)
    return raw, states, palette, {
        "dims": [int(states.shape[2]), int(states.shape[0]), int(states.shape[1])],
        "blocks": int(occ.sum()), "palette_size": len(palette) - 1, "base_materials": len(np.unique(ids[occ])),
        "lights": int((lights > 0).sum()), "stairs": int((piece > 3).sum()),
        "slabs": int(((piece == 2) | (piece == 3)).sum()), "qbin_bytes": len(raw),
    }
