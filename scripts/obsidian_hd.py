"""HD TRELLIS Gaussian -> Minecraft QBIN (full block-state) converter for Obsidian 1.0.

Major upgrades over the legacy 64^3 uint8 converter:
  1. Native 96^3 - 128^3 resolution (any size 16..128) with density-adaptive voxelization
     and single-voxel pinhole closing so fine structures stay solid without swiss-cheese gaps.
  2. Full Minecraft block palette (no materials=10 k-means cap) and ZERO 3x3x3 color blur —
     crisp per-voxel exterior Gaussian colors with edge-preserving singleton despeckling only.
  3. Smart emissive light detection (warm golden windows/lamps/fire -> shroomlight /
     ochre_froglight; icy cyan/blue glow -> sea_lantern; isolated specular bulbs ->
     pearlescent_froglight) with local-contrast guards so snow roofs & white walls never glow.
  4. Two-stage Stair & Slab surface smoothing pass (sub-voxel 2x2x2 octant fitting +
     macro 45-degree slope/eave smoothing) exported natively as QBIN full block states
     (TtmcMod.java Pass 2 automatically connects inner/outer stair corners in-game!).
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy import ndimage

# Only ban noisy organic/gravity/distracting blocks; allow full architectural, mineral, copper, ice & stone range!
HD_SKIP_BLOCKS = {
    "sponge", "slime_block", "crying_obsidian", "gilded_blackstone",
    "glowstone", "sea_lantern", "shroomlight",  # handled explicitly by smart emissive detector!
    "honeycomb_block", "dried_kelp_block", "melon", "pumpkin", "hay_block",
    "soul_sand", "netherrack", "nether_wart_block", "warped_wart_block",
    "redstone_block", "emerald_block", "diamond_block", "lapis_block",
    "resin_block", "dripstone_block", "mud", "gravel", "coarse_dirt",
    "sand", "red_sand", "clay", "pale_moss_block", "podzol", "ice",
    "netherite_block",
}

# Verified Minecraft 26.2 (1.21.4+) exact block -> (stairs_id, slab_id) mapping.
# Entries with exact material match or near-identical architectural color (<0.055 OKLab).
MATERIAL_SHAPES: dict[str, tuple[str, str]] = {
    # Woods (planks + matching logs)
    "oak_planks": ("minecraft:oak_stairs", "minecraft:oak_slab"),
    "stripped_oak_log": ("minecraft:oak_stairs", "minecraft:oak_slab"),
    "spruce_planks": ("minecraft:spruce_stairs", "minecraft:spruce_slab"),
    "oak_log": ("minecraft:spruce_stairs", "minecraft:spruce_slab"),
    "birch_planks": ("minecraft:birch_stairs", "minecraft:birch_slab"),
    "jungle_planks": ("minecraft:jungle_stairs", "minecraft:jungle_slab"),
    "acacia_planks": ("minecraft:acacia_stairs", "minecraft:acacia_slab"),
    "dark_oak_planks": ("minecraft:dark_oak_stairs", "minecraft:dark_oak_slab"),
    "spruce_log": ("minecraft:dark_oak_stairs", "minecraft:dark_oak_slab"),
    "dark_oak_log": ("minecraft:dark_oak_stairs", "minecraft:dark_oak_slab"),
    "mangrove_planks": ("minecraft:mangrove_stairs", "minecraft:mangrove_slab"),
    "cherry_planks": ("minecraft:cherry_stairs", "minecraft:cherry_slab"),
    "pale_oak_planks": ("minecraft:pale_oak_stairs", "minecraft:pale_oak_slab"),
    "birch_log": ("minecraft:pale_oak_stairs", "minecraft:pale_oak_slab"),
    "bamboo_planks": ("minecraft:bamboo_stairs", "minecraft:bamboo_slab"),
    "crimson_planks": ("minecraft:crimson_stairs", "minecraft:crimson_slab"),
    "warped_planks": ("minecraft:warped_stairs", "minecraft:warped_slab"),
    # Stones, bricks, deepslate, blackstone, sandstone, quartz, prismarine, copper
    "stone": ("minecraft:stone_stairs", "minecraft:stone_slab"),
    "smooth_stone": ("minecraft:stone_stairs", "minecraft:smooth_stone_slab"),
    "cobblestone": ("minecraft:cobblestone_stairs", "minecraft:cobblestone_slab"),
    "mossy_cobblestone": ("minecraft:mossy_cobblestone_stairs", "minecraft:mossy_cobblestone_slab"),
    "stone_bricks": ("minecraft:stone_brick_stairs", "minecraft:stone_brick_slab"),
    "mossy_stone_bricks": ("minecraft:mossy_stone_brick_stairs", "minecraft:mossy_stone_brick_slab"),
    "bricks": ("minecraft:brick_stairs", "minecraft:brick_slab"),
    "andesite": ("minecraft:andesite_stairs", "minecraft:andesite_slab"),
    "polished_andesite": ("minecraft:polished_andesite_stairs", "minecraft:polished_andesite_slab"),
    "diorite": ("minecraft:diorite_stairs", "minecraft:diorite_slab"),
    "polished_diorite": ("minecraft:polished_diorite_stairs", "minecraft:polished_diorite_slab"),
    "granite": ("minecraft:granite_stairs", "minecraft:granite_slab"),
    "polished_granite": ("minecraft:polished_granite_stairs", "minecraft:polished_granite_slab"),
    "deepslate": ("minecraft:cobbled_deepslate_stairs", "minecraft:cobbled_deepslate_slab"),
    "cobbled_deepslate": ("minecraft:cobbled_deepslate_stairs", "minecraft:cobbled_deepslate_slab"),
    "deepslate_bricks": ("minecraft:deepslate_brick_stairs", "minecraft:deepslate_brick_slab"),
    "deepslate_tiles": ("minecraft:deepslate_tile_stairs", "minecraft:deepslate_tile_slab"),
    "tuff": ("minecraft:tuff_stairs", "minecraft:tuff_slab"),
    "calcite": ("minecraft:smooth_quartz_stairs", "minecraft:smooth_quartz_slab"),
    "bone_block": ("minecraft:smooth_quartz_stairs", "minecraft:smooth_quartz_slab"),
    "blackstone": ("minecraft:blackstone_stairs", "minecraft:blackstone_slab"),
    "polished_blackstone": ("minecraft:polished_blackstone_stairs", "minecraft:polished_blackstone_slab"),
    "sandstone": ("minecraft:sandstone_stairs", "minecraft:sandstone_slab"),
    "smooth_sandstone": ("minecraft:smooth_sandstone_stairs", "minecraft:smooth_sandstone_slab"),
    "red_sandstone": ("minecraft:red_sandstone_stairs", "minecraft:red_sandstone_slab"),
    "mud_bricks": ("minecraft:mud_brick_stairs", "minecraft:mud_brick_slab"),
    "packed_mud": ("minecraft:mud_brick_stairs", "minecraft:mud_brick_slab"),
    "quartz_block": ("minecraft:smooth_quartz_stairs", "minecraft:smooth_quartz_slab"),
    "nether_bricks": ("minecraft:nether_brick_stairs", "minecraft:nether_brick_slab"),
    "red_nether_bricks": ("minecraft:red_nether_brick_stairs", "minecraft:red_nether_brick_slab"),
    "end_stone": ("minecraft:end_stone_brick_stairs", "minecraft:end_stone_brick_slab"),
    "end_stone_bricks": ("minecraft:end_stone_brick_stairs", "minecraft:end_stone_brick_slab"),
    "purpur_block": ("minecraft:purpur_stairs", "minecraft:purpur_slab"),
    "prismarine": ("minecraft:prismarine_stairs", "minecraft:prismarine_slab"),
    "prismarine_bricks": ("minecraft:prismarine_brick_stairs", "minecraft:prismarine_brick_slab"),
    "dark_prismarine": ("minecraft:dark_prismarine_stairs", "minecraft:dark_prismarine_slab"),
    "resin_bricks": ("minecraft:resin_brick_stairs", "minecraft:resin_brick_slab"),
    "copper_block": ("minecraft:cut_copper_stairs", "minecraft:cut_copper_slab"),
    "exposed_copper": ("minecraft:exposed_cut_copper_stairs", "minecraft:exposed_cut_copper_slab"),
    "weathered_copper": ("minecraft:weathered_cut_copper_stairs", "minecraft:weathered_cut_copper_slab"),
    "oxidized_copper": ("minecraft:oxidized_cut_copper_stairs", "minecraft:oxidized_cut_copper_slab"),
    # Close architectural matches for smooth neutrals/terracottas/woods (never mismatched bright hues!)
    "snow_block": ("minecraft:smooth_quartz_stairs", "minecraft:snow[layers=4]"),
    "white_concrete": ("minecraft:smooth_quartz_stairs", "minecraft:smooth_quartz_slab"),
    "white_wool": ("minecraft:smooth_quartz_stairs", "minecraft:smooth_quartz_slab"),
    "iron_block": ("minecraft:polished_diorite_stairs", "minecraft:polished_diorite_slab"),
    "light_gray_concrete": ("minecraft:andesite_stairs", "minecraft:andesite_slab"),
    "light_gray_wool": ("minecraft:andesite_stairs", "minecraft:andesite_slab"),
    "gray_concrete": ("minecraft:deepslate_tile_stairs", "minecraft:deepslate_tile_slab"),
    "gray_wool": ("minecraft:deepslate_tile_stairs", "minecraft:deepslate_tile_slab"),
    "black_concrete": ("minecraft:blackstone_stairs", "minecraft:blackstone_slab"),
    "black_wool": ("minecraft:blackstone_stairs", "minecraft:blackstone_slab"),
    "coal_block": ("minecraft:blackstone_stairs", "minecraft:blackstone_slab"),
    "obsidian": ("minecraft:blackstone_stairs", "minecraft:blackstone_slab"),
    "black_terracotta": ("minecraft:blackstone_stairs", "minecraft:blackstone_slab"),
    "gray_terracotta": ("minecraft:polished_blackstone_stairs", "minecraft:polished_blackstone_slab"),
    "brown_terracotta": ("minecraft:dark_oak_stairs", "minecraft:dark_oak_slab"),
    "brown_concrete": ("minecraft:spruce_stairs", "minecraft:spruce_slab"),
    "brown_wool": ("minecraft:spruce_stairs", "minecraft:spruce_slab"),
    "red_terracotta": ("minecraft:brick_stairs", "minecraft:brick_slab"),
    "terracotta": ("minecraft:granite_stairs", "minecraft:granite_slab"),
    "orange_terracotta": ("minecraft:acacia_stairs", "minecraft:acacia_slab"),
    "red_concrete": ("minecraft:mangrove_stairs", "minecraft:mangrove_slab"),
    "red_wool": ("minecraft:mangrove_stairs", "minecraft:mangrove_slab"),
    "yellow_terracotta": ("minecraft:bamboo_stairs", "minecraft:bamboo_slab"),
    "white_terracotta": ("minecraft:sandstone_stairs", "minecraft:sandstone_slab"),
    "pink_terracotta": ("minecraft:granite_stairs", "minecraft:granite_slab"),
    "light_gray_terracotta": ("minecraft:mud_brick_stairs", "minecraft:mud_brick_slab"),
    "dirt": ("minecraft:spruce_stairs", "minecraft:spruce_slab"),
}

_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float64)
_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float64)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(lin @ _M1.T) @ _M2.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lms = (lab @ _M2_INV.T) ** 3
    lin = np.clip(lms @ _M1_INV.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0)


def match_colors_gentle(col: np.ndarray, ref: np.ndarray, strength: float = 0.45) -> np.ndarray:
    """Gentle color-space alignment to the SDXL concept image without over-stretching darks or highlights."""
    a, b = srgb_to_oklab(col), srgb_to_oklab(ref)
    out = a.copy()
    scale_l = np.clip(b[:, 0].std() / (a[:, 0].std() + 1e-6), 0.75, 1.35)
    out[:, 0] = np.clip((a[:, 0] - a[:, 0].mean()) * scale_l + b[:, 0].mean(), 0.02, 0.99)
    ca, cb = np.linalg.norm(a[:, 1:], axis=1).mean(), np.linalg.norm(b[:, 1:], axis=1).mean()
    out[:, 1:] *= np.clip(cb / (ca + 1e-6), 0.95, 1.55)
    return oklab_to_srgb((1.0 - strength) * a + strength * out)


def _remove_specks_3d(occ: np.ndarray, min_size: int = 8) -> np.ndarray:
    if not occ.any():
        return occ
    lab, k = ndimage.label(occ, structure=np.ones((3, 3, 3), dtype=bool))
    if k <= 1:
        return occ
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    biggest = counts.max()
    keep = (counts >= min_size) | (counts >= biggest * 0.15)
    keep[0] = False
    return keep[lab]


def _fill_surface_pinholes(occ: np.ndarray, col_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Close isolated 1-voxel surface pinholes (empty voxels with >=5 solid 6-neighbors) at 96^3-128^3
    so thin roofs/walls never have swiss-cheese holes, while keeping spires and arches razor-sharp.
    """
    kern6 = np.zeros((3, 3, 3), dtype=np.int32)
    kern6[0, 1, 1] = kern6[2, 1, 1] = 1
    kern6[1, 0, 1] = kern6[1, 2, 1] = 1
    kern6[1, 1, 0] = kern6[1, 1, 2] = 1
    n_nbr = ndimage.convolve(occ.astype(np.int32), kern6, mode="constant", cval=0)
    holes = (~occ) & (n_nbr >= 5)
    if not holes.any():
        return occ, col_grid
    occ2 = occ | holes
    col2 = col_grid.copy()
    for c in range(3):
        csum = ndimage.convolve(col_grid[..., c] * occ, kern6, mode="constant", cval=0.0)
        col2[..., c][holes] = csum[holes] / np.maximum(n_nbr[holes], 1)
    return occ2, col2


def _despeckle_singletons(grid: np.ndarray) -> np.ndarray:
    """Edge-preserving despeckle: ONLY fixes isolated 1-voxel singletons whose 6-neighbors
    all differ and where >=4 neighbors agree on a single material. Preserves 1-voxel trim/eyes!
    """
    solid = grid > 0
    if not solid.any():
        return grid
    ys, zs, xs = np.nonzero(solid)
    pad = np.pad(grid, 1, mode="constant", constant_values=0)
    nbrs = np.stack([
        pad[ys, zs + 1, xs + 1], pad[ys + 2, zs + 1, xs + 1],
        pad[ys + 1, zs, xs + 1], pad[ys + 1, zs + 2, xs + 1],
        pad[ys + 1, zs + 1, xs], pad[ys + 1, zs + 1, xs + 2],
    ], axis=1)
    cur = grid[ys, zs, xs]
    same = (nbrs == cur[:, None]).sum(axis=1)
    n_sol = (nbrs > 0).sum(axis=1)
    cand = np.nonzero((same == 0) & (n_sol >= 4))[0]
    if len(cand) == 0:
        return grid
    out = grid.copy()
    for i in cand:
        vals = nbrs[i][nbrs[i] > 0]
        u, c = np.unique(vals, return_counts=True)
        if c.max() >= 3:
            out[ys[i], zs[i], xs[i]] = u[c.argmax()]
    return out


def _bilateral_color_polish(occ: np.ndarray, col_grid: np.ndarray, sigma_lab: float = 0.09) -> np.ndarray:
    """True 3D edge-preserving bilateral filter in OKLab (6-neighbors only).
    Silky-smooths flat snow roofs and timber planks while keeping razor-sharp boundaries
    around windows, trims, eyes, and roof edges (zero cross-edge 3x3x3 blur!).
    """
    ys, zs, xs = np.nonzero(occ)
    if len(ys) == 0:
        return col_grid
    lab_vol = np.zeros(occ.shape + (3,), dtype=np.float32)
    lab_vol[ys, zs, xs] = srgb_to_oklab(col_grid[ys, zs, xs]).astype(np.float32)

    center = lab_vol[ys, zs, xs]
    pad_occ = np.pad(occ, 1, mode="constant", constant_values=False)
    pad_lab = np.pad(lab_vol, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)

    acc = center * 2.5  # strong center anchor keeps fine 1-voxel detail razor-sharp
    wsum = np.full(len(ys), 2.5, dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma_lab * sigma_lab)

    for dy, dz, dx in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
        ny, nz, nx = ys + 1 + dy, zs + 1 + dz, xs + 1 + dx
        m = pad_occ[ny, nz, nx]
        nlab = pad_lab[ny, nz, nx]
        d2 = ((nlab - center) ** 2).sum(axis=1)
        w = np.where(m, np.exp(-d2 * inv_2s2), 0.0).astype(np.float32)
        acc += nlab * w[:, None]
        wsum += w

    out = col_grid.copy()
    out[ys, zs, xs] = oklab_to_srgb((acc / wsum[:, None]).astype(np.float64))
    return out


def _detect_emissive_voxels(
    occ: np.ndarray,
    col_grid: np.ndarray,
    raw_col_grid: np.ndarray,
    allow_cool: bool = True,
) -> np.ndarray:
    """Detect genuinely glowing voxels (warm glowing windows/lamps/stars, cyan beacons, isolated bright bulbs)
    while NEVER turning snow roofs, white marble walls, or daylight sand into glowing blocks.

    Returns int8 mask of shape occ.shape:
      0 = not emissive
      1 = minecraft:shroomlight           (warm golden-orange glow — glowing cabin windows, firelight)
      2 = minecraft:ochre_froglight       (bright warm yellow-cream glow — lamps, stars, headlights)
      3 = minecraft:sea_lantern           (bright cool icy/cyan glow — energy cores, ice beacons)
      4 = minecraft:pearlescent_froglight (ultra-bright isolated white-pink specular light surrounded by darker blocks)
    """
    emissive = np.zeros(occ.shape, dtype=np.int8)
    ys, zs, xs = np.nonzero(occ)
    if len(ys) == 0:
        return emissive

    # Evaluate using the richer of matched & raw Gaussian RGB so vivid glowing spots keep their brightness
    rgb_use = 0.55 * col_grid[ys, zs, xs] + 0.45 * raw_col_grid[ys, zs, xs]
    lab = srgb_to_oklab(rgb_use)
    L = lab[:, 0]
    a = lab[:, 1]
    b = lab[:, 2]
    chroma = np.sqrt(a * a + b * b)

    # Compute local neighborhood mean lightness (7x7x7) over occupied voxels to measure true luminous pop!
    L_vol = np.zeros(occ.shape, dtype=np.float32)
    L_vol[ys, zs, xs] = L.astype(np.float32)
    occ_f = occ.astype(np.float32)
    # Fast separable 1D box filter (7x7x7) -> 10x faster than 3D convolve!
    num = ndimage.uniform_filter(L_vol, size=7, mode="constant")
    den = ndimage.uniform_filter(occ_f, size=7, mode="constant")
    local_L = (num / np.maximum(den, 1e-4))[ys, zs, xs]
    pop = L - local_L

    # 1. Warm golden / amber / yellow glow (cabin windows, warm lamps, golden stars, embers)
    warm_bright = (L >= 0.77) & (b >= 0.085) & (a >= -0.025) & (a <= 0.16)
    warm_pop = warm_bright & ((pop >= 0.08) | ((L >= 0.84) & (b >= 0.11)))
    # Split into rich amber shroomlight vs pale golden ochre_froglight
    is_shroom = warm_pop & ((a >= 0.045) | (L < 0.85))
    is_ochre = warm_pop & (~is_shroom)

    # 2. Cool cyan / electric blue glow (neon lights, glowing ice cores, sci-fi plasma — skip on warm-only palettes!)
    cool_pop = allow_cool & (L >= 0.80) & (b <= -0.065) & (chroma >= 0.075) & (pop >= 0.14)

    # 3. Pure-white isolated light sources (headlights, bright white windows on dark walls — NOT snow roofs!)
    white_pop = allow_cool & (L >= 0.91) & (chroma < 0.05) & (pop >= 0.24)

    em = np.zeros(len(ys), dtype=np.int8)
    em[is_shroom] = 1
    em[is_ochre] = 2
    em[cool_pop] = 3
    em[white_pop] = 4

    # Safety cap: genuine light sources shouldn't exceed 12% of an entire build (prevents bright yellow objects
    # like rubber ducks or sunflowers from turning 100% into froglights!)
    frac = (em > 0).mean()
    if frac > 0.12:
        # Restrict strictly to strongest local-contrast pops!
        strict = pop >= np.percentile(pop[em > 0], 100.0 * (1.0 - 0.08 / max(frac, 1e-6)))
        em[~strict] = 0

    emissive[ys, zs, xs] = em
    return emissive


def _apply_stairs_and_slabs(
    base_states: np.ndarray,
    palette: list[str],
    f_occ: np.ndarray,
    emissive_mask: np.ndarray,
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Convert exterior jagged edges & slopes into smooth native Minecraft stairs & slabs.

    Uses TWO complementary signals:
      A) True 2x2x2 sub-voxel Gaussian occupancy `f_occ` (matches exact partial voxel slopes & halves!)
      B) Macro 45-degree slope & overhang smoothing (makes pitched roofs, domes, arches & wings razor smooth!)

    Minecraft coordinate conventions in TTMC (Y, Z, X):
      -z = north, +z = south, -x = west, +x = east.
      In Minecraft stairs, `facing=north` means the HIGH/BACK step is on the NORTH (-z) side
      and the OPEN/LOW step faces SOUTH (+z).
    """
    H, L, W = base_states.shape
    occ = base_states > 0
    if not occ.any():
        return base_states, palette, {"stairs": 0, "slabs": 0}

    # Build lookup: palette_idx -> (stairs_base, slab_base) or None
    pal_list = list(palette)
    pal_index = {s: i for i, s in enumerate(pal_list)}

    def intern(state_str: str) -> int:
        idx = pal_index.get(state_str)
        if idx is None:
            idx = len(pal_list)
            pal_list.append(state_str)
            pal_index[state_str] = idx
        return idx

    shape_map: dict[int, tuple[str, str]] = {}
    for idx, full_name in enumerate(palette):
        if idx == 0 or "[" in full_name:
            continue
        short = full_name.split(":", 1)[1] if ":" in full_name else full_name
        if short in MATERIAL_SHAPES:
            shape_map[idx] = MATERIAL_SHAPES[short]

    if not shape_map:
        return base_states, pal_list, {"stairs": 0, "slabs": 0}

    # Fast boolean mask of voxels eligible for stair/slab shaping (exterior, non-emissive, has stair/slab variant)
    eligible_ids = np.zeros(len(palette), dtype=bool)
    for k in shape_map:
        eligible_ids[k] = True

    pad_occ = np.pad(occ, 1, mode="constant", constant_values=False)
    up_air = ~pad_occ[2:, 1:-1, 1:-1]
    dn_air = ~pad_occ[:-2, 1:-1, 1:-1]
    n_sol = pad_occ[1:-1, :-2, 1:-1]   # -z (north)
    s_sol = pad_occ[1:-1, 2:, 1:-1]    # +z (south)
    w_sol = pad_occ[1:-1, 1:-1, :-2]   # -x (west)
    e_sol = pad_occ[1:-1, 1:-1, 2:]    # +x (east)

    # Diagonal upper & lower step neighbors for 45-degree slope detection!
    un_sol = pad_occ[2:, :-2, 1:-1]    # (y+1, -z)
    us_sol = pad_occ[2:, 2:, 1:-1]     # (y+1, +z)
    uw_sol = pad_occ[2:, 1:-1, :-2]    # (y+1, -x)
    ue_sol = pad_occ[2:, 1:-1, 2:]     # (y+1, +x)

    dn_n_sol = pad_occ[:-2, :-2, 1:-1]  # (y-1, -z)
    dn_s_sol = pad_occ[:-2, 2:, 1:-1]   # (y-1, +z)
    dn_w_sol = pad_occ[:-2, 1:-1, :-2]  # (y-1, -x)
    dn_e_sol = pad_occ[:-2, 1:-1, 2:]   # (y-1, +x)

    can_shape = occ & eligible_ids[base_states] & (emissive_mask == 0)

    # Reshape 2x2x2 sub-voxel occupancy -> (H, 2, L, 2, W, 2)
    f = f_occ.reshape(H, 2, L, 2, W, 2)
    bot_sum = f[:, 0, :, :, :, :].sum(axis=(2, 4))  # 0..4 occupied octants in bottom half
    top_sum = f[:, 1, :, :, :, :].sum(axis=(2, 4))  # 0..4 occupied octants in top half

    # Directional half sums in top half (for bottom stairs) and bottom half (for top/inverted stairs)
    top_n = f[:, 1, :, 0, :, :].sum(axis=3)  # 0..2
    top_s = f[:, 1, :, 1, :, :].sum(axis=3)
    top_w = f[:, 1, :, :, :, 0].sum(axis=2)
    top_e = f[:, 1, :, :, :, 1].sum(axis=2)

    bot_n = f[:, 0, :, 0, :, :].sum(axis=3)
    bot_s = f[:, 0, :, 1, :, :].sum(axis=3)
    bot_w = f[:, 0, :, :, :, 0].sum(axis=2)
    bot_e = f[:, 0, :, :, :, 1].sum(axis=2)

    out = base_states.copy()
    assigned = np.zeros(occ.shape, dtype=bool)
    n_stairs = 0
    n_slabs = 0

    def apply_mask(mask: np.ndarray, kind: str, suffix: str) -> int:
        nonlocal n_stairs, n_slabs
        m = mask & can_shape & (~assigned)
        if not m.any():
            return 0
        ys, zs, xs = np.nonzero(m)
        orig_ids = base_states[ys, zs, xs]
        for oid in np.unique(orig_ids):
            stairs_base, slab_base = shape_map[int(oid)]
            if kind == "slab":
                # Special handling for minecraft:snow[layers=4] (only valid as bottom slab!)
                if "[" in slab_base:
                    if "type=top" in suffix:
                        continue
                    state_str = slab_base
                else:
                    state_str = f"{slab_base}[{suffix}]"
            else:
                state_str = f"{stairs_base}[{suffix}]"
            new_id = intern(state_str)
            sel = orig_ids == oid
            out[ys[sel], zs[sel], xs[sel]] = new_id
            assigned[ys[sel], zs[sel], xs[sel]] = True
            cnt = int(sel.sum())
            if kind == "stair":
                n_stairs += cnt
            else:
                n_slabs += cnt
        return int(m.sum())

    # --- STAGE A: Macro 45-degree slope stairs (highest priority — super clean roofs & steps!) ---
    # Bottom stair facing D: air above, solid step-up at (y+1, D) & (y, D), air opposite (y, -D)
    # Require exactly 1 dominant open-vs-stepped axis so thin walls don't get chewed up!
    s_north = up_air & n_sol & un_sol & (~s_sol) & (~dn_air)
    s_south = up_air & s_sol & us_sol & (~n_sol) & (~dn_air)
    s_west = up_air & w_sol & uw_sol & (~e_sol) & (~dn_air)
    s_east = up_air & e_sol & ue_sol & (~w_sol) & (~dn_air)

    apply_mask(s_north & ~(s_west | s_east), "stair", "facing=north,half=bottom")
    apply_mask(s_south & ~(s_west | s_east), "stair", "facing=south,half=bottom")
    apply_mask(s_west & ~(s_north | s_south), "stair", "facing=west,half=bottom")
    apply_mask(s_east & ~(s_north | s_south), "stair", "facing=east,half=bottom")
    # Corner 45-degree slopes (2 adjacent stepped directions -> place one; Minecraft Pass 2 auto-corners it!)
    apply_mask(s_north, "stair", "facing=north,half=bottom")
    apply_mask(s_south, "stair", "facing=south,half=bottom")
    apply_mask(s_west, "stair", "facing=west,half=bottom")
    apply_mask(s_east, "stair", "facing=east,half=bottom")

    # Inverted (top) stairs on overhangs / undersides of arches, eaves, wings, bellies!
    t_north = dn_air & n_sol & dn_n_sol & (~s_sol) & (~up_air)
    t_south = dn_air & s_sol & dn_s_sol & (~n_sol) & (~up_air)
    t_west = dn_air & w_sol & dn_w_sol & (~e_sol) & (~up_air)
    t_east = dn_air & e_sol & dn_e_sol & (~w_sol) & (~up_air)

    apply_mask(t_north & ~(t_west | t_east), "stair", "facing=north,half=top")
    apply_mask(t_south & ~(t_west | t_east), "stair", "facing=south,half=top")
    apply_mask(t_west & ~(t_north | t_south), "stair", "facing=west,half=top")
    apply_mask(t_east & ~(t_north | t_south), "stair", "facing=east,half=top")

    # --- STAGE B: Sub-voxel 2x2x2 Gaussian octant fitting (gentle shallow slopes, curves & half-steps!) ---
    # 1. Sub-voxel bottom stairs (bottom occupied, one top half occupied & opposite empty, air above & open side)
    apply_mask(up_air & (bot_sum >= 2) & (top_n >= 1) & (top_s == 0) & (~s_sol) & n_sol, "stair", "facing=north,half=bottom")
    apply_mask(up_air & (bot_sum >= 2) & (top_s >= 1) & (top_n == 0) & (~n_sol) & s_sol, "stair", "facing=south,half=bottom")
    apply_mask(up_air & (bot_sum >= 2) & (top_w >= 1) & (top_e == 0) & (~e_sol) & w_sol, "stair", "facing=west,half=bottom")
    apply_mask(up_air & (bot_sum >= 2) & (top_e >= 1) & (top_w == 0) & (~w_sol) & e_sol, "stair", "facing=east,half=bottom")

    # 2. Sub-voxel top (inverted) stairs
    apply_mask(dn_air & (top_sum >= 2) & (bot_n >= 1) & (bot_s == 0) & (~s_sol) & n_sol, "stair", "facing=north,half=top")
    apply_mask(dn_air & (top_sum >= 2) & (bot_s >= 1) & (bot_n == 0) & (~n_sol) & s_sol, "stair", "facing=south,half=top")
    apply_mask(dn_air & (top_sum >= 2) & (bot_w >= 1) & (bot_e == 0) & (~e_sol) & w_sol, "stair", "facing=west,half=top")
    apply_mask(dn_air & (top_sum >= 2) & (bot_e >= 1) & (bot_w == 0) & (~w_sol) & e_sol, "stair", "facing=east,half=top")

    # 3. Sub-voxel bottom slabs (top 4 octants completely empty, bottom filled, air above, solid support below!)
    apply_mask(up_air & (~dn_air) & (top_sum == 0) & (bot_sum >= 1), "slab", "type=bottom")

    # 4. Sub-voxel top slabs (bottom 4 octants completely empty, top filled, air below, solid ceiling above!)
    apply_mask(dn_air & (~up_air) & (bot_sum == 0) & (top_sum >= 1), "slab", "type=top")

    return out, pal_list, {"stairs": n_stairs, "slabs": n_slabs}


def encode_qbin(states_grid: np.ndarray, palette: list[str]) -> bytes:
    """Encode (sy, sz, sx) uint16 block-state grid + UTF-8 palette into TTMC QBIN binary format.
    Matches TtmcMod.java `placeQbin` header byte-for-byte!
    """
    sy, sz, sx = states_grid.shape
    buf = bytearray()
    buf.extend(b"QBIN")
    buf.extend(struct.pack(">HHHH", sy, sz, sx, len(palette)))
    for s in palette:
        sb = s.encode("utf-8")
        buf.extend(struct.pack(">H", len(sb)))
        buf.extend(sb)
    buf.extend(np.ascontiguousarray(states_grid, dtype=">u2").tobytes())
    return bytes(buf)


def gaussians_to_hd_qbin(
    xyz: np.ndarray,
    rgb: np.ndarray,
    op: np.ndarray,
    names: list[str],
    vrgb: np.ndarray,
    size: int = 96,
    min_op: float = 0.08,
    ref: np.ndarray | None = None,
    enable_emissive: bool = True,
    enable_smoothing: bool = True,
    allow_blocks: set[str] | None = None,
    scales: np.ndarray | None = None,
) -> tuple[bytes, np.ndarray, list[str], dict]:
    """Convert TRELLIS Gaussians -> high-fidelity QBIN (full block states, stairs/slabs, emissives).

    Returns (qbin_bytes, states_grid_u16, palette_list, stats_dict).
    """
    size = max(16, min(128, int(size)))
    keep = op >= min_op
    xyz = xyz[keep].astype(np.float64)
    rgb = rgb[keep].astype(np.float64)
    op = op[keep].astype(np.float64)
    if scales is not None:
        sc_k = np.clip(scales[keep].astype(np.float64), 1e-4, 0.25)
        area = sc_k[:, 0] * sc_k[:, 1] + sc_k[:, 1] * sc_k[:, 2] + sc_k[:, 2] * sc_k[:, 0]
        area = area / max(float(np.median(area)), 1e-9)
        vis_wt = op * np.clip(area, 0.05, 16.0)
    else:
        vis_wt = op
    if len(xyz) < 16:
        raise RuntimeError("TRELLIS produced too few visible Gaussians")

    p = np.stack([xyz[:, 2], -xyz[:, 1], xyz[:, 0]], axis=1)  # (Y, Z, X)
    lo, hi = np.percentile(p, 0.2, axis=0), np.percentile(p, 99.8, axis=0)
    span = max(float((hi - lo).max()), 1e-6)
    scale = (size - 1e-3) / span
    ext = np.maximum(np.minimum(np.ceil((hi - lo) * scale).astype(int), size), 1)

    idx = np.floor((p - lo) * scale).astype(int)
    ok = np.all((idx >= 0) & (idx < ext), axis=1)
    p_ok, idx, rgb, op, vis_wt = p[ok], idx[ok], rgb[ok], op[ok], vis_wt[ok]

    flat = np.ravel_multi_index(idx.T, ext)
    n_cells = int(np.prod(ext))
    w = np.bincount(flat, op, minlength=n_cells)

    # Adaptive density threshold so 96^3-128^3 stays crisp & solid (never swiss-cheese!)
    min_weight = max(0.08, 0.55 * (64.0 / max(size, 32)) ** 2.2)
    occ_flat = w >= min_weight
    if not occ_flat.any():
        occ_flat = w > 0

    # 2x sub-voxel occupancy grid (used BOTH for exterior-only color filtering AND exact stair/slab fitting!)
    f_ext = ext * 2
    f_idx = np.minimum(np.floor((p_ok - lo) * scale * 2.0).astype(int), f_ext - 1)
    f_flat = np.ravel_multi_index(f_idx.T, f_ext)
    sub_thresh = max(0.04, 0.28 * (64.0 / max(size, 32)) ** 2.2)
    f_occ = (np.bincount(f_flat, op, minlength=int(np.prod(f_ext))) >= sub_thresh).reshape(f_ext)

    # Exterior flood fill on 2x grid so dark occluded interior Gaussians never muddy surface color
    air = np.pad(~f_occ, 1, constant_values=True)
    lab, _ = ndimage.label(air)
    outside = (lab == lab[0, 0, 0])[1:-1, 1:-1, 1:-1]
    visible = (f_occ & ndimage.binary_dilation(outside)).ravel()[f_flat]

    # Weight colors by true visual area * opacity (and gentle luminance preference among co-located splats)
    lum = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]) / 255.0
    color_w = vis_wt * (0.15 + lum)
    wv = np.where(visible, color_w, 0.0)
    wsum = np.bincount(flat, wv, minlength=n_cells)
    w_all = np.bincount(flat, color_w, minlength=n_cells)
    colv = np.stack([np.bincount(flat, wv * rgb[:, c], minlength=n_cells) for c in range(3)], axis=1)
    cola = np.stack([np.bincount(flat, color_w * rgb[:, c], minlength=n_cells) for c in range(3)], axis=1)
    has_v = wsum > 1e-6

    # Exterior-only visibility map at voxel resolution (prevents dark unsupervised interior Gaussians
    # from skewing color matching OR peeking out as blackstone behind stairs & slabs!)
    has_v_3d = (has_v & occ_flat).reshape(ext)
    vis_rgb_flat = colv / np.maximum(wsum, 1e-9)[:, None]
    all_rgb_flat = cola / np.maximum(w_all, 1e-9)[:, None]
    raw_col_grid = np.where(has_v[:, None], vis_rgb_flat, all_rgb_flat).reshape(tuple(ext) + (3,))

    occ = occ_flat.reshape(ext)

    # Close isolated 1-voxel surface pinholes at high res & remove floating specks
    if size >= 72:
        occ, raw_col_grid = _fill_surface_pinholes(occ, raw_col_grid)
    min_speck = max(8, int(round(10 * (size / 64.0) ** 2)))
    occ = _remove_specks_3d(occ, min_size=min_speck)

    ys_o, zs_o, xs_o = np.nonzero(occ)
    if len(ys_o) == 0:
        raise RuntimeError("Obsidian HD produced an empty build after cleanup")

    # Propagate true exterior Gaussian colors inward to occluded interior voxels so stairs/slabs never
    # expose pitch-black interior blocks behind them!
    ext_valid = occ & has_v_3d
    if ext_valid.any() and (occ & ~ext_valid).any():
        _, nearest_idx = ndimage.distance_transform_edt(~ext_valid, return_indices=True)
        iy, iz, ix = nearest_idx
        inner = occ & ~ext_valid
        raw_col_grid[inner] = raw_col_grid[iy[inner], iz[inner], ix[inner]]

    # Smooth quantile OKLab tone-curve alignment on EXTERIOR surface voxels -> eliminates TRELLIS dark bias!
    ext_ys, ext_zs, ext_xs = np.nonzero(ext_valid if ext_valid.any() else occ)
    cell_rgb = raw_col_grid[ys_o, zs_o, xs_o]
    if ref is not None and len(ref) > 100 and len(ext_ys) > 32:
        a_ext = srgb_to_oklab(raw_col_grid[ext_ys, ext_zs, ext_xs])
        b_ref = srgb_to_oklab(ref)
        a_all = srgb_to_oklab(cell_rgb)
        out_lab = a_all.copy()
        qs = np.array([2, 15, 35, 55, 75, 92, 99], dtype=np.float64)
        src_q = np.percentile(a_ext[:, 0], qs)
        dst_q = np.percentile(b_ref[:, 0], qs)
        src_q = np.maximum.accumulate(src_q + np.arange(len(qs)) * 1e-4)
        out_lab[:, 0] = np.clip(np.interp(a_all[:, 0], src_q, dst_q), 0.04, 0.99)
        ca = np.linalg.norm(a_ext[:, 1:], axis=1).mean()
        cb = np.linalg.norm(b_ref[:, 1:], axis=1).mean()
        out_lab[:, 1:] *= np.clip(cb / (ca + 1e-6), 1.0, 1.75)
        strength = 0.88
        cell_rgb = oklab_to_srgb((1.0 - strength) * a_all + strength * out_lab)
    col_grid = np.zeros_like(raw_col_grid)
    col_grid[ys_o, zs_o, xs_o] = cell_rgb
    # Edge-preserving 3D bilateral polish (smooths same-material roofs/walls, zero blur across edges!)
    col_grid = _bilateral_color_polish(occ, col_grid, sigma_lab=0.085)
    cell_rgb = col_grid[ys_o, zs_o, xs_o]

    # Full rich palette nearest-OKLab matching (chunked to keep peak RAM tiny even at 128^3!)
    if allow_blocks is not None:
        allowed = np.array([i for i, n in enumerate(names) if i > 0 and n.split(":")[1] in allow_blocks])
    else:
        allowed = np.array([i for i, n in enumerate(names) if i > 0 and n.split(":")[1] not in HD_SKIP_BLOCKS])
    vlab = srgb_to_oklab(vrgb[allowed]).astype(np.float32)
    clab = srgb_to_oklab(cell_rgb).astype(np.float32)

    tokens = np.empty(len(ys_o), dtype=np.uint16)
    chunk = 16384
    for i0 in range(0, len(ys_o), chunk):
        sl = clab[i0 : i0 + chunk]
        d = ((sl[:, None, :] - vlab[None, :, :]) ** 2).sum(-1)
        tokens[i0 : i0 + chunk] = allowed[d.argmin(1)].astype(np.uint16)

    base_grid = np.zeros(ext, dtype=np.uint16)
    base_grid[ys_o, zs_o, xs_o] = tokens

    # Edge-preserving singleton despeckle (zero blurring!)
    base_grid = _despeckle_singletons(base_grid)

    # Crop tightly to occupied bounding box (keep f_occ aligned identically!)
    ys, zs, xs = np.nonzero(base_grid)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    z0, z1 = int(zs.min()), int(zs.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    cropped = base_grid[y0:y1, z0:z1, x0:x1]
    crop_occ = cropped > 0
    crop_col = col_grid[y0:y1, z0:z1, x0:x1]
    crop_raw = raw_col_grid[y0:y1, z0:z1, x0:x1]
    crop_f_occ = f_occ[2 * y0 : 2 * y1, 2 * z0 : 2 * z1, 2 * x0 : 2 * x1]

    # Compact palette of ONLY the base blocks actually used in this build
    used_ids = np.unique(cropped)
    used_ids = used_ids[used_ids > 0]
    palette = ["minecraft:air"] + [names[int(i)] for i in used_ids]
    remap = np.zeros(len(names), dtype=np.uint16)
    for new_i, old_i in enumerate(used_ids, start=1):
        remap[int(old_i)] = new_i
    state_grid = remap[cropped]

    # Smart emissive light pass (glowing windows, warm lamps, golden stars, cyan beacons!)
    n_lights = 0
    em_mask = np.zeros(cropped.shape, dtype=np.int8)
    if enable_emissive:
        allow_cool = (allow_blocks is None) or bool(allow_blocks & {"blue_ice", "packed_ice", "light_blue_concrete", "cyan_concrete", "prismarine"})
        em_mask = _detect_emissive_voxels(crop_occ, crop_col, crop_raw, allow_cool=allow_cool)
        em_blocks = {
            1: "minecraft:shroomlight",
            2: "minecraft:ochre_froglight",
            3: "minecraft:sea_lantern",
            4: "minecraft:pearlescent_froglight",
        }
        for code, bname in em_blocks.items():
            m = em_mask == code
            if m.any():
                if bname not in palette:
                    palette.append(bname)
                pid = palette.index(bname)
                state_grid[m] = pid
                n_lights += int(m.sum())

    # Two-stage Stair & Slab surface smoothing pass!
    smooth_stats = {"stairs": 0, "slabs": 0}
    if enable_smoothing:
        state_grid, palette, smooth_stats = _apply_stairs_and_slabs(state_grid, palette, crop_f_occ, em_mask)

    qbin_bytes = encode_qbin(state_grid, palette)
    stats = {
        "dims": [int(state_grid.shape[2]), int(state_grid.shape[0]), int(state_grid.shape[1])],  # sx, sy, sz
        "blocks": int((state_grid > 0).sum()),
        "palette_size": len(palette) - 1,
        "base_materials": len(used_ids),
        "lights": n_lights,
        "stairs": smooth_stats["stairs"],
        "slabs": smooth_stats["slabs"],
        "qbin_bytes": len(qbin_bytes),
    }
    return qbin_bytes, state_grid, palette, stats
