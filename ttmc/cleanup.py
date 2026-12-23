"""Post-processing for generated builds.

remove_specks     drop small pieces floating apart from the build
smooth_colors     a lone block of an odd type among neighbours of one type becomes that type
simplify_palette  merge rarely used block types into the closest-coloured common one, so a
                  build uses a handful of materials like a hand-made build
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def remove_specks(grid: np.ndarray, rel: float = 0.01, min_size: int = 8) -> np.ndarray:
    """grid (Y, Z, X) uint8 block tokens, 0 = air. Removes pieces smaller than
    max(min_size, rel * largest piece). The largest piece always stays."""
    labels, n = ndimage.label(grid > 0, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return grid
    sizes = np.bincount(labels.ravel())[1:]
    keep = sizes >= max(min_size, rel * sizes.max())
    keep[sizes.argmax()] = True
    out = grid.copy()
    out[~np.concatenate([[True], keep])[labels]] = 0
    return out


def smooth_colors(grid: np.ndarray, lonely: int = 2, majority: int = 6, iters: int = 2) -> np.ndarray:
    """A solid block whose type occurs at most `lonely` times in its 3x3x3 neighbourhood
    (itself included) takes the most common type there, if that type occurs at least
    `majority` times. Shape is unchanged; only block types change."""
    out = grid.copy()
    for _ in range(iters):
        types = [t for t in np.unique(out) if t != 0]
        if len(types) < 2:
            break
        counts = np.stack([ndimage.convolve((out == t).astype(np.int16), np.ones((3, 3, 3), np.int16),
                                            mode="constant") for t in types])       # (T, Y, Z, X)
        best = counts.argmax(0)
        own = np.take_along_axis(counts, np.searchsorted(types, np.maximum(out, types[0]))[None], 0)[0]
        change = (out > 0) & (own <= lonely) & (counts.max(0) >= majority)
        if not change.any():
            break
        out[change] = np.asarray(types, dtype=out.dtype)[best[change]]
    return out


def simplify_palette(grid: np.ndarray, rgb: np.ndarray, keep: int = 8, min_share: float = 0.02) -> np.ndarray:
    """Keep the `keep` most used block types (and only those with at least `min_share` of the
    blocks); every other type becomes the kept type with the closest colour. rgb[token] is
    the block's average colour (ttmc.voxelize.block_vocab)."""
    types, n = np.unique(grid[grid > 0], return_counts=True)
    if len(types) <= 1:
        return grid
    order = np.argsort(-n)
    kept = [int(types[i]) for i in order[:keep] if n[i] >= min_share * n.sum()] or [int(types[order[0]])]
    lut = np.arange(max(int(grid.max()) + 1, 1), dtype=grid.dtype)
    k = rgb[kept].astype(np.float32)
    for t in types:
        if int(t) not in kept:
            lut[t] = kept[int(((k - rgb[t].astype(np.float32)) ** 2).sum(1).argmin())]
    return lut[grid]


def clean(grid: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """The full post-processing chain used for builds."""
    return simplify_palette(smooth_colors(remove_specks(grid)), rgb)
