"""Converter tests on a synthetic house, so they need no GPU and no model weights."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from obsidian_hd import srgb_to_oklab  # noqa: E402
from obsidian_voxel import PIECE_SOLID, PIECES, _fit_pieces, _join_loose_parts, gaussians_to_blocks, gaussians_to_cube, gaussians_to_qbin  # noqa: E402

from ttmc.voxelize import block_vocab  # noqa: E402

RED, WHITE, BLUE = (205, 45, 40), (232, 232, 228), (40, 110, 200)


def house(shade: bool = False):
    """White walls, red pitched roof, one small blue door. TRELLIS frame: x right, y back, z up."""
    rng = np.random.default_rng(0)
    pts, cols = [], []

    def quad(o, u, v, colour, light, n=26000):
        a, b = rng.random((2, n))
        pts.append(np.array(o) + a[:, None] * np.array(u) + b[:, None] * np.array(v) + rng.normal(0, 0.001, (n, 3)))
        cols.append(np.tile(np.array(colour, float) * (light if shade else 1.0), (n, 1)))

    quad((-.4, -.3, -.4), (.8, 0, 0), (0, 0, .4), WHITE, 1.0)
    quad((-.4, .3, -.4), (.8, 0, 0), (0, 0, .4), WHITE, 0.6)
    quad((-.4, -.3, -.4), (0, .6, 0), (0, 0, .4), WHITE, 0.8)
    quad((.4, -.3, -.4), (0, .6, 0), (0, 0, .4), WHITE, 0.8)
    quad((-.45, -.35, -.02), (.9, 0, 0), (0, .35, .35), RED, 1.0, 40000)
    quad((-.45, .35, -.02), (.9, 0, 0), (0, -.35, .35), RED, 0.65, 40000)
    quad((-.08, -.312, -.4), (.16, 0, 0), (0, 0, .24), BLUE, 1.0, 16000)
    xyz, rgb = np.concatenate(pts).astype(np.float32), np.concatenate(cols).astype(np.float32)
    return xyz, rgb, np.full(len(xyz), 0.9, np.float32)


@pytest.fixture(scope="module")
def vocab():
    return block_vocab()


def shares(grid, vrgb, name):
    c = vrgb[grid[grid > 0]].astype(float)
    r, g, b = c.T
    return {"red": (r > 1.6 * g) & (r > 1.6 * b), "blue": (b > 1.3 * r) & (b > 1.05 * g)}[name]


@pytest.mark.parametrize("size", [16, 24, 32, 48, 64, 96])
def test_size_is_respected(vocab, size):
    names, vrgb = vocab
    grid = gaussians_to_blocks(*house(), names, vrgb, size=size)["grid"]
    assert max(grid.shape) <= size
    assert max(grid.shape) >= 0.85 * size


@pytest.mark.parametrize("size", [24, 32, 48, 64])
def test_red_roof_stays_red_and_small_door_survives(vocab, size):
    names, vrgb = vocab
    grid = gaussians_to_blocks(*house(), names, vrgb, size=size)["grid"]
    top = grid[int(grid.shape[0] * 0.6):]
    assert shares(top, vrgb, "red").mean() > 0.95
    assert shares(grid, vrgb, "blue").sum() >= 6


def test_baked_shadow_does_not_split_the_roof_hue(vocab):
    names, vrgb = vocab
    grid = gaussians_to_blocks(*house(shade=True), names, vrgb, size=48)["grid"]
    assert shares(grid[int(grid.shape[0] * 0.6):], vrgb, "red").mean() > 0.95


def test_dark_render_is_lifted_to_the_concept_image(vocab):
    names, vrgb = vocab
    xyz, rgb, op = house()
    lightness = srgb_to_oklab(vrgb.astype(float))[:, 0]
    bright = gaussians_to_blocks(xyz, rgb, op, names, vrgb, size=48)["grid"]
    dark = gaussians_to_blocks(xyz, rgb * 0.65, op, names, vrgb, size=48, ref=rgb)["grid"]
    assert lightness[dark[dark > 0]].mean() > 0.9 * lightness[bright[bright > 0]].mean()


def test_allow_blocks_limits_the_palette(vocab):
    names, vrgb = vocab
    allow = {"red_concrete", "white_concrete", "blue_concrete"}
    grid = gaussians_to_blocks(*house(), names, vrgb, size=32, allow_blocks=allow)["grid"]
    assert {names[i].split(":")[1] for i in np.unique(grid[grid > 0])} <= allow


def test_cube_and_qbin_formats(vocab):
    names, vrgb = vocab
    cube = gaussians_to_cube(*house(), names, vrgb, size=64)
    assert cube.shape == (64, 64, 64) and cube.dtype == np.uint8 and cube[0].any()
    raw, states, palette, stats = gaussians_to_qbin(*house(), names, vrgb, size=32)
    magic, sy, sz, sx, n = struct.unpack(">4sHHHH", raw[:12])
    assert magic == b"QBIN" and (sy, sz, sx) == states.shape and n == len(palette)
    assert states.max() < len(palette) and stats["blocks"] == (states > 0).sum()
    assert stats["stairs"] > 0


def test_same_input_gives_same_build(vocab):
    names, vrgb = vocab
    a = gaussians_to_blocks(*house(), names, vrgb, size=32)["grid"]
    assert np.array_equal(a, gaussians_to_blocks(*house(), names, vrgb, size=32)["grid"])


def corners(piece):
    out = np.zeros(tuple(2 * n for n in piece.shape), bool)
    for k, (a, b, c) in enumerate([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]):
        out[a::2, b::2, c::2] = PIECE_SOLID[piece][..., k]
    return out


def test_stairs_face_their_tall_side():
    """facing=north means the tall half is on the north (-z) side, as the game draws it."""
    solid = dict(zip(PIECES, PIECE_SOLID.reshape(-1, 2, 2, 2)))
    s = solid["stairs[facing=north,half=bottom,shape=straight]"]
    assert s[0].all() and s[1, 0].all() and not s[1, 1].any()
    s = solid["stairs[facing=north,half=bottom,shape=outer_left]"]
    assert s[0].all() and s[1].sum() == 1 and s[1, 0, 0]  # north-west corner
    s = solid["stairs[facing=east,half=top,shape=straight]"]
    assert s[1].all() and s[0, :, 1].all() and not s[0, :, 0].any()


def ball(cells=128):
    g = np.indices((cells,) * 3) - (cells - 1) / 2
    return (g**2).sum(0) < (0.45 * cells) ** 2


def test_pieces_follow_a_curved_shape_better_than_full_blocks():
    solid = ball()
    size = 16

    def mismatch(shaped):
        piece, _, origin, scale = _fit_pieces(solid, size, shaped)
        at = (np.arange(128) + 0.5) / 128
        i = [np.floor((at - origin[a]) * scale * 2).astype(int) for a in range(3)]
        ok = [(j >= 0) & (j < 2 * piece.shape[a]) for a, j in enumerate(i)]
        built = np.zeros_like(solid)
        built[np.ix_(*ok)] = corners(piece)[np.ix_(*[j[k] for j, k in zip(i, ok)])]
        return (built != solid).sum()

    assert mismatch(True) < 0.75 * mismatch(False)


def test_thin_pole_survives():
    solid = np.zeros((256,) * 3, bool)
    solid[:40, 60:200, 60:200] = True
    solid[40:200, 129:132, 129:132] = True  # three quarters of a block wide at 32 blocks across
    piece, *_ = _fit_pieces(solid, 32)
    column = (piece > 0).any((1, 2))
    assert column.all()


def test_short_gap_is_bridged_and_dust_is_dropped():
    solid = np.zeros((256,) * 3, bool)
    solid[100:110, 100:110, 40:120] = True
    solid[100:110, 100:110, 128:200] = True
    solid[200:202, 200:202, 200:202] = True
    out = _join_loose_parts(solid, 14)
    assert out[100:110, 100:110, 120:128].any((0, 1)).all()
    assert not out[200:202].any()


def test_blue_part_is_not_turned_grey_to_get_stairs(vocab):
    names, vrgb = vocab
    xyz, _, op = house()
    rgb = np.tile(np.array(BLUE, np.float32), (len(xyz), 1))
    grid = gaussians_to_blocks(xyz, rgb, op, names, vrgb, size=48, shaped=True)["grid"]
    assert shares(grid, vrgb, "blue").mean() > 0.95
