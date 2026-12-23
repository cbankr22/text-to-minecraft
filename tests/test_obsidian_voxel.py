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
from obsidian_voxel import gaussians_to_blocks, gaussians_to_cube, gaussians_to_qbin  # noqa: E402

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
