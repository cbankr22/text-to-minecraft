"""The hand-picked Obsidian picture in README.md -> docs/images/showcase.jpg.

    .venv/Scripts/python scripts/make_showcase.py --data data

Takes saved TRELLIS outputs (scripts/teacher_gen.py), turns them into blocks the way the mod does, 96 blocks on the
longest side, and draws them. Finished conversions in <data>/showcase are reused.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from make_comparison_images import BG, FG, OUT, ROOT, font
from render_builds import render

SIZE = 96
# saved output (prompt and seed), prompt, camera angle
PICKS = [
    ("a_medieval_stone_castle_with_towers__0", "a medieval stone castle with towers", 60),
    ("a_dragon__0", "a dragon", 30),
    ("a_floating_island__1", "a floating island", 45),
    ("a_pirate_ship__1", "a pirate ship", 32),
    ("a_japanese_pagoda__0", "a japanese pagoda", 60),
    ("a_steam_locomotive__1", "a steam locomotive", 45),
    ("a_mushroom_house__0", "a mushroom house", 30),
    ("a_wizard_tower__0", "a wizard tower", 60),
    ("a_knight_in_armor__0", "a knight in armor", 75),
]


def convert(src: Path, name: str, out: Path) -> None:
    from obsidian_voxel import gaussians_to_qbin
    from ttmc.voxelize import block_vocab
    names, vrgb = block_vocab()
    g = np.load(src / "raw" / f"{name}.npz")
    px = np.asarray(Image.open(src / "prep" / f"{name}.png").convert("RGB"), dtype=np.float64).reshape(-1, 3)
    _, states, palette, _ = gaussians_to_qbin(g["xyz"].astype(np.float64), g["rgb"].astype(np.float64),
                                              g["opacity"].astype(np.float64), names, vrgb, size=SIZE, ref=px[px.sum(1) > 40])
    np.savez_compressed(out, states=states, palette=np.array(palette))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    done = args.data / "showcase"
    done.mkdir(parents=True, exist_ok=True)
    tile, text, cols = 560, 52, 3
    img = Image.new("RGB", (cols * tile, -(-len(PICKS) // cols) * (tile + text)), BG)
    d = ImageDraw.Draw(img)
    for i, (name, prompt, angle) in enumerate(PICKS):
        f = done / f"{name}.npz"
        if not f.exists():
            convert(args.data / "teacher/run1", name, f)
        x, y = i % cols * tile, i // cols * (tile + text)
        img.paste(render(f, tile, tile, azimuth=angle), (x, y))
        d.text((x + tile // 2, y + tile + 6), prompt, fill=FG, font=font(26), anchor="ma")
        print(prompt, flush=True)
    img.save(OUT / "showcase.jpg", quality=90, optimize=True)


if __name__ == "__main__":
    main()
