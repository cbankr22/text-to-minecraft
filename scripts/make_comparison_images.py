"""Model comparison images for README.md and docs/COMPARISON.md -> docs/images/.

    .venv/Scripts/python scripts/make_comparison_images.py [convert] [hero] [full]

convert  saved TRELLIS outputs -> Obsidian blocks with the current converter (CPU; finished models are skipped, --redo repeats them)
hero     models.jpg: one prompt, one column per model
full     models_1.jpg .. models_3.jpg: all 24 evaluation prompts, eight per image

Every build is seed 0, one try per prompt. Cobble and Quartz grids come from the evaluation dumps written by
scripts/quartz_eval.py and scripts/eval_quartz_refine.py. Blocks are drawn in their average colour, without textures.
Obsidian's stairs and slabs are drawn in their real shape; its light blocks are not marked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ttmc.voxelize import block_vocab  # noqa: E402

OUT = ROOT / "docs" / "images"
HERO = "a_medieval_stone_castle_with_towers"
MODELS = [("cobble", "Cobble 1.0", "32 blocks"), ("qf_s2_b_qf_s1_b_s1", "Quartz 1.0", "64 blocks"),
          ("obsidian_v3", "Obsidian 1.0", "64 blocks")]
BG, FG, DIM = (233, 238, 245), (28, 32, 40), (95, 103, 116)


def font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def prompts() -> list[dict]:
    return json.loads((ROOT / "assets/quartz/prompts.json").read_text(encoding="utf-8"))


def convert(data: Path, redo: bool) -> None:
    from obsidian_voxel import gaussians_to_blocks
    names, vrgb = block_vocab()
    out = data / "quartz2/eval/obsidian_v3"
    out.mkdir(parents=True, exist_ok=True)
    for r in prompts():
        if (out / f"{r['slug']}__s0.npz").exists() and not redo:
            continue
        src = next(d for d in (data / "teacher/run1", data / "teacher/eval_heldout")
                   if (d / "raw" / f"{r['slug']}__0.npz").exists())
        g = np.load(src / "raw" / f"{r['slug']}__0.npz")
        px = np.asarray(Image.open(src / "prep" / f"{r['slug']}__0.png").convert("RGB"), dtype=np.float64).reshape(-1, 3)
        res = gaussians_to_blocks(g["xyz"].astype(np.float64), g["rgb"].astype(np.float64),
                                  g["opacity"].astype(np.float64), names, vrgb, size=64, ref=px[px.sum(1) > 40],
                                  shaped=True)
        np.savez_compressed(out / f"{r['slug']}__s0.npz", blocks=res["grid"], piece=res["piece"], prompt=r["prompt"])
        print(f"{r['slug']}: {int((res['grid'] > 0).sum())} blocks", flush=True)


def tile(path: Path, size: int) -> Image.Image:
    from render_builds import render
    return render(path, size, size, bg=BG)


def sheet(data: Path, rows: list[dict], size: int, name: str) -> None:
    label, top = 190, 84
    img = Image.new("RGB", (label + size * len(MODELS), top + size * len(rows)), BG)
    d = ImageDraw.Draw(img)
    for j, (tag, title, note) in enumerate(MODELS):
        x = label + j * size + size // 2
        d.text((x, 14), title, fill=FG, font=font(26), anchor="ma")
        d.text((x, 46), note, fill=DIM, font=font(17), anchor="ma")
        for i, r in enumerate(rows):
            img.paste(tile(data / "quartz2/eval" / tag / f"{r['slug']}__s0.npz", size), (label + j * size, top + i * size))
    for i, r in enumerate(rows):
        words, lines = r["prompt"].split(), [""]
        for w in words:
            if len(lines[-1]) + len(w) > 16:
                lines.append("")
            lines[-1] = f"{lines[-1]} {w}".strip()
        d.multiline_text((16, top + i * size + size // 2), "\n".join(lines), fill=FG, font=font(20), anchor="lm", spacing=6)
    img.save(OUT / name, quality=88, optimize=True)
    print(name, img.size)


def hero(data: Path) -> None:
    size, top = 480, 76
    img = Image.new("RGB", (size * len(MODELS), top + size), BG)
    d = ImageDraw.Draw(img)
    for j, (tag, title, note) in enumerate(MODELS):
        img.paste(tile(data / "quartz2/eval" / tag / f"{HERO}__s0.npz", size), (j * size, top))
        d.text((j * size + size // 2, 22), title, fill=FG, font=font(32), anchor="ma")
        d.text((j * size + size // 2, 60), note, fill=DIM, font=font(20), anchor="ma")
    img.save(OUT / "models.jpg", quality=90, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*", default=["convert", "hero", "full"])
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = prompts()
    if "convert" in args.steps:
        convert(args.data, args.redo)
    if "hero" in args.steps:
        hero(args.data)
    if "full" in args.steps:
        for k in range(3):
            sheet(args.data, rows[k * 8:k * 8 + 8], 260, f"models_{k + 1}.jpg")


if __name__ == "__main__":
    main()
