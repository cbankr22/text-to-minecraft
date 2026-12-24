"""Model comparison images for README.md and docs/COMPARISON.md -> docs/images/.

    .venv/Scripts/python scripts/make_comparison_images.py [convert] [hero] [full]

convert  saved TRELLIS outputs -> Obsidian blocks with the current converter (CPU; finished models are skipped, --redo repeats them)
hero     models.png: six prompts, one column per model
full     models_1.png .. models_3.png: all 24 evaluation prompts, eight per image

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
from ttmc.render import render_iso  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402

OUT = ROOT / "docs" / "images"
HERO = ["a_medieval_stone_castle_with_towers", "a_small_cottage_with_a_red_roof", "a_pirate_ship",
        "a_steam_locomotive", "a_dragon", "a_giraffe"]
MODELS = [("cobble", "Cobble 1.0", "32 blocks"), ("qf_s2_b_qf_s1_b_s1", "Quartz 1.0", "64 blocks"),
          ("obsidian_v3", "Obsidian 1.0", "64 blocks")]
BG, FG, DIM = (22, 24, 29), (235, 235, 235), (150, 155, 165)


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
    _, vrgb = block_vocab()
    f = np.load(path)
    b = f["blocks"]
    if "piece" in f:  # stairs and slabs: draw at two cells per block
        from obsidian_voxel import _corner_grid
        occ = _corner_grid(f["piece"])
        col = vrgb[b].astype(np.uint8).repeat(2, 0).repeat(2, 1).repeat(2, 2)
        return render_iso(col, occ, size * 3, bg=BG).resize((size, size), Image.Resampling.LANCZOS)
    ys, zs, xs = np.nonzero(b)
    b = b[ys.min():ys.max() + 1, zs.min():zs.max() + 1, xs.min():xs.max() + 1]
    return render_iso(vrgb[b].astype(np.uint8), b > 0, size * 3, bg=BG).resize((size, size), Image.Resampling.LANCZOS)


def sheet(data: Path, rows: list[dict], size: int, name: str) -> None:
    label, top = 190, 74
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
    img.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(OUT / name, optimize=True)
    print(name, img.size)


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
        sheet(args.data, [next(r for r in rows if r["slug"] == s) for s in HERO], 300, "models.png")
    if "full" in args.steps:
        for k in range(3):
            sheet(args.data, rows[k * 8:k * 8 + 8], 260, f"models_{k + 1}.png")


if __name__ == "__main__":
    main()
