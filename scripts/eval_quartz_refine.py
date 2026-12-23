"""Evaluate QuartzRefiner64 on 32^3 eval dumps -> 64^3 discrete Minecraft block builds + sheets."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.quartz_refine import QuartzRefiner64, refine_64  # noqa: E402
from ttmc.render import contact_sheet, render_iso  # noqa: E402
from ttmc.t2v import TextEncoder  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402


def load_refiner(ckpt_path: Path, dev: str = "cuda") -> QuartzRefiner64:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = QuartzRefiner64(**cfg)
    model.load_state_dict(ck["ema"], strict=True)
    return model.to(dev).eval()


def run_eval_dir(
    model: QuartzRefiner64,
    text: TextEncoder,
    prompts_files: list[Path],
    src_dir: Path,
    out_dir: Path,
    steps: int = 4,
    cfg: float = 1.5,
    occ_thresh: float = 0.5,
    tier: str = "trellis64",
    batch_size: int = 4,
    autocast_dtype: torch.dtype = torch.float32,
) -> int:
    rows = []
    for pf in prompts_files:
        rows.extend(json.loads(pf.read_text(encoding="utf-8")))
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for r in rows:
        f = src_dir / f"{r['slug']}__s0.npz"
        if f.exists():
            todo.append((r["slug"], r["prompt"], f))

    t0 = time.time()
    uh_one, up_one = text([""])
    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        b32 = np.stack([np.load(f)["blocks"].astype(np.int64) for _, _, f in chunk])
        x32 = torch.from_numpy(b32)
        th, tp = text([p for _, p, _ in chunk])
        B = len(chunk)
        uh = uh_one.expand(B, -1, -1) if cfg != 1.0 else None
        up = up_one.expand(B, -1) if cfg != 1.0 else None
        out64 = refine_64(
            model, x32, th, tp, uh, up,
            tier=tier, steps=steps, cfg=cfg, occ_thresh=occ_thresh, autocast_dtype=autocast_dtype,
        ).cpu().numpy()
        for (slug, prompt, _), g64 in zip(chunk, out64):
            np.savez_compressed(out_dir / f"{slug}__s0.npz", blocks=g64, prompt=prompt)
    el = time.time() - t0
    print(f"[eval] {src_dir.name} -> {out_dir.name} ({len(todo)} builds, steps={steps}, cfg={cfg}): {el:.1f}s ({el/max(len(todo),1):.2f}s/build)", flush=True)
    return len(todo)


def render_sheet(eval_dir: Path, slugs: list[str], cols: list[str], out_png: Path, size: int = 360) -> None:
    """Render side-by-side iso sheet (32^3 or 64^3 grids transparently)."""
    from PIL import Image, ImageDraw
    _, vrgb = block_vocab()
    cols = [c for c in cols if (eval_dir / c).exists()]
    if not cols:
        return
    # Map slug -> prompt text
    pmap = {}
    for pf in ("prompts.json", "prompts_novel.json"):
        p = eval_dir / pf
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8")):
                pmap[r["slug"]] = r["prompt"]

    pad_top = 34
    row_h = size + 24
    W = len(cols) * size
    H = pad_top + len(slugs) * row_h
    canvas = Image.new("RGB", (W, H), (232, 232, 224))
    draw = ImageDraw.Draw(canvas)
    for j, c in enumerate(cols):
        draw.text((j * size + 8, 8), c, fill=(20, 20, 20))
    for i, slug in enumerate(slugs):
        y0 = pad_top + i * row_h
        draw.text((8, y0 + 2), pmap.get(slug, slug), fill=(25, 25, 25))
        for j, c in enumerate(cols):
            f = eval_dir / c / f"{slug}__s0.npz"
            if not f.exists():
                continue
            b = np.load(f)["blocks"]
            img = render_iso(vrgb[b].astype(np.uint8), b > 0, size)
            canvas.paste(img, (j * size, y0 + 20))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"[sheet] saved {out_png} ({canvas.size})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "data" / "quartz2" / "eval")
    ap.add_argument("--srcs", nargs="+", default=["c2a", "c2b", "cobble", "g0_L25_tok"])
    ap.add_argument("--prefix", default="qr")
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--occ-thresh", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sheets-dir", type=Path, default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = load_refiner(args.ckpt, dev=dev)
    text = TextEncoder(dev)
    pfiles = [p for p in (args.eval_dir / "prompts.json", args.eval_dir / "prompts_novel.json") if p.exists()]

    for src in args.srcs:
        sdir = args.eval_dir / src
        if not sdir.exists():
            continue
        for st in args.steps:
            c = 1.0 if st == 1 else args.cfg
            tag = f"{args.prefix}_{src}_s{st}"
            run_eval_dir(model, text, pfiles, sdir, args.eval_dir / tag, steps=st, cfg=c,
                         occ_thresh=args.occ_thresh, batch_size=args.batch, autocast_dtype=torch.float32)

    if args.sheets_dir is not None:
        main8 = ["a_medieval_stone_castle_with_towers", "a_windmill", "a_pirate_ship", "a_dragon",
                 "a_ferris_wheel", "a_steam_locomotive", "a_giraffe", "a_small_cottage_with_a_red_roof"]
        novel8 = ["a_cathedral", "a_gas_station", "a_tugboat", "a_gorilla",
                  "a_forklift", "a_bicycle", "a_fire_truck", "a_water_tower"]
        render_sheet(args.eval_dir, main8, ["cobble", "c2a", f"{args.prefix}_c2a_s1", f"{args.prefix}_c2a_s4", "ttL_full"],
                     args.sheets_dir / f"{args.prefix}_main_c2a.png")
        render_sheet(args.eval_dir, main8, ["cobble", "c2b", f"{args.prefix}_c2b_s1", f"{args.prefix}_c2b_s4", "ttL_full"],
                     args.sheets_dir / f"{args.prefix}_main_c2b.png")
        render_sheet(args.eval_dir, novel8, ["cobble", "c2a", f"{args.prefix}_c2a_s4", f"{args.prefix}_c2b_s4", "g0_L25"],
                     args.sheets_dir / f"{args.prefix}_novel.png")
        render_sheet(args.eval_dir, main8, ["g0_L25_tok", f"{args.prefix}_g0_L25_tok_s1", f"{args.prefix}_g0_L25_tok_s4", "ttL_full"],
                     args.sheets_dir / f"{args.prefix}_ceiling_tok2_64.png")


if __name__ == "__main__":
    main()
