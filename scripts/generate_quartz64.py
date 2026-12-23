"""End-to-end Quartz 64^3 text-to-Minecraft generator (Stage 1 Flow DiT -> Stage 2 QuartzRefiner64).

Generates crisp 64^3 native Minecraft block builds in ~1.5s/build on an RTX 3070 (8 GB):
    .venv/Scripts/python scripts/generate_quartz64.py "a medieval stone castle with towers" "a red sports car"
    .venv/Scripts/python scripts/generate_quartz64.py --seeds 3 --save-mod --save-schem "a dragon"
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.flow import FlowT2V, latent_to_codes, sample  # noqa: E402
from ttmc.quartz_refine import QuartzRefiner64, refine_64  # noqa: E402
from ttmc.render import contact_sheet, render_iso  # noqa: E402
from ttmc.schem import crop, write_schem  # noqa: E402
from ttmc.t2v import TextEncoder  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402
from ttmc.vqvae import load_tokenizer  # noqa: E402


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48] or "build"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="+", help="one or more text prompts")
    ap.add_argument("--stage1", type=Path, default=ROOT / "data/runs/quartz_full/s1_b.pt")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "data/runs/vqvae32b/last.pt")
    ap.add_argument("--refiner", type=Path, default=ROOT / "data/runs/quartz_full/s2_b.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "data/generated/quartz64")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--s1-steps", type=int, default=24)
    ap.add_argument("--s1-cfg", type=float, default=6.8)
    ap.add_argument("--s1-shift", type=float, default=3.0)
    ap.add_argument("--s2-steps", type=int, default=1, help="1=fast crisp pass, 4=balanced iterative refinement")
    ap.add_argument("--s2-cfg", type=float, default=1.0)
    ap.add_argument("--occ-thresh", type=float, default=0.46)
    ap.add_argument("--save-schem", action="store_true")
    ap.add_argument("--save-mod", action="store_true", help="also copy 64^3 .bin to data/showcase/builds/q64-<slug>.bin")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    text = TextEncoder(dev)
    tok = load_tokenizer(args.tokenizer, device=dev)

    ck1 = torch.load(args.stage1, map_location="cpu", weights_only=False)
    c1 = ck1["config"]
    s1 = FlowT2V(latent_dim=c1["latent_dim"], d=c1["d"], layers=c1["layers"], heads=c1["heads"]).to(dev).eval()
    s1.load_state_dict(ck1["ema"])

    ck2 = torch.load(args.refiner, map_location="cpu", weights_only=False)
    s2 = QuartzRefiner64(**ck2["cfg"]).to(dev).eval()
    s2.load_state_dict(ck2["ema"])
    print(f"Loaded Stage 1 + Tokenizer + QuartzRefiner64 in {time.time() - t0:.1f}s on {dev}", flush=True)

    names, vrgb = block_vocab()
    args.out.mkdir(parents=True, exist_ok=True)
    mod_dir = ROOT / "data/showcase/builds"
    if args.save_mod:
        mod_dir.mkdir(parents=True, exist_ok=True)

    tiles = []
    uh_one, up_one = text([""])
    for prompt in args.prompts:
        th, tp = text([prompt])
        imgs = []
        for si in range(args.seeds):
            seed = args.seed0 + si
            ts = time.time()
            with torch.no_grad():
                z = sample(s1, text, [prompt], steps=args.s1_steps, cfg=args.s1_cfg, shift=args.s1_shift, seed=seed)
                idx = latent_to_codes(z, tok.fsq).view(1, 8, 8, 8)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    b32 = tok.decode_indices(idx).argmax(1)
                uh = uh_one if args.s2_cfg != 1.0 else None
                up = up_one if args.s2_cfg != 1.0 else None
                b64 = refine_64(
                    s2, b32, th, tp, uh, up,
                    tier="trellis64", steps=args.s2_steps, cfg=args.s2_cfg,
                    occ_thresh=args.occ_thresh, autocast_dtype=torch.bfloat16,
                )[0].cpu().numpy()
            el = time.time() - ts
            slug = slugify(prompt)
            stem = f"{slug}_s{seed}" if args.seeds > 1 else slug
            np.savez_compressed(args.out / f"{stem}.npz", blocks=b64, prompt=prompt, seed=seed)
            im = render_iso(vrgb[b64].astype(np.uint8), b64 > 0, 360)
            im.save(args.out / f"{stem}.png")
            imgs.append(im)
            if args.save_schem and b64.any():
                write_schem(crop(b64), names, args.out / f"{stem}.schem")
            if args.save_mod:
                (mod_dir / f"q64-{stem}.bin").write_bytes(b64.tobytes())
            print(f"  {prompt!r} (seed {seed}): {int((b64 > 0).sum())} blocks in {el:.2f}s -> {stem}", flush=True)
        tiles.append((imgs, prompt))

    contact_sheet(tiles, cols=min(4, len(tiles))).save(args.out / "gallery.png")
    print(f"Saved gallery -> {args.out / 'gallery.png'}", flush=True)


if __name__ == "__main__":
    main()
