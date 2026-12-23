"""Same generated latents, two decoders: what a decoder upgrade changes in actual builds.

    .venv/Scripts/python scripts/compare_decoders.py data/runs/decoder_big/best.pt

Generates with the flow model (mod settings) once, decodes each latent with the flow model's
own tokenizer and with the new one, and writes <new tokenizer dir>/compare_generated.png
(per prompt and seed: old decoder | new decoder).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from make_readme_images import grid  # noqa: E402
from ttmc.flow import FlowT2V, latent_to_codes, sample  # noqa: E402
from ttmc.render import render_iso  # noqa: E402
from ttmc.t2v import TextEncoder  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402
from ttmc.vqvae import load_tokenizer  # noqa: E402

PROMPTS = ["a medieval stone castle with towers", "a mushroom house", "a red sports car", "a pirate ship",
           "a lighthouse", "a wooden chair", "a turtle", "a dragon", "a treasure chest", "a robot",
           "a small house with a red roof", "a pumpkin"]


def main() -> None:
    new_path = Path(sys.argv[1])
    ck = torch.load(ROOT / "data/runs/flow_big/best.pt", map_location="cuda")
    c = ck["config"]
    model = FlowT2V(latent_dim=c["latent_dim"], d=c["d"], layers=c["layers"], heads=c["heads"]).cuda().eval()
    model.load_state_dict(ck["ema"])
    old, new = load_tokenizer(c["tokenizer"]), load_tokenizer(new_path)
    text = TextEncoder()
    _, rgb = block_vocab()
    images, labels = [], []
    for seed in (0, 1):
        z = torch.cat([sample(model, text, PROMPTS[i:i + 6], steps=10, cfg=7.5, seed=seed, shift=3.0)
                       for i in range(0, len(PROMPTS), 6)])
        codes = latent_to_codes(z, old.fsq).view(-1, 8, 8, 8)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            a = old.decode_indices(codes).argmax(1).cpu().numpy()
            b = new.decode_indices(codes).argmax(1).cpu().numpy()
        for i, p in enumerate(PROMPTS):
            for name, g in (("old decoder", a[i]), ("new decoder", b[i])):
                images.append(render_iso(rgb[g].astype(np.uint8), g > 0, 256))
                labels.append(f"{p[2:] if p.startswith('a ') else p} (seed {seed}): {name}")
    out = new_path.parent / "compare_generated.png"
    grid(images, labels, cols=4, size=256, title="Same generated latent, old vs new decoder").save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
