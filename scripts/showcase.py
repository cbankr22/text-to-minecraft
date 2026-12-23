"""Many builds per prompt, ranked by CLIP, in a page to pick the best from.

    .venv/Scripts/python scripts/showcase.py                    # PROMPTS x 12 seeds
    .venv/Scripts/python scripts/showcase.py --seeds 20 --out data/showcase

For every build (id = <prompt nr>-<seed>) writes to --out:
    img/<id>.png      iso render
    builds/<id>.bin   the raw 32^3 grid (Y, Z, X) uint8, for /ttmc load in the mod
    schem/<id>.schem  cropped Sponge schematic (WorldEdit / Litematica)
    index.json        prompt, seed, CLIP score per build
    index.html        builds grouped by prompt, best CLIP score first; click to star, copy starred ids
Uses the mod's sampling settings (10 steps, cfg 7.5, shift 3). Needs the GPU.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ttmc.flow import FlowT2V, latent_to_codes, sample  # noqa: E402
from ttmc.render import render_iso  # noqa: E402
from ttmc.schem import crop, write_schem  # noqa: E402
from ttmc.t2v import TextEncoder  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402
from ttmc.vqvae import load_tokenizer  # noqa: E402
from tune_flow import Judge  # noqa: E402

PROMPTS = [
    # buildings
    "a medieval stone castle with towers", "a fantasy castle", "a mushroom house", "a small cottage with a red roof",
    "a lighthouse", "a windmill", "a japanese pagoda", "a wizard tower", "a red barn", "a treehouse",
    "a church with a tall steeple", "a wooden cabin", "a stone well", "ancient temple ruins", "a viking longhouse",
    # vehicles
    "a red sports car", "a pirate ship", "a sailing ship", "a steam locomotive", "a hot air balloon",
    "a fighter jet", "a submarine", "a blue pickup truck", "a tank", "a rocket", "a helicopter",
    # creatures and characters
    "a turtle", "a dragon", "a giant snail", "a frog", "an elephant", "a whale", "a dinosaur", "a cat",
    "a horse", "an owl", "a crab", "a pig", "a robot", "a knight in armor", "a snowman", "a statue of a lion",
    # objects
    "a treasure chest", "a pumpkin", "a wooden chair", "a royal throne", "a coffee mug", "a teapot",
    "a birthday cake", "a sword in a stone", "a globe", "a guitar", "a lantern", "a cauldron", "a hamburger",
    "a jukebox", "a grandfather clock",
    # nature
    "an oak tree", "a palm tree", "a cherry blossom tree", "a cactus", "a red mushroom", "a floating island",
    "a bonsai tree", "a volcano",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "data" / "runs" / "flow_big" / "best.pt"))
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "data" / "showcase"))
    args = ap.parse_args()
    out = Path(args.out)
    for d in ("img", "builds", "schem"):
        (out / d).mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cuda")
    c = ck["config"]
    model = FlowT2V(latent_dim=c["latent_dim"], d=c["d"], layers=c["layers"], heads=c["heads"]).cuda().eval()
    model.load_state_dict(ck["ema"])
    del ck
    tok = load_tokenizer(c["tokenizer"])
    text, judge = TextEncoder(), Judge()
    names, vrgb = block_vocab()
    names = list(names)

    index, t0 = [], time.time()
    for seed in range(args.seeds):
        for i in range(0, len(PROMPTS), args.batch):
            prompts = PROMPTS[i:i + args.batch]
            z = sample(model, text, prompts, steps=10, cfg=7.5, seed=1000 + seed, shift=3.0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                grids = tok.decode_indices(latent_to_codes(z, tok.fsq).view(-1, 8, 8, 8)).argmax(1).cpu().numpy().astype(np.uint8)
            ims = [render_iso(vrgb[g].astype(np.uint8), g > 0, 256) for g in grids]
            scores = judge(ims, prompts)
            for k, (p, g, im, s) in enumerate(zip(prompts, grids, ims, scores)):
                bid = f"{i + k:02d}-{seed:02d}"
                im.save(out / "img" / f"{bid}.png")
                (out / "builds" / f"{bid}.bin").write_bytes(g.tobytes())
                if g.any():
                    write_schem(crop(g), names, out / "schem" / f"{bid}.schem")
                index.append({"id": bid, "prompt": p, "seed": seed, "clip": round(float(s), 4),
                              "blocks": int((g > 0).sum())})
        print(f"seed {seed + 1}/{args.seeds} done ({time.time() - t0:.0f} s)", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=0))
    write_html(index, out / "index.html")
    print(f"{len(index)} builds -> {out / 'index.html'}")


def write_html(index: list[dict], path: Path) -> None:
    by_prompt: dict[str, list[dict]] = {}
    for r in index:
        by_prompt.setdefault(r["prompt"], []).append(r)
    sections = []
    for p, rows in by_prompt.items():
        rows.sort(key=lambda r: -r["clip"])
        cards = "".join(f'<div class="card" data-id="{r["id"]}"><img loading="lazy" src="img/{r["id"]}.png">'
                        f'<span>{r["id"]} · {r["clip"]:.3f}</span></div>' for r in rows)
        sections.append(f'<h2>{html.escape(p)}</h2><div class="row">{cards}</div>')
    path.write_text("""<!doctype html><html><head><meta charset="utf-8"><title>TTMC showcase picker</title>
<style>
body{background:#16181d;color:#ddd;font:14px system-ui,sans-serif;margin:16px}
h1{font-size:20px} h2{font-size:15px;margin:22px 0 6px;color:#fff}
.row{display:flex;flex-wrap:wrap;gap:6px}
.card{background:#1f2229;border:2px solid transparent;border-radius:6px;cursor:pointer;text-align:center}
.card img{width:180px;height:180px;display:block}
.card span{font-size:11px;color:#999}
.card.star{border-color:#f5c542;background:#2b2715}
#bar{position:sticky;top:0;background:#16181d;padding:8px 0;z-index:1;border-bottom:1px solid #333}
button{background:#f5c542;border:0;padding:6px 12px;border-radius:4px;font-weight:600;cursor:pointer}
</style></head><body>
<div id="bar"><h1>TTMC showcase picker</h1>Click builds to star them (best CLIP score first in each row).
<button onclick="copyStars()">Copy starred ids</button> <span id="n">0 starred</span></div>
""" + "\n".join(sections) + """
<script>
let stars = new Set(); try { stars = new Set(JSON.parse(localStorage.getItem('ttmcStars') || '[]')); } catch (e) {}
function paint(){ document.querySelectorAll('.card').forEach(c => c.classList.toggle('star', stars.has(c.dataset.id)));
  document.getElementById('n').textContent = stars.size + ' starred'; }
document.querySelectorAll('.card').forEach(c => c.onclick = () => {
  stars.has(c.dataset.id) ? stars.delete(c.dataset.id) : stars.add(c.dataset.id);
  try { localStorage.setItem('ttmcStars', JSON.stringify([...stars])); } catch (e) {} paint(); });
function copyStars(){ const t = [...stars].sort().join(' '); navigator.clipboard.writeText(t).then(
  () => alert('Copied: ' + t), () => prompt('Copy these ids:', t)); }
paint();
</script></body></html>""", encoding="utf-8")


if __name__ == "__main__":
    main()
