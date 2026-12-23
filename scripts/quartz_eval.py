"""Eval harness: same prompts, same seed, every model side by side + a score.

Run from the project root with the main .venv:
    python scripts/quartz_eval.py prompts                 # write data/quartz2/eval/prompts.json
    python scripts/quartz_eval.py dump-cobble             # Cobble 1.0 (flow_big) -> eval/cobble/
    python scripts/quartz_eval.py dump-obsidian           # Obsidian builds on disk -> eval/obsidian/
    python scripts/quartz_eval.py sheet --models cobble qf_s2_b_qf_s1_b_s1 obsidian

Dump format (one file per prompt): data/quartz2/eval/<model>/<slug>__s<seed>.npz with EITHER
    blocks: (Y, Z, X) uint8 block tokens (ttmc.voxelize.block_vocab), Minecraft frame, any size
OR  occ: (64, 64, 64) bool, TRELLIS frame (X, Y, Z), Z up   [+ optional rgb: (64, 64, 64, 3) uint8]
occ-only builds are drawn in one neutral block; occ + rgb go through Obsidian's converter
(k-means materials -> nearest blocks, speck removal, smoothing).

Score: SigLIP-base (not the CLIP model that conditions the generators) on 4 rendered views:
    sim     mean cosine(image, own prompt), averaged over views
    top1    fraction of builds whose view-averaged image embedding is closest to its own prompt
            among all 24 prompts (retrieval accuracy; chance = 1/24)
reported per split (structure / object / held_out). The sheet is the go/no-go gate; the score
is for comparing runs quickly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
EVAL = ROOT / "data" / "quartz2" / "eval"

STRUCTURES = ["a medieval stone castle with towers", "a small cottage with a red roof", "a lighthouse",
              "a windmill", "a japanese pagoda", "a wizard tower", "a red barn", "a viking longhouse"]
OBJECTS = ["a red sports car", "a pirate ship", "a steam locomotive", "a hot air balloon", "a dragon",
           "an elephant", "a royal throne", "a treasure chest"]
HELD_OUT = ["a giraffe", "an octopus", "a yellow submarine", "a helicopter", "a grand piano",
            "a ferris wheel", "an igloo", "a clock tower"]          # never in any training tier
# Generalisation set (prompts_novel.json, 2026-12-05): subjects in 0-1 of the 2,734 teacher captions ("novel") or
# 2-3 ("rare"), synonyms included. They can be in obj64/up32, so this measures reach beyond the teacher prompts
# (e.g. whether teacher-heavy SFT narrows the model), not true held-out generalisation. No Cobble/Obsidian refs.
NOVEL = ["a hovercraft", "a tugboat", "a bathtub", "a washing machine", "a blimp", "a wheelbarrow", "a water tower",
         "a sailboat", "a refrigerator", "a satellite", "a desk lamp", "a stone archway", "a drone", "a skull",
         "an armadillo", "a forklift"]
RARE = ["a bookshelf", "a gorilla", "a pineapple", "a totem pole", "a trumpet", "an umbrella", "a cathedral", "a hippo",
        "a jellyfish", "a lobster", "a fire truck", "a gas station", "a cow", "a fire hydrant", "a bicycle", "a banana"]
NEUTRAL = "minecraft:smooth_stone"


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s.lower()).strip("_")[:60]


def load_prompts(name: str = "prompts.json") -> list[dict]:
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def font(n: int):
    try:
        return ImageFont.truetype("arial.ttf", n)
    except OSError:
        return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# dumps
# --------------------------------------------------------------------------- #

def cmd_prompts(args) -> None:
    if args.set == "novel":
        rows = ([{"prompt": p, "slug": slug(p), "split": "novel"} for p in NOVEL]
                + [{"prompt": p, "slug": slug(p), "split": "rare"} for p in RARE])
        name = "prompts_novel.json"
    else:
        rows = ([{"prompt": p, "slug": slug(p), "split": "structure"} for p in STRUCTURES]
                + [{"prompt": p, "slug": slug(p), "split": "object"} for p in OBJECTS]
                + [{"prompt": p, "slug": slug(p), "split": "held_out"} for p in HELD_OUT])
        name = "prompts.json"
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / name).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{len(rows)} prompts -> {EVAL / name}")


def cmd_dump_cobble(args) -> None:
    import torch
    from ttmc.flow import FlowT2V, latent_to_codes, sample
    from ttmc.t2v import TextEncoder
    from ttmc.vqvae import load_tokenizer
    rows = load_prompts(args.prompts)
    ck = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    cfg = ck["config"]
    model = FlowT2V(latent_dim=cfg["latent_dim"], d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"]).cuda().eval()
    model.load_state_dict(ck["ema"])
    del ck
    tok = load_tokenizer(cfg["tokenizer"])
    text = TextEncoder()
    out = EVAL / args.tag
    out.mkdir(parents=True, exist_ok=True)
    prompts = [r["prompt"] for r in rows]
    for i in range(0, len(prompts), 8):
        z = sample(model, text, prompts[i:i + 8], steps=args.steps, cfg=args.cfg, seed=args.seed, shift=args.shift)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            g = tok.decode_indices(latent_to_codes(z, tok.fsq).view(-1, 8, 8, 8)).argmax(1)
        for r, b in zip(rows[i:i + 8], g.cpu().numpy().astype(np.uint8)):
            np.savez_compressed(out / f"{r['slug']}__s{args.seed}.npz", blocks=b, prompt=r["prompt"])
    print(f"cobble: {len(rows)} builds -> {out}")


def cmd_dump_obsidian(args) -> None:
    rows = load_prompts()
    out = EVAL / "obsidian"
    out.mkdir(parents=True, exist_ok=True)
    found = 0
    for r in rows:
        for d in args.dirs:
            f = Path(d) / "blocks" / f"{r['slug']}__{args.seed}_64.npz"
            if f.exists():
                np.savez_compressed(out / f"{r['slug']}__s{args.seed}.npz", blocks=np.load(f)["blocks"],
                                    prompt=r["prompt"])
                found += 1
                break
    print(f"obsidian: {found}/{len(rows)} builds on disk -> {out}"
          + ("" if found == len(rows) else "  (missing ones: generate with teacher_gen + teacher_blocks)"))


# --------------------------------------------------------------------------- #
# rendering + scoring
# --------------------------------------------------------------------------- #

def trellis_to_mc(D: np.ndarray) -> np.ndarray:
    """(X, Y, Z[, C]) TRELLIS -> (Y, Z, X[, C]) Minecraft; ungrounded (: the
    renderer crops to the occupied box anyway)."""
    return np.flip(D.swapaxes(0, 2), axis=1)


def to_blocks(z) -> np.ndarray:
    """Dump file -> (Y, Z, X) uint8 block tokens."""
    from ttmc.voxelize import block_vocab
    if "blocks" in z.files:
        return z["blocks"].astype(np.uint8)
    names, _ = block_vocab()
    occ = trellis_to_mc(z["occ"].astype(bool))
    g = np.zeros(occ.shape, np.uint8)
    if "rgb" not in z.files:
        g[occ] = names.index(NEUTRAL)
        return g
    from teacher_blocks import quantize_colors
    from ttmc.cleanup import remove_specks, smooth_colors
    rgb = trellis_to_mc(z["rgb"])
    cells = np.flatnonzero(occ)
    g.reshape(-1)[cells] = quantize_colors(cells, rgb.reshape(-1, 3)[cells].astype(np.float64), occ.shape)
    return smooth_colors(remove_specks(g))


def render_views(blocks: np.ndarray, tex, size: int) -> list[Image.Image]:
    from ttmc.textured import render
    from ttmc.voxelize import block_vocab
    names, _ = block_vocab()
    used = np.unique(blocks)
    lut = np.zeros(256, np.int64)
    lut[used] = np.arange(len(used))
    pal = [names[t] for t in used]
    return [render(lut[blocks], pal, blocks > 0, tex, turns=k, size=size) for k in range(4)]


def siglip():
    import torch
    from transformers import AutoProcessor, SiglipModel
    name = "google/siglip-base-patch16-224"
    model = SiglipModel.from_pretrained(name).cuda().eval()
    proc = AutoProcessor.from_pretrained(name)

    def img_emb(imgs):
        with torch.no_grad():
            x = proc(images=imgs, return_tensors="pt").to("cuda")
            e = model.get_image_features(**x)
            e = getattr(e, "pooler_output", e)
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    def txt_emb(texts):
        with torch.no_grad():
            x = proc(text=texts, padding="max_length", return_tensors="pt").to("cuda")
            e = model.get_text_features(**x)
            e = getattr(e, "pooler_output", e)
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
    return img_emb, txt_emb


def cmd_sheet(args) -> None:
    from ttmc.textured import Textures
    rows = load_prompts(args.prompts)
    splits = list(dict.fromkeys(r["split"] for r in rows))
    tex = Textures()
    img_emb, txt_emb = siglip()
    T = txt_emb([r["prompt"] for r in rows])                                   # (24, d)
    scores, cols = {}, {}
    for m in args.models:
        tiles, embs = [], []
        for r in rows:
            f = EVAL / m / f"{r['slug']}__s{args.seed}.npz"
            if not f.exists():
                tiles.append(None); embs.append(None)
                continue
            views = render_views(to_blocks(np.load(f)), tex, args.tile)
            tiles.append(views[0])
            embs.append(img_emb(views))                                        # (4, d)
        cols[m] = tiles
        per = {}
        for split in (*splits, "all"):
            idx = [i for i, r in enumerate(rows) if (split == "all" or r["split"] == split) and embs[i] is not None]
            if not idx:
                continue
            sim = float(np.mean([(embs[i] @ T[i]).mean() for i in idx]))
            top1 = float(np.mean([int(np.argmax(embs[i].mean(0) @ T.T) == i) for i in idx]))
            per[split] = {"sim": round(sim, 4), "top1": round(top1, 3), "n": len(idx)}
        scores[m] = per
        print(f"{m:16s} " + "  ".join(f"{s}: sim {v['sim']:.3f} top1 {v['top1']:.2f} (n={v['n']})"
                                      for s, v in per.items()), flush=True)

    tile, lab_w, top = args.tile, 330, 70
    sheet = Image.new("RGB", (lab_w + tile * len(cols), top + tile * len(rows) + 30), (22, 24, 29))
    d = ImageDraw.Draw(sheet)
    for c, m in enumerate(cols):
        s = scores[m].get("all")
        d.text((lab_w + c * tile + tile // 2, 10), m, fill=(235, 235, 235), font=font(20), anchor="ma")
        if s:
            d.text((lab_w + c * tile + tile // 2, 38), f"SigLIP {s['sim']:.3f} | top1 {s['top1']:.2f}",
                   fill=(160, 200, 160), font=font(15), anchor="ma")
    split_name = {"structure": "seen", "object": "seen", "held_out": "HELD OUT", "novel": "NOVEL (0-1 teacher)",
                  "rare": "RARE (2-3 teacher)"}
    # a separator before the second group: held-out in the main set, rare in the novel set
    second = next((i for i, r in enumerate(rows) if r["split"] in ("held_out", "rare")), None)
    for i, r in enumerate(rows):
        y = top + i * tile + (30 if second is not None and i >= second else 0)
        d.text((12, y + tile // 2 - 10), r["prompt"], fill=(200, 200, 205), font=font(16), anchor="lm")
        d.text((12, y + tile // 2 + 14), split_name.get(r["split"], r["split"]), fill=(120, 125, 135), font=font(13), anchor="lm")
        for c, m in enumerate(cols):
            if cols[m][i] is not None:
                sheet.paste(cols[m][i], (lab_w + c * tile, y))
    if second is not None:
        yb = top + second * tile
        d.line([(0, yb + 15), (sheet.width, yb + 15)], fill=(200, 120, 80), width=3)
    tag = ("" if args.prompts == "prompts.json" else Path(args.prompts).stem.replace("prompts_", "") + "_") + "_".join(args.models)
    out = EVAL / f"sheet_{tag}.png"
    sheet.save(out)
    (EVAL / f"scores_{tag}.json").write_text(json.dumps(scores, indent=1))
    print("sheet:", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prompts")
    pr.add_argument("--set", choices=["main", "novel"], default="main", help="novel -> prompts_novel.json")
    c = sub.add_parser("dump-cobble")
    c.add_argument("--ckpt", default="data/runs/flow_big/best.pt")
    c.add_argument("--tag", default="cobble")
    c.add_argument("--steps", type=int, default=20)
    c.add_argument("--cfg", type=float, default=7.5)
    c.add_argument("--shift", type=float, default=3.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--prompts", default="prompts.json", help="file in data/quartz2/eval (e.g. prompts_novel.json)")
    o = sub.add_parser("dump-obsidian")
    o.add_argument("--dirs", nargs="+", default=["data/teacher/run1", "data/teacher/eval_heldout"])
    o.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("sheet")
    s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--tile", type=int, default=224)
    s.add_argument("--prompts", default="prompts.json", help="file in data/quartz2/eval (e.g. prompts_novel.json)")
    args = ap.parse_args()
    {"prompts": cmd_prompts, "dump-cobble": cmd_dump_cobble, "dump-obsidian": cmd_dump_obsidian,
     "sheet": cmd_sheet}[args.cmd](args)


if __name__ == "__main__":
    main()
