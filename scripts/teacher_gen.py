"""Teacher pipeline, stage A: prompt -> image (SDXL-Lightning) -> 3D (TRELLIS) -> raw Gaussians.

Runs in the separate Python 3.11 env (.venv_teacher), because TRELLIS needs spconv/xformers
wheels that don't exist for 3.14. Stage B (scripts/teacher_blocks.py, main .venv) turns the
saved Gaussians into Minecraft block grids, renders and .schem files.

Licenses (all allow using outputs as training data): SDXL base + SDXL-Lightning
(CreativeML OpenRAIL++-M), sdxl-vae-fp16-fix (MIT), TRELLIS (MIT), DINOv2 (Apache 2.0),
rembg u2net (Apache 2.0).

Run from the project root (where data/ lives):
    .venv_teacher/Scripts/python scripts/teacher_gen.py --prompts data/teacher/prompts.txt \
        --out data/teacher/run1 --per-prompt 2

Resumable: images and npz files that already exist are skipped. Touch <out>/STOP to end.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")

import numpy as np
import torch
from PIL import Image

IMAGE_TEMPLATE = ("{p}, a single isolated object, 3D render, isometric three-quarter view, "
                  "whole object fully in frame, centered, plain white background, "
                  "detailed, vibrant colors, game asset")


DEADLINE: float | None = None     # epoch seconds; set by --until
OFFLOAD = True                    # --no-offload on big GPUs


def should_stop(out: Path) -> bool:
    return (out / "STOP").exists() or (DEADLINE is not None and time.time() > DEADLINE)


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s.lower()).strip("_")[:60]


def load_prompts(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


# --------------------------------------------------------------------------- #
# Phase 1: images
# --------------------------------------------------------------------------- #

def make_images(jobs: list[tuple[str, int, Path]], out: Path, steps: int) -> None:
    todo = [j for j in jobs if not j[2].exists()]
    if not todo:
        return
    from diffusers import (AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline,
                           UNet2DConditionModel)
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    base = "stabilityai/stable-diffusion-xl-base-1.0"
    from accelerate import init_empty_weights
    with init_empty_weights():          # no 10 GB fp32 allocation: weights arrive as fp16 below
        unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base, subfolder="unet"))
    ckpt = hf_hub_download("ByteDance/SDXL-Lightning", f"sdxl_lightning_{steps}step_unet.safetensors")
    unet.load_state_dict(load_file(ckpt), assign=True)
    unet = unet.to(torch.float16)
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    # assemble from parts so nothing beyond the fp16 text encoders is downloaded
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    te = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", variant="fp16",
                                       torch_dtype=torch.float16)
    te2 = CLIPTextModelWithProjection.from_pretrained(base, subfolder="text_encoder_2", variant="fp16",
                                                      torch_dtype=torch.float16)
    sched = EulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler", timestep_spacing="trailing")
    pipe = StableDiffusionXLPipeline(
        vae=vae, text_encoder=te, text_encoder_2=te2, unet=unet, scheduler=sched,
        tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
        tokenizer_2=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer_2"))
    if OFFLOAD:
        pipe.enable_model_cpu_offload()       # 8 GB cards (3070)
    else:
        pipe.to("cuda")                       # 24 GB+ cards: everything stays on the GPU
    t0 = time.time()
    for i, (prompt, seed, path) in enumerate(todo):
        if should_stop(out):
            break
        g = torch.Generator("cpu").manual_seed(seed)
        img = pipe(IMAGE_TEMPLATE.format(p=prompt), num_inference_steps=steps,
                   guidance_scale=0, generator=g, height=1024, width=1024).images[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
        print(f"[img] {i + 1}/{len(todo)} {path.name} ({(time.time() - t0) / (i + 1):.1f} s/img)",
              flush=True)
    del pipe, unet, vae
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Phase 2: TRELLIS
# --------------------------------------------------------------------------- #

def make_3d(jobs: list[tuple[str, int, Path]], out: Path, trellis_dir: Path,
            ss_steps: int, slat_steps: int) -> None:
    todo = [j for j in jobs if j[2].exists() and not (out / "raw" / (j[2].stem + ".npz")).exists()]
    if not todo:
        return
    sys.path.insert(0, str(trellis_dir.resolve()))
    import types
    o3d = types.ModuleType("open3d")            # only the text pipeline uses open3d
    o3d.geometry = types.SimpleNamespace(TriangleMesh=object)
    sys.modules.setdefault("open3d", o3d)
    for name in ("kaolin", "kaolin.utils", "kaolin.utils.testing"):   # FlexiCubes import only
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["kaolin.utils.testing"].check_tensor = lambda *a, **k: True
    from trellis.pipelines import TrellisImageTo3DPipeline
    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipe.cuda()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "prep").mkdir(parents=True, exist_ok=True)
    C0 = 0.28209479177387814          # SH degree-0 constant: rgb = 0.5 + C0 * dc
    t0 = time.time()
    for i, (prompt, seed, img_path) in enumerate(todo):
        if should_stop(out):
            break
        img = pipe.preprocess_image(Image.open(img_path))
        img.save(out / "prep" / img_path.name)
        with torch.no_grad():
            torch.manual_seed(seed)
            cond = pipe.get_cond([img])
            coords = pipe.sample_sparse_structure(cond, 1, {"steps": ss_steps, "cfg_strength": 7.5})
            slat = pipe.sample_slat(cond, coords, {"steps": slat_steps, "cfg_strength": 3.0})
            g = pipe.decode_slat(slat, ["gaussian"])["gaussian"][0]
        xyz = g.get_xyz.float().cpu().numpy()
        rgb = (0.5 + C0 * g._features_dc[:, 0, :].float()).clamp(0, 1).cpu().numpy()
        op = g.get_opacity.float().cpu().numpy()[:, 0]
        np.savez_compressed(out / "raw" / (img_path.stem + ".npz"),
                            xyz=xyz.astype(np.float16), rgb=(rgb * 255).astype(np.uint8),
                            opacity=op.astype(np.float16),
                            coords=coords[:, 1:].cpu().numpy().astype(np.int16),
                            prompt=prompt, seed=seed)
        del cond, coords, slat, g
        torch.cuda.empty_cache()
        print(f"[3d] {i + 1}/{len(todo)} {img_path.stem} ({(time.time() - t0) / (i + 1):.1f} s/obj)",
              flush=True)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trellis", type=Path, default=Path("data/teacher/TRELLIS"))
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--img-steps", type=int, default=4, choices=[2, 4, 8])
    ap.add_argument("--ss-steps", type=int, default=25)
    ap.add_argument("--slat-steps", type=int, default=25)
    ap.add_argument("--phase", choices=["all", "img", "3d"], default="all")
    ap.add_argument("--chunk", type=int, default=0,
                    help="jobs per images->3D round (0 = all images first, then all 3D)")
    ap.add_argument("--until", default="", help="local HH:MM to stop at (finishes the current object)")
    ap.add_argument("--no-offload", action="store_true", help="keep SDXL fully on the GPU (24 GB+ cards)")
    args = ap.parse_args()
    global DEADLINE, OFFLOAD
    OFFLOAD = not args.no_offload
    if args.until:
        import datetime as dt
        hh, mm = map(int, args.until.split(":"))
        now = dt.datetime.now()
        end = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if end <= now:
            end += dt.timedelta(days=1)
        DEADLINE = end.timestamp()
        print(f"stopping at {end:%Y-%m-%d %H:%M}", flush=True)

    prompts = load_prompts(args.prompts)
    jobs = [(p, s, args.out / "img" / f"{slug(p)}__{s}.png")
            for p in prompts for s in range(args.per_prompt)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "jobs.json").write_text(json.dumps([(p, s, str(x)) for p, s, x in jobs], indent=0))
    step = args.chunk or len(jobs)
    for i in range(0, len(jobs), step):
        if should_stop(args.out):
            break
        part = jobs[i:i + step]
        if args.phase in ("all", "img"):
            make_images(part, args.out, args.img_steps)
        if args.phase in ("all", "3d"):
            make_3d(part, args.out, args.trellis, args.ss_steps, args.slat_steps)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
