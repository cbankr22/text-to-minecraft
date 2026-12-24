---
license: other
license_name: mit-with-openrail-use-restrictions
tags:
  - text-to-3d
  - voxel
  - minecraft
pipeline_tag: text-to-3d
---

# Quartz 1.0

A text-to-voxel model that turns a short prompt into a 64×64×64 build of Minecraft blocks. It runs inside the CraftGVT
mod through ONNX Runtime. It needs the Cobble 1.0 download too, because the two share a text encoder and a decoder.

## Files

| File | What |
|---|---|
| `quartz/flow.onnx` | step 1: the fine-tuned flow transformer (211M parameters) |
| `quartz/refiner64.onnx` | step 2: 32³ to 64³ blocks (42.4M parameters) |
| `quartz/quartz.json` | settings and the block list |
| from Cobble | `clip_text.onnx`, `decoder.onnx`, `vocab.json`, `merges.txt` |

## Model

- **Step 1** is Cobble 1.0's flow transformer, fine-tuned. It makes a 32³ build: 24 steps, guidance 6.8, shift 3.
- **Step 2** is a new network that predicts a 64³ build from the 32³ one in a single pass, choosing each block directly.

On 12 builds kept out of training, step 2 raised the shape overlap with the true 64³ build from 0.63 (plain doubling)
to 0.74. Starting from the blurrier builds step 1 really produces, it went from 0.50 to 0.61.

## Training data

- **TRELLIS builds:** 34,347 builds for step 2, made with TRELLIS-text-large from a set of 36,000 prompts, 12,000 of
  them Cap3D captions. Step 1 also trained on TRELLIS builds.
- **Objaverse:** 14,000 models at 64³ for step 2 and 50,000 encoded models for step 1, all CC BY 4.0 or CC0 and all
  in the published attribution list.
- **Obsidian builds:** 2,663 builds for step 2, made with SDXL-Lightning and TRELLIS-image-large.

Training ran on four rented A40 GPUs for about 16 hours, including making the TRELLIS builds. This is the base model:
it had no reward tuning or preference tuning afterwards.

## Limitations

- Full blocks only: no stairs, slabs or other block states.
- Colors can be dull, patchy or wrong. Thin parts are often lost.
- The shared 32³ decoder limits fine detail.
- It is slower than Cobble on a CPU: about 35 seconds per build on a 6-core Ryzen 5 5600X, with 24 steps against 10.

## License

The weights are free to use under the MIT license, with one addition. Some training builds were made with
SDXL-Lightning, whose CreativeML Open RAIL++-M license asks for its use restrictions to be passed on to models trained
on its output. **You may not use these weights, or models made from them, for the uses listed in Attachment A of
[SDXL_OPENRAIL.md](licenses/SDXL_OPENRAIL.md)**, and you must pass this condition on. In the release zip, that file is
next to this one.

Credits: Objaverse (Deitke et al., 2023), Cap3D (Luo et al., 2023), CLIP (Radford et al., 2021), TRELLIS (Xiang et
al., 2024), SDXL (Podell et al., 2023), SDXL-Lightning (Lin et al., 2024). Not affiliated with Mojang or Microsoft.
