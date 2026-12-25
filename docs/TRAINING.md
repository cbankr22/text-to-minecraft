# How the models work and how to train them

## How Cobble works

```mermaid
flowchart LR
    P["prompt<br/>'a mushroom house'"] --> C["CLIP text encoder<br/>(frozen, 63M)"]
    C --> F["flow transformer<br/>211M, 10 steps"]
    N["random noise<br/>8×8×8×5"] --> F
    F --> D["3D decoder<br/>(tokenizer)"]
    D --> G["32×32×32 blocks"]
    G --> S["resize + place<br/>in the world"]
```

Two networks, both trained from scratch for this project:

1. **A 3D tokenizer** compresses a 32×32×32 grid of Minecraft blocks into an 8×8×8 grid of
   5 numbers each (an FSQ autoencoder, 15,360 possible codes per cell), and decodes it back.
   It learned to reconstruct builds from 527k examples, without any text.
2. **A flow-matching transformer** (rectified flow, DiT-style with adaLN-Zero and QK-norm,
   16 layers, 211M parameters) learns to turn random noise into that compressed latent,
   guided by the prompt through cross-attention to CLIP text features. At generation time it
   takes 10 denoising steps with classifier-free guidance (scale 7.5).

The decoder turns the latent into blocks, the mod crops and scales the result to the size you
asked for, and places it. Everything runs through [ONNX Runtime](https://onnxruntime.ai/) in
Java, so players don't need Python or a GPU.

## How Quartz works

Quartz builds in two steps. A copy of Cobble's 211M transformer, fine-tuned for this job, makes a
32×32×32 build. Then a second network of 42M parameters redraws it at 64×64×64, choosing a block for
every cell instead of just doubling the old ones.

Much of what Quartz knows comes from other models. It was tuned on about 34,000 builds made with
[TRELLIS](https://github.com/microsoft/TRELLIS), a smaller set made with Obsidian, and Objaverse
models. Training took about 16 hours on four rented A40 GPUs. There was no extra tuning on human
or automatic ratings. Details are in the [Quartz model card](QUARTZ_CARD.md).

## How Obsidian works

Obsidian draws your prompt as a picture with SDXL-Lightning, turns the picture into a 3D model with
TRELLIS, and converts that into blocks. The first two models are other people's work. The converter
in `scripts/obsidian_voxel.py` is ours. It rebuilds the model as a solid,
fits each spot with the piece that matches its shape best (a full block, slab, stair or corner stair),
then picks blocks by color and adds lights.

## Training Cobble

**Data.** 527,084 3D models from [Objaverse](https://objaverse.allenai.org/) (only CC0 and
CC BY licenses, so the weights can be released), each voxelized to a 64³ grid, with every
color mapped to the closest Minecraft block, then downsampled to 32³ and seen in 8
orientations. Captions come from [Cap3D](https://huggingface.co/datasets/tiange/Cap3D), plus
short casual versions ("a turtle") because players type short prompts.

**Compute.** The final model trained for 40.8 hours on one rented RTX 4090: 910,000 steps,
about 15 million examples, **about $36**. All rented GPU time for the project, including the
earlier models and failed experiments up to that point, came to about $59.

<div align="center">
<img src="images/progression.gif" width="80%" alt="The same six prompts across training">

*The same six prompts over the course of training, from noise-like blobs to buildings.*
</div>

**Getting here.** v0 was a 55M MaskGIT transformer on 48k objects. Scaling MaskGIT to 175M
parameters and all 527k objects helped, but an audit showed it ignored the prompt once some
codes were placed and could not get fine structure right. Switching to flow matching on the
tokenizer's continuous latent fixed both: a 71M flow model trained for 6 hours on a home GPU
already matched the 175M MaskGIT model, and the 211M version is clearly better.

<div align="center">
<img src="images/compare.png" width="70%" alt="Same prompts through three versions of the model">
</div>

## Experimental: sketch to build

Because the model is a diffusion model, it can also start from your own rough shape instead
of pure noise (SDEdit). Block out a shape in gray wool, give it a prompt, and the model
keeps your proportions while filling in the detail, with no retraining needed. Same sketch,
different prompt, different build:

<div align="center">
<img src="images/sketch.png" width="85%" alt="Gray wool sketches and the builds made from them">
</div>

This works in Python today (`scripts/sketch_build.py`); an in-game `/ttmc sketch` command is
planned.

## Run and train it yourself

```bash
python -m venv .venv
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/pip install -r requirements.txt
```

The [release](../../../releases/latest) has the models in ONNX format. The scripts by purpose:

| Script | Purpose |
|---|---|
| `scripts/objaverse_build.py`, `make_vox32.py` | download and voxelize Objaverse |
| `scripts/train_vqvae.py`, `encode_codes.py` | train the 3D tokenizer, encode the dataset |
| `scripts/train_flow.py` | train the flow transformer (time budget, EMA, divergence guard) |
| `scripts/tune_flow.py` | sampling-settings grid scored with CLIP |
| `scripts/sketch_build.py` | sketch to build |
| `scripts/export_onnx.py` | export to ONNX for the mod (verified against PyTorch) |
| `scripts/teacher_gen.py`, `quartz_teacher.py` | make 3D training examples with TRELLIS |
| `scripts/train_quartz_s1.py`, `train_quartz_refine.py` | train the two Quartz steps |
| `scripts/export_quartz_onnx.py` | export Quartz for the mod |
| `scripts/obsidian_server.py`, `obsidian_voxel.py` | Obsidian's Python side, which the mod runs, and its block converter |
| `scripts/setup_obsidian.ps1`, `start_obsidian.ps1` | run that Python side by hand, for development (set `TTMC_OBSIDIAN_URL` to use it from the mod) |
| `scripts/make_comparison_images.py` | the model comparison pictures |
| `scripts/render_builds.py`, `make_showcase.py` | the pictures in the README |
| `scripts/runpod_launch.py`, `runpod_watch.py` | one-command training on a rented GPU |
| `mod/` | the Fabric mod (Java 25, `./gradlew build`) |

## Mod build with GPU support

The released jar runs Cobble and Quartz on the CPU. In `mod/`, `./gradlew build -Pgpu` makes a jar of about 680 MB that
uses an NVIDIA GPU, if CUDA 12 and cuDNN 9 are installed. It cuts a Quartz build to about 1 second.
