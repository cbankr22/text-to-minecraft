"""Local GPU HTTP sidecar for TTMC Obsidian 1.0 (SDXL-Lightning -> TRELLIS-image-large -> 64^3 blocks).

Run in the teacher Python 3.11 environment (where xformers + spconv live):
    .venv_teacher\\Scripts\\python.exe scripts\\obsidian_server.py

The Fabric mod calls POST http://127.0.0.1:8771/generate when a player runs:
    /ttmc obsidian a medieval stone castle

Players never start this by hand: the mod installs, starts and stops it (ObsidianRuntime.java) with
    --port 0 --parent-stdin     serve on a free port, exit as soon as the game goes away
    --download-only             fetch the model files once, then exit
Running it yourself is only needed for development.

Endpoints:
    GET  /health     -> JSON status (device, mode, res)
    POST /generate   -> JSON {"prompt": str, "size": 64, "seed": int}
                        Returns raw res^3 uint8 Minecraft block grid (Y, Z, X) in ttmc/blocks.json IDs.

VRAM safety:
    - On 8-16 GB GPUs (e.g. RTX 3070 8 GB), defaults to sequential mode (SDXL with CPU offload ->
      free -> TRELLIS on CUDA -> free) so peak VRAM stays < 7 GB even with Minecraft open.
    - Pass --keep-warm on 24 GB+ GPUs (or 32 GB+ RAM) to keep pipelines resident between requests.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
TRELLIS_DIR = ROOT / "data" / "teacher" / "TRELLIS"
BLOCKS_JSON = ROOT / "ttmc" / "blocks.json"

IMAGE_TEMPLATE = (
    "isolated 3D game asset on plain solid white background, even soft studio lighting, "
    "isometric three-quarter view, centered, {p}"
)
C0 = 0.28209479177387814  # SH degree-0 constant

SDXL_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
LIGHTNING_REPO = "ByteDance/SDXL-Lightning"
VAE_REPO = "madebyollin/sdxl-vae-fp16-fix"
TRELLIS_REPO = "microsoft/TRELLIS-image-large"
# The 4 TRELLIS models used here; the mesh and radiance field decoders (~3 GB) are never downloaded.
TRELLIS_MODELS = ("sparse_structure_flow_model", "sparse_structure_decoder", "slat_flow_model", "slat_decoder_gs")
SDXL_FILES = (
    "unet/config.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model.fp16.safetensors",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer_2/vocab.json",
    "tokenizer_2/merges.txt",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_2/special_tokens_map.json",
)
DINO_COMMIT = "e1277af2ba9496fbadf7aec6eba56e8d882d1e35"


def hub_file(repo: str, name: str) -> str:
    """Path of a Hugging Face file, without touching the network when it is already on disk."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(repo, name)
    return cached if isinstance(cached, str) else hf_hub_download(repo, name)


def load_dinov2(name: str):
    """TRELLIS's image encoder. torch.hub asks GitHub on every load, so use the local copy when there is one."""
    repo = Path(torch.hub.get_dir()) / f"facebookresearch_dinov2_{DINO_COMMIT}"
    if repo.is_dir():
        return torch.hub.load(str(repo), name, source="local", pretrained=True)
    return torch.hub.load(
        f"facebookresearch/dinov2:{DINO_COMMIT}", name, pretrained=True, skip_validation=True, trust_repo=True
    )

# Match teacher_blocks.py SKIP_BLOCKS for clean Minecraft-friendly materials
SKIP_BLOCKS = {
    "sponge", "slime_block", "crying_obsidian", "gilded_blackstone", "glowstone",
    "sea_lantern", "shroomlight", "honeycomb_block", "dried_kelp_block", "melon",
    "pumpkin", "hay_block", "bone_block", "soul_sand", "netherrack", "nether_wart_block",
    "warped_wart_block", "redstone_block", "emerald_block", "diamond_block", "lapis_block",
    "resin_block", "resin_bricks", "amethyst_block", "crimson_planks", "warped_planks",
    "dripstone_block", "mud", "gravel", "coarse_dirt", "sand", "red_sand", "clay",
    "pale_moss_block", "end_stone", "end_stone_bricks", "purpur_block", "obsidian",
    "netherite_block", "coal_block", "iron_block", "copper_block", "exposed_copper",
    "weathered_copper", "oxidized_copper", "tuff", "calcite", "podzol", "mud_bricks",
    "packed_mud", "nether_bricks", "red_nether_bricks", "blue_ice", "ice", "packed_ice",
}

_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float64)
_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float64)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


# --------------------------------------------------------------------------- #
# Standalone block palette + Gaussian -> 64^3 Minecraft block converter
# (zero trimesh dependency so this runs cleanly inside .venv_teacher)
# --------------------------------------------------------------------------- #

def load_block_vocab() -> tuple[list[str], np.ndarray]:
    data = json.loads(BLOCKS_JSON.read_text(encoding="utf-8"))["blocks"]
    names = ["minecraft:air"] + [b["name"] for b in data]
    rgb = np.array([[0, 0, 0]] + [b["rgb"] for b in data], dtype=np.float64)
    return names, rgb


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(lin @ _M1.T) @ _M2.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lms = (lab @ _M2_INV.T) ** 3
    lin = np.clip(lms @ _M1_INV.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0)


def match_colors(col: np.ndarray, ref: np.ndarray, strength: float = 0.8) -> np.ndarray:
    a, b = srgb_to_oklab(col), srgb_to_oklab(ref)
    out = a.copy()
    out[:, 0] = (a[:, 0] - a[:, 0].mean()) / (a[:, 0].std() + 1e-6) * b[:, 0].std() + b[:, 0].mean()
    ca, cb = np.linalg.norm(a[:, 1:], axis=1).mean(), np.linalg.norm(b[:, 1:], axis=1).mean()
    out[:, 1:] *= np.clip(cb / (ca + 1e-6), 1.0, 2.0)
    return oklab_to_srgb((1.0 - strength) * a + strength * out)


def remove_specks(grid: np.ndarray, min_size: int = 8) -> np.ndarray:
    solid = grid > 0
    if not solid.any():
        return grid
    lab, k = ndimage.label(solid, structure=np.ones((3, 3, 3), dtype=bool))
    if k <= 1:
        return grid
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    biggest = counts.max()
    keep = (counts >= min_size) | (counts >= biggest * 0.25)
    keep[0] = False
    out = grid.copy()
    out[~keep[lab]] = 0
    return out


def smooth_colors(grid: np.ndarray) -> np.ndarray:
    """Replace isolated 1-block color speckles with majority neighbor block."""
    solid = grid > 0
    if not solid.any():
        return grid
    out = grid.copy()
    ys, zs, xs = np.nonzero(solid)
    H, L, W = grid.shape
    pad = np.pad(grid, 1, mode="constant", constant_values=0)
    nbrs = np.stack([
        pad[ys, zs + 1, xs + 1], pad[ys + 2, zs + 1, xs + 1],
        pad[ys + 1, zs, xs + 1], pad[ys + 1, zs + 2, xs + 1],
        pad[ys + 1, zs + 1, xs], pad[ys + 1, zs + 1, xs + 2],
    ], axis=1)
    cur = grid[ys, zs, xs]
    same = (nbrs == cur[:, None]).sum(axis=1)
    n_sol = (nbrs > 0).sum(axis=1)
    isolated = (same == 0) & (n_sol >= 3)
    if isolated.any():
        for i in np.nonzero(isolated)[0]:
            vals = nbrs[i][nbrs[i] > 0]
            u, c = np.unique(vals, return_counts=True)
            out[ys[i], zs[i], xs[i]] = u[c.argmax()]
    return out


def gaussians_to_cube64(
    xyz: np.ndarray,
    rgb: np.ndarray,
    op: np.ndarray,
    names: list[str],
    vrgb: np.ndarray,
    size: int = 64,
    min_op: float = 0.1,
    min_weight: float = 0.6,
    materials: int = 10,
    ref: np.ndarray | None = None,
) -> np.ndarray:
    """Convert TRELLIS Gaussians -> grounded, centered (size, size, size) uint8 Minecraft grid."""
    keep = op >= min_op
    xyz = xyz[keep].astype(np.float64)
    rgb = rgb[keep].astype(np.float64)
    op = op[keep].astype(np.float64)
    if len(xyz) < 16:
        raise RuntimeError("TRELLIS produced too few visible Gaussians")

    p = np.stack([xyz[:, 2], -xyz[:, 1], xyz[:, 0]], axis=1)  # (Y, Z, X)
    lo, hi = np.percentile(p, 0.2, axis=0), np.percentile(p, 99.8, axis=0)
    span = max(float((hi - lo).max()), 1e-6)
    scale = (size - 1e-3) / span
    ext = np.maximum(np.minimum(np.ceil((hi - lo) * scale).astype(int), size), 1)
    idx = np.floor((p - lo) * scale).astype(int)
    ok = np.all((idx >= 0) & (idx < ext), axis=1)
    idx, rgb, op = idx[ok], rgb[ok], op[ok]
    flat = np.ravel_multi_index(idx.T, ext)
    n_cells = int(np.prod(ext))
    w = np.bincount(flat, op, minlength=n_cells)
    occ = w >= min_weight
    if not occ.any():
        occ = w > 0

    # Exterior 2x flood fill so dark unsupervised interior Gaussians don't muddy surface color
    f_ext = ext * 2
    f_idx = np.minimum(np.floor((p[ok] - lo) * scale * 2.0).astype(int), f_ext - 1)
    f_flat = np.ravel_multi_index(f_idx.T, f_ext)
    f_occ = (np.bincount(f_flat, op, minlength=int(np.prod(f_ext))) >= 0.3).reshape(f_ext)
    air = np.pad(~f_occ, 1, constant_values=True)
    lab, _ = ndimage.label(air)
    outside = (lab == lab[0, 0, 0])[1:-1, 1:-1, 1:-1]
    visible = (f_occ & ndimage.binary_dilation(outside)).ravel()[f_flat]

    wv = np.where(visible, op, 0.0)
    wsum = np.bincount(flat, wv, minlength=n_cells)
    colv = np.stack([np.bincount(flat, wv * rgb[:, c], minlength=n_cells) for c in range(3)], axis=1)
    cola = np.stack([np.bincount(flat, op * rgb[:, c], minlength=n_cells) for c in range(3)], axis=1)
    has_v = wsum > 1e-6
    col = np.where(has_v[:, None], colv / np.maximum(wsum, 1e-9)[:, None] * w[:, None], cola)

    cells = np.nonzero(occ)[0]
    cell_rgb = col[occ] / np.maximum(w[occ, None], 1e-9)
    if ref is not None and len(ref) > 100:
        cell_rgb = match_colors(cell_rgb, ref)

    # Smooth cell colors with 3x3x3 occupied neighbors + OKLab k-means palette quantization
    occ_3d = occ.reshape(ext)
    acc = np.zeros(tuple(ext) + (3,), dtype=np.float64)
    acc.reshape(-1, 3)[cells] = cell_rgb
    kern = np.ones((3, 3, 3), dtype=np.float64)
    num = np.stack([ndimage.convolve(acc[..., c], kern, mode="constant") for c in range(3)], axis=-1)
    den = ndimage.convolve(occ_3d.astype(np.float64), kern, mode="constant")
    smooth = 0.5 * cell_rgb + 0.5 * (num.reshape(-1, 3)[cells] / np.maximum(den.reshape(-1)[cells, None], 1.0))

    allowed = np.array([i for i, n in enumerate(names) if i > 0 and n.split(":")[1] not in SKIP_BLOCKS])
    vlab = srgb_to_oklab(vrgb[allowed])
    clab = srgb_to_oklab(smooth)
    k = min(materials, max(1, len(np.unique(np.round(clab, 2), axis=0))))
    if materials > 0 and k >= 2:
        centers, label = kmeans2(clab, k, minit="++", seed=0)
        d = ((centers[:, None, :] - vlab[None, :, :]) ** 2).sum(-1)
        tokens = allowed[d.argmin(1)][label].astype(np.uint8)
    else:
        d = ((clab[:, None, :] - vlab[None, :, :]) ** 2).sum(-1)
        tokens = allowed[d.argmin(1)].astype(np.uint8)

    grid = np.zeros(n_cells, dtype=np.uint8)
    grid[cells] = tokens
    grid = remove_specks(grid.reshape(ext))
    if materials > 0:
        grid = smooth_colors(grid)

    ys, zs, xs = np.nonzero(grid)
    if len(ys) == 0:
        raise RuntimeError("Obsidian produced an empty build after cleanup")
    cropped = grid[ys.min() : ys.max() + 1, zs.min() : zs.max() + 1, xs.min() : xs.max() + 1]

    # Pad into grounded, centered (size, size, size) cube for /ttmc
    out = np.zeros((size, size, size), dtype=np.uint8)
    h, l, w_x = cropped.shape
    h, l, w_x = min(h, size), min(l, size), min(w_x, size)
    z0, x0 = (size - l) // 2, (size - w_x) // 2
    out[:h, z0 : z0 + l, x0 : x0 + w_x] = cropped[:h, :l, :w_x]
    return out


# --------------------------------------------------------------------------- #
# Obsidian 1.0 Engine (SDXL-Lightning -> TRELLIS-image-large -> 64^3 cube)
# --------------------------------------------------------------------------- #

def _init_dinov2(pipe, name: str) -> None:
    """Same as TrellisImageTo3DPipeline._init_image_cond_model, with the encoder loaded from disk."""
    from torchvision import transforms

    pipe.models["image_cond_model"] = load_dinov2(name).eval()
    pipe.image_cond_model_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def lower_priority() -> None:
    """Let the game and everything else on the computer go first."""
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess()), 0x00004000)  # BELOW_NORMAL
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))


def exit_with_parent() -> None:
    """The game holds our stdin open. When it closes, however the game ended, free the GPU and quit."""
    try:
        if sys.platform == "win32":
            # Look at the pipe instead of reading it: while a read waits, loading some libraries (SciPy) hangs.
            import ctypes
            import msvcrt

            pipe = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
            while ctypes.windll.kernel32.PeekNamedPipe(pipe, None, 0, None, None, None):
                time.sleep(0.5)
        else:
            while sys.stdin.buffer.read(1024):
                pass
    finally:
        os._exit(0)


class ObsidianEngine:
    def __init__(
        self,
        img_steps: int = 4,
        ss_steps: int = 16,
        slat_steps: int = 16,
        keep_warm: bool = False,
        save_dir: Path | None = None,
    ):
        self.img_steps = img_steps
        self.ss_steps = ss_steps
        self.slat_steps = slat_steps
        self.keep_warm = keep_warm
        self.save_dir = save_dir
        self.names, self.vrgb = load_block_vocab()
        self.lock = threading.Lock()
        self._sdxl = None
        self._trellis = None
        self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
        )
        self._stub_trellis_deps()

    @staticmethod
    def _stub_trellis_deps() -> None:
        tdir = str(TRELLIS_DIR.resolve())
        if tdir not in sys.path:
            sys.path.insert(0, tdir)
        # Only the Gaussian output is used, so the mesh code and its libraries (kaolin, open3d, FlexiCubes)
        # and the .ply reader (plyfile, GPL) are replaced by empty stand-ins and need not be installed.
        o3d = types.ModuleType("open3d")
        o3d.geometry = types.SimpleNamespace(TriangleMesh=object)
        mesh = types.ModuleType("trellis.representations.mesh")
        mesh.MeshExtractResult = mesh.SparseFeatures2Mesh = object
        ply = types.ModuleType("plyfile")
        ply.PlyData = ply.PlyElement = object
        for mod in (o3d, mesh, ply, types.ModuleType("utils3d")):
            sys.modules.setdefault(mod.__name__, mod)

    def ensure_cached(self) -> None:
        """Download any missing model files, one status line each, so generating never needs the network."""
        import rembg

        files = [(LIGHTNING_REPO, f"sdxl_lightning_{self.img_steps}step_unet.safetensors")]
        files += [(SDXL_REPO, fn) for fn in SDXL_FILES]
        files += [(VAE_REPO, "config.json"), (VAE_REPO, "diffusion_pytorch_model.safetensors")]
        models = json.loads(Path(hub_file(TRELLIS_REPO, "pipeline.json")).read_text(encoding="utf-8"))["args"]["models"]
        files += [(TRELLIS_REPO, f"{models[k]}.{ext}") for k in TRELLIS_MODELS for ext in ("json", "safetensors")]
        for i, (repo, fn) in enumerate(files, 1):
            print(f"[obsidian] model file {i}/{len(files) + 2}: {repo.split('/')[-1]}/{fn}", flush=True)
            hub_file(repo, fn)
        print(f"[obsidian] model file {len(files) + 1}/{len(files) + 2}: DINOv2 image encoder", flush=True)
        load_dinov2("dinov2_vitl14_reg")
        print(f"[obsidian] model file {len(files) + 2}/{len(files) + 2}: U2Net background remover", flush=True)
        rembg.new_session("u2net")
        print("[obsidian] all model files are on disk.", flush=True)

    def _load_sdxl(self):
        from accelerate import init_empty_weights
        from diffusers import (
            AutoencoderKL,
            EulerDiscreteScheduler,
            StableDiffusionXLPipeline,
            UNet2DConditionModel,
        )
        from safetensors.torch import load_file
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

        base = SDXL_REPO
        with init_empty_weights():
            unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base, subfolder="unet"))
        ckpt = hub_file(LIGHTNING_REPO, f"sdxl_lightning_{self.img_steps}step_unet.safetensors")
        unet.load_state_dict(load_file(ckpt), assign=True)
        unet = unet.to(torch.float16)
        vae = AutoencoderKL.from_pretrained(VAE_REPO, torch_dtype=torch.float16)
        te = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16)
        te2 = CLIPTextModelWithProjection.from_pretrained(
            base, subfolder="text_encoder_2", variant="fp16", torch_dtype=torch.float16
        )
        sched = EulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler", timestep_spacing="trailing")
        pipe = StableDiffusionXLPipeline(
            vae=vae, text_encoder=te, text_encoder_2=te2, unet=unet, scheduler=sched,
            tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
            tokenizer_2=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer_2"),
        )
        if self.vram_gb < 18.0:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        return pipe

    def _load_trellis(self):
        from trellis import models as t_models
        from trellis.pipelines import samplers
        from trellis.pipelines.trellis_image_to_3d import TrellisImageTo3DPipeline

        cfg_file = hub_file(TRELLIS_REPO, "pipeline.json")
        args = json.loads(Path(cfg_file).read_text(encoding="utf-8"))["args"]
        loaded = {}
        for k in TRELLIS_MODELS:
            cfg = hub_file(TRELLIS_REPO, f"{args['models'][k]}.json")
            hub_file(TRELLIS_REPO, f"{args['models'][k]}.safetensors")
            loaded[k] = t_models.from_pretrained(cfg[: -len(".json")])
        TrellisImageTo3DPipeline._init_image_cond_model = _init_dinov2
        pipe = TrellisImageTo3DPipeline(
            models=loaded,
            sparse_structure_sampler=getattr(samplers, args["sparse_structure_sampler"]["name"])(
                **args["sparse_structure_sampler"]["args"]
            ),
            slat_sampler=getattr(samplers, args["slat_sampler"]["name"])(**args["slat_sampler"]["args"]),
            slat_normalization=args["slat_normalization"],
            image_cond_model=args["image_cond_model"],
        )
        pipe.sparse_structure_sampler_params = args["sparse_structure_sampler"]["params"]
        pipe.slat_sampler_params = args["slat_sampler"]["params"]
        return pipe

    def _run_trellis_stage_safe(self, trellis, prep: Image.Image, seed: int):
        """Run TRELLIS one sub-model at a time on CUDA so peak VRAM stays < 3.5 GB (zero 8 GB WDDM thrash)."""
        from trellis.modules import sparse as sp

        dev = torch.device("cuda")
        # 2a. DINOv2 image conditioning
        trellis.models["image_cond_model"].to(dev)
        with torch.no_grad():
            # encode_image calls self.device -> ensure first model or direct call uses cuda
            img_t = torch.tensor(np.array(prep.resize((518, 518), Image.Resampling.LANCZOS))).permute(2, 0, 1).float() / 255.0
            img_t = trellis.image_cond_model_transform(img_t).unsqueeze(0).to(dev)
            feats = trellis.models["image_cond_model"](img_t, is_training=True)["x_prenorm"]
            cond_t = torch.nn.functional.layer_norm(feats, feats.shape[-1:])
            cond = {"cond": cond_t, "neg_cond": torch.zeros_like(cond_t)}
        trellis.models["image_cond_model"].cpu()
        torch.cuda.empty_cache()

        # 2b. Sparse structure (64^3 occupancy)
        ss_flow = trellis.models["sparse_structure_flow_model"].to(dev)
        ss_dec = trellis.models["sparse_structure_decoder"].to(dev)
        with torch.no_grad():
            torch.manual_seed(seed)
            noise = torch.randn(1, ss_flow.in_channels, ss_flow.resolution, ss_flow.resolution, ss_flow.resolution, device=dev)
            ss_params = {**trellis.sparse_structure_sampler_params, "steps": self.ss_steps, "cfg_strength": 7.5}
            z_s = trellis.sparse_structure_sampler.sample(ss_flow, noise, **cond, **ss_params, verbose=False).samples
            coords = torch.argwhere(ss_dec(z_s) > 0)[:, [0, 2, 3, 4]].int()
        ss_flow.cpu()
        ss_dec.cpu()
        torch.cuda.empty_cache()

        # 2c. SLAT flow + Gaussian decoder
        slat_flow = trellis.models["slat_flow_model"].to(dev)
        gs_dec = trellis.models["slat_decoder_gs"].to(dev)
        with torch.no_grad():
            torch.manual_seed(seed)
            noise_s = sp.SparseTensor(
                feats=torch.randn(coords.shape[0], slat_flow.in_channels, device=dev),
                coords=coords,
            )
            slat_params = {**trellis.slat_sampler_params, "steps": self.slat_steps, "cfg_strength": 3.0}
            slat = trellis.slat_sampler.sample(slat_flow, noise_s, **cond, **slat_params, verbose=False).samples
            std = torch.tensor(trellis.slat_normalization["std"], device=dev)[None]
            mean = torch.tensor(trellis.slat_normalization["mean"], device=dev)[None]
            gs = gs_dec(slat * std + mean)[0]
            xyz = gs.get_xyz.float().cpu().numpy()
            rgb = (0.5 + C0 * gs._features_dc[:, 0, :].float()).clamp(0, 1).cpu().numpy() * 255.0
            op = gs.get_opacity.float().cpu().numpy()[:, 0]
            scales = gs.get_scaling.float().cpu().numpy()
        slat_flow.cpu()
        gs_dec.cpu()
        del cond, coords, slat, gs
        torch.cuda.empty_cache()
        return xyz, rgb, op, scales

    def _generate_gaussians(self, prompt: str, seed: int) -> tuple[Image.Image, Image.Image, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        # Stage 1: SDXL-Lightning 4-step image
        t_img0 = time.time()
        sdxl = self._sdxl if self._sdxl is not None else self._load_sdxl()
        gen = torch.Generator("cpu").manual_seed(seed)
        img = sdxl(
            IMAGE_TEMPLATE.format(p=prompt),
            num_inference_steps=self.img_steps,
            guidance_scale=0,
            generator=gen,
            height=1024,
            width=1024,
        ).images[0]
        t_img = time.time() - t_img0
        if self.keep_warm:
            self._sdxl = sdxl
        else:
            del sdxl
            self._sdxl = None
            gc.collect()
            torch.cuda.empty_cache()

        # Stage 2: TRELLIS-image-large -> Gaussians (stage-by-stage on CUDA, < 3.5 GB VRAM!)
        t_3d0 = time.time()
        trellis = self._trellis if self._trellis is not None else self._load_trellis()
        prep = trellis.preprocess_image(img)
        xyz, rgb, op, scales = self._run_trellis_stage_safe(trellis, prep, seed)
        t_3d = time.time() - t_3d0
        if self.keep_warm:
            self._trellis = trellis
        else:
            del trellis
            self._trellis = None
            gc.collect()
            torch.cuda.empty_cache()
        return img, prep, xyz, rgb, op, scales, t_img, t_3d

    def generate(self, prompt: str, size: int = 64, seed: int = 0) -> tuple[np.ndarray, dict]:
        from obsidian_voxel import gaussians_to_cube

        with self.lock:
            t0 = time.time()
            seed = int(seed) & 0x7FFFFFFF
            print(f"[obsidian] start (bin) prompt={prompt!r} size={size} seed={seed}", flush=True)
            img, prep, xyz, rgb, op, _, t_img, t_3d = self._generate_gaussians(prompt, seed)

            # Stage 3: Gaussians -> Minecraft blocks
            t_blk0 = time.time()
            px = np.asarray(prep.convert("RGB"), dtype=np.float64).reshape(-1, 3)
            px = px[px.sum(1) > 40]
            ref = (
                px[np.random.default_rng(0).choice(len(px), min(len(px), 20000), replace=False)]
                if len(px) > 100
                else None
            )
            cube = gaussians_to_cube(xyz, rgb, op, self.names, self.vrgb, size=size, ref=ref)
            t_blk = time.time() - t_blk0
            total = time.time() - t0

            if self.save_dir is not None:
                self.save_dir.mkdir(parents=True, exist_ok=True)
                slug = "".join(c if c.isalnum() else "_" for c in prompt.lower()).strip("_")[:48] or "build"
                img.save(self.save_dir / f"{slug}_{seed}.png")
                (self.save_dir / f"{slug}_{seed}.bin").write_bytes(cube.tobytes())

            n_blocks = int((cube > 0).sum())
            info = {
                "format": "bin",
                "res": size,
                "blocks": n_blocks,
                "seconds": round(total, 2),
                "img_s": round(t_img, 2),
                "3d_s": round(t_3d, 2),
                "blk_s": round(t_blk, 2),
            }
            print(
                f"[obsidian] done {n_blocks} blocks in {total:.1f}s "
                f"(img {t_img:.1f}s + 3d {t_3d:.1f}s + blocks {t_blk:.1f}s)",
                flush=True,
            )
            return cube, info

    def generate_hd(
        self,
        prompt: str,
        size: int = 64,
        seed: int = 0,
        emissive: bool = True,
        smoothing: bool = True,
    ) -> tuple[bytes, dict]:
        from obsidian_voxel import gaussians_to_qbin

        with self.lock:
            t0 = time.time()
            seed = int(seed) & 0x7FFFFFFF
            print(
                f"[obsidian-hd] start prompt={prompt!r} size={size} seed={seed} "
                f"(emissive={emissive}, smooth={smoothing})",
                flush=True,
            )
            img, prep, xyz, rgb, op, _, t_img, t_3d = self._generate_gaussians(prompt, seed)

            t_blk0 = time.time()
            px = np.asarray(prep.convert("RGB"), dtype=np.float64).reshape(-1, 3)
            px = px[px.sum(1) > 40]
            ref = (
                px[np.random.default_rng(0).choice(len(px), min(len(px), 20000), replace=False)]
                if len(px) > 100
                else None
            )
            qbin_bytes, _, _, stats = gaussians_to_qbin(
                xyz, rgb, op, self.names, self.vrgb,
                size=size, ref=ref, enable_emissive=emissive, enable_smoothing=smoothing,
            )
            t_blk = time.time() - t_blk0
            total = time.time() - t0

            if self.save_dir is not None:
                self.save_dir.mkdir(parents=True, exist_ok=True)
                slug = "".join(c if c.isalnum() else "_" for c in prompt.lower()).strip("_")[:48] or "build"
                img.save(self.save_dir / f"{slug}_{seed}.png")
                (self.save_dir / f"{slug}_{seed}.qbin").write_bytes(qbin_bytes)

            info = {
                "format": "qbin",
                "res": size,
                "seconds": round(total, 2),
                "img_s": round(t_img, 2),
                "3d_s": round(t_3d, 2),
                "blk_s": round(t_blk, 2),
                **stats,
            }
            print(
                f"[obsidian-hd] done {stats['blocks']} blocks ({stats['dims'][0]}x{stats['dims'][1]}x{stats['dims'][2]} | "
                f"{stats['stairs']} stairs, {stats['slabs']} slabs, {stats['lights']} lights, "
                f"{stats['base_materials']} mats) in {total:.1f}s "
                f"(img {t_img:.1f}s + 3d {t_3d:.1f}s + hd {t_blk:.1f}s)",
                flush=True,
            )
            return qbin_bytes, info


def make_handler(engine: ObsidianEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # engine logs cleanly

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": "obsidian-1.0-hd",
                    "formats": ["qbin", "bin"],
                    "device": engine.device_name,
                    "vram_gb": round(engine.vram_gb, 1),
                    "keep_warm": engine.keep_warm,
                    "ss_steps": engine.ss_steps,
                    "slat_steps": engine.slat_steps,
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/generate":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "empty prompt"})
                    return
                fmt = str(body.get("format", "qbin" if body.get("hd") else "bin")).lower()
                size = max(16, min(128, int(body.get("size", 64))))
                seed = int(body.get("seed", int(time.time() * 1000) & 0x7FFFFFFF))
                if fmt == "qbin":
                    emissive = bool(body.get("emissive", True))
                    smoothing = bool(body.get("smoothing", True))
                    raw, info = engine.generate_hd(
                        prompt, size=size, seed=seed, emissive=emissive, smoothing=smoothing
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("X-TTMC-Format", "qbin")
                    self.send_header("X-TTMC-Res", str(info["res"]))
                    self.send_header("X-TTMC-Blocks", str(info["blocks"]))
                    self.send_header("X-TTMC-Stairs", str(info["stairs"]))
                    self.send_header("X-TTMC-Slabs", str(info["slabs"]))
                    self.send_header("X-TTMC-Lights", str(info["lights"]))
                    self.send_header("X-TTMC-Materials", str(info["base_materials"]))
                    self.send_header("X-TTMC-Seconds", str(info["seconds"]))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    cube, info = engine.generate(prompt, size=size, seed=seed)
                    raw = cube.tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("X-TTMC-Format", "bin")
                    self.send_header("X-TTMC-Res", str(info["res"]))
                    self.send_header("X-TTMC-Blocks", str(info["blocks"]))
                    self.send_header("X-TTMC-Seconds", str(info["seconds"]))
                    self.end_headers()
                    self.wfile.write(raw)
            except Exception as e:  # noqa: BLE001
                print(f"[obsidian] ERROR: {e}", flush=True)
                self._send_json(500, {"error": str(e)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="TTMC Obsidian 1.0 local GPU HTTP sidecar")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--img-steps", type=int, default=4, choices=[2, 4, 8])
    ap.add_argument("--ss-steps", type=int, default=16, help="TRELLIS shape steps (12 fast, 16 balanced, 25 max)")
    ap.add_argument("--slat-steps", type=int, default=16, help="TRELLIS texture steps (12 fast, 16 balanced, 25 max)")
    ap.add_argument("--keep-warm", action="store_true", help="keep SDXL + TRELLIS in memory (needs 24GB+ VRAM or 32GB+ RAM)")
    ap.add_argument("--save-dir", type=Path, default=None, help="optional folder to save generated PNG + .bin")
    ap.add_argument("--download-only", action="store_true", help="download the model files, then exit")
    ap.add_argument("--parent-stdin", action="store_true", help="exit when stdin closes (set by the mod)")
    ap.add_argument("--no-precache", action="store_true", help="skip startup Hugging Face cache check")
    args = ap.parse_args()

    if args.parent_stdin or args.download_only:
        lower_priority()
    if args.parent_stdin:
        threading.Thread(target=exit_with_parent, daemon=True).start()
    engine = ObsidianEngine(
        img_steps=args.img_steps,
        ss_steps=args.ss_steps,
        slat_steps=args.slat_steps,
        keep_warm=args.keep_warm,
        save_dir=args.save_dir,
    )
    if args.download_only or not args.no_precache:
        engine.ensure_cached()
    if args.download_only:
        return
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"TTMC Obsidian 1.0 server listening on http://{args.host}:{server.server_port} | "
        f"{engine.device_name} ({engine.vram_gb:.1f} GB VRAM) | "
        f"steps=({args.img_steps}, {args.ss_steps}, {args.slat_steps}) | "
        f"mode={'warm' if args.keep_warm else 'sequential-8GB-safe'}",
        flush=True,
    )
    print("Ready for /ttmc obsidian <prompt> in Minecraft. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Obsidian server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
