"""Pictures of saved block builds: perspective camera, sun shadows, soft shading. No Minecraft textures.

    from render_builds import load, render

Every stair and slab is drawn in its real shape, in the average colour of its block. Uses the GPU when there is one.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from obsidian_voxel import EMISSIVE, MATERIAL_SHAPES, PIECES, _corner_grid  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402

LIGHTS = {"minecraft:shroomlight": (255, 176, 92), "minecraft:ochre_froglight": (255, 236, 170),
          "minecraft:sea_lantern": (205, 235, 235), "minecraft:pearlescent_froglight": (250, 232, 245)}
assert set(LIGHTS) == set(EMISSIVE.values())


def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(solid cells at two per block, colour per block, glow per block), all (Y, Z, X)."""
    f = np.load(path)
    names, vrgb = block_vocab()
    if "blocks" in f:  # evaluation dumps: block ids, and piece ids for Obsidian
        b = f["blocks"]
        at = np.argwhere(b)
        cut = tuple(slice(a, z + 1) for a, z in zip(at.min(0), at.max(0)))
        b, piece = b[cut], (f["piece"][cut] if "piece" in f else (b[cut] > 0).astype(int))
        return _corner_grid(piece), vrgb[b].astype(np.float32) / 255, np.zeros(b.shape, bool)
    colour = dict(zip(names, vrgb))
    for block, shapes in MATERIAL_SHAPES.items():
        for s in shapes:
            colour.setdefault(s, colour.get(f"minecraft:{block}"))
    piece, rgb, glow = [0], [(0, 0, 0)], [False]
    for state in map(str, f["palette"][1:]):
        name, _, props = state.partition("[")
        shape = "full" if not props else ("stairs[" if name.endswith("_stairs") else "slab[") + props
        piece.append(PIECES.index(shape) if shape in PIECES else 1)
        rgb.append(LIGHTS.get(name) or tuple(colour[name]))
        glow.append(name in LIGHTS)
    s = f["states"]
    return _corner_grid(np.array(piece)[s]), np.array(rgb, dtype=np.float32)[s] / 255, np.array(glow)[s]


def _march(occ: torch.Tensor, o: torch.Tensor, d: torch.Tensor, steps: int):
    """First solid cell along each ray: hit flag, distance, cell index and the axis of the face that was hit."""
    n = torch.tensor(occ.shape, device=o.device)
    d = torch.where(d.abs() < 1e-7, torch.full_like(d, 1e-7), d)
    t0, t1 = (0 - o) / d, (n - o) / d
    enter, leave = torch.minimum(t0, t1), torch.maximum(t0, t1).amin(1)
    start, axis = enter.max(1)
    start = start.clamp(min=0)
    alive = (leave > start).nonzero()[:, 0]
    hit = torch.zeros(len(o), dtype=torch.bool, device=o.device)
    dist = torch.full((len(o),), 1e9, device=o.device)
    cell_out, axis_out = torch.zeros((len(o), 3), dtype=torch.long, device=o.device), torch.zeros(len(o), dtype=torch.long, device=o.device)
    oo, dd, t, ax = o[alive], d[alive], start[alive], axis[alive]
    cell = torch.minimum((oo + dd * (t[:, None] + 1e-4)).floor().long().clamp(min=0), n - 1)
    step = dd.sign().long()
    nxt, delta = (cell + (step > 0) - oo) / dd, 1 / dd.abs()
    for i in range(steps):
        if not len(alive):
            break
        h = occ[cell[:, 0], cell[:, 1], cell[:, 2]]
        if h.any():
            a = alive[h]
            hit[a], dist[a], cell_out[a], axis_out[a] = True, t[h], cell[h], ax[h]
        t, ax = nxt.min(1)
        k = ax[:, None]
        cell = cell.scatter_add(1, k, step.gather(1, k))
        nxt = nxt.scatter_add(1, k, delta.gather(1, k))
        c = cell.gather(1, k)[:, 0]
        keep = ~h & (c >= 0) & (c < n[ax])
        alive, cell, step, nxt, delta, t, ax = (v[keep] for v in (alive, cell, step, nxt, delta, t, ax))
    return hit, dist, cell_out, axis_out


@torch.no_grad()
def render(path: Path, w: int, h: int, azimuth: float = 45, elevation: float = 24, zoom: float = 1.0, bg=(233, 238, 245),
           ss: int = 2, fov: float = 22) -> Image.Image:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solid, rgb, glow = load(path)
    occ, rgb, glow = torch.tensor(solid, device=dev), torch.tensor(rgb, device=dev) ** 2.2, torch.tensor(glow, device=dev)
    size = torch.tensor(occ.shape, dtype=torch.float32, device=dev)
    az, el = math.radians(azimuth), math.radians(elevation)
    back = torch.tensor([math.sin(el), math.cos(el) * math.cos(az), math.cos(el) * math.sin(az)], device=dev)
    right = torch.tensor([0, -math.sin(az), math.cos(az)], device=dev)
    up = torch.linalg.cross(right, back)
    up = up * up[0].sign()
    pts = occ.nonzero().float()
    pts = torch.cat([pts, pts + 1])[:: max(1, len(pts) // 100_000)]
    tan = math.tan(math.radians(fov) / 2)

    def view(target, distance):
        rel = pts - (target + back * distance)
        depth = -(rel @ back)
        return (rel @ right) / depth / tan, (rel @ up) / depth / tan
    target, distance = size / 2, float(size.max()) * 4
    margin = 1.12 / zoom
    for _ in range(12):  # fit the box to the picture
        x, y = view(target, distance)
        target = target + right * ((x.max() + x.min()) / 2 * distance * tan) + up * ((y.max() + y.min()) / 2 * distance * tan)
        distance *= float(max((x.max() - x.min()) / 2 / (w / h), (y.max() - y.min()) / 2)) * margin
    eye = target + back * distance
    W, H = w * ss, h * ss
    px = ((torch.arange(W, device=dev) + 0.5) / W * 2 - 1) * tan * w / h
    py = (1 - (torch.arange(H, device=dev) + 0.5) / H * 2) * tan
    d = -back + px[None, :, None] * right + py[:, None, None] * up
    d = torch.nn.functional.normalize(d.reshape(-1, 3), dim=1)
    o = eye.expand_as(d)
    steps = int(size.sum()) + 3
    hit, t, cell, axis = _march(occ, o, d, steps)

    ground_t = -eye[0] / d[:, 0]
    ground = ~hit & (d[:, 0] < 0)
    t = torch.where(ground, ground_t, t)
    shown = (hit | ground).nonzero()[:, 0]
    ground, axis, cell = ground[shown], axis[shown], cell[shown]
    normal = torch.zeros((len(shown), 3), device=dev)
    normal.scatter_(1, axis[:, None], -d[shown].gather(1, axis[:, None]).sign())
    normal[ground] = torch.tensor([1.0, 0, 0], device=dev)
    p = o[shown] + d[shown] * t[shown][:, None] + normal * 2e-3
    sa = az + math.radians(-52)
    sun = torch.nn.functional.normalize(torch.tensor([1.15, math.cos(sa), math.sin(sa)], device=dev), dim=0)
    gen = torch.Generator(dev).manual_seed(0)
    facing = (normal @ sun).clamp(min=0)
    lit = torch.zeros(len(shown), device=dev)
    for _ in range(4):  # a few jittered sun rays give soft edges
        s = torch.nn.functional.normalize(sun + 0.035 * torch.randn((len(shown), 3), device=dev, generator=gen), dim=1)
        lit += (~_march(occ, p, s, steps)[0]).float() / 4
    sky, rays = torch.zeros(len(shown), device=dev), 28
    for _ in range(rays):
        s = torch.nn.functional.normalize(normal * 1.001 + torch.nn.functional.normalize(torch.randn((len(shown), 3), device=dev, generator=gen), dim=1), dim=1)
        near, dist, _, _ = _march(occ, p, s, 26)
        sky += torch.where(near, (dist / 26).clamp(max=1) * 0.8, 1.0) / rays
    base = torch.tensor(bg, device=dev, dtype=torch.float32).div(255) ** 2.2
    block = cell // 2
    albedo = rgb[block[:, 0], block[:, 1], block[:, 2]]
    shade = (block * torch.tensor([73, 179, 283], device=dev)).sum(1) % 17 / 16 - 0.5
    albedo = albedo * (1 + 0.09 * shade)[:, None]  # a little variation, so single blocks stay readable
    sunlight, skylight = torch.tensor([1.28, 1.19, 1.05], device=dev), torch.tensor([0.60, 0.66, 0.76], device=dev)
    light = (facing * lit)[:, None] * sunlight + (sky * (0.8 + 0.2 * normal[:, 0]))[:, None] * skylight
    colour = albedo * light
    g = glow[block[:, 0], block[:, 1], block[:, 2]]
    colour[g] = albedo[g] * 1.25
    dark = (0.42 + 0.58 * lit) * (0.35 + 0.65 * sky.clamp(max=1))
    away = ((p[:, 1:] - size[1:] / 2).norm(dim=1) / size.max()).clamp(0.75, 1.5)
    dark = dark + (1 - dark) * (away - 0.75) / 0.75
    edge = torch.stack([shown % W / W, 1 - shown % W / W, shown // W / H, 1 - shown // W / H]).amin(0)
    dark = 1 - (1 - dark) * (edge / 0.09).clamp(max=1)  # no hard shadow edge at the border
    colour[ground] = base * dark[ground][:, None]
    img = base.expand(len(d), 3).clone()
    img[shown] = colour
    img = (img.clamp(0, 1) ** (1 / 2.2)).reshape(H, W, 3).permute(2, 0, 1)[None]
    img = torch.nn.functional.avg_pool2d(img, ss)[0].permute(1, 2, 0)
    return Image.fromarray((img * 255).round().byte().cpu().numpy())
