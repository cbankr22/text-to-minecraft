"""Train QuartzRefiner64 (32^3 -> 64^3 Discrete-Block Refiner) on packed builds64.bin.

Key features:
  - Auto-benchmarks fp32 (TF32) vs bf16 on the actual GPU at startup and picks the fastest.
  - On-the-fly vqvae32b roundtrip + mild FSQ latent jitter so training inputs match Stage 1 outputs.
  - 8x D4 horizontal orientation augmentation on native Minecraft (Y, Z, X) 64^3 grids.
  - Configurable trellis64 vs obj64 sampling ratio + optional clean-TRELLIS cooldown phase.
  - Self-conditioned active-band masking (50% full-mask 1-pass, 50% partial-mask iterative).
  - Fixed val eval split by tier (trellis64 vs obj64), EMA weights, atomic saves, visual previews.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import signal
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.downsample import down2  # noqa: E402
from ttmc.flow import latent_to_codes  # noqa: E402
from ttmc.quartz_refine import (  # noqa: E402
    QuartzRefiner64,
    make_prev64_train,
    refine_64,
    refiner_loss,
)
from ttmc.render import contact_sheet, render_iso  # noqa: E402
from ttmc.t2v import TextEncoder  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402
from ttmc.vqvae import load_tokenizer  # noqa: E402


def unpack_grid64(blob: bytes) -> np.ndarray:
    arr = np.frombuffer(zlib.decompress(blob), dtype=np.uint32)
    grid = np.zeros((64, 64, 64), dtype=np.uint8)
    if arr.size:
        grid[(arr >> 20) & 63, (arr >> 14) & 63, (arr >> 8) & 63] = (arr & 255).astype(np.uint8)
    return grid


def d4_augment(grid: np.ndarray, k: int, flip: bool) -> np.ndarray:
    out = grid
    if k % 4:
        out = np.rot90(out, k % 4, axes=(1, 2))
    if flip:
        out = out[:, :, ::-1]
    return np.ascontiguousarray(out)


class Builds64Dataset(Dataset):
    def __init__(self, data_dir: Path, indices: np.ndarray, meta: dict, augment: bool = True, short_prob: float = 0.3):
        self.bin_path = str(data_dir / "builds64.bin")
        self.index = np.load(data_dir / "index.npy")
        self.indices = indices
        self.captions = meta["captions"]
        self.short = meta.get("short") or [[] for _ in self.captions]
        self.tier = meta["tier"]
        self.augment = augment
        self.short_prob = short_prob
        self._fh = None

    def _get_fh(self):
        if self._fh is None:
            self._fh = open(self.bin_path, "rb")
        return self._fh

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        off, length = int(self.index[idx, 0]), int(self.index[idx, 1])
        fh = self._get_fh()
        fh.seek(off)
        g64 = unpack_grid64(fh.read(length))
        if self.augment:
            g64 = d4_augment(g64, random.randint(0, 3), random.random() < 0.5)
        g32 = down2(g64)
        cap = self.captions[idx]
        if self.augment and self.short[idx] and random.random() < self.short_prob:
            cap = random.choice(self.short[idx])
        return torch.from_numpy(g32.astype(np.int64)), torch.from_numpy(g64.astype(np.int64)), cap, int(self.tier[idx])


def make_sampler(indices: np.ndarray, tiers: list[int], trellis_weight: float, num_samples: int) -> WeightedRandomSampler:
    t_arr = np.array([tiers[int(i)] for i in indices], dtype=np.int64)
    n_t = max(int((t_arr == 1).sum()), 1)
    n_o = max(int((t_arr == 0).sum()), 1)
    w_t = trellis_weight / n_t
    w_o = (1.0 - trellis_weight) / n_o
    weights = np.where(t_arr == 1, w_t, w_o).astype(np.float64)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=num_samples, replacement=True)


@torch.no_grad()
def degrade_batch_32(
    g32: torch.Tensor,
    tok,
    tok_dtype: torch.dtype,
    p_tok: float = 0.85,
    p_jitter: float = 0.40,
    p_morph: float = 0.0,
    p_patch: float = 0.0,
) -> torch.Tensor:
    """Apply frozen Cobble vqvae32b roundtrip + mild FSQ latent jitter + optional 32^3 surface/patch corruption on GPU."""
    out = g32.clone()
    B = g32.shape[0]
    dev = g32.device
    if p_morph > 0.0:
        # Randomly drop ~10% of surface voxels on 32^3 input so refiner learns to repair thin/lumpy shapes
        mmask = torch.rand(B, device=dev) < p_morph
        if mmask.any():
            sub_m = out[mmask]
            occ_m = (sub_m > 0).unsqueeze(1).float()
            ero = (-F.max_pool3d(-occ_m, kernel_size=3, stride=1, padding=1)).squeeze(1) > 0.5
            surf = (sub_m > 0) & (~ero)
            drop = surf & (torch.rand_like(occ_m.squeeze(1)) < 0.10)
            sub_m = sub_m.clone()
            sub_m[drop] = 0
            out[mmask] = sub_m
    if p_patch > 0.0:
        # Random 3D localized cutout patch (4..7 voxels on 32^3) so refiner learns to actively reconstruct missing pieces
        pmask = torch.rand(B, device=dev) < p_patch
        for i in torch.nonzero(pmask, as_tuple=False).flatten().tolist():
            nz = torch.nonzero(out[i] > 0, as_tuple=False)
            if nz.shape[0] < 32:
                continue
            c = nz[random.randrange(nz.shape[0])]
            r = random.randint(2, 3)  # 4..6 voxel cube on 32^3 (= 8..12 on 64^3)
            y0, y1 = max(0, int(c[0]) - r), min(32, int(c[0]) + r + 1)
            z0, z1 = max(0, int(c[1]) - r), min(32, int(c[1]) + r + 1)
            x0, x1 = max(0, int(c[2]) - r), min(32, int(c[2]) + r + 1)
            out[i, y0:y1, z0:z1, x0:x1] = 0
    if p_tok <= 0.0:
        return out
    use_tok = torch.rand(B, device=dev) < p_tok
    if not use_tok.any():
        return out
    sub = out[use_tok]
    use_amp = tok_dtype != torch.float32
    with torch.amp.autocast("cuda", dtype=tok_dtype, enabled=use_amp):
        q, _ = tok.encode(sub)
        if p_jitter > 0.0:
            jmask = torch.rand(sub.shape[0], device=dev) < p_jitter
            if jmask.any():
                eps = (0.05 + 0.17 * torch.rand((int(jmask.sum().item()), 1, 1, 1, 1), device=dev))
                qj = q[jmask].float() + eps * torch.randn_like(q[jmask].float())
                codes = latent_to_codes(qj.movedim(1, -1), tok.fsq)
                q = q.clone()
                q[jmask] = tok.fsq.indices_to_codes(codes).to(q.dtype)
        rec = tok.decode(q).argmax(1)
    out[use_tok] = rec
    return out


def pick_fastest_dtype(model: QuartzRefiner64, dev: str, bench_bs: int = 4) -> torch.dtype:
    """Benchmark TF32/fp32 vs bf16 on 3D convolutions; return fastest stable dtype."""
    bs = max(1, min(bench_bs, 4))
    b32 = torch.randint(0, 150, (bs, 32, 32, 32), device=dev)
    b64 = torch.randint(0, 150, (bs, 64, 64, 64), device=dev)
    th = torch.randn(bs, 77, 512, device=dev)
    tp = torch.zeros(bs, 77, dtype=torch.bool, device=dev)
    tier = torch.ones(bs, dtype=torch.long, device=dev)
    prev = make_prev64_train(b32, b64, p_partial=0.5)
    best_dt, best_t = torch.float32, float("inf")
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        try:
            for _ in range(2):
                with torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    occ, feat = model.forward_features(b32, th, tp, tier, prev)
                    loss, _ = refiner_loss(model, occ, feat, b32, b64, prev)
                loss.backward()
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(4):
                with torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    occ, feat = model.forward_features(b32, th, tp, tier, prev)
                    loss, _ = refiner_loss(model, occ, feat, b32, b64, prev)
                loss.backward()
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt_s = time.time() - t0
            print(f"[bench] {name}: {dt_s/4*1000:.1f} ms/step ({4*bs/dt_s:.1f} samp/s)", flush=True)
            if dt_s < best_t and math.isfinite(float(loss.item())):
                best_t, best_dt = dt_s, dt
        except Exception as e:
            print(f"[bench] {name} failed: {e}", flush=True)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    torch.cuda.empty_cache()
    print(f"[bench] selected compute dtype: {best_dt}", flush=True)
    return best_dt


def pick_tok_dtype(tok, dev: str) -> torch.dtype:
    x = torch.randint(0, 150, (8, 32, 32, 32), device=dev)
    best_dt, best_t = torch.float32, float("inf")
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        with torch.no_grad():
            for _ in range(2):
                with torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    q, _ = tok.encode(x)
                    _ = tok.decode(q)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(5):
                with torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    q, _ = tok.encode(x)
                    _ = tok.decode(q)
            torch.cuda.synchronize()
            el = time.time() - t0
            print(f"[tok bench] {name}: {el/5*1000:.1f} ms/batch", flush=True)
            if el < best_t:
                best_t, best_dt = el, dt
    return best_dt


@torch.no_grad()
def evaluate(
    net: QuartzRefiner64,
    val_loader: DataLoader,
    tok,
    tok_dtype: torch.dtype,
    text: TextEncoder,
    compute_dtype: torch.dtype,
    dev: str,
) -> dict[str, float]:
    """Fixed-seed validation on tokenizer-roundtripped 32^3 -> 64^3 (1-pass, masked=all)."""
    net.eval()
    sums = {"all_loss": 0.0, "all_iou": 0.0, "all_blk": 0.0, "all_n": 0,
            "t_iou": 0.0, "t_blk": 0.0, "t_n": 0, "o_iou": 0.0, "o_blk": 0.0, "o_n": 0}
    use_amp = compute_dtype != torch.float32
    for g32, g64, caps, tiers in val_loader:
        g32 = g32.to(dev, non_blocking=True)
        g64 = g64.to(dev, non_blocking=True)
        tiers = tiers.to(dev, non_blocking=True)
        # Deterministic vqvae32b roundtrip (no jitter) for comparable val metrics
        with torch.amp.autocast("cuda", dtype=tok_dtype, enabled=(tok_dtype != torch.float32)):
            q, _ = tok.encode(g32)
            g32_tok = tok.decode(q).argmax(1)
        th, tp = text(list(caps))
        prev = torch.full_like(g64, 150)  # full 1-pass evaluation
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=use_amp):
            occ, feat = net.forward_features(g32_tok, th, tp, tiers, prev)
            loss, st = refiner_loss(net, occ, feat, g32_tok, g64, prev)
        B = g64.shape[0]
        sums["all_loss"] += st["loss"] * B
        sums["all_iou"] += st["iou"] * B
        sums["all_blk"] += st["blk_acc"] * B
        sums["all_n"] += B
        # Per-sample IoU split by tier
        probs = torch.sigmoid(occ.squeeze(1).float()) > 0.5
        t_bool = g64 > 0
        for i in range(B):
            iou_i = float((probs[i] & t_bool[i]).sum().item()) / max(int((probs[i] | t_bool[i]).sum().item()), 1)
            k = "t" if int(tiers[i].item()) == 1 else "o"
            sums[f"{k}_iou"] += iou_i
            sums[f"{k}_n"] += 1
    net.train()
    n = max(sums["all_n"], 1)
    return {
        "val_loss": round(sums["all_loss"] / n, 5),
        "val_iou": round(sums["all_iou"] / n, 4),
        "val_blk_acc": round(sums["all_blk"] / n, 4),
        "val_trellis_iou": round(sums["t_iou"] / max(sums["t_n"], 1), 4),
        "val_obj_iou": round(sums["o_iou"] / max(sums["o_n"], 1), 4),
    }


@torch.no_grad()
def render_preview(
    net: QuartzRefiner64,
    text: TextEncoder,
    eval_dir: Path,
    out_png: Path,
    compute_dtype: torch.dtype,
    dev: str,
) -> None:
    """Preview 4 iconic Stage 1 c2a builds: [c2a 32^3 | Quartz 64^3 1-pass | Quartz 64^3 4-pass | ttL 64^3]."""
    slugs = [
        ("a_medieval_stone_castle_with_towers", "a medieval stone castle with towers"),
        ("a_dragon", "a dragon"),
        ("a_windmill", "a windmill"),
        ("a_small_cottage_with_a_red_roof", "a small cottage with a red roof"),
    ]
    c2a_dir = eval_dir / "c2a"
    ttl_dir = eval_dir / "ttL_full"
    if not c2a_dir.exists():
        return
    _, vrgb = block_vocab()
    net.eval()
    b32s, prompts, refs = [], [], []
    for slug, prompt in slugs:
        f = c2a_dir / f"{slug}__s0.npz"
        if not f.exists():
            continue
        b32s.append(np.load(f)["blocks"].astype(np.int64))
        prompts.append(prompt)
        rf = ttl_dir / f"{slug}__s0.npz"
        refs.append(np.load(rf)["blocks"].astype(np.uint8) if rf.exists() else None)
    if not b32s:
        net.train()
        return
    x32 = torch.from_numpy(np.stack(b32s)).to(dev)
    th, tp = text(prompts)
    uh, up = text([""] * len(prompts))
    o1 = refine_64(net, x32, th, tp, steps=1, cfg=1.0, autocast_dtype=compute_dtype).cpu().numpy()
    o4 = refine_64(net, x32, th, tp, uh, up, steps=4, cfg=1.5, autocast_dtype=compute_dtype).cpu().numpy()
    tiles = []
    for i, prompt in enumerate(prompts):
        imgs = [
            render_iso(vrgb[b32s[i]].astype(np.uint8), b32s[i] > 0, 260),
            render_iso(vrgb[o1[i]].astype(np.uint8), o1[i] > 0, 260),
            render_iso(vrgb[o4[i]].astype(np.uint8), o4[i] > 0, 260),
        ]
        if refs[i] is not None:
            imgs.append(render_iso(vrgb[refs[i]].astype(np.uint8), refs[i] > 0, 260))
        tiles.append((imgs, prompt))
    contact_sheet(tiles, cols=1).save(out_png)
    net.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "quartz_refine")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "data" / "runs" / "vqvae32b" / "last.pt")
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "data" / "quartz2" / "eval")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "runs" / "quartz_refine")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--trellis-weight", type=float, default=0.60)
    ap.add_argument("--cooldown-trellis-weight", type=float, default=0.85)
    ap.add_argument("--cooldown-frac", type=float, default=0.75)
    ap.add_argument("--p-partial", type=float, default=0.50)
    ap.add_argument("--p-tok", type=float, default=0.85)
    ap.add_argument("--p-jitter", type=float, default=0.40)
    ap.add_argument("--p-morph", type=float, default=0.0, help="random 32^3 surface erosion jitter probability")
    ap.add_argument("--p-patch", type=float, default=0.0, help="random 32^3 local chunk cutout probability for repair")
    ap.add_argument("--shape-boost", action="store_true", help="boost 3D surface-edge BCE (5.5x) & Dice (1.6x)")
    ap.add_argument("--init", type=Path, default=None, help="optional warm-start checkpoint (e.g. s2_b.pt)")
    ap.add_argument("--ema-warm-start", type=float, default=0.998, help="EMA decay floor when using --init")
    ap.add_argument("--cond-drop", type=float, default=0.10)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--preview-every", type=int, default=2000)
    ap.add_argument("--val-n", type=int, default=128, help="max val samples per tier")
    ap.add_argument("--save-minutes", type=float, default=20.0)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    args.out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    val_arr = np.array(meta["val"], dtype=bool)
    tr_idx = np.nonzero(~val_arr)[0]
    va_idx = np.nonzero(val_arr)[0]
    # Cap val set deterministically to <= 256 (keeping all trellis val + slice of obj val) for fast evals
    rng = np.random.default_rng(0)
    va_t = np.array([i for i in va_idx if meta["tier"][int(i)] == 1], dtype=np.int64)
    va_o = np.array([i for i in va_idx if meta["tier"][int(i)] == 0], dtype=np.int64)
    if len(va_t) > args.val_n:
        va_t = rng.choice(va_t, args.val_n, replace=False)
    if len(va_o) > args.val_n:
        va_o = rng.choice(va_o, args.val_n, replace=False)
    va_fixed = np.sort(np.concatenate([va_t, va_o]))
    n_tr_t = sum(1 for i in tr_idx if meta["tier"][int(i)] == 1)
    n_tr_o = len(tr_idx) - n_tr_t
    print(f"Dataset: train={len(tr_idx)} (trellis64={n_tr_t}, obj64={n_tr_o}) | val={len(va_fixed)} (t={len(va_t)}, o={len(va_o)})", flush=True)

    tok = load_tokenizer(args.tokenizer, device=dev)
    tok.requires_grad_(False)
    tok_dtype = pick_tok_dtype(tok, dev)
    text = TextEncoder(dev)

    model = QuartzRefiner64(use_checkpoint=args.checkpoint).to(dev)
    compute_dtype = pick_fastest_dtype(model, dev, bench_bs=args.batch)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    step, best, hours_used = 0, float("inf"), 0.0
    warm_started = False
    if args.auto_resume and (args.out / "last.pt").exists():
        ck = torch.load(args.out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        best = float(ck["best"])
        hours_used = float(ck.get("hours_used", 0.0))
        del ck
        print(f"Resumed from step={step}, best={best:.5f}, hours_used={hours_used:.2f}h", flush=True)
    elif args.init is not None:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ck["ema"] if "ema" in ck else ck["model"]
        model.load_state_dict(sd, strict=True)
        ema.load_state_dict(sd, strict=True)
        del ck
        warm_started = True
        print(f"Warm-started QuartzRefiner64 from {args.init} (EMA floor={args.ema_warm_start})", flush=True)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"QuartzRefiner64 {n_params:.2f}M params | batch={args.batch}x{args.grad_accum} lr={args.lr} hours={args.hours} dtype={compute_dtype}", flush=True)

    tr_ds = Builds64Dataset(args.data, tr_idx, meta, augment=True, short_prob=0.3)
    va_ds = Builds64Dataset(args.data, va_fixed, meta, augment=False, short_prob=0.0)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    def build_train_loader(t_weight: float):
        sampler = make_sampler(tr_idx, meta["tier"], t_weight, num_samples=max(len(tr_idx) * 4, 100000))
        return DataLoader(tr_ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                          pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0))

    cur_tw = args.trellis_weight
    tr_loader = build_train_loader(cur_tw)
    tr_iter = iter(tr_loader)

    def next_batch():
        nonlocal tr_iter
        try:
            return next(tr_iter)
        except StopIteration:
            tr_iter = iter(tr_loader)
            return next(tr_iter)

    def lr_now(h_done: float) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(args.warmup, 1)
        if args.max_steps > 0:
            frac = min(step / args.max_steps, 1.0)
        else:
            frac = min(h_done / max(args.hours, 1e-6), 1.0)
        return args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * frac)))

    def save(name: str, h_done: float, weights_only: bool = False) -> None:
        tmp = args.out / (name + ".tmp")
        state = {"ema": {k: v.cpu() for k, v in ema.state_dict().items()},
                 "cfg": model.cfg, "step": step, "best": best, "hours_used": h_done}
        if not weights_only:
            state["model"] = {k: v.cpu() for k, v in model.state_dict().items()}
            state["opt"] = opt.state_dict()
        torch.save(state, tmp)
        os.replace(tmp, args.out / name)

    interrupted = [False]
    signal.signal(signal.SIGINT, lambda *_: interrupted.__setitem__(0, True))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: interrupted.__setitem__(0, True))

    log_f = open(args.out / "log.jsonl", "a", encoding="utf-8")
    t_start = time.time() - hours_used * 3600.0
    hours = lambda: (time.time() - t_start) / 3600.0  # noqa: E731
    last_save = t0 = time.time()
    running = []
    use_amp = compute_dtype != torch.float32
    in_cooldown = False
    model.train()

    while True:
        h_done = hours()
        frac = (step / args.max_steps) if args.max_steps > 0 else (h_done / max(args.hours, 1e-6))
        if (not in_cooldown) and frac >= args.cooldown_frac and args.cooldown_trellis_weight != cur_tw:
            in_cooldown = True
            cur_tw = args.cooldown_trellis_weight
            tr_loader = build_train_loader(cur_tw)
            tr_iter = iter(tr_loader)
            print(f"[cooldown] step={step} ({h_done:.2f}h) switching trellis_weight -> {cur_tw}", flush=True)

        lr = lr_now(h_done)
        for gp in opt.param_groups:
            gp["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_stats = {"loss": 0.0, "iou": 0.0, "blk_acc": 0.0}
        try:
            for _ in range(args.grad_accum):
                g32, g64, caps, tiers = next_batch()
                g32 = g32.to(dev, non_blocking=True)
                g64 = g64.to(dev, non_blocking=True)
                tiers = tiers.to(dev, non_blocking=True)
                g32_in = degrade_batch_32(
                    g32, tok, tok_dtype,
                    p_tok=args.p_tok, p_jitter=args.p_jitter, p_morph=args.p_morph, p_patch=args.p_patch,
                )
                caps_list = [("" if random.random() < args.cond_drop else c) for c in caps]
                th, tp = text(caps_list)
                prev = make_prev64_train(g32_in, g64, p_partial=args.p_partial)
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=use_amp):
                    occ, feat = model.forward_features(g32_in, th, tp, tiers, prev)
                    loss, st = refiner_loss(model, occ, feat, g32_in, g64, prev, shape_boost=args.shape_boost)
                (loss / args.grad_accum).backward()
                for k in step_stats:
                    step_stats[k] += st[k] / args.grad_accum
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if args.batch <= 2:
                raise
            args.batch //= 2
            args.grad_accum *= 2
            tr_loader = build_train_loader(cur_tw)
            tr_iter = iter(tr_loader)
            print(f"[OOM] adjusted microbatch -> {args.batch}x{args.grad_accum}", flush=True)
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            if warm_started:
                d = max(args.ema_warm_start, d)
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1.0 - d)
        step += 1
        running.append(step_stats)

        if step % 50 == 0:
            el = max(time.time() - t0, 1e-6)
            samp_s = 50 * args.batch * args.grad_accum / el
            ml = float(np.mean([r["loss"] for r in running]))
            mi = float(np.mean([r["iou"] for r in running]))
            mb = float(np.mean([r["blk_acc"] for r in running]))
            print(
                f"step {step:6d} | loss {ml:.4f} | iou {mi:.3f} | blk {mb:.3f} | "
                f"lr {lr:.2e} | {samp_s:5.1f} samp/s | {hours():.2f}h",
                flush=True,
            )
            running, t0 = [], time.time()

        stop = (
            interrupted[0]
            or (args.max_steps > 0 and step >= args.max_steps)
            or (args.hours > 0 and hours() >= args.hours)
        )

        if step % args.eval_every == 0 or stop:
            ev = evaluate(ema, va_loader, tok, tok_dtype, text, compute_dtype, dev)
            rec = {"step": step, "hours": round(hours(), 3), "lr": lr, **ev}
            print("EVAL", rec, flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if ev["val_loss"] < best:
                best = ev["val_loss"]
                save("best.pt", hours(), weights_only=True)
            save("last.pt", hours(), weights_only=False)
            last_save = t0 = time.time()

        if step % args.preview_every == 0 or (stop and not interrupted[0]):
            render_preview(ema, text, args.eval_dir, args.out / f"preview_{step:06d}.png", compute_dtype, dev)
            t0 = time.time()

        if time.time() - last_save > args.save_minutes * 60:
            save("last.pt", hours(), weights_only=False)
            last_save = time.time()

        if stop:
            print(f"FINISHED step={step} best_val={best:.5f} elapsed={hours():.2f}h", flush=True)
            break

    log_f.close()


if __name__ == "__main__":
    main()
