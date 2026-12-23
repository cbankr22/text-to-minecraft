"""Train Quartz Stage 1 Flow DiT (211M) on balanced TRELLIS-text + Objaverse codes.

Upgrades over scripts/train_flow.py (leaving Cobble 1.0's original script untouched):
  - Exact source-weighted sampling (--trellis-weight 0.70 -> --cooldown-trellis-weight 0.90)
    without duplicating rows in codes.npy.
  - Proper warm-start EMA (--init): initializes BOTH model and ema from Cobble 1.0's converged
    EMA weights AND starts EMA decay at --ema-start (0.998) instead of 0.1 so step-1 cold AdamW
    gradients never shock the EMA weights!
  - Separate fixed-seed val_trellis and val_obj evaluation metrics logged every eval.
  - Saves compact fp16 EMA slim.pt at finish alongside best.pt and last.pt.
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
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.flow import FlowT2V, codes_to_latent, latent_to_codes, sample  # noqa: E402
from ttmc.render import contact_sheet, render_iso  # noqa: E402
from ttmc.t2v import TextEncoder  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402
from ttmc.vqvae import load_tokenizer  # noqa: E402

PREVIEW_PROMPTS = [
    "a medieval stone castle with towers", "a windmill", "a pirate ship", "a dragon",
    "a ferris wheel", "a steam locomotive", "a helicopter", "a small cottage with a red roof",
    "a red sports car", "a japanese pagoda", "a giraffe", "a wooden chair",
]


@torch.no_grad()
def preview(model, text, tok, path: Path, steps: int = 16, cfg: float = 7.5, shift: float = 3.0) -> None:
    _, vrgb = block_vocab()
    model.eval()
    torch.cuda.empty_cache()
    builds = []
    for seed in (0, 1):
        parts = []
        for j in range(0, len(PREVIEW_PROMPTS), 4):
            z = sample(model, text, PREVIEW_PROMPTS[j : j + 4], steps=steps, cfg=cfg, shift=shift, seed=seed)
            idx = latent_to_codes(z, tok.fsq).view(-1, 8, 8, 8)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                parts.append(tok.decode_indices(idx).argmax(1).cpu().numpy())
        builds.append(np.concatenate(parts, axis=0))
    tiles = []
    for i, p in enumerate(PREVIEW_PROMPTS):
        imgs = [render_iso(vrgb[b[i]].astype(np.uint8), b[i] > 0, 220) for b in builds]
        tiles.append((imgs, p))
    contact_sheet(tiles, cols=3).save(path)
    torch.cuda.empty_cache()
    model.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=ROOT / "data/runs/flow_big/best.pt",
                    help="warm-start EMA checkpoint (Cobble 1.0)")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "data/runs/vqvae32b/last.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=9e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--hours", type=float, default=5.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--trellis-weight", type=float, default=0.70)
    ap.add_argument("--cooldown-trellis-weight", type=float, default=0.90)
    ap.add_argument("--cooldown-frac", type=float, default=0.72)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema-warm-start", type=float, default=0.998,
                    help="floor for EMA decay when warm-starting from converged weights")
    ap.add_argument("--cond-drop", type=float, default=0.10)
    ap.add_argument("--short-prob", type=float, default=0.30)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--sample-every", type=int, default=8000)
    ap.add_argument("--save-minutes", type=float, default=20.0)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.codes / "meta.json").read_text(encoding="utf-8"))
    codes = np.load(args.codes / "codes.npy", mmap_mode="r")
    caps = meta["captions"]
    short = meta.get("short") or [[] for _ in caps]
    val = np.array(meta["val"], dtype=bool)
    src = meta.get("source") or ["objaverse"] * len(caps)
    is_teacher = np.array([s == "teacher" for s in src], dtype=bool)

    tr_t = np.nonzero((~val) & is_teacher)[0]
    tr_o = np.nonzero((~val) & (~is_teacher))[0]
    va_t = np.nonzero(val & is_teacher)[0]
    va_o = np.nonzero(val & (~is_teacher))[0]
    print(f"[s1] train: teacher={len(tr_t)}, obj={len(tr_o)} | val: teacher={len(va_t)}, obj={len(va_o)}", flush=True)

    tok = load_tokenizer(args.tokenizer, device=dev)
    tok.requires_grad_(False)
    text = TextEncoder(dev)

    ck_init = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = dict(ck_init["config"])
    try:
        cfg["tokenizer"] = args.tokenizer.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        cfg["tokenizer"] = args.tokenizer.as_posix()
    model = FlowT2V(latent_dim=cfg["latent_dim"], d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"]).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    step, best_t, hours_used = 0, float("inf"), 0.0
    if args.auto_resume and (args.out / "last.pt").exists():
        ck = torch.load(args.out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        best_t = float(ck.get("best_t", float("inf")))
        hours_used = float(ck.get("hours_used", 0.0))
        del ck
        print(f"[s1] resumed step={step}, best_t={best_t:.5f}, hours_used={hours_used:.2f}h", flush=True)
    else:
        sd = ck_init["ema"]
        model.load_state_dict(sd)
        ema.load_state_dict(sd)
        print(f"[s1] warm-started from {args.init} (EMA floor={args.ema_warm_start})", flush=True)
    del ck_init

    print(f"[s1] FlowT2V {sum(p.numel() for p in model.parameters())/1e6:.1f}M params | batch={args.batch} lr={args.lr} "
          f"mix={args.trellis_weight}->{args.cooldown_trellis_weight} hours={args.hours}", flush=True)

    def lr_now(h_done: float) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(args.warmup, 1)
        frac = (step / args.max_steps) if args.max_steps > 0 else (h_done / max(args.hours, 1e-6))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(frac, 1.0))))

    def sample_batch(bs: int, tw: float):
        if len(tr_t) > 0 and len(tr_o) > 0:
            n_t = int(round(bs * tw))
            n_o = bs - n_t
            pick = np.concatenate([
                np.random.choice(tr_t, n_t, replace=True),
                np.random.choice(tr_o, n_o, replace=True),
            ])
        elif len(tr_t) > 0:
            pick = np.random.choice(tr_t, bs, replace=True)
        else:
            pick = np.random.choice(tr_o, bs, replace=True)
        orient = np.random.randint(0, 8, bs)
        x = torch.from_numpy(codes[pick, orient].astype(np.int64)).to(dev, non_blocking=True)

        def cap_of(i: int) -> str:
            if random.random() < args.cond_drop:
                return ""
            if short[i] and random.random() < args.short_prob:
                return random.choice(short[i])
            return caps[i]

        return codes_to_latent(x, tok.fsq), [cap_of(int(i)) for i in pick]

    def flow_loss(net, x0, texts, t=None, noise=None):
        if t is None:
            t = torch.sigmoid(torch.randn(len(x0), device=dev))
        if noise is None:
            noise = torch.randn_like(x0)
        xt = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * noise
        h, pad = text(texts)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v = net(xt, t, h, pad)
        return F.mse_loss(v.float(), noise - x0)

    @torch.no_grad()
    def eval_pool(net, pool: np.ndarray, n: int = 256) -> float:
        if len(pool) == 0:
            return float("nan")
        net.eval()
        rng = np.random.RandomState(0)
        g = torch.Generator(device=dev).manual_seed(0)
        losses = []
        bs = min(args.batch, len(pool))
        for _ in range(max(1, -(-min(n, len(pool)) // bs))):
            pick = rng.choice(pool, bs, replace=(len(pool) < bs))
            x = torch.from_numpy(codes[pick, 0].astype(np.int64)).to(dev)
            x0 = codes_to_latent(x, tok.fsq)
            t = torch.rand(len(x0), device=dev, generator=g) * 0.9 + 0.05
            noise = torch.randn(x0.shape, device=dev, generator=g)
            losses.append(flow_loss(net, x0, [caps[int(i)] for i in pick], t, noise).item())
        net.train()
        return float(np.mean(losses))

    def save(name: str, h_done: float, weights_only: bool = False) -> None:
        tmp = args.out / (name + ".tmp")
        state = {"ema": {k: v.cpu() for k, v in ema.state_dict().items()},
                 "step": step, "best_t": best_t, "hours_used": h_done, "config": cfg}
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
    in_cooldown = False
    model.train()

    while True:
        h_done = hours()
        frac = (step / args.max_steps) if args.max_steps > 0 else (h_done / max(args.hours, 1e-6))
        tw = args.cooldown_trellis_weight if frac >= args.cooldown_frac else args.trellis_weight
        if frac >= args.cooldown_frac and not in_cooldown:
            in_cooldown = True
            print(f"[s1 cooldown] step={step} ({h_done:.2f}h) trellis_weight -> {tw}", flush=True)

        lr = lr_now(h_done)
        for gp in opt.param_groups:
            gp["lr"] = lr

        x0, texts = sample_batch(args.batch, tw)
        try:
            loss = flow_loss(model, x0, texts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
        except torch.OutOfMemoryError:
            del x0, texts
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if args.batch <= 4:
                raise
            args.batch //= 2
            print(f"[s1 OOM] batch -> {args.batch}", flush=True)
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = max(args.ema_warm_start, min(args.ema, (1 + step) / (10 + step)))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1.0 - d)
        step += 1
        running.append(float(loss.item()))

        if step % 100 == 0:
            el = max(time.time() - t0, 1e-6)
            print(f"step {step:6d} | loss {np.mean(running):.4f} | lr {lr:.2e} | tw {tw:.2f} | "
                  f"{100 * args.batch / el:5.1f} samp/s | {hours():.2f}h", flush=True)
            running, t0 = [], time.time()

        stop = (
            interrupted[0]
            or (args.max_steps > 0 and step >= args.max_steps)
            or (args.hours > 0 and hours() >= args.hours)
        )

        if step % args.eval_every == 0 or stop:
            vt = eval_pool(ema, va_t)
            vo = eval_pool(ema, va_o)
            rec = {"step": step, "hours": round(hours(), 3), "lr": lr, "tw": tw,
                   "val_trellis": round(vt, 5) if math.isfinite(vt) else None,
                   "val_obj": round(vo, 5) if math.isfinite(vo) else None}
            print("EVAL", rec, flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            score = vt if math.isfinite(vt) else vo
            if score < best_t:
                best_t = score
                save("best.pt", hours(), weights_only=True)
            save("last.pt", hours(), weights_only=False)
            last_save = t0 = time.time()

        if args.sample_every > 0 and (step % args.sample_every == 0 or (stop and not interrupted[0])):
            preview(ema, text, tok, args.out / f"samples_{step:06d}.png")
            t0 = time.time()

        if time.time() - last_save > args.save_minutes * 60:
            save("last.pt", hours(), weights_only=False)
            last_save = time.time()

        if stop:
            # Export fp16 slim weights (prefer best.pt EMA if saved) for fast download
            best_p = args.out / "best.pt"
            if best_p.exists():
                bck = torch.load(best_p, map_location="cpu", weights_only=False)
                src_ema = bck["ema"]
                slim_step = int(bck.get("step", step))
                del bck
            else:
                src_ema = ema.state_dict()
                slim_step = step
            slim = {"ema": {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in src_ema.items()},
                    "config": cfg, "step": slim_step, "best_t": best_t}
            torch.save(slim, args.out / "slim.pt")
            print(f"[s1] FINISHED step={step} best_t={best_t:.5f} (slim from step {slim_step}) elapsed={hours():.2f}h", flush=True)
            break

    log_f.close()


if __name__ == "__main__":
    main()
