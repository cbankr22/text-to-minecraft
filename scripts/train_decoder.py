"""Train a bigger decoder for an existing tokenizer, keeping its encoder and latent space.

    .venv/Scripts/python scripts/train_decoder.py --hours 7          # data/runs/decoder_big

The flow model generates the tokenizer's latent, so a better decoder for the *same* latent
makes every generated build sharper without retraining the flow model. The encoder, FSQ and
block embedding are copied from --tokenizer and frozen; only the new decoder
(ttmc/vqvae.py build_decoder, residual blocks at every resolution) trains.

Evaluation uses the tokenizer run's pinned held-out objects (val_uids.json), so its numbers
compare directly with the old decoder's, which are measured first ("baseline" in log.jsonl).
Writes best.pt (a complete tokenizer checkpoint for load_tokenizer / export_onnx --tokenizer),
last.pt (+ optimizer, for --auto-resume), log.jsonl, recon_<step>.png (original | old | new).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.dataset import VoxelDataset, load_manifest, split  # noqa: E402
from ttmc.render import contact_sheet, render_iso  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402
from ttmc.vqvae import VoxelVQVAE, load_tokenizer, project_path, recon_loss, recon_metrics  # noqa: E402

DATA = ROOT / "data" / "objaverse"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/runs/vqvae32b/last.pt")
    ap.add_argument("--out", default=str(ROOT / "data" / "runs" / "decoder_big"))
    ap.add_argument("--dec-channels", default="384,192,96")
    ap.add_argument("--dec-blocks", default="3,2,1")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--hours", type=float, default=7)
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-objects", type=int, default=640)
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--stop-file", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    old = load_tokenizer(args.tokenizer).requires_grad_(False)
    ck_cfg = torch.load(project_path(args.tokenizer), map_location="cpu")["config"]
    dec_ch = tuple(int(v) for v in args.dec_channels.split(","))
    dec_bl = tuple(int(v) for v in args.dec_blocks.split(","))
    config = {**ck_cfg, "dec_channels": dec_ch, "dec_blocks": dec_bl, "encoder_from": args.tokenizer}
    model = VoxelVQVAE(ck_cfg["vocab"], channels=tuple(ck_cfg["channels"]), levels=tuple(ck_cfg["levels"]),
                       dec_channels=dec_ch, dec_blocks=dec_bl).to(dev)
    model.embed.load_state_dict(old.embed.state_dict())
    model.encoder.load_state_dict(old.encoder.state_dict())
    model.embed.requires_grad_(False)
    model.encoder.requires_grad_(False)
    model.embed.eval()
    model.encoder.eval()
    params = list(model.decoder.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print(f"decoder {sum(p.numel() for p in params) / 1e6:.1f}M params "
          f"(old {sum(p.numel() for p in old.decoder.parameters()) / 1e6:.1f}M)", flush=True)

    # data: same license filter as the release, val = the tokenizer run's pinned held-out objects
    val_file = project_path(Path(args.tokenizer).parent / "val_uids.json")
    pinned = set(json.loads(val_file.read_text())) if val_file.exists() else None
    tr_rows, va_rows = split(load_manifest(DATA / "manifest.jsonl", licenses={"by", "cc0"}), val_uids=pinned)
    vox = DATA / "vox32"
    va_rows =[r for r in va_rows if (vox / f"{r['uid']}.npz").exists()][:args.val_objects]
    train_ds = SafeDataset(tr_rows, vox, augment=True)
    val_ds = VoxelDataset(va_rows, vox)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                          persistent_workers=True, pin_memory=True)
    val_dl = DataLoader(val_ds, args.batch, num_workers=0)
    print(f"train {len(train_ds)}  val {len(val_ds)}", flush=True)

    @torch.no_grad()
    def evaluate(net) -> dict:
        net.eval()
        tot, n = {"loss": 0.0, "occ_iou": 0.0, "block_acc": 0.0}, 0
        for batch in val_dl:
            x = batch["blocks"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q, _ = net.encode(x)
                logits = net.decode(q)
            tot["loss"] += recon_loss(logits, x).item()
            for k, v in recon_metrics(logits, x).items():
                tot[k] += v
            n += 1
        net.train()
        model.embed.eval()
        model.encoder.eval()
        return {k: round(v / max(n, 1), 4) for k, v in tot.items()}

    step, best, t_used = 0, float("inf"), 0.0
    log = open(out / "log.jsonl", "a")
    if args.auto_resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        model.decoder.load_state_dict(ck["decoder"])
        opt.load_state_dict(ck["opt"])
        step, best, t_used = ck["step"], ck["best"], ck["hours_used"]
        print(f"resumed at step {step}", flush=True)
    else:
        base = evaluate(old)
        base["baseline"] = args.tokenizer
        print("baseline (old decoder)", base, flush=True)
        log.write(json.dumps(base) + "\n")
        log.flush()

    def lr_at(hours_done: float) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = min(1.0, hours_done / args.hours)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))

    def save(name: str, hours_done: float, full: bool) -> None:
        state = {"model": model.state_dict(), "config": config, "step": step}
        if full:
            state.update(decoder=model.decoder.state_dict(), opt=opt.state_dict(), best=best, hours_used=hours_done)
        torch.save(state, out / (name + ".tmp"))
        os.replace(out / (name + ".tmp"), out / name)

    def sheet(path: Path) -> None:
        _, rgb = block_vocab()
        model.eval()
        tiles = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, min(12, len(val_ds))):
                x = val_ds[i]["blocks"][None].to(dev)
                q, _ = model.encode(x)
                views = [x[0].cpu().numpy(), old.decode(q).argmax(1)[0].cpu().numpy(),
                         model.decode(q).argmax(1)[0].cpu().numpy()]
                tiles.append(([render_iso(rgb[v].astype(np.uint8), v > 0, 200) for v in views],
                              "original | old decoder | new decoder"))
        contact_sheet(tiles, cols=2).save(path)
        model.train()
        model.embed.eval()
        model.encoder.eval()

    stop_file = Path(args.stop_file) if args.stop_file else None
    t_start = time.time() - t_used * 3600
    hours = lambda: (time.time() - t_start) / 3600  # noqa: E731
    t0, running, done = time.time(), [], False
    model.decoder.train()
    while not done:
        for batch in train_dl:
            for g in opt.param_groups:
                g["lr"] = lr_at(hours())
            x = batch["blocks"].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    q, _ = model.encode(x)
                logits = model.decode(q)
            loss = recon_loss(logits, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            running.append(loss.item())
            if step % 100 == 0:
                print(f"step {step}  loss {np.mean(running):.4f}  lr {opt.param_groups[0]['lr']:.2e}  "
                      f"{100 * args.batch / (time.time() - t0):.0f} samples/s  "
                      f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB  {hours():.2f} h", flush=True)
                running, t0 = [], time.time()
            done = (hours() >= args.hours or step >= args.steps
                    or (stop_file is not None and stop_file.exists()))
            if step % args.eval_every == 0 or done:
                ev = evaluate(model)
                ev.update(step=step, hours=round(hours(), 2))
                print("eval", ev, flush=True)
                log.write(json.dumps(ev) + "\n")
                log.flush()
                if ev["loss"] < best:
                    best = ev["loss"]
                    save("best.pt", hours(), full=False)
                save("last.pt", hours(), full=True)
                if step % (args.eval_every * 5) == 0 or done:
                    sheet(out / f"recon_{step:06d}.png")
                t0 = time.time()
            if done:
                break
    print(f"finished at step {step}", flush=True)


class SafeDataset(VoxelDataset):
    """Skips objects whose grid file is missing or unreadable (the manifest has a few)."""

    def __getitem__(self, i: int) -> dict:
        for _ in range(10):
            try:
                return super().__getitem__(i)
            except (FileNotFoundError, OSError, ValueError, KeyError):
                i = random.randrange(len(self.rows))
        raise RuntimeError("too many unreadable grids")


if __name__ == "__main__":
    main()
