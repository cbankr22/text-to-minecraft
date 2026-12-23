"""Export Quartz 2.0 (64^3 Cascaded Discrete-Block Generator) to ONNX for the Fabric Minecraft mod.

Exports to --out (default mod/run/config/ttmc/quartz):
  - flow.onnx         Stage 1 FlowT2V (211M): (latent [B,512,5], t [B], text_h [B,77,512], text_pad [B,77]) -> velocity
  - refiner64.onnx    Stage 2 QuartzRefiner64 (42.4M): (blocks32 [B,32,32,32] u8, text_h [B,77,512], text_pad [B,77]) -> blocks64 [B,64,64,64] u8
  - quartz.json       Metadata, sampling defaults (steps, cfg, shift), and 150-entry Minecraft block palette
  - (Optional with --standalone: also copies clip_text.onnx, decoder.onnx, vocab.json, merges.txt;
     otherwise QuartzGenerator.java automatically shares those identical files from the parent config/ttmc/ dir!)

Verifies BOTH flow.onnx and refiner64.onnx numerically against PyTorch with ONNX Runtime.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttmc.flow import FlowT2V  # noqa: E402
from ttmc.quartz_refine import MASK_ID, QuartzRefiner64, refine_64  # noqa: E402
from ttmc.t2v import CLIP_NAME  # noqa: E402
from ttmc.voxelize import block_vocab  # noqa: E402

OPSET = 18


class Refiner64OnnxWrapper(nn.Module):
    """Single-pass 32^3 uint8 -> 64^3 uint8 wrapper around QuartzRefiner64 (static graph, zero dynamic ops)."""

    def __init__(self, model: QuartzRefiner64, tier_id: int = 1, occ_thresh: float = 0.46):
        super().__init__()
        self.model = model
        self.tier_id = int(tier_id)
        self.logit_thresh = float(math.log(occ_thresh / (1.0 - occ_thresh)))
        # Convert block_head Linear(40->128)->SiLU->Linear(128->149) to exact 1x1x1 Conv3d weights
        lin1, lin2 = model.block_head[0], model.block_head[2]
        self.register_buffer("bh_w1", lin1.weight.detach().float()[:, :, None, None, None].contiguous())
        self.register_buffer("bh_b1", lin1.bias.detach().float().contiguous())
        self.register_buffer("bh_w2", lin2.weight.detach().float()[:, :, None, None, None].contiguous())
        self.register_buffer("bh_b2", lin2.bias.detach().float().contiguous())

    def forward(self, blocks32_u8: torch.Tensor, text_h: torch.Tensor, text_pad: torch.Tensor) -> torch.Tensor:
        blocks32 = blocks32_u8.to(torch.long)
        B = blocks32.shape[0]
        dev = blocks32.device
        tier_t = torch.full((B,), self.tier_id, dtype=torch.long, device=dev)
        prev64 = torch.full((B, 64, 64, 64), MASK_ID, dtype=torch.long, device=dev)
        occ_logits, feat = self.model.forward_features(blocks32, text_h, text_pad, tier_t, prev64)
        h = F.silu(F.conv3d(feat, self.bh_w1, self.bh_b1))
        blk_logits = F.conv3d(h, self.bh_w2, self.bh_b2)
        blk_ids = blk_logits.argmax(dim=1) + 1  # (B, 64, 64, 64) in 1..149
        occ = occ_logits[:, 0] > self.logit_thresh
        return torch.where(occ, blk_ids, torch.zeros_like(blk_ids)).to(torch.uint8)


def export_onnx(model: nn.Module, args: tuple, path: Path, inputs: list[str], outputs: list[str],
                dynamic_batch: bool = True) -> None:
    dyn = {n: {0: "batch"} for n in inputs + outputs} if dynamic_batch else None
    t0 = time.time()
    torch.onnx.export(
        model, args, str(path),
        input_names=inputs, output_names=outputs,
        dynamic_axes=dyn, opset_version=OPSET, dynamo=False,
    )
    print(f"  exported {path.name}: {path.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", type=Path, default=ROOT / "data/runs/quartz_full/s1_b.pt")
    ap.add_argument("--s2", type=Path, default=ROOT / "data/runs/quartz_full/s2_b.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "mod/run/config/ttmc/quartz")
    ap.add_argument("--shared-from", type=Path, default=ROOT / "mod/run/config/ttmc",
                    help="parent dir already holding clip_text.onnx, decoder.onnx, vocab.json, merges.txt")
    ap.add_argument("--standalone", action="store_true",
                    help="also copy clip_text.onnx, decoder.onnx, vocab.json, merges.txt into --out")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=6.8)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--occ-thresh", type=float, default=0.46)
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.mha.set_fastpath_enabled(False)

    print(f"[export_quartz] Stage 1: {args.s1}", flush=True)
    ck1 = torch.load(args.s1, map_location="cpu", weights_only=False)
    cfg1 = ck1["config"]
    flow = FlowT2V(
        latent_dim=cfg1["latent_dim"], d=cfg1["d"], layers=cfg1["layers"], heads=cfg1["heads"],
    ).eval()
    flow.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck1["ema"].items()}, strict=True)
    s1_step = int(ck1.get("step", 0))
    del ck1

    print(f"[export_quartz] Stage 2: {args.s2}", flush=True)
    ck2 = torch.load(args.s2, map_location="cpu", weights_only=False)
    cfg2 = ck2["cfg"]
    ref_raw = QuartzRefiner64(**cfg2).eval()
    ref_raw.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck2["ema"].items()}, strict=True)
    s2_step = int(ck2.get("step", 0))
    del ck2
    ref_wrap = Refiner64OnnxWrapper(ref_raw, tier_id=1, occ_thresh=args.occ_thresh).eval()

    # Export Stage 1 flow.onnx (batch=2 dummy so dynamic batch works for CFG batch=2 and batch=1)
    with torch.no_grad():
        lat = torch.randn(2, flow.seq, flow.latent_dim)
        t = torch.tensor([0.7, 0.2], dtype=torch.float32)
        th2 = torch.randn(2, 77, 512)
        tp2 = torch.zeros(2, 77, dtype=torch.bool)
        tp2[:, 10:] = True
        flow_expected = flow(lat, t, th2, tp2).numpy()
        export_onnx(
            flow, (lat, t, th2, tp2), out / "flow.onnx",
            ["latent", "t", "text_h", "text_pad"], ["velocity"], dynamic_batch=True,
        )

        # Export Stage 2 refiner64.onnx (batch=1, static 64^3 graph)
        b32 = torch.randint(0, 150, (1, 32, 32, 32), dtype=torch.uint8)
        b32[0, 20:, :, :] = 0  # realistic half-empty 32^3 build
        th1 = th2[:1]
        tp1 = tp2[:1]
        ref_expected = ref_wrap(b32, th1, tp1).numpy()
        # Verify wrapper matches refine_64() identically in PyTorch!
        ref_py = refine_64(
            ref_raw, b32.long(), th1, tp1, tier=1, steps=1, cfg=1.0,
            occ_thresh=args.occ_thresh, autocast_dtype=torch.float32,
        ).numpy()
        assert np.array_equal(ref_expected, ref_py), "Refiner64OnnxWrapper differs from refine_64()!"
        print("  verified Refiner64OnnxWrapper == refine_64() bit-for-bit in PyTorch!", flush=True)

        export_onnx(
            ref_wrap, (b32, th1, tp1), out / "refiner64.onnx",
            ["blocks32", "text_h", "text_pad"], ["blocks64"], dynamic_batch=True,
        )

    if args.standalone:
        for fname in ("clip_text.onnx", "decoder.onnx", "vocab.json", "merges.txt"):
            src = args.shared_from / fname
            if src.exists():
                shutil.copy2(src, out / fname)
                print(f"  copied shared {fname}", flush=True)

    names, _ = block_vocab()
    meta = {
        "kind": "quartz_cascade_64",
        "version": "2.0",
        "res": 64,
        "coarse_res": 32,
        "seq": int(flow.seq),
        "latent_dim": int(flow.latent_dim),
        "context": 77,
        "steps": int(args.steps),
        "cfg": float(args.cfg),
        "shift": float(args.shift),
        "occ_thresh": float(args.occ_thresh),
        "s1_step": s1_step,
        "s2_step": s2_step,
        "blocks": list(names),
    }
    (out / "quartz.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  wrote {out / 'quartz.json'}", flush=True)

    if not args.skip_check:
        import onnxruntime as ort
        print("[export_quartz] Verifying ONNX Runtime numerical parity...", flush=True)
        sess_f = ort.InferenceSession(str(out / "flow.onnx"), providers=["CPUExecutionProvider"])
        got_f = sess_f.run(None, {
            "latent": lat.numpy(), "t": t.numpy(), "text_h": th2.numpy(), "text_pad": tp2.numpy(),
        })[0]
        err_f = float(np.abs(got_f - flow_expected).max())
        print(f"  check flow.onnx: max abs diff = {err_f:.2e}", flush=True)
        assert err_f < 5e-3, f"flow.onnx diff too large: {err_f}"
        del sess_f

        sess_r = ort.InferenceSession(str(out / "refiner64.onnx"), providers=["CPUExecutionProvider"])
        got_r = sess_r.run(None, {
            "blocks32": b32.numpy(), "text_h": th1.numpy(), "text_pad": tp1.numpy(),
        })[0]
        diff_frac = float((got_r != ref_expected).mean())
        print(f"  check refiner64.onnx: {diff_frac:.4%} voxels differ (exact match {(1 - diff_frac):.4%})", flush=True)
        assert diff_frac < 0.005, f"refiner64.onnx diff too large: {diff_frac}"
        del sess_r

    print(f"[export_quartz] DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
