"""Quartz 64^3 Discrete-Block Refiner (32^3 -> 64^3).

Takes a 32^3 Minecraft block grid (e.g. from Cobble / Stage 1, or a downsampled build) plus a CLIP
text prompt and refines it to a crisp 64^3 Minecraft block grid in native Minecraft (Y, Z, X) frame:

  - Dual-branch 3D ResUNet with 16^3 CLIP cross-attention, 8^3 global DiT bottleneck, and
    PixelShuffle3D 2x2x2 sub-voxel upsampling (exact inverse geometry of 2x downsampling).
  - Two-head sparse output:
      1. Geometry head: 64^3 binary occupancy logits trained with surface-band BCE + Soft Dice.
      2. Discrete palette head: 149 Minecraft block logits (blocks.json IDs 1..149) evaluated
         ONLY on occupied voxels (10x faster/smaller than dense 64^3x150, zero OKLab snapping).
  - Self-conditioned iterative refinement (prev64 with MASK_ID=150): supports both instant
    1-pass refinement and multi-pass MaskGIT-style surface refinement from the same checkpoint.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from ttmc.voxelize import block_vocab, srgb_to_oklab

AIR_ID: int = 0
NUM_BLOCKS: int = 149
MASK_ID: int = 150
VOCAB_SIZE: int = 151  # 0=air, 1..149=Minecraft blocks, 150=MASK
OKLAB_AB_SCALE: float = 0.35

TIER_TO_ID: dict[str, int] = {"obj64": 0, "trellis64": 1}


def build_vocab_oklab_table() -> torch.Tensor:
    """Return (151, 3) float32 normalized OKLab table in ~[-1, 1] for IDs 0..150."""
    _, rgb = block_vocab()
    assert len(rgb) == NUM_BLOCKS + 1, f"Expected {NUM_BLOCKS + 1} vocab entries, got {len(rgb)}"
    lab = srgb_to_oklab(rgb[1:])  # (149, 3)
    scaled = np.stack(
        [2.0 * lab[:, 0] - 1.0, lab[:, 1] / OKLAB_AB_SCALE, lab[:, 2] / OKLAB_AB_SCALE],
        axis=-1,
    ).astype(np.float32)
    table = np.zeros((VOCAB_SIZE, 3), dtype=np.float32)
    table[1 : NUM_BLOCKS + 1] = scaled
    return torch.from_numpy(table)


def pool_clip_eos(text_h: torch.Tensor, text_pad: torch.Tensor) -> torch.Tensor:
    """Pool CLIP EOS token (last non-pad token)."""
    eos = (~text_pad).to(torch.long).sum(dim=1).clamp_min(1) - 1
    idx = eos[:, None, None].expand(-1, 1, text_h.shape[-1])
    return text_h.gather(1, idx).squeeze(1)


def pixel_shuffle_3d(x: torch.Tensor, s: int = 2) -> torch.Tensor:
    B, C, Y, Z, X = x.shape
    c_out = C // (s ** 3)
    x = x.reshape(B, c_out, s, s, s, Y, Z, X).permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
    return x.reshape(B, c_out, Y * s, Z * s, X * s)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, ctx_dim: int | None = None):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.hd = d // heads
        cd = d if ctx_dim is None else ctx_dim
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(cd, d)
        self.v = nn.Linear(cd, d)
        self.o = nn.Linear(d, d)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None, attn_mask: torch.Tensor | None = None):
        B, L, D = x.shape
        src = x if ctx is None else ctx
        S = src.shape[1]
        q = self.qn(self.q(x).reshape(B, L, self.h, self.hd)).permute(0, 2, 1, 3)
        k = self.kn(self.k(src).reshape(B, S, self.h, self.hd)).permute(0, 2, 1, 3)
        v = self.v(src).reshape(B, S, self.h, self.hd).permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o(out.permute(0, 2, 1, 3).reshape(B, L, D))


class DiTBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(d, heads)
        self.n2 = nn.LayerNorm(d, eps=1e-6)
        self.cross = Attention(d, heads)
        self.n3 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, ctx: torch.Tensor, attn_mask: torch.Tensor):
        s1, k1, g1, s2, k2, g2 = self.ada(F.silu(c))[:, None].chunk(6, dim=-1)
        x = x + g1 * self.attn(self.n1(x) * (1.0 + k1) + s1)
        x = x + self.cross(self.n2(x), ctx, attn_mask)
        return x + g2 * self.mlp(self.n3(x) * (1.0 + k2) + s2)


class FiLMResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.skip = nn.Conv3d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(F.silu(c)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class CrossAttn3D(nn.Module):
    """Text cross-attention at 16^3 (4096 x 77) with zero-init residual gate."""

    def __init__(self, ch: int, text_dim: int, heads: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(ch, eps=1e-6)
        self.cross = Attention(ch, heads, ctx_dim=text_dim)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, text_h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, C, Y, Z, X = x.shape
        tok = x.permute(0, 2, 3, 4, 1).reshape(B, Y * Z * X, C)
        out = self.cross(self.norm(tok), text_h, attn_mask)
        out = out.reshape(B, Y, Z, X, C).permute(0, 4, 1, 2, 3).contiguous()
        return x + self.gate * out


class PixelShuffleUp3D(nn.Module):
    """Exact 2x2x2 sub-voxel upsampling (aligns 1-to-1 with down2)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pixel_shuffle_3d(self.conv(x), 2)


class QuartzRefiner64(nn.Module):
    """32^3 -> 64^3 Discrete-Block Refiner with global 8^3 DiT + CLIP cross-attention."""

    def __init__(
        self,
        c0: int = 40,
        c1: int = 80,
        c2: int = 160,
        d_bot: int = 384,
        bot_layers: int = 4,
        bot_heads: int = 6,
        emb_dim: int = 16,
        text_dim: int = 512,
        num_tiers: int = 2,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.cfg = dict(
            c0=c0,
            c1=c1,
            c2=c2,
            d_bot=d_bot,
            bot_layers=bot_layers,
            bot_heads=bot_heads,
            emb_dim=emb_dim,
            text_dim=text_dim,
            num_tiers=num_tiers,
        )
        self.use_checkpoint = use_checkpoint

        self.register_buffer("vocab_lab", build_vocab_oklab_table(), persistent=True)
        self.block_emb = nn.Embedding(VOCAB_SIZE, emb_dim)

        # Normalized 3D coordinate grids in [-1, 1] (Y, Z, X)
        for res, name in ((32, "coords32"), (64, "coords64")):
            g = torch.linspace(-1.0, 1.0, res)
            yy, zz, xx = torch.meshgrid(g, g, g, indexing="ij")
            self.register_buffer(name, torch.stack([yy, zz, xx], dim=0).unsqueeze(0), persistent=False)

        # Conditioning vector c (pooled CLIP + tier) and token context ctx
        self.pool_proj = nn.Linear(text_dim, d_bot)
        self.text_proj = nn.Linear(text_dim, d_bot)
        self.tier_emb = nn.Embedding(num_tiers, d_bot)
        nn.init.normal_(self.tier_emb.weight, std=0.02)
        self.bot_pos = nn.Parameter(torch.randn(1, 512, d_bot) * 0.02)

        # Coarse 32^3 encoder stem: emb_dim + 3 lab + 1 solid + 3 coords
        self.stem32 = nn.Conv3d(emb_dim + 7, c1, 3, padding=1)
        self.enc32 = FiLMResBlock3D(c1, c1, d_bot)

        # Fine 64^3 encoder stem: 3 up32_lab + 1 up32_solid + emb_dim prev + 3 prev_lab + 1 mask + 1 solid + 3 coords
        self.stem64 = nn.Conv3d(emb_dim + 12, c0, 3, padding=1)
        self.enc0 = FiLMResBlock3D(c0, c0, d_bot)

        self.down1 = nn.Conv3d(c0, c1, 3, stride=2, padding=1)  # 32^3
        self.fuse32 = nn.Conv3d(c1 * 2, c1, 1)
        self.enc1a = FiLMResBlock3D(c1, c1, d_bot)
        self.enc1b = FiLMResBlock3D(c1, c1, d_bot)

        self.down2 = nn.Conv3d(c1, c2, 3, stride=2, padding=1)  # 16^3
        self.enc2a = FiLMResBlock3D(c2, c2, d_bot)
        self.enc2b = FiLMResBlock3D(c2, c2, d_bot)
        self.enc2_xattn = CrossAttn3D(c2, text_dim, heads=4)

        self.down3 = nn.Conv3d(c2, d_bot, 3, stride=2, padding=1)  # 8^3
        self.bot_blocks = nn.ModuleList([DiTBlock(d_bot, bot_heads) for _ in range(bot_layers)])
        self.bot_norm = nn.LayerNorm(d_bot, eps=1e-6)

        # Decoder with PixelShuffle3D
        self.up2 = PixelShuffleUp3D(d_bot, c2)  # 16^3
        self.dec2a = FiLMResBlock3D(c2 * 2, c2, d_bot)
        self.dec2b = FiLMResBlock3D(c2, c2, d_bot)
        self.dec2_xattn = CrossAttn3D(c2, text_dim, heads=4)

        self.up1 = PixelShuffleUp3D(c2, c1)  # 32^3
        self.dec1a = FiLMResBlock3D(c1 * 2, c1, d_bot)
        self.dec1b = FiLMResBlock3D(c1, c1, d_bot)

        self.up0 = PixelShuffleUp3D(c1, c0)  # 64^3
        self.dec0a = FiLMResBlock3D(c0 * 2, c0, d_bot)
        self.dec0b = FiLMResBlock3D(c0, c0, d_bot)

        self.out_norm = nn.GroupNorm(min(8, c0), c0)
        self.occ_head = nn.Conv3d(c0, 1, 1)
        self.block_head = nn.Sequential(
            nn.Linear(c0, 128),
            nn.SiLU(),
            nn.Linear(128, NUM_BLOCKS),
        )

    def _run_res(self, mod: nn.Module, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return grad_ckpt(mod, x, c, use_reentrant=False)
        return mod(x, c)

    def forward_features(
        self,
        blocks32: torch.Tensor,           # (B, 32, 32, 32) long in 0..149
        text_h: torch.Tensor,             # (B, 77, text_dim)
        text_pad: torch.Tensor,           # (B, 77) bool (True=pad)
        tier_id: torch.Tensor,            # (B,) long
        prev64: torch.Tensor | None = None,  # (B, 64, 64, 64) long in 0..150
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (occ_logits (B, 1, 64, 64, 64), feat (B, c0, 64, 64, 64))."""
        B = blocks32.shape[0]
        dev = blocks32.device
        dtype = text_h.dtype if text_h.is_floating_point() else torch.float32

        if prev64 is None:
            prev64 = torch.full((B, 64, 64, 64), MASK_ID, dtype=torch.long, device=dev)

        pooled = pool_clip_eos(text_h, text_pad)
        c = self.pool_proj(pooled) + self.tier_emb(tier_id)
        ctx = self.text_proj(text_h)
        attn_mask = ~text_pad[:, None, None, :]

        # Coarse 32^3 branch
        emb32 = self.block_emb(blocks32).permute(0, 4, 1, 2, 3).contiguous()
        lab32 = self.vocab_lab[blocks32].permute(0, 4, 1, 2, 3).contiguous().to(emb32.dtype)
        sol32 = (blocks32 > 0).unsqueeze(1).to(emb32.dtype)
        c32 = self.coords32.to(emb32.dtype).expand(B, -1, -1, -1, -1)
        f32 = self._run_res(self.enc32, self.stem32(torch.cat([emb32, lab32, sol32, c32], dim=1)), c)

        # Fine 64^3 branch
        up32_lab = F.interpolate(lab32, scale_factor=2.0, mode="nearest")
        up32_sol = F.interpolate(sol32, scale_factor=2.0, mode="nearest")
        emb64 = self.block_emb(prev64).permute(0, 4, 1, 2, 3).contiguous()
        lab64 = self.vocab_lab[prev64].permute(0, 4, 1, 2, 3).contiguous().to(emb64.dtype)
        is_mask = (prev64 == MASK_ID).unsqueeze(1).to(emb64.dtype)
        is_sol = ((prev64 > 0) & (prev64 < MASK_ID)).unsqueeze(1).to(emb64.dtype)
        c64 = self.coords64.to(emb64.dtype).expand(B, -1, -1, -1, -1)
        inp64 = torch.cat([up32_lab, up32_sol, emb64, lab64, is_mask, is_sol, c64], dim=1)

        # Encoder
        h0 = self._run_res(self.enc0, self.stem64(inp64), c)
        h1_in = self.fuse32(torch.cat([self.down1(h0), f32], dim=1))
        h1 = self._run_res(self.enc1b, self._run_res(self.enc1a, h1_in, c), c)
        h2 = self._run_res(self.enc2b, self._run_res(self.enc2a, self.down2(h1), c), c)
        h2 = self.enc2_xattn(h2, text_h.to(h2.dtype), attn_mask)

        # 8^3 Global DiT bottleneck
        hb = self.down3(h2)
        tok = hb.permute(0, 2, 3, 4, 1).reshape(B, 512, -1) + self.bot_pos.to(hb.dtype)
        for blk in self.bot_blocks:
            if self.use_checkpoint and self.training:
                tok = grad_ckpt(blk, tok, c, ctx.to(tok.dtype), attn_mask, use_reentrant=False)
            else:
                tok = blk(tok, c, ctx.to(tok.dtype), attn_mask)
        tok = self.bot_norm(tok)
        hb = tok.reshape(B, 8, 8, 8, -1).permute(0, 4, 1, 2, 3).contiguous()

        # Decoder
        d2 = self._run_res(self.dec2b, self._run_res(self.dec2a, torch.cat([self.up2(hb), h2], dim=1), c), c)
        d2 = self.dec2_xattn(d2, text_h.to(d2.dtype), attn_mask)
        d1 = self._run_res(self.dec1b, self._run_res(self.dec1a, torch.cat([self.up1(d2), h1], dim=1), c), c)
        d0 = self._run_res(self.dec0b, self._run_res(self.dec0a, torch.cat([self.up0(d1), h0], dim=1), c), c)

        feat = F.silu(self.out_norm(d0))
        occ_logits = self.occ_head(feat)
        return occ_logits, feat

    def predict_blocks_at(self, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Evaluate block_head ONLY at bool mask (B, 64, 64, 64) -> (N_true, 149) logits."""
        # feat: (B, C, 64, 64, 64) -> (B, 64, 64, 64, C)
        f = feat.permute(0, 2, 3, 4, 1)[mask]
        if f.shape[0] == 0:
            return f.new_empty((0, NUM_BLOCKS))
        return self.block_head(f)


def active_band_64(blocks32: torch.Tensor, extra_occ64: torch.Tensor | None = None) -> torch.Tensor:
    """Boolean (B, 64, 64, 64) band around 2x-upsampled blocks32 (and optional target occ)."""
    up_occ = F.interpolate((blocks32 > 0).unsqueeze(1).float(), scale_factor=2.0, mode="nearest")
    if extra_occ64 is not None:
        up_occ = torch.maximum(up_occ, (extra_occ64 > 0).unsqueeze(1).float())
    dilated = F.max_pool3d(up_occ, kernel_size=3, stride=1, padding=1)
    return dilated.squeeze(1) > 0.5


def make_prev64_train(
    blocks32: torch.Tensor,
    target64: torch.Tensor,
    p_partial: float = 0.5,
) -> torch.Tensor:
    """Build self-conditioned prev64 for training:
      - With prob (1 - p_partial): all MASK_ID (teaches 1-pass 32^3 -> 64^3).
      - With prob p_partial: outside active band = known air (0), inside active band randomly
        keep (1 - mask_ratio) of target64 and mask mask_ratio ~ U(0.15, 0.85) (matches inference!).
    """
    B = target64.shape[0]
    dev = target64.device
    prev = torch.full_like(target64, MASK_ID)
    band = active_band_64(blocks32, target64)
    for i in range(B):
        if torch.rand((), device=dev).item() < p_partial:
            m_ratio = 0.15 + 0.70 * torch.rand((), device=dev).item()
            p_i = torch.zeros_like(target64[i])  # outside band = known air
            keep = band[i] & (torch.rand((64, 64, 64), device=dev) >= m_ratio)
            mask = band[i] & (~keep)
            p_i[keep] = target64[i][keep]
            p_i[mask] = MASK_ID
            prev[i] = p_i
    return prev


def refiner_loss(
    model: QuartzRefiner64,
    occ_logits: torch.Tensor,   # (B, 1, 64, 64, 64)
    feat: torch.Tensor,         # (B, c0, 64, 64, 64)
    blocks32: torch.Tensor,     # (B, 32, 32, 32) long
    target64: torch.Tensor,     # (B, 64, 64, 64) long
    prev64: torch.Tensor,       # (B, 64, 64, 64) long
    shape_boost: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Surface-weighted BCE + Soft Dice occupancy loss + sparse 149-class block CE + OKLab color aux.
    When shape_boost=True, adds 5x weight on the exact 2-voxel 3D surface boundary shell and boosts
    Soft Dice (1.6x) so 64^3 geometry/silhouettes get priority over fine coloring.
    """
    occ_l = occ_logits.squeeze(1).float()
    t_occ = (target64 > 0).float()
    band = active_band_64(blocks32, target64)
    is_masked = prev64 == MASK_ID

    # 1. Weighted BCE (focus on active band & masked voxels; extra 3D surface-edge weight if shape_boost)
    w = torch.where(band, 3.0, 0.4)
    if shape_boost:
        t_4d = t_occ.unsqueeze(1)
        dil = F.max_pool3d(t_4d, kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
        ero = (-F.max_pool3d(-t_4d, kernel_size=3, stride=1, padding=1)).squeeze(1) > 0.5
        edge = dil ^ ero  # exact 2-voxel 3D surface shell (surface solid + 1-voxel exterior air border)
        w = torch.where(edge, 5.5, w)
    w = torch.where(is_masked, w, w * 0.15)
    bce_raw = F.binary_cross_entropy_with_logits(occ_l, t_occ, reduction="none")
    loss_bce = (bce_raw * w).sum() / w.sum().clamp_min(1.0)

    # 2. Per-sample Soft Dice loss directly optimizing 64^3 IoU
    probs = torch.sigmoid(occ_l)
    inter = (probs * t_occ).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + t_occ.sum(dim=(1, 2, 3))
    loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

    # 3. Sparse discrete Minecraft block palette CE + perceptual OKLab expected-color loss
    solid_mask = target64 > 0
    blk_logits = model.predict_blocks_at(feat, solid_mask).float()
    if blk_logits.shape[0] > 0:
        tgt_cls = target64[solid_mask] - 1  # 0..148
        bw = torch.where(is_masked[solid_mask], 1.0, 0.15)
        ce_each = F.cross_entropy(blk_logits, tgt_cls, reduction="none", label_smoothing=0.02)
        loss_blk = (ce_each * bw).sum() / bw.sum().clamp_min(1.0)

        # Perceptual OKLab soft color distance
        blk_probs = F.softmax(blk_logits, dim=-1)
        palette_lab = model.vocab_lab[1 : NUM_BLOCKS + 1].float()  # (149, 3)
        pred_lab = blk_probs @ palette_lab
        tgt_lab = palette_lab[tgt_cls]
        lab_each = F.smooth_l1_loss(pred_lab, tgt_lab, reduction="none").mean(dim=-1)
        loss_lab = (lab_each * bw).sum() / bw.sum().clamp_min(1.0)
    else:
        loss_blk = occ_l.new_zeros(())
        loss_lab = occ_l.new_zeros(())

    if shape_boost:
        total = 1.2 * loss_bce + 1.6 * loss_dice + 0.45 * loss_blk + 0.18 * loss_lab
    else:
        total = loss_bce + 1.0 * loss_dice + 0.6 * loss_blk + 0.25 * loss_lab

    # Cheap monitoring metrics
    with torch.no_grad():
        pred_occ = probs > 0.5
        t_bool = target64 > 0
        iou = (pred_occ & t_bool).sum().float() / (pred_occ | t_bool).sum().clamp_min(1).float()
        blk_acc = (blk_logits.argmax(-1) == tgt_cls).float().mean() if blk_logits.shape[0] > 0 else occ_l.new_zeros(())

    stats = {
        "loss": float(total.item()),
        "bce": float(loss_bce.item()),
        "dice": float(loss_dice.item()),
        "blk": float(loss_blk.item()),
        "lab": float(loss_lab.item()),
        "iou": float(iou.item()),
        "blk_acc": float(blk_acc.item()),
    }
    return total, stats


@torch.no_grad()
def refine_64(
    model: QuartzRefiner64,
    blocks32: torch.Tensor,       # (B, 32, 32, 32) long
    text_h: torch.Tensor,         # (B, 77, text_dim)
    text_pad: torch.Tensor,       # (B, 77) bool
    uncond_h: torch.Tensor | None = None,
    uncond_pad: torch.Tensor | None = None,
    tier: int | str = "trellis64",
    steps: int = 1,
    cfg: float = 1.0,
    occ_thresh: float = 0.5,
    autocast_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Refine 32^3 Minecraft blocks -> 64^3 Minecraft blocks (B, 64, 64, 64) uint8."""
    dev = next(model.parameters()).device
    blocks32 = blocks32.to(dev, dtype=torch.long)
    B = blocks32.shape[0]
    tier_idx = TIER_TO_ID[tier] if isinstance(tier, str) else int(tier)
    tier_t = torch.full((B,), tier_idx, dtype=torch.long, device=dev)
    th, tp = text_h.to(dev), text_pad.to(dev)
    use_cfg = (cfg != 1.0) and (uncond_h is not None) and (uncond_pad is not None)
    uh, up = (uncond_h.to(dev), uncond_pad.to(dev)) if use_cfg else (None, None)
    use_amp = dev.type == "cuda" and autocast_dtype != torch.float32

    prev64 = torch.full((B, 64, 64, 64), MASK_ID, dtype=torch.long, device=dev)
    band = active_band_64(blocks32)

    for s in range(max(1, steps)):
        with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=use_amp):
            occ_c, feat_c = model.forward_features(blocks32, th, tp, tier_t, prev64)
            if use_cfg:
                occ_u, feat_u = model.forward_features(blocks32, uh, up, tier_t, prev64)
                occ_logits = occ_u.float() + cfg * (occ_c.float() - occ_u.float())
            else:
                occ_logits = occ_c.float()

        occ_prob = torch.sigmoid(occ_logits.squeeze(1))
        is_last = (s == steps - 1)

        if is_last:
            # Finalize every remaining masked voxel
            rem = prev64 == MASK_ID
            new_air = rem & (occ_prob <= occ_thresh)
            new_sol = rem & (occ_prob > occ_thresh)
            prev64[new_air] = AIR_ID
            if new_sol.any():
                with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=use_amp):
                    bl_c = model.predict_blocks_at(feat_c, new_sol).float()
                    if use_cfg:
                        bl_u = model.predict_blocks_at(feat_u, new_sol).float()
                        bl = bl_u + cfg * (bl_c - bl_u)
                    else:
                        bl = bl_c
                prev64[new_sol] = bl.argmax(-1) + 1
        else:
            # Outside active band: lock obvious air immediately
            far_air = (prev64 == MASK_ID) & (~band) & (occ_prob < 0.05)
            prev64[far_air] = AIR_ID

            # Inside active band (plus any high-prob outside): lock top quantile by confidence
            target_cum = 1.0 - math.cos((s + 1) / steps * (math.pi / 2.0))
            active = band | (occ_prob > 0.05)
            for i in range(B):
                rem_i = (prev64[i] == MASK_ID) & active[i]
                n_active = int(active[i].sum().item())
                n_locked = int(((prev64[i] != MASK_ID) & active[i]).sum().item())
                n_need = max(0, int(round(target_cum * n_active)) - n_locked)
                n_rem = int(rem_i.sum().item())
                if n_need <= 0 or n_rem == 0:
                    continue
                n_pick = min(n_need, n_rem)
                # Lock solid and air proportionally to their predicted counts so high-confidence air never erodes surfaces
                pred_sol_i = rem_i & (occ_prob[i] > occ_thresh)
                pred_air_i = rem_i & (~pred_sol_i)
                n_ps = int(pred_sol_i.sum().item())
                n_pa = int(pred_air_i.sum().item())
                k_sol = min(n_ps, max(0, int(round(n_pick * (n_ps / max(n_rem, 1))))))
                k_air = min(n_pa, n_pick - k_sol)

                pick_mask = torch.zeros((64, 64, 64), dtype=torch.bool, device=dev)
                if k_sol > 0:
                    s_idx = torch.nonzero(pred_sol_i, as_tuple=False)
                    s_top = torch.topk(occ_prob[i][pred_sol_i], k=k_sol, largest=True).indices
                    sp = s_idx[s_top]
                    pick_mask[sp[:, 0], sp[:, 1], sp[:, 2]] = True
                if k_air > 0:
                    a_idx = torch.nonzero(pred_air_i, as_tuple=False)
                    a_top = torch.topk((1.0 - occ_prob[i])[pred_air_i], k=k_air, largest=True).indices
                    ap = a_idx[a_top]
                    pick_mask[ap[:, 0], ap[:, 1], ap[:, 2]] = True

                p_air = pick_mask & (occ_prob[i] <= occ_thresh)
                p_sol = pick_mask & (occ_prob[i] > occ_thresh)
                prev64[i][p_air] = AIR_ID
                if p_sol.any():
                    full_mask = torch.zeros((B, 64, 64, 64), dtype=torch.bool, device=dev)
                    full_mask[i] = p_sol
                    with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=use_amp):
                        bl_c = model.predict_blocks_at(feat_c, full_mask).float()
                        if use_cfg:
                            bl_u = model.predict_blocks_at(feat_u, full_mask).float()
                            bl = bl_u + cfg * (bl_c - bl_u)
                        else:
                            bl = bl_c
                    prev64[i][p_sol] = bl.argmax(-1) + 1

    return prev64.clamp(0, NUM_BLOCKS).to(torch.uint8)
