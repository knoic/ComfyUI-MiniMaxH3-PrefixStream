"""Self-contained MiniMax H3 2D & 3D latent upscaler loader and runtime.

Architecture and 24-channel normalization constants follow LBH-123-AI's
``Comfyui_Minimax_h3_latent_Upscaler`` (MIT License, Copyright (c) 2026
LBH-123-AI) so ``minimax_h3_latent_upscaler_2d_conv_v1_*`` (including its
1-6 sharpness tier conditioning) and ``*_3d_conv_v1_*`` weights can both be
loaded behind ComfyUI's ``LATENT_UPSCALE_MODEL`` interface without requiring
``einops`` or external nodes.
"""
from __future__ import annotations

import gc
import logging
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("minimax_prefix_stream")

_LATENT_UPSCALE_FOLDER = "latent_upscale_models"
_VALID_EXTENSIONS = (".safetensors", ".pth")
_DEFAULT_CHUNK_FRAMES = 32
_MODEL_WEIGHT_CACHE: Dict[Tuple[str, str], Tuple[str, Any, Dict[str, Any]]] = {}

# Exact 24-channel MiniMax H3 VAE latent normalization stats (matching
# LBH-123-AI's training and inference code for 2d_conv_v1 / 3d_conv_v1).
H3_LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)
H3_LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
)

_DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _normalization(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if channels >= 32 else channels, channels)


def _zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.detach().zero_()
    return module


def _make_norm_tensors(device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(H3_LATENTS_MEAN, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(H3_LATENTS_STD, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    return mean, std


def _btchw_to_bt_chw(x: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = x.shape
    return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)


def _bt_chw_to_bcthw(x: torch.Tensor, b: int, t: int) -> torch.Tensor:
    _, c, h, w = x.shape
    return x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


class FourierScaleEmbedding2D(nn.Module):
    """Fourier encoding for (scale_h, scale_w) plus optional sharpness tier."""

    def __init__(self, embed_dim: int, num_frequencies: int = 16, tier_dim: int = 0):
        super().__init__()
        self.num_frequencies = int(num_frequencies)
        self.tier_dim = int(tier_dim)
        in_dim = 4 * self.num_frequencies + self.tier_dim
        self.linear = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        if self.tier_dim > 0:
            with torch.no_grad():
                self.linear[0].weight[:, 4 * self.num_frequencies:].zero_()

    def forward(self, scale_h: Any, scale_w: Any, tier: Any = None) -> torch.Tensor:
        dev = self.linear[0].weight.device
        if isinstance(scale_h, (float, int)):
            scale_h = torch.tensor([float(scale_h)], device=dev)
        if isinstance(scale_w, (float, int)):
            scale_w = torch.tensor([float(scale_w)], device=dev)
        sh = scale_h.to(device=dev, dtype=torch.float32)
        sw = scale_w.to(device=dev, dtype=torch.float32)
        if sh.dim() == 0:
            sh = sh.unsqueeze(0)
        if sw.dim() == 0:
            sw = sw.unsqueeze(0)

        freqs = 2.0 ** torch.arange(self.num_frequencies, device=dev, dtype=torch.float32)
        emb_h = torch.cat(
            [torch.sin(sh.unsqueeze(1) * freqs.unsqueeze(0)), torch.cos(sh.unsqueeze(1) * freqs.unsqueeze(0))],
            dim=1,
        )
        emb_w = torch.cat(
            [torch.sin(sw.unsqueeze(1) * freqs.unsqueeze(0)), torch.cos(sw.unsqueeze(1) * freqs.unsqueeze(0))],
            dim=1,
        )
        emb = torch.cat([emb_h, emb_w], dim=1)

        if self.tier_dim > 0:
            # Canonical zero phase corresponds to tier=1 (softest / lowest MSE).
            if tier is None:
                t = torch.ones(1, device=dev, dtype=torch.float32)
            elif isinstance(tier, (float, int)):
                t = torch.tensor([float(tier)], device=dev, dtype=torch.float32)
            else:
                t = tier.to(device=dev, dtype=torch.float32)
                if t.dim() == 0:
                    t = t.unsqueeze(0)
            t = t - 1.0
            t_freqs = 2.0 ** torch.arange(self.tier_dim // 2, device=dev, dtype=torch.float32)
            emb = torch.cat(
                [
                    emb,
                    torch.sin(t.unsqueeze(1) * t_freqs.unsqueeze(0)),
                    torch.cos(t.unsqueeze(1) * t_freqs.unsqueeze(0)),
                ],
                dim=1,
            )

        return self.linear(emb.to(dtype=self.linear[0].weight.dtype))


class CoordConv2D(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        yc = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xc = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        return torch.cat([x, yc, xc], dim=1)


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 16)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.SiLU(True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class LargeKernelBlock(nn.Module):
    def __init__(self, ch: int, ks: int = 7):
        super().__init__()
        self.norm = _normalization(ch)
        self.dw = nn.Conv2d(ch, ch, ks, padding=ks // 2, groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.dw(F.silu(self.norm(x))))


class PostUpsampleRefine(nn.Module):
    def __init__(self, ch: int, n: int = 2):
        super().__init__()
        layers: List[nn.Module] = []
        for i in range(n):
            layers.append(nn.Conv2d(ch, ch, 3, padding=1))
            if i < n - 1:
                layers.append(nn.SiLU(True))
        self.refine = nn.Sequential(*layers)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.refine(x)


class MultiScaleTemporalConv(nn.Module):
    def __init__(self, ch: int, kernel_sizes: Tuple[int, ...] = (3, 5, 9)):
        super().__init__()
        self.norm = _normalization(ch)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch),
                nn.Conv3d(ch, ch, 1),
            )
            for ks in kernel_sizes
        ])
        self.fusion = nn.Conv3d(ch * len(kernel_sizes), ch, 1)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t, _, _ = x.shape
        h = self.norm(_btchw_to_bt_chw(x))
        h = _bt_chw_to_bcthw(h, b, t)
        return x + self.fusion(torch.cat([br(F.silu(h)) for br in self.branches], dim=1))


class TemporalConv(nn.Module):
    def __init__(self, ch: int, ks: int = 5):
        super().__init__()
        self.norm = _normalization(ch)
        self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
        self.pwconv = nn.Conv3d(ch, ch, 1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t, _, _ = x.shape
        h = self.norm(_btchw_to_bt_chw(x))
        h = _bt_chw_to_bcthw(h, b, t)
        return x + self.pwconv(self.dwconv(F.silu(h)))


class ResBlockEmb(nn.Module):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float = 0.0,
        out_channels: Optional[int] = None,
        use_se: bool = True,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.out_channels = out_channels or channels
        self.in_layers = nn.Sequential(
            _normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels),
        )
        self.out_norm = _normalization(self.out_channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(p=dropout),
            _zero_module(nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)),
        )
        self.skip: nn.Module = (
            nn.Conv2d(channels, self.out_channels, 1)
            if self.out_channels != channels
            else nn.Identity()
        )
        self.se = SEBlock(self.out_channels, se_reduction) if use_se else None

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).to(dtype=h.dtype)
        while emb_out.ndim < h.ndim:
            emb_out = emb_out.unsqueeze(-1)
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1.0 + scale) + shift
        h = self.out_layers(h)
        if self.se is not None:
            h = self.se(h)
        return self.skip(x) + h


def _bilinear_taps(k: int) -> List[torch.Tensor]:
    taps: List[torch.Tensor] = []
    for a in range(k):
        t = (a + 0.5) / k - 0.5
        lo = math.floor(t)
        frac = t - lo
        v = torch.zeros(3)
        v[lo + 1] = 1.0 - frac
        v[lo + 2] = frac
        taps.append(v)
    return taps


class PSUpsample(nn.Module):
    """Exclusive integer-factor PixelShuffle(k) upsampler branch."""

    def __init__(self, channels: int, k: int = 2):
        super().__init__()
        self.k = int(k)
        if self.k < 2:
            raise ValueError(f"PixelShuffle factor must be >= 2, got {k}")
        self.conv = nn.Conv2d(
            channels,
            self.k * self.k * channels,
            3,
            padding=1,
            padding_mode="replicate",
        )
        self.ps = nn.PixelShuffle(self.k)
        self._init_bilinear_kernel()

    def _init_bilinear_kernel(self) -> None:
        k, c_in = self.k, self.conv.in_channels
        taps = _bilinear_taps(k)
        with torch.no_grad():
            w = torch.zeros_like(self.conv.weight)
            for a in range(k):
                for b in range(k):
                    ker = torch.outer(taps[a], taps[b])
                    idx = a * k + b
                    for c in range(c_in):
                        w[c * k * k + idx, c] = ker
            self.conv.weight.copy_(w)
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ps(self.conv(x))


class PSUpsampleBank(nn.Module):
    def __init__(self, channels: int, ks: List[int]):
        super().__init__()
        self.ks = sorted({int(k) for k in ks})
        if not self.ks or any(k < 2 for k in self.ks):
            raise ValueError(f"Invalid learned_upsample_ks: {ks}")
        self.branches = nn.ModuleDict({str(k): PSUpsample(channels, k) for k in self.ks})

    def select_k(self, scale: float) -> int:
        for k in self.ks:
            if abs(k - scale) <= 1e-3:
                return k
        for k in self.ks:
            if k > scale:
                return k
        return self.ks[-1]

    def forward(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        return self.branches[str(self.select_k(scale))](x)


class LatentResizer2D(nn.Module):
    """2D ConvResizer backbone matching LBH ``minimax_h3_latent_upscaler_2d_conv_v1``."""

    def __init__(
        self,
        in_channels: int = 24,
        in_blocks: int = 12,
        out_blocks: int = 12,
        channels: int = 640,
        dropout: float = 0.0,
        attn: bool = False,
        use_dual_scale: bool = True,
        use_coord: bool = False,
        use_se: bool = False,
        se_reduction: int = 8,
        use_large_kernel: bool = True,
        large_kernel_size: int = 7,
        large_kernel_every: int = 3,
        use_post_refine: bool = False,
        post_refine_layers: int = 2,
        dual_embed_freq: int = 16,
        embed_dim: int = 128,
        learned_upsample_ks: Optional[List[int]] = None,
        tier_dim: int = 0,
    ):
        super().__init__()
        self.use_dual_scale = bool(use_dual_scale)
        self.use_coord = bool(use_coord)
        self.tier_dim = int(tier_dim)

        if self.use_dual_scale:
            self.embed: nn.Module = FourierScaleEmbedding2D(embed_dim, dual_embed_freq, tier_dim=self.tier_dim)
        else:
            self.embed = nn.Sequential(nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

        conv_in_ch = in_channels + 2 if self.use_coord else in_channels
        self.coord_conv = CoordConv2D() if self.use_coord else None
        self.conv_in = nn.Conv2d(conv_in_ch, channels, 3, padding=1)
        self.learned_up = PSUpsampleBank(channels, learned_upsample_ks) if learned_upsample_ks else None

        self.in_blocks = nn.ModuleList()
        for b in range(in_blocks):
            self.in_blocks.append(ResBlockEmb(channels, embed_dim, dropout, use_se=use_se, se_reduction=se_reduction))
            if use_large_kernel and b % large_kernel_every == (large_kernel_every - 1):
                self.in_blocks.append(LargeKernelBlock(channels, large_kernel_size))

        self.out_blocks = nn.ModuleList()
        for b in range(out_blocks):
            self.out_blocks.append(ResBlockEmb(channels, embed_dim, dropout, use_se=use_se, se_reduction=se_reduction))
            if use_large_kernel and b % large_kernel_every == (large_kernel_every - 1):
                self.out_blocks.append(LargeKernelBlock(channels, large_kernel_size))

        self.post_up = PostUpsampleRefine(channels, post_refine_layers) if use_post_refine else None
        self.norm_out = _normalization(channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)

    def _upsample_mid(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if self.learned_up is not None:
            s = min(size[0] / x.shape[-2], size[1] / x.shape[-1])
            k = self.learned_up.select_k(s)
            if abs(k - s) <= 1e-3 and x.shape[-2] * k >= size[0] and x.shape[-1] * k >= size[1]:
                y = self.learned_up(x, s)
                if y.shape[-2] != size[0] or y.shape[-1] != size[1]:
                    y = y[..., :size[0], :size[1]]
                return y
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(
        self,
        x: torch.Tensor,
        scale_h: Optional[float] = None,
        scale_w: Optional[float] = None,
        target_hw: Optional[Tuple[int, int]] = None,
        tier: Any = None,
    ) -> torch.Tensor:
        if target_hw is not None:
            size = (int(target_hw[0]), int(target_hw[1]))
        elif scale_h is not None and scale_w is not None:
            size = (int(round(x.shape[-2] * scale_h)), int(round(x.shape[-1] * scale_w)))
        else:
            return x
        if size == tuple(x.shape[-2:]):
            return x

        sh = float(size[0] / x.shape[-2]) if scale_h is None else float(scale_h)
        sw = float(size[1] / x.shape[-1]) if scale_w is None else float(scale_w)
        if self.use_dual_scale:
            emb = self.embed(sh, sw, tier=tier)
        else:
            emb = self.embed(torch.tensor([(sh + sw) / 2.0], device=x.device, dtype=x.dtype))

        if self.coord_conv is not None:
            x = self.coord_conv(x)
        x = self.conv_in(x)
        for blk in self.in_blocks:
            x = blk(x, emb.expand(x.shape[0], -1)) if isinstance(blk, ResBlockEmb) else blk(x)
        x = self._upsample_mid(x, size)
        if self.post_up is not None:
            x = self.post_up(x)
        for blk in self.out_blocks:
            x = blk(x, emb.expand(x.shape[0], -1)) if isinstance(blk, ResBlockEmb) else blk(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class VideoLatentResizer2D(nn.Module):
    """5D video wrapper adding interleaved temporal Conv1d blocks and exact chunking."""

    def __init__(
        self,
        in_channels: int = 24,
        in_blocks: int = 12,
        out_blocks: int = 12,
        channels: int = 640,
        dropout: float = 0.0,
        attn: bool = False,
        temporal_every: int = 2,
        use_multiscale_temporal: bool = False,
        temporal_kernel_sizes: Tuple[int, ...] = (3, 5, 9),
        temporal_kernel: int = 5,
        **resizer_kwargs: Any,
    ):
        super().__init__()
        self.resizer = LatentResizer2D(
            in_channels=in_channels,
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            channels=channels,
            dropout=dropout,
            attn=attn,
            **resizer_kwargs,
        )
        self.temporal_every = int(temporal_every)
        self.temporal_blocks = nn.ModuleList()
        if self.temporal_every > 0:
            if use_multiscale_temporal:
                self.temporal_blocks.append(MultiScaleTemporalConv(channels, temporal_kernel_sizes))
                self.temporal_blocks.append(MultiScaleTemporalConv(channels, temporal_kernel_sizes))
            else:
                self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))
                self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))

    def forward(
        self,
        x: torch.Tensor,
        scale: Optional[float] = None,
        target_hw: Optional[Tuple[int, int]] = None,
        enable_chunking: bool = True,
        chunk_frames: Optional[int] = None,
        tier: Any = None,
    ) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if target_hw is not None:
            size = (int(target_hw[0]), int(target_hw[1]))
        elif scale is not None:
            size = (int(round(h * scale)), int(round(w * scale)))
        else:
            size = (h, w)

        if size == (h, w):
            return x

        tk = 0
        for blk in self.temporal_blocks:
            if isinstance(blk, TemporalConv):
                tk = int(blk.dwconv.weight.shape[2])
                break
            if isinstance(blk, MultiScaleTemporalConv):
                tk = max(int(br[0].weight.shape[2]) for br in blk.branches)
                break

        radius = max(tk // 2, 1)
        n_temporal = sum(1 for i in range(len(self.resizer.in_blocks)) if i % self.temporal_every == 0)
        n_temporal += sum(1 for i in range(len(self.resizer.out_blocks)) if i % self.temporal_every == 0)
        overlap = radius * max(n_temporal, 1)
        chunk = max(1, int(chunk_frames)) if chunk_frames else _DEFAULT_CHUNK_FRAMES

        if not enable_chunking or t <= chunk or len(self.temporal_blocks) == 0:
            return self._forward_full(x, size, tier=tier)

        out_full = torch.zeros(b, c, t, size[0], size[1], device=x.device, dtype=x.dtype)
        start = 0
        while start < t:
            seg_start = start
            seg_end = min(t, start + chunk)
            lo = max(0, seg_start - overlap)
            hi = min(t, seg_end + overlap)
            seg = x[:, :, lo:hi].contiguous()
            seg_out = self._forward_full(seg, size, tier=tier)
            s0 = seg_start - lo
            out_full[:, :, seg_start:seg_end] = seg_out[:, :, s0:s0 + (seg_end - seg_start)]
            start += chunk
            del seg, seg_out
            if start % (chunk * 4) == 0:
                gc.collect()
        return out_full

    def _forward_full(self, x: torch.Tensor, size: Tuple[int, int], tier: Any = None) -> torch.Tensor:
        b, _, t, h, w = x.shape
        x_flat = _btchw_to_bt_chw(x)
        scale_h = size[0] / h
        scale_w = size[1] / w

        if len(self.temporal_blocks) == 0:
            out = self.resizer(x_flat, scale_h=scale_h, scale_w=scale_w, target_hw=size, tier=tier)
            return _bt_chw_to_bcthw(out, b, t)

        if self.resizer.use_dual_scale:
            emb = self.resizer.embed(scale_h, scale_w, tier=tier)
        else:
            emb = self.resizer.embed(torch.tensor([(scale_h + scale_w) / 2.0], device=x.device, dtype=x.dtype))

        feat = self.resizer.coord_conv(x_flat) if self.resizer.coord_conv is not None else x_flat
        out = self.resizer.conv_in(feat)

        for i, block in enumerate(self.resizer.in_blocks):
            out = block(out, emb.expand(b * t, -1)) if isinstance(block, ResBlockEmb) else block(out)
            if i % self.temporal_every == 0 and len(self.temporal_blocks) > 0:
                out_3d = _bt_chw_to_bcthw(out, b, t)
                out_3d = self.temporal_blocks[0](out_3d)
                out = _btchw_to_bt_chw(out_3d)

        out = self.resizer._upsample_mid(out, size)
        if self.resizer.post_up is not None:
            out = self.resizer.post_up(out)

        for i, block in enumerate(self.resizer.out_blocks):
            out = block(out, emb.expand(b * t, -1)) if isinstance(block, ResBlockEmb) else block(out)
            if i % self.temporal_every == 0 and len(self.temporal_blocks) > 1:
                out_3d = _bt_chw_to_bcthw(out, b, t)
                out_3d = self.temporal_blocks[1](out_3d)
                out = _btchw_to_bt_chw(out_3d)

        out = self.resizer.conv_out(F.silu(self.resizer.norm_out(out)))
        return _bt_chw_to_bcthw(out, b, t)


def extract_upscaler_state_dict(raw_sd: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Unwrap nested checkpoint dicts, strip ``upscaler.`` prefix, and upcast fp8."""
    sd = raw_sd["model"] if isinstance(raw_sd, dict) and isinstance(raw_sd.get("model"), dict) else raw_sd
    if not isinstance(sd, dict):
        raise RuntimeError("Invalid latent upscaler checkpoint format.")
    if any(k.startswith("upscaler.") for k in sd):
        sd = {k[len("upscaler."):]: v for k, v in sd.items() if k.startswith("upscaler.")}
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is not None:
        sd = {k: (v.to(torch.float16) if torch.is_tensor(v) and v.dtype == fp8_dtype else v) for k, v in sd.items()}
    return sd


def detect_h3_upscaler_kind(sd: Dict[str, torch.Tensor]) -> str:
    """Return ``"2d"`` or ``"3d"`` for recognized MiniMax H3 latent upscaler checkpoints."""
    if "resizer.conv_in.weight" in sd or (
        "conv_in.weight" in sd and torch.is_tensor(sd["conv_in.weight"]) and sd["conv_in.weight"].ndim == 4
    ):
        return "2d"
    if (
        "in_blocks.0.emb_layers.1.weight" in sd
        and "conv_in.weight" in sd
        and torch.is_tensor(sd["conv_in.weight"])
        and sd["conv_in.weight"].ndim == 5
    ):
        return "3d"
    raise RuntimeError(
        "Unrecognized MiniMax H3 latent upscaler checkpoint. "
        "Expected minimax_h3_latent_upscaler_2d_conv_v1 or 3d_conv_v1 weights."
    )


def detect_2d_arch(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Auto-detect ``VideoLatentResizer2D`` hyperparameters from state dict keys/shapes."""
    cfg: Dict[str, Any] = {
        "in_channels": 24,
        "in_blocks": 8,
        "out_blocks": 8,
        "channels": 768,
        "dropout": 0.0,
        "attn": False,
        "temporal_every": 2,
        "use_dual_scale": True,
        "use_coord": False,
        "use_se": False,
        "se_reduction": 8,
        "use_large_kernel": False,
        "large_kernel_size": 7,
        "large_kernel_every": 3,
        "use_post_refine": False,
        "post_refine_layers": 2,
        "embed_dim": 128,
        "dual_embed_freq": 16,
        "tier_dim": 0,
        "use_multiscale_temporal": False,
        "temporal_kernel_sizes": (3, 5, 9),
        "temporal_kernel": 5,
        "learned_upsample_ks": [],
    }

    conv_key = "resizer.conv_in.weight"
    if conv_key in sd:
        w = sd[conv_key]
        cfg["channels"] = int(w.shape[0])
        conv_in_ch = int(w.shape[1])
        real_in_ch = int(sd["resizer.conv_out.weight"].shape[0]) if "resizer.conv_out.weight" in sd else 24
        if conv_in_ch == real_in_ch + 2:
            cfg["use_coord"] = True
            cfg["in_channels"] = real_in_ch
        else:
            cfg["use_coord"] = False
            cfg["in_channels"] = conv_in_ch

    in_ids: set[int] = set()
    out_ids: set[int] = set()
    for k in sd.keys():
        m = re.match(r"resizer\.in_blocks\.(\d+)\.", k)
        if m:
            in_ids.add(int(m.group(1)))
        m = re.match(r"resizer\.out_blocks\.(\d+)\.", k)
        if m:
            out_ids.add(int(m.group(1)))
    if in_ids:
        cfg["in_blocks"] = max(in_ids) + 1
    if out_ids:
        cfg["out_blocks"] = max(out_ids) + 1

    cfg["use_se"] = any(".se.fc." in k for k in sd)
    cfg["use_large_kernel"] = any(
        ".dw.weight" in k and "resizer.in_blocks" in k and "temporal" not in k for k in sd
    )
    if cfg["use_large_kernel"]:
        for k in sd.keys():
            if ".dw.weight" in k and "resizer.in_blocks" in k and "temporal" not in k:
                cfg["large_kernel_size"] = int(sd[k].shape[2])
                break

    cfg["use_post_refine"] = any("resizer.post_up.refine." in k for k in sd)

    lu_ks = set()
    for k in sd.keys():
        m = re.match(r"resizer\.learned_up\.branches\.(\d+)\.", k)
        if m:
            lu_ks.add(int(m.group(1)))
    cfg["learned_upsample_ks"] = sorted(lu_ks)

    cfg["use_dual_scale"] = any("resizer.embed.linear." in k for k in sd)
    emb_k = sd.get("resizer.embed.linear.0.weight")
    if emb_k is not None:
        cfg["embed_dim"] = int(emb_k.shape[0])
        in_dim = int(emb_k.shape[1])
        if in_dim == 96:
            cfg["dual_embed_freq"], cfg["tier_dim"] = 16, 32
        else:
            cfg["dual_embed_freq"], cfg["tier_dim"] = max(1, in_dim // 4), 0

    cfg["use_multiscale_temporal"] = any("temporal_blocks.0.branches." in k for k in sd)
    if cfg["use_multiscale_temporal"]:
        ks = set()
        for k in sd.keys():
            m = re.match(r"temporal_blocks\.0\.branches\.(\d+)\.0\.weight", k)
            if m:
                ks.add(int(sd[k].shape[2]))
        if ks:
            cfg["temporal_kernel_sizes"] = tuple(sorted(ks))
    else:
        for k in sd.keys():
            if "temporal_blocks.0.dwconv.weight" in k or "temporal_blocks.0.dw.weight" in k:
                cfg["temporal_kernel"] = int(sd[k].shape[2])
                break

    cfg["attn"] = False
    return cfg


def _load_raw_state_dict(path: str) -> Dict[str, Any]:
    if path.lower().endswith(".safetensors"):
        try:
            import comfy.utils
            return comfy.utils.load_torch_file(path, safe_load=True)
        except Exception:
            from safetensors.torch import load_file
            return load_file(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=False)


def _resolve_precision_dtype(precision: str) -> torch.dtype:
    key = str(precision or "auto").strip().lower()
    if key in _DTYPE_MAP:
        return _DTYPE_MAP[key]
    try:
        import comfy.model_management as mm
        return mm.vae_dtype(allowed_dtypes=[torch.float16, torch.bfloat16, torch.float32])
    except Exception:
        return torch.float16 if torch.cuda.is_available() else torch.float32


def _resolve_device() -> torch.device:
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _intermediate_device(fallback: torch.device) -> torch.device:
    try:
        import comfy.model_management as mm
        return mm.intermediate_device()
    except Exception:
        return fallback


def list_latent_upscale_models() -> List[str]:
    """Return available ``.safetensors`` / ``.pth`` filenames in ``latent_upscale_models``."""
    try:
        import folder_paths
        names = [
            name
            for name in folder_paths.get_filename_list(_LATENT_UPSCALE_FOLDER)
            if os.path.splitext(name)[1].lower() in _VALID_EXTENSIONS
        ]
        if names:
            return names
    except Exception:
        pass
    return ["(place models in models/latent_upscale_models)"]


def _resolve_model_path(model_name_or_path: str) -> str:
    raw = str(model_name_or_path or "").strip()
    if not raw or raw.startswith("("):
        raise ValueError("Please select a valid MiniMax H3 latent upscaler model file.")
    if os.path.isabs(raw) and os.path.isfile(raw):
        return raw
    import folder_paths
    return folder_paths.get_full_path_or_raise(_LATENT_UPSCALE_FOLDER, raw)


def _clamp_sharpness(val: Any, default: int = 1) -> int:
    try:
        num = int(val)
    except (TypeError, ValueError):
        return max(1, min(6, int(default)))
    return max(1, min(6, num))


class _UpscalerRunner:
    """ComfyUI-compatible ``.model`` callable proxy for ``H3LatentUpscalerHandle``."""

    def __init__(self, handle: "H3LatentUpscalerHandle"):
        self._handle = handle

    def memory_required(self, shape: Tuple[int, ...], size: Tuple[int, int, int]) -> int:
        if self._handle.arch == "3d" and hasattr(self._handle._net, "model"):
            inner = self._handle._net.model
            if hasattr(inner, "memory_required"):
                return int(inner.memory_required(shape, size))
        if len(shape) == 5:
            _, _, t, h, w = shape
            itemsize = self._handle.model_dtype().itemsize
            ch = 640
            if isinstance(self._handle._net, VideoLatentResizer2D):
                ch = int(self._handle._net.resizer.conv_in.out_channels)
            return int(ch * min(int(t), self._handle.chunk_frames + 48) * max(h * w, size[1] * size[2]) * itemsize * 2)
        return 0

    def __call__(self, video_5d: torch.Tensor, size: Tuple[int, int, int], sharpness: Optional[int] = None) -> torch.Tensor:
        return self._handle.upscale(video_5d, size, sharpness=sharpness)


class H3LatentUpscalerHandle:
    """Unified handle for LBH 2D (with sharpness tiers 1-6) and core 3D H3 upscalers."""

    is_h3_latent_upscaler_handle = True

    def __init__(
        self,
        *,
        arch: str,
        net: Any,
        model_name: str,
        precision: str,
        compute_dtype: torch.dtype,
        supports_sharpness: bool,
        default_sharpness: int = 1,
        temporal_chunking: str = "chunked",
        chunk_frames: int = _DEFAULT_CHUNK_FRAMES,
        force_unload: bool = True,
        load_device: Optional[torch.device] = None,
    ):
        self.arch = str(arch)
        self._net = net
        self.model_name = str(model_name)
        self.precision = str(precision)
        self._compute_dtype = compute_dtype
        self.supports_sharpness = bool(supports_sharpness)
        self.default_sharpness = _clamp_sharpness(default_sharpness, default=1)
        self.temporal_chunking = str(temporal_chunking or "chunked").strip().lower()
        self.chunk_frames = max(4, int(chunk_frames or _DEFAULT_CHUNK_FRAMES))
        self.force_unload = bool(force_unload)
        self.load_device = load_device if load_device is not None else _resolve_device()
        self._runner = _UpscalerRunner(self)

    def model_dtype(self) -> torch.dtype:
        return self._compute_dtype

    @property
    def model(self) -> _UpscalerRunner:
        return self._runner

    def upscale(
        self,
        video_5d: torch.Tensor,
        size: Tuple[int, int, int],
        sharpness: Optional[int] = None,
    ) -> torch.Tensor:
        if video_5d is None or not torch.is_tensor(video_5d) or video_5d.ndim != 5:
            raise ValueError("H3LatentUpscalerHandle.upscale expects a 5D tensor [B, C, T, H, W]")
        t, th, tw = int(size[0]), int(size[1]), int(size[2])
        if int(video_5d.shape[3]) == th and int(video_5d.shape[4]) == tw:
            return video_5d

        if sharpness is not None and int(sharpness) > 0:
            eff_sharp = _clamp_sharpness(sharpness, default=self.default_sharpness)
        else:
            eff_sharp = self.default_sharpness

        inter_dev = _intermediate_device(video_5d.device)

        if self.arch == "2d":
            if not self.supports_sharpness and eff_sharp != 1:
                logger.info(
                    "[H3 Upscaler 2D] '%s' has no sharpness tier channels; ignoring sharpness=%d (using 1).",
                    self.model_name, eff_sharp,
                )
            elif self.supports_sharpness:
                logger.info(
                    "[H3 Upscaler 2D] Upscaling %dx%d -> %dx%d (sharpness=%d/6, %s).",
                    int(video_5d.shape[4]) * 16, int(video_5d.shape[3]) * 16,
                    tw * 16, th * 16, eff_sharp, self.temporal_chunking,
                )
            dev = self.load_device
            dtype = self._compute_dtype
            net = self._net
            net.to(device=dev, dtype=dtype)
            mean, std = _make_norm_tensors(dev, dtype)
            chunk_on = self.temporal_chunking not in ("single pass", "off", "false", "0", "none")
            tier = eff_sharp if self.supports_sharpness else None
            try:
                with torch.inference_mode():
                    s_in = video_5d.to(device=dev, dtype=dtype)
                    s_norm = (s_in - mean) / std
                    del s_in
                    out = net(
                        s_norm,
                        target_hw=(th, tw),
                        enable_chunking=chunk_on,
                        chunk_frames=self.chunk_frames,
                        tier=tier,
                    )
                    del s_norm
                    out = out * std + mean
            finally:
                if self.force_unload and dev.type == "cuda":
                    net.to(device="cpu")
                    try:
                        import comfy.model_management as mm
                        mm.soft_empty_cache()
                    except Exception:
                        torch.cuda.empty_cache()
                    gc.collect()
            return out.to(device=inter_dev, dtype=video_5d.dtype).contiguous()

        # 3D CoreModelPatcher path
        if eff_sharp != 1:
            logger.info(
                "[H3 Upscaler 3D] '%s' does not support 2D sharpness tiers; ignoring sharpness=%d.",
                self.model_name, eff_sharp,
            )
        patcher = self._net
        model_obj = patcher.model
        try:
            import comfy.model_management as mm
            mem_req = model_obj.memory_required(video_5d.shape, (t, th, tw)) if hasattr(model_obj, "memory_required") else 0
            mm.load_models_gpu([patcher], memory_required=mem_req)
            load_dev = getattr(patcher, "load_device", video_5d.device)
            model_dtype = patcher.model_dtype() if hasattr(patcher, "model_dtype") else video_5d.dtype
        except Exception:
            load_dev = getattr(patcher, "load_device", video_5d.device)
            model_dtype = patcher.model_dtype() if hasattr(patcher, "model_dtype") else video_5d.dtype
        with torch.inference_mode():
            out = model_obj(video_5d.to(device=load_dev, dtype=model_dtype), (t, th, tw))
        return out.to(device=inter_dev, dtype=video_5d.dtype).contiguous()


def _build_3d_patcher(sd: Dict[str, torch.Tensor], compute_dtype: torch.dtype) -> Any:
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.ops
    from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler

    model = MiniMaxH3LatentUpscaler(
        in_channels=int(sd["conv_in.weight"].shape[1]),
        channels=int(sd["conv_in.weight"].shape[0]),
        in_blocks=len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k}),
        out_blocks=len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k}),
        temporal_kernel=int(sd["in_blocks.1.dwconv.weight"].shape[2]),
        dtype=compute_dtype,
        operations=comfy.ops.disable_weight_init,
    )
    mm.archive_model_dtypes(model)
    patcher = comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=mm.get_torch_device(),
        offload_device=mm.unet_offload_device(),
    )
    model.load_state_dict(sd, assign=patcher.is_dynamic())
    return patcher


def load_h3_latent_upscaler(
    model_name_or_path: str,
    sharpness: int = 1,
    precision: str = "auto",
    temporal_chunking: str = "chunked",
    chunk_frames: int = _DEFAULT_CHUNK_FRAMES,
    force_unload: bool = True,
) -> H3LatentUpscalerHandle:
    """Load a MiniMax H3 2D or 3D latent upscaler checkpoint (weights cached by path & precision)."""
    path = _resolve_model_path(model_name_or_path)
    compute_dtype = _resolve_precision_dtype(precision)
    dtype_key = str(compute_dtype)
    cache_key = (os.path.normcase(os.path.abspath(path)), dtype_key)

    cached = _MODEL_WEIGHT_CACHE.get(cache_key)
    if cached is not None:
        arch, net, meta = cached
    else:
        raw_sd = _load_raw_state_dict(path)
        sd = extract_upscaler_state_dict(raw_sd)
        arch = detect_h3_upscaler_kind(sd)
        if arch == "2d":
            cfg = detect_2d_arch(sd)
            net = VideoLatentResizer2D(
                in_channels=cfg["in_channels"],
                in_blocks=cfg["in_blocks"],
                out_blocks=cfg["out_blocks"],
                channels=cfg["channels"],
                dropout=cfg["dropout"],
                attn=cfg["attn"],
                temporal_every=cfg["temporal_every"],
                use_multiscale_temporal=cfg["use_multiscale_temporal"],
                temporal_kernel_sizes=cfg["temporal_kernel_sizes"],
                temporal_kernel=cfg["temporal_kernel"],
                use_dual_scale=cfg["use_dual_scale"],
                use_coord=cfg["use_coord"],
                use_se=cfg["use_se"],
                se_reduction=cfg["se_reduction"],
                use_large_kernel=cfg["use_large_kernel"],
                large_kernel_size=cfg["large_kernel_size"],
                large_kernel_every=cfg["large_kernel_every"],
                use_post_refine=cfg["use_post_refine"],
                post_refine_layers=cfg["post_refine_layers"],
                dual_embed_freq=cfg["dual_embed_freq"],
                embed_dim=cfg["embed_dim"],
                tier_dim=cfg["tier_dim"],
                learned_upsample_ks=cfg["learned_upsample_ks"],
            )
            missing, unexpected = net.load_state_dict(sd, strict=False)
            if missing:
                preview = ", ".join(missing[:12])
                raise RuntimeError(
                    f"[H3 Upscaler 2D] Weight mismatch for '{os.path.basename(path)}': "
                    f"{len(missing)} missing keys ({preview})."
                )
            if unexpected:
                logger.warning(
                    "[H3 Upscaler 2D] Ignored %d unexpected keys in '%s': %s",
                    len(unexpected), os.path.basename(path), unexpected[:5],
                )
            net = net.to(dtype=compute_dtype).eval().requires_grad_(False)
            meta = {"supports_sharpness": int(cfg.get("tier_dim", 0)) > 0, "cfg": cfg}
            logger.info(
                "[H3 Upscaler 2D] Loaded '%s' (tier_dim=%d, learned_up=%s, precision=%s).",
                os.path.basename(path), cfg.get("tier_dim", 0), cfg.get("learned_upsample_ks"), dtype_key,
            )
        else:
            net = _build_3d_patcher(sd, compute_dtype)
            meta = {"supports_sharpness": False, "cfg": {}}
            logger.info("[H3 Upscaler 3D] Loaded '%s' (precision=%s).", os.path.basename(path), dtype_key)
        _MODEL_WEIGHT_CACHE[cache_key] = (arch, net, meta)

    return H3LatentUpscalerHandle(
        arch=arch,
        net=net,
        model_name=os.path.basename(path),
        precision=str(precision or "auto"),
        compute_dtype=compute_dtype,
        supports_sharpness=bool(meta.get("supports_sharpness", False)),
        default_sharpness=sharpness,
        temporal_chunking=temporal_chunking,
        chunk_frames=chunk_frames,
        force_unload=force_unload,
        load_device=(_resolve_device() if arch == "2d" else getattr(net, "load_device", _resolve_device())),
    )
