"""Wavelock-21D: Zero-leakage 2D FFT cosine-ring spectral anchor in 21D subspace.

Replaces box-filter avg_pool2d (which has sinc sidelobes leaking across frequencies)
with 4 smooth cosine-windowed radial FFT rings in the 21D orthogonal subspace:
  - Ring 0 (layout, low spatial frequency)
  - Ring 1 (contour / 8-32px mottling wavelength in H3 16x latent!)
  - Ring 2 (mid-detail)
  - Ring 3 (fine edges / high frequency)

Supports asymmetric gating: caps excess energy in the mottling ring (Ring 1)
while gently restoring collapsed energy in the fine-detail ring (Ring 3).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch

try:
    from .closed_loop_21d_anchor import _get_21d_operators
except (ImportError, ValueError):
    from pipeline.closed_loop_21d_anchor import _get_21d_operators


def _radial_fft_masks(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Return 4 smooth partition-of-unity radial frequency masks [4, H, W//2+1]."""
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)[:, None] * 2.0  # [-1, 1]
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)[None, :] * 2.0  # [0, 1]
    r = torch.sqrt(fy * fy + fx * fx).clamp_max(1.42)
    # Edges at 0.16, 0.36, 0.65 (normalized Nyquist=1.0)
    def _smooth_step(x: torch.Tensor, e0: float, e1: float) -> torch.Tensor:
        u = ((x - e0) / max(1e-6, e1 - e0)).clamp(0.0, 1.0)
        return 0.5 * (1.0 - torch.cos(math.pi * u))

    s1 = _smooth_step(r, 0.10, 0.22)
    s2 = _smooth_step(r, 0.28, 0.44)
    s3 = _smooth_step(r, 0.54, 0.74)
    m0 = 1.0 - s1
    m1 = s1 * (1.0 - s2)
    m2 = s2 * (1.0 - s3)
    m3 = s3
    # Exclude DC (0,0) so channel means remain strictly owned by phase-mean anchor
    masks = torch.stack([m0, m1, m2, m3], dim=0)
    masks[:, 0, 0] = 0.0
    return masks


def apply_wavelock_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    p_steps: int,
    strength: float = 0.65,
    ring_caps: Tuple[Tuple[float, float], ...] = ((0.94, 1.04), (0.94, 1.03), (0.95, 1.08), (0.96, 1.14)),
    phase_stratified: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Apply zero-leakage radial FFT octave spectral anchoring in 21D subspace."""
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"wl_applied": False}

    dev = x_24.device
    _, _, tb, h, w = x_24.shape
    tr = int(r_24.shape[2])
    r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)

    masks = _radial_fft_masks(h, w, dev)  # [4, H, Wf]
    rf = torch.fft.rfft2(r21, dim=(-2, -1))
    xf = torch.fft.rfft2(x21, dim=(-2, -1))
    # Parseval power weights: rfft2 folds interior x-frequencies (doubled in full spectrum)
    pw = torch.ones((1, 1, 1, 1, rf.shape[-1]), device=dev, dtype=torch.float32)
    if w % 2 == 0 and rf.shape[-1] > 2:
        pw[..., 1:-1] = 2.0
    elif w % 2 == 1 and rf.shape[-1] > 1:
        pw[..., 1:] = 2.0

    groups = [(list(range(tr)), list(range(tb)))]
    if phase_stratified:
        groups = [
            ([t for t in range(tr) if t % 5 == 0], [t for t in range(tb) if (p_steps + t) % 5 == 0]),
            ([t for t in range(tr) if t % 5 != 0], [t for t in range(tb) if (p_steps + t) % 5 != 0]),
        ]

    dx_freq = torch.zeros_like(xf)
    ring_ratios = []
    for r_idx, b_idx in groups:
        if not r_idx or not b_idx:
            continue
        r_pow = rf[:, :, r_idx].abs().square() * pw
        x_pow = xf[:, :, b_idx].abs().square() * pw
        gain = torch.ones((1, 24, 1, h, xf.shape[-1]), device=dev, dtype=torch.float32)
        for k in range(4):
            mk = masks[k].view(1, 1, 1, h, xf.shape[-1])
            er = ((r_pow * mk).sum(dim=(0, 2, 3, 4)) / max(1, len(r_idx))).clamp_min(1e-6).sqrt()
            ex = ((x_pow * mk).sum(dim=(0, 2, 3, 4)) / max(1, len(b_idx))).clamp_min(1e-6).sqrt()
            lo, hi = ring_caps[k]
            gk = (er / ex).clamp(float(lo), float(hi))
            gk = 1.0 + float(strength) * (gk - 1.0)
            gain = gain + mk * (gk.view(1, 24, 1, 1, 1) - 1.0)
            if len(b_idx) > 0:
                ring_ratios.append(round(float((ex / er).mean().item()), 3))
        dx_freq[:, :, b_idx] = xf[:, :, b_idx] * (gain - 1.0)

    dx_24 = torch.fft.irfft2(dx_freq, s=(h, w), dim=(-2, -1))
    dx_21 = torch.einsum("bdthw,dc->bcthw", dx_24, p21)
    return dx_21, {
        "wl_applied": True,
        "wl_ratios": ring_ratios[:4],
        "wl_rms": round(float(dx_21.square().mean().sqrt().item()), 5),
    }
