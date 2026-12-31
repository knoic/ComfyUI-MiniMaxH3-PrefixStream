"""Zero-DC, Zero-Chroma, Checkerboard-Free Multi-Band Detail-Trajectory Restorer.

Restores collapsed medium (``avg3x3 - avg7x7``) and fine axial
(``(z - avg3x3) - (8/9) * chk_pi_pi``) structural detail strictly inside the
orthogonal 21D subspace and zero-DC Y luma channel (never touching ``Cb``/``Cr``),
with soft per-channel ``tanh`` limiting to prevent unsharp halos or ringing.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .subspace_ops import Root21DCache, get_subspace_ops, get_ycc_matrices
except (ImportError, ValueError):
    from pipeline.subspace_ops import Root21DCache, get_subspace_ops, get_ycc_matrices

DEFAULT_DT_MID21_STRENGTH = 0.85
DEFAULT_DT_FINE21_STRENGTH = 0.75
DEFAULT_DT_Y_MID_STRENGTH = 0.70
DEFAULT_DT_Y_FINE_STRENGTH = 0.65
DEFAULT_DT_MID_TOL = 0.98
DEFAULT_DT_FINE_TOL = 0.98
DEFAULT_DT_MID21_MAX_GAIN = 1.42
DEFAULT_DT_FINE21_MAX_GAIN = 1.35
DEFAULT_DT_Y_MID_MAX_GAIN = 1.35
DEFAULT_DT_Y_FINE_MAX_GAIN = 1.30
DEFAULT_DT_CAP_MULT = 2.5


def split_mid_fine_clean(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``z [1, C, T, H, W]`` into ``(z_mid, z_fine, z_chk)`` with zero DC and interior (outside 4px replicate border) zero ``(pi,pi)``."""
    c, t, h, w = int(z.shape[1]), int(z.shape[2]), int(z.shape[3]), int(z.shape[4])
    k_chk = z.new_tensor([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]]).view(1, 1, 1, 3, 3) / 16.0
    pad = F.pad(z, (1, 1, 1, 1, 0, 0), mode="replicate")
    z_chk = F.conv3d(pad.reshape(c, 1, t, h + 2, w + 2), k_chk).reshape(1, c, t, h, w)
    z_noch = z - z_chk
    s3 = F.avg_pool3d(z_noch, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), count_include_pad=False)
    s7 = F.avg_pool3d(z_noch, kernel_size=(1, 7, 7), stride=1, padding=(0, 3, 3), count_include_pad=False)
    z_mid = s3 - s7
    z_fine = z_noch - s3
    return z_mid, z_fine, z_chk


def _detail_ratios_per_frame(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-frame ``(r_mid, r_fine)`` with shape ``[1, 1, T, 1, 1]`` plus ``(z_mid, z_fine)``."""
    zc = z - z.mean(dim=(-2, -1), keepdim=True)
    tot = zc.square().mean(dim=(1, 3, 4), keepdim=True).sqrt().clamp_min(1e-5)
    z_mid, z_fine, _ = split_mid_fine_clean(z)
    r_mid = z_mid.square().mean(dim=(1, 3, 4), keepdim=True).sqrt() / tot
    r_fine = z_fine.square().mean(dim=(1, 3, 4), keepdim=True).sqrt() / tot
    return r_mid, r_fine, z_mid, z_fine


def _detail_ratios(z: torch.Tensor) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
    """Return temporal median ``(mid_rms/tot_rms, fine_rms/tot_rms, z_mid, z_fine)``."""
    r_mid, r_fine, z_mid, z_fine = _detail_ratios_per_frame(z)
    return float(r_mid.median().item()), float(r_fine.median().item()), z_mid, z_fine


def _soft_limit_zero_dc(delta: torch.Tensor, band: torch.Tensor, cap_mult: float = DEFAULT_DT_CAP_MULT) -> torch.Tensor:
    """Apply per-channel per-frame ``tanh`` halo limiter and exact spatial zero-DC projection."""
    r = band.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-4)
    lim = max(0.1, float(cap_mult)) * r
    d = lim * torch.tanh(delta / lim)
    return d - d.mean(dim=(-2, -1), keepdim=True)


def _one_sided_gain_tensor(cur_r: torch.Tensor, ref_r: float, strength: float, tol: float, max_gain: float) -> torch.Tensor:
    """Return per-frame one-sided gain tensor ``[1, 1, T, 1, 1]`` with exact ``1.0`` on sharp frames."""
    ones = torch.ones_like(cur_r)
    if float(strength) <= 0.0 or ref_r <= 1e-6:
        return ones
    thr = float(ref_r) * float(tol)
    raw = (1.0 + float(strength) * (float(ref_r) / cur_r.clamp_min(1e-5) - 1.0)).clamp(1.0, float(max_gain))
    return torch.where(cur_r < thr, raw, ones)


def apply_detail_trajectory_21d_y(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    *,
    mid21_strength: float = DEFAULT_DT_MID21_STRENGTH,
    fine21_strength: float = DEFAULT_DT_FINE21_STRENGTH,
    y_mid_strength: float = DEFAULT_DT_Y_MID_STRENGTH,
    y_fine_strength: float = DEFAULT_DT_Y_FINE_STRENGTH,
    mid_tol: float = DEFAULT_DT_MID_TOL,
    fine_tol: float = DEFAULT_DT_FINE_TOL,
    mid21_max_gain: float = DEFAULT_DT_MID21_MAX_GAIN,
    fine21_max_gain: float = DEFAULT_DT_FINE21_MAX_GAIN,
    y_mid_max_gain: float = DEFAULT_DT_Y_MID_MAX_GAIN,
    y_fine_max_gain: float = DEFAULT_DT_Y_FINE_MAX_GAIN,
    cap_mult: float = DEFAULT_DT_CAP_MULT,
    ref_ratios: Optional[Tuple[float, float, float, float]] = None,
    root_cache: Optional[Root21DCache] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return zero-DC, zero-Cb/Cr ``d24`` restoring collapsed 21D and Y mid/fine detail."""
    zero = torch.zeros_like(body)
    skip: Dict[str, Any] = {
        "dt_applied": False,
        "dt_g_m21": 1.0,
        "dt_g_f21": 1.0,
        "dt_g_mY": 1.0,
        "dt_g_fY": 1.0,
        "dt_rms": 0.0,
    }
    if not torch.is_tensor(body) or not torch.is_tensor(r_clean):
        return zero, skip
    if body.ndim != 5 or r_clean.ndim != 5 or int(body.shape[1]) != 24 or int(r_clean.shape[1]) != 24:
        return zero, skip
    if int(body.shape[3]) < 8 or int(body.shape[4]) < 8:
        return zero, skip
    if max(float(mid21_strength), float(fine21_strength), float(y_mid_strength), float(y_fine_strength)) <= 0.0:
        return zero, skip

    dev = body.device
    bf = body.to(dtype=torch.float32)
    rf = r_clean.to(device=dev, dtype=torch.float32)
    if not (bool(torch.isfinite(bf).all()) and bool(torch.isfinite(rf).all())):
        return zero, skip

    _, b21, f_mat, p_mat = get_subspace_ops(dev)
    m_ycc, m_rgb = get_ycc_matrices(dev)

    if ref_ratios is not None:
        r_m21, r_f21, r_mY, r_fY = (float(v) for v in ref_ratios)
    elif root_cache is not None and hasattr(root_cache, "r_detail_ratios"):
        r_m21, r_f21, r_mY, r_fY = root_cache.r_detail_ratios(dev)
    else:
        r21_ref = torch.einsum("bdthw,dk->bkthw", rf, b21)
        ry_ref = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", rf, f_mat), m_ycc)[:, 0:1]
        r_m21, r_f21, _, _ = _detail_ratios(r21_ref)
        r_mY, r_fY, _, _ = _detail_ratios(ry_ref)

    delta_24 = torch.zeros_like(bf)
    t_len = int(bf.shape[2])
    ones_t = torch.ones((1, 1, t_len, 1, 1), device=dev, dtype=torch.float32)
    g_m21 = g_f21 = g_mY = g_fY = ones_t

    if float(mid21_strength) > 0.0 or float(fine21_strength) > 0.0:
        x21 = torch.einsum("bdthw,dk->bkthw", bf, b21)
        c_m21, c_f21, xm21, xf21 = _detail_ratios_per_frame(x21)
        g_m21 = _one_sided_gain_tensor(c_m21, r_m21, mid21_strength, mid_tol, mid21_max_gain)
        g_f21 = _one_sided_gain_tensor(c_f21, r_f21, fine21_strength, fine_tol, fine21_max_gain)
        m21_on = float((g_m21 - 1.0).max().item()) > 0.0
        f21_on = float((g_f21 - 1.0).max().item()) > 0.0
        if m21_on or f21_on:
            dz21 = torch.zeros_like(x21)
            if m21_on:
                dz21 = dz21 + _soft_limit_zero_dc((g_m21 - 1.0) * xm21, xm21, cap_mult=cap_mult)
            if f21_on:
                dz21 = dz21 + _soft_limit_zero_dc((g_f21 - 1.0) * xf21, xf21, cap_mult=cap_mult)
            delta_24 = delta_24 + torch.einsum("bkthw,dk->bdthw", dz21, b21)

    if float(y_mid_strength) > 0.0 or float(y_fine_strength) > 0.0:
        xy = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", bf, f_mat), m_ycc)[:, 0:1]
        c_mY, c_fY, xmY, xfY = _detail_ratios_per_frame(xy)
        g_mY = _one_sided_gain_tensor(c_mY, r_mY, y_mid_strength, mid_tol, y_mid_max_gain)
        g_fY = _one_sided_gain_tensor(c_fY, r_fY, y_fine_strength, fine_tol, y_fine_max_gain)
        mY_on = float((g_mY - 1.0).max().item()) > 0.0
        fY_on = float((g_fY - 1.0).max().item()) > 0.0
        if mY_on or fY_on:
            dy = torch.zeros_like(xy)
            if mY_on:
                dy = dy + _soft_limit_zero_dc((g_mY - 1.0) * xmY, xmY, cap_mult=cap_mult)
            if fY_on:
                dy = dy + _soft_limit_zero_dc((g_fY - 1.0) * xfY, xfY, cap_mult=cap_mult)
            dycc = torch.zeros((1, 3, t_len, int(bf.shape[3]), int(bf.shape[4])), device=dev, dtype=torch.float32)
            dycc[:, 0:1] = dy
            drgb = torch.einsum("bkthw,ck->bcthw", dycc, m_rgb)
            delta_24 = delta_24 + torch.einsum("bcthw,cd->bdthw", drgb, p_mat)

    if not bool(torch.isfinite(delta_24).all()):
        return zero, skip

    active_mask = (g_m21 > 1.0) | (g_f21 > 1.0) | (g_mY > 1.0) | (g_fY > 1.0)
    active_frames = int(active_mask.sum().item())
    rms = float(delta_24.square().mean().sqrt().item())
    if active_frames == 0 or rms <= 0.0:
        return zero, skip

    return delta_24.to(dtype=body.dtype), {
        "dt_applied": True,
        "dt_active_frames": active_frames,
        "dt_g_m21": round(float(g_m21.mean().item()), 4),
        "dt_g_f21": round(float(g_f21.mean().item()), 4),
        "dt_g_mY": round(float(g_mY.mean().item()), 4),
        "dt_g_fY": round(float(g_fY.mean().item()), 4),
        "dt_g_m21_max": round(float(g_m21.max().item()), 4),
        "dt_g_f21_max": round(float(g_f21.max().item()), 4),
        "dt_g_mY_max": round(float(g_mY.max().item()), 4),
        "dt_g_fY_max": round(float(g_fY.max().item()), 4),
        "dt_rms": round(rms, 5),
    }


def restore_prefix_detail_copy_only(
    raw_prefix: torch.Tensor,
    r_clean: torch.Tensor,
    *,
    strength: float = 0.80,
    tol: float = 0.95,
    max_gain: float = 1.28,
    cap_mult: float = 2.2,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return sharpened copy of ``raw_prefix`` against clean interior of ``r_clean`` without mutating inputs."""
    skip: Dict[str, Any] = {"dt_applied": False, "dt_rms": 0.0}
    if not torch.is_tensor(raw_prefix) or not torch.is_tensor(r_clean):
        return raw_prefix, skip
    if raw_prefix.ndim != 5 or r_clean.ndim != 5 or int(r_clean.shape[2]) < 5:
        return raw_prefix, skip
    if tuple(raw_prefix.shape[:2]) != (1, 24) or tuple(r_clean.shape[:2]) != (1, 24):
        return raw_prefix, skip
    if tuple(raw_prefix.shape[3:]) != tuple(r_clean.shape[3:]) or int(raw_prefix.shape[2]) < 1:
        return raw_prefix, skip

    r_t = int(r_clean.shape[2])
    r_int = r_clean[:, :, : max(5, r_t - 5)].to(device=raw_prefix.device, dtype=torch.float32)
    s = float(strength)
    mg = float(max_gain)
    delta, stats = apply_detail_trajectory_21d_y(
        raw_prefix.to(dtype=torch.float32),
        r_int,
        mid21_strength=s,
        fine21_strength=s,
        y_mid_strength=0.20 * s,
        y_fine_strength=s,
        mid_tol=float(tol),
        fine_tol=float(tol),
        mid21_max_gain=mg,
        fine21_max_gain=mg,
        y_mid_max_gain=1.12,
        y_fine_max_gain=mg,
        cap_mult=float(cap_mult),
    )
    if not stats.get("dt_applied") or float(stats.get("dt_rms", 0.0)) <= 1e-4:
        return raw_prefix, skip
    return (raw_prefix.to(dtype=torch.float32) + delta).to(dtype=raw_prefix.dtype), stats
