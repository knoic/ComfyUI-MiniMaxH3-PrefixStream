"""v2.11.0 Orthogonal Spectral-Slope & Separable (pi, pi) Checkerboard Guard.

Addresses two newly discovered multi-minute / One-Take degradation axes verified
via real H3 Video VAE decoding and forensic audits of ``Prod_v210r2`` outputs:

1. Separable 2x2 Diagonal Checkerboard ``(pi, pi)`` Excess Damper (21D):
   Uses the exact separable high-pass kernel ``[[1,-2,1],[-2,4,-2],[1,-2,1]] / 16``
   with transfer function ``H(wx, wy) = sin^2(wx/2) * sin^2(wy/2)``:
     - ``H(0, 0) = 0`` (zero brightness / DC shift)
     - ``H(pi, 0) = 0`` (zero vertical edge blur)
     - ``H(0, pi) = 0`` (zero horizontal edge blur)
     - ``H(pi, pi) = 1`` (100% targeted diagonal checkerboard aliasing)
   Gated by the scale-invariant diagonal-to-axial ratio ``e_hh / e_HV`` vs Shot 1.

2. Scale-Invariant Mid-Band (``avg3 - avg7``) Spectral-Slope Floor (21D):
   Restores medium-scale structural clarity that collapses up to ``-30.6%`` in
   60s One-Take (and ``-4.5% ~ -6.6%`` in 50s/3min Talking Head), normalized by
   total centered RMS so indoor/outdoor contrast changes never false-trigger.
   Strictly inside the orthogonal 21D subspace (0.000 3D-RGB color/exposure leak).

3. Optional One-Take Zero-Mean 3D-RGB Mid-Band Floor:
   Strictly gated (default off in Talking Head; only active in moving One-Take
   when relative RGB mid-band collapses below ``0.94 * root_ratio``) with exact
   per-frame, per-channel zero mean.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .subspace_ops import Root21DCache, get_subspace_ops, get_ycc_matrices
except (ImportError, ValueError):
    from pipeline.subspace_ops import Root21DCache, get_subspace_ops, get_ycc_matrices

DEFAULT_HH_CHK_STRENGTH = 0.65
DEFAULT_HH_CHK_TOL = 1.02
DEFAULT_HH_CHK_MAX_DAMP = 0.52
DEFAULT_HH_YCC_STRENGTH = 0.70
DEFAULT_HH_YCC_TOL = 1.02
DEFAULT_HH_YCC_MAX_DAMP = 0.60
DEFAULT_HH_YCC_CHROMA_WEIGHT = 0.55
DEFAULT_MID21_STRENGTH = 0.50
DEFAULT_MID21_TOL = 0.96
DEFAULT_MID21_MAX_GAIN = 1.18
DEFAULT_RGB_MID_STRENGTH = 0.35
DEFAULT_RGB_MID_TOL = 0.94
DEFAULT_RGB_MID_MAX_GAIN = 1.15


def _hh_to_hv_ratio(z: torch.Tensor) -> float:
    """Shift-invariant ratio of diagonal ``HH`` to axial ``(LH, HL)`` 2x2 Haar RMS."""
    h2 = (int(z.shape[3]) // 2) * 2
    w2 = (int(z.shape[4]) // 2) * 2
    if h2 < 2 or w2 < 2:
        return 0.0
    zc = z[..., :h2, :w2]
    c, t = int(zc.shape[1]), int(zc.shape[2])
    z5 = zc.reshape(c, 1, t, h2, w2)
    k_hh = z.new_tensor([[1.0, -1.0], [-1.0, 1.0]]).view(1, 1, 1, 2, 2) / 4.0
    k_lh = z.new_tensor([[1.0, -1.0], [1.0, -1.0]]).view(1, 1, 1, 2, 2) / 4.0
    k_hl = z.new_tensor([[1.0, 1.0], [-1.0, -1.0]]).view(1, 1, 1, 2, 2) / 4.0
    e_hh = float(F.conv3d(z5, k_hh).square().mean().sqrt().item())
    e_lh_sq = float(F.conv3d(z5, k_lh).square().mean().item())
    e_hl_sq = float(F.conv3d(z5, k_hl).square().mean().item())
    e_hv = max(1e-6, (0.5 * (e_lh_sq + e_hl_sq)) ** 0.5)
    return e_hh / e_hv


def _mid_band_3_7(z: torch.Tensor) -> torch.Tensor:
    """Zero-DC spatial mid-band residual ``avg3x3(z) - avg7x7(z)``."""
    s3 = F.avg_pool3d(z, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), count_include_pad=False)
    s7 = F.avg_pool3d(z, kernel_size=(1, 7, 7), stride=1, padding=(0, 3, 3), count_include_pad=False)
    return s3 - s7


def _mid_band_ratio(z: torch.Tensor) -> Tuple[float, torch.Tensor]:
    zm = _mid_band_3_7(z)
    centered_rms = float((z - z.mean(dim=(2, 3, 4), keepdim=True)).square().mean().sqrt().clamp_min(1e-5).item())
    mid_rms = float(zm.square().mean().sqrt().item())
    return mid_rms / centered_rms, zm


def apply_hh_checkerboard_21d(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    b21: torch.Tensor,
    strength: float = DEFAULT_HH_CHK_STRENGTH,
    tol: float = DEFAULT_HH_CHK_TOL,
    max_damp: float = DEFAULT_HH_CHK_MAX_DAMP,
    ref_ratio: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return strictly 21D delta ``d24`` damping excess ``(pi, pi)`` diagonal aliasing."""
    zero = torch.zeros_like(body)
    if float(strength) <= 0.0 or int(body.shape[3]) < 6 or int(body.shape[4]) < 6:
        return zero, {"hh_chk_applied": False}
    z_b = torch.einsum("bdthw,dk->bkthw", body, b21)
    r_rat = float(ref_ratio) if ref_ratio is not None else _hh_to_hv_ratio(torch.einsum("bdthw,dk->bkthw", r_clean, b21))
    if r_rat <= 1e-6:
        return zero, {"hh_chk_applied": False}
    b_rat = _hh_to_hv_ratio(z_b)
    if b_rat <= r_rat * float(tol):
        return zero, {"hh_chk_applied": False, "hh_b_rat": round(b_rat, 4), "hh_r_rat": round(r_rat, 4)}

    target_r = r_rat * float(tol)
    damp_frac = min(float(max_damp), float(strength) * (1.0 - target_r / b_rat))
    c, t, h, w = int(z_b.shape[1]), int(z_b.shape[2]), int(z_b.shape[3]), int(z_b.shape[4])
    # Exact 3x3 separable (pi, pi) kernel: H(wx, wy) = sin^2(wx/2) * sin^2(wy/2)
    k_chk = z_b.new_tensor([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]]).view(1, 1, 1, 3, 3) / 16.0
    pad = F.pad(z_b, (1, 1, 1, 1, 0, 0), mode="replicate")
    chk = F.conv3d(pad.reshape(c, 1, t, h + 2, w + 2), k_chk).reshape(1, c, t, h, w)
    dz21 = -damp_frac * chk
    d24 = torch.einsum("bkthw,dk->bdthw", dz21, b21)
    return d24, {
        "hh_chk_applied": True,
        "hh_damp": round(damp_frac, 4),
        "hh_b_rat": round(b_rat, 4),
        "hh_r_rat": round(r_rat, 4),
    }


def apply_midband_slope_21d(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    b21: torch.Tensor,
    strength: float = DEFAULT_MID21_STRENGTH,
    tol: float = DEFAULT_MID21_TOL,
    max_gain: float = DEFAULT_MID21_MAX_GAIN,
    ref_ratio: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return strictly 21D delta ``d24`` restoring collapsed ``avg3 - avg7`` mid-band ratio."""
    zero = torch.zeros_like(body)
    if float(strength) <= 0.0 or int(body.shape[3]) < 8 or int(body.shape[4]) < 8:
        return zero, {"mid21_applied": False}
    z_b = torch.einsum("bdthw,dk->bkthw", body, b21)
    r_rat = float(ref_ratio) if ref_ratio is not None else _mid_band_ratio(torch.einsum("bdthw,dk->bkthw", r_clean, b21))[0]
    b_rat, zm = _mid_band_ratio(z_b)
    if r_rat <= 1e-6 or b_rat >= r_rat * float(tol):
        return zero, {"mid21_applied": False, "mid21_b_rat": round(b_rat, 4), "mid21_r_rat": round(r_rat, 4)}
    gain = min(float(max_gain), 1.0 + float(strength) * (r_rat / max(b_rat, 1e-5) - 1.0))
    dz21 = (gain - 1.0) * zm
    d24 = torch.einsum("bkthw,dk->bdthw", dz21, b21)
    return d24, {
        "mid21_applied": True,
        "mid21_gain": round(gain, 4),
        "mid21_b_rat": round(b_rat, 4),
        "mid21_r_rat": round(r_rat, 4),
    }


def apply_rgb_midband_floor(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    f_mat: torch.Tensor,
    p_mat: torch.Tensor,
    strength: float = DEFAULT_RGB_MID_STRENGTH,
    tol: float = DEFAULT_RGB_MID_TOL,
    max_gain: float = DEFAULT_RGB_MID_MAX_GAIN,
    ref_ratio: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return exact zero-mean 3D-RGB delta ``d24`` restoring collapsed RGB mid-band micro-contrast."""
    zero = torch.zeros_like(body)
    if float(strength) <= 0.0 or int(body.shape[3]) < 8 or int(body.shape[4]) < 8:
        return zero, {"mid_rgb_applied": False}
    x_rgb = torch.einsum("bdthw,dc->bcthw", body, f_mat)
    r_rat = float(ref_ratio) if ref_ratio is not None else _mid_band_ratio(torch.einsum("bdthw,dc->bcthw", r_clean, f_mat))[0]
    b_rat, xm = _mid_band_ratio(x_rgb)
    if r_rat <= 1e-6 or b_rat >= r_rat * float(tol):
        return zero, {"mid_rgb_applied": False, "mid_rgb_b_rat": round(b_rat, 4), "mid_rgb_r_rat": round(r_rat, 4)}
    gain = min(float(max_gain), 1.0 + float(strength) * (r_rat / max(b_rat, 1e-5) - 1.0))
    drgb = (gain - 1.0) * xm
    drgb = drgb - drgb.mean(dim=(3, 4), keepdim=True)
    d24 = torch.einsum("bcthw,cd->bdthw", drgb, p_mat)
    return d24, {
        "mid_rgb_applied": True,
        "mid_rgb_gain": round(gain, 4),
        "mid_rgb_b_rat": round(b_rat, 4),
        "mid_rgb_r_rat": round(r_rat, 4),
    }


def apply_hh_checkerboard_ycc(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    f_mat: torch.Tensor,
    p_mat: torch.Tensor,
    strength: float = DEFAULT_HH_YCC_STRENGTH,
    tol: float = DEFAULT_HH_YCC_TOL,
    max_damp: float = DEFAULT_HH_YCC_MAX_DAMP,
    chroma_weight: float = DEFAULT_HH_YCC_CHROMA_WEIGHT,
    ref_ratios: Optional[Tuple[float, float, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return exact zero-DC, zero-21D delta ``d24`` damping 3D-RGB ``(pi, pi)`` diagonal aliasing.

    Targets the +14..+26% Y/Cb/Cr diagonal checkerboard excess uncovered on One-Take
    and 3-min tail latents without blurring horizontal/vertical edges or shifting exposure.
    """
    zero = torch.zeros_like(body)
    s_base = float(strength or 0.0)
    if s_base <= 0.0 or int(body.shape[3]) < 6 or int(body.shape[4]) < 6:
        return zero, {"hh_ycc_applied": False}
    dev = body.device
    m_ycc, m_rgb = get_ycc_matrices(dev)
    cycc = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", body, f_mat), m_ycc)
    if ref_ratios is not None:
        r_hh = ref_ratios
    else:
        rycc = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", r_clean, f_mat), m_ycc)
        r_hh = tuple(_hh_to_hv_ratio(rycc[:, c : c + 1]) for c in range(3))

    k_chk = cycc.new_tensor([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]]).view(1, 1, 1, 3, 3) / 16.0
    d_ycc = torch.zeros_like(cycc)
    stats: Dict[str, Any] = {"hh_ycc_applied": False}
    ch_names = ("y", "cb", "cr")
    any_applied = False
    for c in range(3):
        cw = 1.0 if c == 0 else float(chroma_weight)
        if cw <= 0.0:
            continue
        r_rat = float(r_hh[c])
        if r_rat <= 1e-6:
            continue
        ch = cycc[:, c : c + 1]
        b_rat = _hh_to_hv_ratio(ch)
        if b_rat <= r_rat * float(tol):
            continue
        damp = min(float(max_damp), s_base * cw * (1.0 - (r_rat * float(tol)) / b_rat))
        pad = F.pad(ch, (1, 1, 1, 1, 0, 0), mode="replicate")
        chk = F.conv3d(pad, k_chk)
        dc = -damp * chk
        # Enforce exact zero per-frame spatial DC leak
        d_ycc[:, c : c + 1] = dc - dc.mean(dim=(-2, -1), keepdim=True)
        stats[f"hh_{ch_names[c]}_r"] = round(b_rat / r_rat, 3)
        stats[f"hh_{ch_names[c]}_damp"] = round(damp, 4)
        any_applied = True
    if not any_applied:
        return zero, stats
    d_rgb = torch.einsum("bkthw,ck->bcthw", d_ycc, m_rgb)
    d24 = torch.einsum("bcthw,cd->bdthw", d_rgb, p_mat)
    if not bool(torch.isfinite(d24).all()):
        return zero, {"hh_ycc_applied": False, "reason": "nonfinite"}
    stats["hh_ycc_applied"] = True
    return d24, stats


def apply_spectral_slope_guard(
    body: torch.Tensor,
    r_clean: torch.Tensor,
    hh_strength: float = DEFAULT_HH_CHK_STRENGTH,
    mid21_strength: float = DEFAULT_MID21_STRENGTH,
    rgb_mid_strength: float = 0.0,
    hh_ycc_strength: float = 0.0,
    hh_tol: float = DEFAULT_HH_CHK_TOL,
    mid21_tol: float = DEFAULT_MID21_TOL,
    rgb_mid_tol: float = DEFAULT_RGB_MID_TOL,
    hh_ycc_tol: float = DEFAULT_HH_YCC_TOL,
    root_cache: Optional[Root21DCache] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Combined zero-DC spectral-slope & ``(pi, pi)`` checkerboard delta on generated body."""
    dev = body.device
    _, b21, f_mat, p_mat = get_subspace_ops(dev)
    delta = torch.zeros_like(body)
    stats: Dict[str, Any] = {}

    if float(mid21_strength) > 0.0:
        r_mid_ref = root_cache.r_mid21_ratio(dev) if (root_cache is not None and hasattr(root_cache, "r_mid21_ratio")) else None
        d_m, st_m = apply_midband_slope_21d(body, r_clean, b21, strength=mid21_strength, tol=mid21_tol, ref_ratio=r_mid_ref)
        delta = delta + d_m
        stats.update(st_m)

    if float(hh_strength) > 0.0:
        r_hh_ref = root_cache.r_hh_ratio(dev) if (root_cache is not None and hasattr(root_cache, "r_hh_ratio")) else None
        d_h, st_h = apply_hh_checkerboard_21d(body + delta, r_clean, b21, strength=hh_strength, tol=hh_tol, ref_ratio=r_hh_ref)
        delta = delta + d_h
        stats.update(st_h)

    if float(rgb_mid_strength) > 0.0:
        d_r, st_r = apply_rgb_midband_floor(
            body + delta, r_clean, f_mat, p_mat, strength=rgb_mid_strength, tol=rgb_mid_tol
        )
        delta = delta + d_r
        stats.update(st_r)

    if float(hh_ycc_strength) > 0.0:
        r_hh_ycc = root_cache.r_hh_ycc_ratios(dev) if (root_cache is not None and hasattr(root_cache, "r_hh_ycc_ratios")) else None
        d_hy, st_hy = apply_hh_checkerboard_ycc(
            body + delta, r_clean, f_mat, p_mat, strength=hh_ycc_strength, tol=hh_ycc_tol, ref_ratios=r_hh_ycc
        )
        delta = delta + d_hy
        stats.update(st_hy)

    if not bool(torch.isfinite(delta).all()):
        return torch.zeros_like(body), {"slope_guard_applied": False, "reason": "nonfinite"}
    stats["slope_guard_applied"] = bool(
        stats.get("mid21_applied") or stats.get("hh_chk_applied") or stats.get("mid_rgb_applied") or stats.get("hh_ycc_applied")
    )
    return delta, stats
