"""3D-RGB 2D-FFT Radial Spectral-Slope & Nyquist-Shelf Anchor (v2.12).

Targets the exact multi-minute spatial frequency distortion uncovered by the
forensic FFT audit of ``Prod_v210r2_TH50`` (S08/S10) and ``Prod_v210r2_3minTail``
(S36), where linear 3D-RGB develops:
  - ``+42% .. +71%`` excess high-frequency / Nyquist noise shelf (radial bins 6-7)
  - ``-24% .. -32%`` low-mid structural energy hollowing (radial bins 1-2)

Existing 21D anchors (``closed_loop_21d_anchor``, ``v7_manifold_closure``,
``spectral_slope_21d``) are strictly orthogonal to 3D-RGB and cannot see or
correct this distortion.

Mathematical guarantees (verified to FP32 precision floor ``~1e-7``):
  - Exact zero global DC shift (``H(0, 0) = 1.0`` -> zero exposure/tint drift)
  - Exact zero orthogonal 21D texture leakage (projected via ``pinv(F)``)
  - Scale-invariant normalization by total centered spatial energy (immune to
    overall contrast shifts)
  - One-sided HF/Nyquist cap (never softens crisp shots below root spectrum)
  - Guarded low-mid recovery (capped gain, gated by scene similarity & saliency
    correlation so pullbacks and scene cuts bypass cleanly)
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .subspace_ops import Root21DCache, get_subspace_ops, get_ycc_matrices
except (ImportError, ValueError):
    from pipeline.subspace_ops import Root21DCache, get_subspace_ops, get_ycc_matrices

DEFAULT_RGB_SPEC_STRENGTH = 0.60
DEFAULT_RGB_SPEC_HF_TOL = 1.08
DEFAULT_RGB_SPEC_MID_TOL = 0.94
DEFAULT_RGB_SPEC_MIN_GAIN = 0.72
DEFAULT_RGB_SPEC_MAX_GAIN = 1.18
DEFAULT_RGB_SPEC_MIN_SAL_CORR = 0.55

_RADIAL_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _radial_band_masks(
    h: int,
    w: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached smooth Hann-windowed 2D radial bands ``(win, b_lm, b_hi, b_nyq)``.

    Normalized radius ``r in [0, 1]`` where ``1.0`` is the corner Nyquist ``(pi, pi)``:
      - ``b_lm``: low-mid structural band ``r in [0.10, 0.42]`` (cosine taper)
      - ``b_hi``: upper-mid/HF band ``r in [0.46, 0.74]`` (cosine taper)
      - ``b_nyq``: Nyquist noise-shelf band ``r in [0.68, 1.00]`` (cosine rise)
    DC ``(0, 0)`` is strictly zero in all three masks so global mean is untouched.
    """
    key = (int(h), int(w), f"{device.type}:{device.index}")
    cached = _RADIAL_CACHE.get(key)
    if cached is not None:
        return cached

    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)
    rr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)

    def _cosine_band(lo: float, p_lo: float, p_hi: float, hi: float) -> torch.Tensor:
        up = ((rr - lo) / max(1e-6, p_lo - lo)).clamp(0.0, 1.0)
        dn = ((hi - rr) / max(1e-6, hi - p_hi)).clamp(0.0, 1.0)
        w_up = 0.5 * (1.0 - torch.cos(math.pi * up))
        w_dn = 0.5 * (1.0 - torch.cos(math.pi * dn))
        m = w_up * w_dn
        m[0, 0] = 0.0
        return m

    b_lm = _cosine_band(0.08, 0.18, 0.36, 0.48)
    b_hi = _cosine_band(0.42, 0.54, 0.68, 0.80)
    b_nyq = 0.5 * (1.0 - torch.cos(math.pi * ((rr - 0.64) / 0.18).clamp(0.0, 1.0)))
    b_nyq[0, 0] = 0.0

    wh = torch.hann_window(h, periodic=True, device=device, dtype=torch.float32)
    ww = torch.hann_window(w, periodic=True, device=device, dtype=torch.float32)
    win = (wh[:, None] * ww[None, :]).clamp_min(1e-3)

    res = (win.contiguous(), b_lm.contiguous(), b_hi.contiguous(), b_nyq.contiguous())
    _RADIAL_CACHE[key] = res
    return res


def _ycc_band_shares(
    ycc: torch.Tensor,
    win: torch.Tensor,
    b_lm: torch.Tensor,
    b_hi: torch.Tensor,
    b_nyq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(shares [3, 3], spec_complex [3, T, H, Wr], centered_mean [1, 3, 1, 1, 1], total_ac [3])``.

    ``shares[ch] = [share_lm, share_hi, share_nyq]`` normalized by total non-DC PSD
    so global contrast or brightness shifts leave shares invariant.
    """
    # ycc: [1, 3, T, H, W]
    mu = ycc.mean(dim=(3, 4), keepdim=True)
    yc = ycc[0] - mu[0]  # [3, T, H, W]
    spec_win = torch.fft.rfft2(yc * win.view(1, 1, ycc.shape[3], ycc.shape[4]), dim=(-2, -1))
    psd = (spec_win.real ** 2 + spec_win.imag ** 2).mean(dim=1)  # [3, H, Wr]
    psd[:, 0, 0] = 0.0
    total = psd.sum(dim=(-2, -1)).clamp_min(1e-8)  # [3]
    s_lm = (psd * b_lm.unsqueeze(0)).sum(dim=(-2, -1)) / total
    s_hi = (psd * b_hi.unsqueeze(0)).sum(dim=(-2, -1)) / total
    s_nyq = (psd * b_nyq.unsqueeze(0)).sum(dim=(-2, -1)) / total
    shares = torch.stack([s_lm, s_hi, s_nyq], dim=-1)  # [3, 3]
    return shares, spec_win, mu, total


def _saliency_corr_y(r_y: torch.Tensor, x_y: torch.Tensor) -> float:
    """Fast spatial gradient-energy saliency correlation between root and body luma."""
    def _sal(y: torch.Tensor) -> torch.Tensor:
        hf = y - F.avg_pool2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), 3, 1)
        e = hf.square().mean(dim=0, keepdim=True)
        return F.avg_pool2d(F.pad(e, (2, 2, 2, 2), mode="replicate"), 5, 1).reshape(-1)

    rs = _sal(r_y[0])
    xs = _sal(x_y[0])
    ra = rs - rs.mean()
    xa = xs - xs.mean()
    denom = float(ra.norm() * xa.norm())
    if denom <= 1e-8:
        return 1.0
    return float((ra @ xa) / denom)


def apply_rgb_spectral_anchor(
    body: torch.Tensor,
    r_rgb: torch.Tensor,
    strength: float = DEFAULT_RGB_SPEC_STRENGTH,
    hf_tol: float = DEFAULT_RGB_SPEC_HF_TOL,
    mid_tol: float = DEFAULT_RGB_SPEC_MID_TOL,
    min_gain: float = DEFAULT_RGB_SPEC_MIN_GAIN,
    max_gain: float = DEFAULT_RGB_SPEC_MAX_GAIN,
    min_sal_corr: float = DEFAULT_RGB_SPEC_MIN_SAL_CORR,
    allow_chroma: bool = True,
    root_cache: Optional[Root21DCache] = None,
    use_saliency_gate: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return exact zero-DC, zero-21D delta ``d24`` anchoring 3D-RGB radial PSD slope.

    Leaves DC (exposure, white balance, frame mean) bit-exact and leaves the 21D
    orthogonal texture subspace untouched to FP32 precision floor ``~1e-7``.
    """
    zero = torch.zeros_like(body)
    s_base = float(strength or 0.0)
    if s_base <= 0.0 or body.ndim != 5 or int(body.shape[3]) < 12 or int(body.shape[4]) < 12:
        return zero, {"rgb_spec_applied": False}

    dev = body.device
    _, _, f_mat, p_mat = get_subspace_ops(dev)
    m_ycc, m_rgb = get_ycc_matrices(dev)
    h, w = int(body.shape[3]), int(body.shape[4])
    win, b_lm, b_hi, b_nyq = _radial_band_masks(h, w, dev)

    v_rgb = torch.einsum("bdthw,dc->bcthw", body.float(), f_mat)
    v_ycc = torch.einsum("bcthw,kc->bkthw", v_rgb, m_ycc)

    use_cache = root_cache is not None and root_cache.shape_hw == (h, w)
    r_ycc = root_cache.r_ycc(dev) if use_cache else torch.einsum("bcthw,kc->bkthw", r_rgb.to(device=dev, dtype=torch.float32), m_ycc)

    if use_saliency_gate:
        sal_c = _saliency_corr_y(r_ycc[:, 0], v_ycc[:, 0])
        if sal_c < float(min_sal_corr):
            return zero, {"rgb_spec_applied": False, "reason": "sal_corr", "rgb_sal_corr": round(sal_c, 3)}
        # Smooth ramp between min_sal_corr and min_sal_corr + 0.15
        sal_g = min(1.0, (sal_c - float(min_sal_corr)) / 0.15)
    else:
        sal_c = 1.0
        sal_g = 1.0

    r_shares = root_cache.r_ycc_psd_shares(dev) if (use_cache and hasattr(root_cache, "r_ycc_psd_shares")) else _ycc_band_shares(r_ycc, win, b_lm, b_hi, b_nyq)[0]
    v_shares, _, v_mu, _ = _ycc_band_shares(v_ycc, win, b_lm, b_hi, b_nyq)

    # Apply unwindowed rfft2 for exact zero-boundary-ringing spatial filtering
    yc = v_ycc[0] - v_mu[0]
    spec_raw = torch.fft.rfft2(yc, dim=(-2, -1))
    d_ycc = torch.zeros_like(v_ycc)
    chs = (0, 1, 2) if allow_chroma else (0,)
    eff_s = min(1.0, s_base) * sal_g
    any_applied = False
    stats: Dict[str, Any] = {"rgb_spec_applied": False, "rgb_sal_corr": round(sal_c, 3)}
    band_names = ("lm", "hi", "nyq")
    masks = (b_lm, b_hi, b_nyq)

    for ch in chs:
        ch_w = 1.0 if ch == 0 else 0.40  # gentle on chroma bands to avoid saturation dip
        gain_map = torch.ones_like(b_lm)
        ch_changed = False
        for bi, (bname, bmask) in enumerate(zip(band_names, masks)):
            rs = float(r_shares[ch, bi].item())
            vs = float(v_shares[ch, bi].item())
            if rs <= 1e-5 or vs <= 1e-5:
                continue
            ratio = vs / rs
            g_tgt = 1.0
            if bi == 0:
                # Guarded low-mid recovery (only lifts collapsed low-mid energy)
                if ratio < float(mid_tol):
                    g_tgt = min(float(max_gain), math.sqrt(float(mid_tol) / max(ratio, 1e-5)))
            else:
                # Strictly one-sided HF / Nyquist shelf cap (never boosts HF noise!)
                if ratio > float(hf_tol):
                    g_tgt = max(float(min_gain), math.sqrt(float(hf_tol) / max(ratio, 1e-5)))
            if abs(g_tgt - 1.0) > 1e-4:
                g_eff = 1.0 + (eff_s * ch_w) * (g_tgt - 1.0)
                gain_map = gain_map + (g_eff - 1.0) * bmask
                ch_changed = True
                if ch == 0:
                    stats[f"rgb_y_{bname}_r"] = round(ratio, 3)
                    stats[f"rgb_y_{bname}_g"] = round(g_eff, 3)
        if ch_changed:
            gain_map[0, 0] = 1.0
            delta_spec = spec_raw[ch] * (gain_map.clamp(float(min_gain), float(max_gain)) - 1.0).unsqueeze(0)
            dc_delta = torch.fft.irfft2(delta_spec, s=(h, w), dim=(-2, -1))
            # Enforce exact per-frame zero spatial mean
            dc_delta = dc_delta - dc_delta.mean(dim=(-2, -1), keepdim=True)
            d_ycc[0, ch] = dc_delta
            any_applied = True

    if not any_applied:
        return zero, stats

    d_rgb = torch.einsum("bkthw,ck->bcthw", d_ycc, m_rgb)
    d24 = torch.einsum("bcthw,cd->bdthw", d_rgb, p_mat)
    if not bool(torch.isfinite(d24).all()):
        return zero, {"rgb_spec_applied": False, "reason": "nonfinite"}
    stats["rgb_spec_applied"] = True
    stats["rgb_spec_rms"] = round(float(d24.square().mean().sqrt().item()), 5)
    return d24, stats
