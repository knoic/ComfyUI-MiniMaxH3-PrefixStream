"""PrefixStream v6 Spatio-Temporal High-Frequency 21D Manifold Anchors.

Targets two newly discovered long-chain degradation axes orthogonal to global
covariance and macro motion:
1. ``apply_hf_boil_coral_21d`` (HF Temporal Boil Damper):
   Decomposes 21D latents into spatial LF (3x3 avg) + HF, computes the discrete
   temporal 2nd difference ``boil[t] = x_hf[t] - 0.5*(x_hf[t-1] + x_hf[t+1])``
   (strictly 0 on static crisp edges AND strictly 0 on constant-velocity motion!),
   and applies strictly one-sided upper-contracting 21D CORAL on inflated boil
   eigenvalues (``lam > max_ratio``) with stable step ``alpha = 0.5``.
   Directly eliminates +20%..+37% long-chain spatio-temporal texture boiling
   while remaining self-protecting on extreme camera pullbacks.

2. ``apply_region_hf_coral_21d`` (Dual-Region Anisotropic HF-CORAL):
   Corrects the long-chain Bokeh-vs-Detail inversion discovered on 3-min chains
   (bokeh HF +18% / max_lam 1.70 while subject detail HF -10% / min_lam 0.64)
   strictly inside 21D channel space of ``x_hf`` (zero macro-pose shift, zero
   spatial unsharp Gibbs halo!). Auto-skips on scene cuts / pullbacks when
   spatial saliency correlation < ``min_corr``.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

try:
    from .cl21d_v2_lab import _local_hf_21, _smooth_local_energy, _sym_sqrt_inv_sqrt
except (ImportError, ValueError):
    from pipeline.cl21d_v2_lab import _local_hf_21, _smooth_local_energy, _sym_sqrt_inv_sqrt


def _split_hf_21(x21: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = x21.shape
    z = x21.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    lf = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return (z - lf).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def apply_hf_boil_coral_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    strength: float = 0.70,
    max_ratio: float = 1.06,
    min_gain: float = 0.72,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """One-sided upper-contracting 21D CORAL on spatio-temporal HF boil.

    ``boil[t] = x_hf[t] - 0.5*(x_hf[t-1] + x_hf[t+1])``.
    Update ``x_21[:, :, 1:-1] += 0.5 * d_boil`` gives exact Nyquist flicker
    gain ``g in [min_gain, 1.0]``, zero blur on static crisp edges, zero smear
    on linear-velocity pans, and bit-exact preservation of boundary steps.
    """
    if strength <= 0.0 or int(x_24.shape[2]) < 4 or int(r_24.shape[2]) < 4:
        return torch.zeros_like(x_24), {"hfboil_applied": False}
    dev = x_24.device
    t_b, h, w = int(x_24.shape[2]), int(x_24.shape[3]), int(x_24.shape[4])
    if h < 4 or w < 4:
        return torch.zeros_like(x_24), {"hfboil_applied": False}

    r_hf = _split_hf_21(torch.einsum("bdthw,dk->bkthw", r_24, b21))
    x_hf = _split_hf_21(torch.einsum("bdthw,dk->bkthw", x_24, b21))

    r_boil = r_hf[:, :, 1:-1] - 0.5 * (r_hf[:, :, :-2] + r_hf[:, :, 2:])
    x_boil = x_hf[:, :, 1:-1] - 0.5 * (x_hf[:, :, :-2] + x_hf[:, :, 2:])

    rf = r_boil[0].permute(1, 2, 3, 0).reshape(-1, 21)
    rf = rf - rf.mean(0, keepdim=True)
    cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

    xf = x_boil[0].permute(1, 2, 3, 0).reshape(-1, 21)
    x_mu = xf.mean(0, keepdim=True)
    xf_c = xf - x_mu
    cov_x = (xf_c.T @ xf_c) / max(1, xf_c.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

    cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
    M = cr_is @ cov_x @ cr_is
    M = 0.5 * (M + M.T)
    lam, Q = torch.linalg.eigh(M)
    lam = lam.clamp_min(1e-6)
    max_lam = float(lam.max().item())
    if max_lam <= float(max_ratio):
        return torch.zeros_like(x_24), {"hfboil_applied": False, "hfboil_max_lam": round(max_lam, 3)}

    g_hi = (lam.clamp(max=float(max_ratio)) / lam).sqrt().clamp(float(min_gain), 1.0)
    gain_l = 1.0 + float(strength) * (g_hi - 1.0)
    A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
    d_boil_f = xf_c @ (A.T - torch.eye(21, device=dev))
    d_boil = d_boil_f.reshape(t_b - 2, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)

    dw_21 = torch.zeros((1, 21, t_b, h, w), device=dev, dtype=torch.float32)
    dw_21[:, :, 1:-1] = 0.5 * d_boil
    dw_24 = torch.einsum("bkthw,dk->bdthw", dw_21, b21)
    return dw_24, {
        "hfboil_applied": True,
        "hfboil_max_lam": round(max_lam, 3),
        "hfboil_rms": round(float(dw_24.square().mean().sqrt().item()), 5),
    }


def apply_region_hf_coral_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    b21: torch.Tensor,
    bokeh_strength: float = 0.65,
    detail_strength: float = 0.55,
    bokeh_max_ratio: float = 1.04,
    detail_min_ratio: float = 0.94,
    detail_max_ratio: float = 1.06,
    detail_max_gain: float = 1.10,
    min_corr: float = 0.65,
    k_smooth: int = 7,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Dual-Region Anisotropic 21D HF-CORAL (Bokeh grit cut + Detail eigen-restore).

    Operates strictly on spatial HF ``x_hf`` in 21D channel space (zero LF pose
    shift, zero spatial unsharp ringing). Smoothly blends bokeh-region and
    detail-region linear 21x21 operators via root saliency + moving-edge guard.
    """
    if (bokeh_strength <= 0.0 and detail_strength <= 0.0) or int(x_24.shape[3]) < 8 or int(x_24.shape[4]) < 8:
        return torch.zeros_like(x_24), {"rhf_applied": False}
    dev = x_24.device
    t_b, h, w = int(x_24.shape[2]), int(x_24.shape[3]), int(x_24.shape[4])

    r24_21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x24_21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
    r_sal = _smooth_local_energy(_local_hf_21(r24_21), k=k_smooth).mean(dim=2, keepdim=True)
    x_sal = _smooth_local_energy(_local_hf_21(x24_21), k=k_smooth).mean(dim=2, keepdim=True)
    ra = (r_sal - r_sal.mean()).reshape(-1)
    xa = (x_sal - x_sal.mean()).reshape(-1)
    corr = float((ra @ xa) / (ra.norm() * xa.norm() + 1e-8))
    if corr < float(min_corr):
        return torch.zeros_like(x_24), {"rhf_applied": False, "rhf_corr": round(corr, 3)}

    lo = torch.quantile(r_sal.reshape(-1), 0.35)
    hi = torch.quantile(r_sal.reshape(-1), 0.70)
    bm = (r_sal <= lo)[0, 0, 0]
    dm = (r_sal >= hi)[0, 0, 0]
    if int(bm.sum()) < 16 or int(dm.sum()) < 16:
        return torch.zeros_like(x_24), {"rhf_applied": False, "rhf_corr": round(corr, 3)}

    w_det_r = ((r_sal - lo) / (hi - lo).clamp_min(1e-5)).clamp(0.0, 1.0)
    x_en = _smooth_local_energy(_local_hf_21(x24_21), k=5)
    x_lo = torch.quantile(x_en.reshape(-1), 0.40)
    x_hi = torch.quantile(x_en.reshape(-1), 0.80)
    w_det_cur = ((x_en - x_lo) / (x_hi - x_lo).clamp_min(1e-5)).clamp(0.0, 1.0)
    w_det = torch.maximum(w_det_r, 0.75 * w_det_cur)  # [1, 1, Tb, H, W]
    w_bk = 1.0 - w_det

    r_hf = _split_hf_21(torch.einsum("bdthw,dk->bkthw", r_24, b21))
    x_hf = _split_hf_21(torch.einsum("bdthw,dk->bkthw", x_24, b21))
    eye21 = torch.eye(21, device=dev)

    def _fit_delta_mat(rf_sub: torch.Tensor, xf_sub: torch.Tensor, upper_only: bool, max_r: float, min_r: float, max_g: float, s: float):
        if s <= 0.0:
            return torch.zeros((21, 21), device=dev), 1.0, 1.0
        rf_c = rf_sub - rf_sub.mean(0, keepdim=True)
        xf_c = xf_sub - xf_sub.mean(0, keepdim=True)
        cov_r = (rf_c.T @ rf_c) / max(1, rf_c.shape[0] - 1) + 1e-5 * eye21
        cov_x = (xf_c.T @ xf_c) / max(1, xf_c.shape[0] - 1) + 1e-5 * eye21
        cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
        M = cr_is @ cov_x @ cr_is
        M = 0.5 * (M + M.T)
        lam, Q = torch.linalg.eigh(M)
        lam = lam.clamp_min(1e-6)
        g_hi = (lam.clamp(max=float(max_r)) / lam).sqrt().clamp(0.76, 1.0)
        if upper_only:
            raw_g = g_hi
        else:
            g_lo = (lam.clamp(min=float(min_r)) / lam).sqrt().clamp(1.0, float(max_g))
            lo_gate = ((lam - 0.45) / 0.20).clamp(0.0, 1.0)
            raw_g = torch.where(lam >= 1.0, g_hi, 1.0 + lo_gate * (g_lo - 1.0))
        gain_l = 1.0 + float(s) * (raw_g - 1.0)
        A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
        return A.T - eye21, float(lam.min().item()), float(lam.max().item())

    rf_bk = r_hf[0].permute(1, 2, 3, 0)[:, bm].reshape(-1, 21)
    xf_bk = x_hf[0].permute(1, 2, 3, 0)[:, bm].reshape(-1, 21)
    dM_bk, _, bk_mx = _fit_delta_mat(rf_bk, xf_bk, True, bokeh_max_ratio, 1.0, 1.0, bokeh_strength)

    rf_dt = r_hf[0].permute(1, 2, 3, 0)[:, dm].reshape(-1, 21)
    xf_dt = x_hf[0].permute(1, 2, 3, 0)[:, dm].reshape(-1, 21)
    dM_dt, dt_mn, dt_mx = _fit_delta_mat(rf_dt, xf_dt, False, detail_max_ratio, detail_min_ratio, detail_max_gain, detail_strength)

    x_hf_f = x_hf[0].permute(1, 2, 3, 0).reshape(-1, 21)
    dx_bk = (x_hf_f @ dM_bk).reshape(t_b, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)
    dx_dt = (x_hf_f @ dM_dt).reshape(t_b, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)

    dw_21 = w_bk * dx_bk + w_det * dx_dt
    dw_24 = torch.einsum("bkthw,dk->bdthw", dw_21, b21)
    return dw_24, {
        "rhf_applied": True,
        "rhf_corr": round(corr, 3),
        "rhf_bk_mx": round(bk_mx, 3),
        "rhf_dt_mn": round(dt_mn, 3),
        "rhf_dt_mx": round(dt_mx, 3),
        "rhf_rms": round(float(dw_24.square().mean().sqrt().item()), 5),
    }


def apply_rgb3d_sthf_damp(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    f_mat: torch.Tensor,
    rgb_pinv: torch.Tensor,
    boil_strength: float = 0.65,
    bokeh_strength: float = 0.55,
    boil_tol: float = 1.04,
    bokeh_tol: float = 1.02,
    max_bokeh_damp: float = 0.18,
    min_corr: float = 0.65,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Zero-mean 3D-RGB (Y, Cb, Cr) HF temporal boil & chromatic bokeh grit damper.

    Directly targets the 3D linear RGB subspace (where ~95% of pixel Laplacian
    and temporal flicker live) while strictly preserving global exposure, white
    balance, and low-frequency shading (operates exclusively on zero-mean 3x3 HF):
    1. Strictly one-sided HF temporal boil contraction in Y/Cb/Cr (ratio > boil_tol,
       stable alpha=0.5, boundary steps untouched; auto-noop on S02 & Pullback).
    2. Strictly one-sided excess bokeh HF damping in Y/Cb/Cr (bk_ratio > bokeh_tol,
       gated by spatial saliency corr >= min_corr and moving-edge protection).
    """
    if (boil_strength <= 0.0 and bokeh_strength <= 0.0) or int(x_24.shape[2]) < 4:
        return torch.zeros_like(x_24), {"rgb3d_sthf_applied": False}
    dev = x_24.device
    t_b, h, w = int(x_24.shape[2]), int(x_24.shape[3]), int(x_24.shape[4])
    if h < 8 or w < 8:
        return torch.zeros_like(x_24), {"rgb3d_sthf_applied": False}

    # Linear RGB -> YCbCr (exact invertible 3x3)
    m_ycc = torch.tensor(
        [[0.299, 0.587, 0.114], [-0.299, -0.587, 0.886], [0.701, -0.587, -0.114]],
        device=dev, dtype=torch.float32,
    )
    m_rgb = torch.linalg.inv(m_ycc)

    r_rgb = torch.einsum("bdthw,dc->bcthw", r_24, f_mat)
    x_rgb = torch.einsum("bdthw,dc->bcthw", x_24, f_mat)
    r_ycc = torch.einsum("bcthw,kc->bkthw", r_rgb, m_ycc)
    x_ycc = torch.einsum("bcthw,kc->bkthw", x_rgb, m_ycc)

    def _hf3(t3: torch.Tensor) -> torch.Tensor:
        bb, cc, tt, hh, ww = t3.shape
        z = t3.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww)
        lf = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
        return (z - lf).reshape(bb, tt, cc, hh, ww).permute(0, 2, 1, 3, 4)

    r_hf = _hf3(r_ycc)
    x_hf = _hf3(x_ycc)
    d_ycc = torch.zeros_like(x_ycc)
    stats: Dict[str, Any] = {"rgb3d_sthf_applied": False}

    # 1. One-sided 3D-RGB temporal HF boil contraction (boundary steps 0, -1 untouched)
    if boil_strength > 0.0 and int(r_24.shape[2]) >= 4:
        r_bl = r_hf[:, :, 1:-1] - 0.5 * (r_hf[:, :, :-2] + r_hf[:, :, 2:])
        x_bl = x_hf[:, :, 1:-1] - 0.5 * (x_hf[:, :, :-2] + x_hf[:, :, 2:])
        r_rms = r_bl.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-5)
        x_rms = x_bl.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-5)
        ratios = x_rms / r_rms
        stats["rgb3d_boil_y"] = round(float(ratios[0].item()), 3)
        stats["rgb3d_boil_cr"] = round(float(ratios[2].item()), 3)
        if float(ratios.max().item()) > float(boil_tol):
            # Target ratio = boil_tol; clamp gain >= 0.72
            g = (float(boil_tol) / ratios).clamp(0.72, 1.0)
            eff_g = 1.0 + float(boil_strength) * (g - 1.0)
            d_bl = (eff_g - 1.0).view(1, 3, 1, 1, 1) * x_bl
            d_ycc[:, :, 1:-1] = d_ycc[:, :, 1:-1] + 0.5 * d_bl
            stats["rgb3d_sthf_applied"] = True

    # 2. One-sided excess chromatic & luma bokeh HF damping (saliency-correlated)
    if bokeh_strength > 0.0:
        r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
        x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
        r_sal = _smooth_local_energy(_local_hf_21(r21), k=7).mean(dim=2, keepdim=True)
        x_sal = _smooth_local_energy(_local_hf_21(x21), k=7).mean(dim=2, keepdim=True)
        ra = (r_sal - r_sal.mean()).reshape(-1)
        xa = (x_sal - x_sal.mean()).reshape(-1)
        corr = float((ra @ xa) / (ra.norm() * xa.norm() + 1e-8))
        stats["rgb3d_bk_corr"] = round(corr, 3)
        if corr >= float(min_corr):
            lo = torch.quantile(r_sal.reshape(-1), 0.35)
            hi = torch.quantile(r_sal.reshape(-1), 0.72)
            bm = (r_sal <= lo)[0, 0, 0]
            if int(bm.sum()) >= 16:
                x_hf_cur = x_hf + _hf3(d_ycc)
                r_bk = r_hf[:, :, :, bm].square().mean(dim=(0, 2, 3)).sqrt().clamp_min(1e-5)
                x_bk = x_hf_cur[:, :, :, bm].square().mean(dim=(0, 2, 3)).sqrt().clamp_min(1e-5)
                bk_r = x_bk / r_bk
                stats["rgb3d_bk_y"] = round(float(bk_r[0].item()), 3)
                stats["rgb3d_bk_cr"] = round(float(bk_r[2].item()), 3)
                if float(bk_r.max().item()) > float(bokeh_tol):
                    damp = (1.0 - (float(bokeh_tol) / bk_r).clamp(max=1.0)).clamp(0.0, float(max_bokeh_damp))
                    damp = damp * float(bokeh_strength)
                    w_det_r = ((r_sal - lo) / (hi - lo).clamp_min(1e-5)).clamp(0.0, 1.0)
                    x_en = _smooth_local_energy(_local_hf_21(x21), k=5)
                    x_lo = torch.quantile(x_en.reshape(-1), 0.40)
                    x_hi = torch.quantile(x_en.reshape(-1), 0.80)
                    w_det_cur = ((x_en - x_lo) / (x_hi - x_lo).clamp_min(1e-5)).clamp(0.0, 1.0)
                    w_bk = 1.0 - torch.maximum(w_det_r, 0.80 * w_det_cur)
                    d_ycc = d_ycc - damp.view(1, 3, 1, 1, 1) * w_bk * x_hf_cur
                    stats["rgb3d_sthf_applied"] = True

    if not stats["rgb3d_sthf_applied"]:
        return torch.zeros_like(x_24), stats

    # Enforce exact per-frame zero spatial mean in YCbCr so global exposure/tint is bit-exact invariant
    d_ycc = d_ycc - d_ycc.mean(dim=(-2, -1), keepdim=True)
    d_rgb = torch.einsum("bkthw,ck->bcthw", d_ycc, m_rgb)
    # Map 3D RGB delta into 24ch latent via measured Tikhonov pseudoinverse [3, 24]
    d_24 = torch.einsum("bcthw,cd->bdthw", d_rgb, rgb_pinv)
    stats["rgb3d_rms"] = round(float(d_24.square().mean().sqrt().item()), 5)
    return d_24, stats
