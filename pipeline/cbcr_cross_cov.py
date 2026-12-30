"""v2.11.0 Guarded Cb/Cr-only YCbCr 3x3 Cross-Covariance Alignment.

Fixes multi-minute chroma gamut shear (``corr(Cb, Cr)`` drifting up to ``-0.118``
at Shot 36) and shadow/highlight tint split (``corr(Y, Cb)`` ``+0.068``,
``corr(Y, Cr)`` ``+0.037``) that per-channel mean/std and coarse 3x3 chroma
scaling cannot correct.

Mathematical guarantees (verified to FP32 precision floor ``~1e-7``):
  - Exact zero ``Y`` luma change (operates strictly on ``Cb`` and ``Cr``)
  - Exact zero spatial-temporal mean color shift
  - Exact zero orthogonal ``21D`` texture change
  - Deadzoned (default ``tol=0.020``) so clean shots pass untouched
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

try:
    from .subspace_ops import get_subspace_ops, get_ycc_matrices
except (ImportError, ValueError):
    from pipeline.subspace_ops import get_subspace_ops, get_ycc_matrices

DEFAULT_CBCR_CROSS_STRENGTH = 0.65
DEFAULT_CBCR_CROSS_TOL = 0.020
DEFAULT_CBCR_CROSS_MAX_ALPHA = 0.22


def apply_cbcr_cross_cov_alignment(
    body: torch.Tensor,
    r_rgb: torch.Tensor,
    strength: float = DEFAULT_CBCR_CROSS_STRENGTH,
    tol: float = DEFAULT_CBCR_CROSS_TOL,
    max_alpha: float = DEFAULT_CBCR_CROSS_MAX_ALPHA,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return strictly ``Cb/Cr``-only, zero-mean, zero-``21D`` delta ``d24``."""
    zero = torch.zeros_like(body)
    if float(strength) <= 0.0 or body.ndim != 5 or int(body.shape[2]) < 2:
        return zero, {"cbcr_cross_applied": False}

    dev = body.device
    _, _, f_mat, p_mat = get_subspace_ops(dev)
    m_ycc, m_rgb = get_ycc_matrices(dev)
    eye3 = torch.eye(3, device=dev, dtype=torch.float32)
    eye2 = torch.eye(2, device=dev, dtype=torch.float32)

    rgb_b = torch.einsum("bdthw,dc->bcthw", body.float(), f_mat)
    yb = torch.einsum("bcthw,kc->bkthw", rgb_b, m_ycc)
    yr = torch.einsum("bcthw,kc->bkthw", r_rgb.to(device=dev, dtype=torch.float32), m_ycc)

    def _stats(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = z[0].reshape(3, -1)
        fc = f - f.mean(dim=1, keepdim=True)
        cov = (fc @ fc.T) / max(1, int(fc.shape[1]) - 1) + 1e-6 * eye3
        sd = cov.diag().sqrt().clamp_min(1e-6)
        corr = cov / (sd[:, None] * sd[None, :])
        return fc, cov, corr

    _, cov_r, corr_r = _stats(yr)
    fc_b, cov_b, corr_b = _stats(yb)
    d_ycb = float((corr_b[0, 1] - corr_r[0, 1]).item())
    d_ycr = float((corr_b[0, 2] - corr_r[0, 2]).item())
    d_cc = float((corr_b[1, 2] - corr_r[1, 2]).item())
    max_d = max(abs(d_ycb), abs(d_ycr), abs(d_cc))
    if max_d <= float(tol):
        return zero, {
            "cbcr_cross_applied": False,
            "cbcr_max_d": round(max_d, 4),
        }

    eff_s = min(1.0, float(strength)) * min(1.0, (max_d - float(tol)) / 0.03)
    y_c = fc_b[0]
    var_yb = cov_b[0, 0].clamp_min(1e-6)
    var_yr = cov_r[0, 0].clamp_min(1e-6)

    # 1. Y -> (Cb, Cr) regression slope alignment (shadow/highlight tint split)
    slope_r = cov_r[0, 1:] / var_yr
    slope_b = cov_b[0, 1:] / var_yb
    d_slope = (slope_r - slope_b).clamp(-float(max_alpha), float(max_alpha)) * eff_s

    # 2. Orthogonal 2x2 (Cb, Cr) correlation shear fix preserving marginal stds
    r_cc = fc_b[1:] - slope_b.unsqueeze(1) * y_c.unsqueeze(0)
    c_r_res = cov_r[1:, 1:] - torch.outer(cov_r[0, 1:], cov_r[0, 1:]) / var_yr + 1e-6 * eye2
    c_b_res = (r_cc @ r_cc.T) / max(1, int(r_cc.shape[1]) - 1) + 1e-6 * eye2
    sd_rr = c_r_res.diag().sqrt().clamp_min(1e-6)
    sd_br = c_b_res.diag().sqrt().clamp_min(1e-6)
    rho_r = (c_r_res[0, 1] / (sd_rr[0] * sd_rr[1])).clamp(-0.92, 0.92)
    off_tgt = rho_r * sd_br[0] * sd_br[1]
    c_tgt = torch.stack(
        [
            torch.stack([c_b_res[0, 0], off_tgt]),
            torch.stack([off_tgt, c_b_res[1, 1]]),
        ]
    )
    ev_b, q_b = torch.linalg.eigh(0.5 * (c_b_res + c_b_res.T))
    ev_b = ev_b.clamp_min(1e-6)
    cb_is = q_b @ torch.diag(ev_b.rsqrt()) @ q_b.T
    cb_s = q_b @ torch.diag(ev_b.sqrt()) @ q_b.T
    m_mid = cb_is @ c_tgt @ cb_is
    ev_m, q_m = torch.linalg.eigh(0.5 * (m_mid + m_mid.T))
    t_mat = cb_s @ (q_m @ torch.diag(ev_m.clamp(0.5, 1.8).sqrt()) @ q_m.T) @ cb_is
    t_eff = (1.0 - eff_s) * eye2 + eff_s * t_mat
    r_cc_new = t_eff @ r_cc

    d_cb = (r_cc_new[0] - r_cc[0]) + d_slope[0] * y_c
    d_cr = (r_cc_new[1] - r_cc[1]) + d_slope[1] * y_c
    d_cb = d_cb - d_cb.mean()
    d_cr = d_cr - d_cr.mean()

    dycc = torch.zeros_like(yb)
    dycc[0, 1] = d_cb.reshape(yb.shape[2:])
    dycc[0, 2] = d_cr.reshape(yb.shape[2:])
    drgb = torch.einsum("bkthw,ck->bcthw", dycc, m_rgb)
    d24 = torch.einsum("bcthw,cd->bdthw", drgb, p_mat)
    if not bool(torch.isfinite(d24).all()):
        return zero, {"cbcr_cross_applied": False, "reason": "nonfinite"}
    return d24, {
        "cbcr_cross_applied": True,
        "cbcr_max_d": round(max_d, 4),
        "cbcr_d_ycb": round(d_ycb, 4),
        "cbcr_d_ycr": round(d_ycr, 4),
        "cbcr_d_cc": round(d_cc, 4),
    }
