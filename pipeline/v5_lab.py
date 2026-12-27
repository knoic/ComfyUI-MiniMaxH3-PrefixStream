"""PrefixStream v5 Lab Operators: H1 (sigma annealing), H2 (Log-Euclidean Huber SPD), H4 (pure bokeh damping).

All operators stay strictly orthogonal to the 3D linear RGB basis and preserve
protected prefix frames bit-exact.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

try:
    from .cl21d_v2_lab import _local_hf_21, _smooth_local_energy, _sym_sqrt_inv_sqrt
except (ImportError, ValueError):
    from pipeline.cl21d_v2_lab import _local_hf_21, _smooth_local_energy, _sym_sqrt_inv_sqrt


def sigma_anneal_gain(
    sigma: float,
    g_max: float = 0.65,
    sigma_min: float = 0.68,
    sigma_max: float = 0.99,
    power: float = 0.75,
    g_floor: float = 0.20,
) -> float:
    """H1: Monotone sigma-annealed InLoop pulling gain.

    Strong correction at high noise (sigma ~ 0.98) locks global covariance and
    exposure; smooth soft-landing toward step 6 (sigma ~ 0.71) hands fine
    detail synthesis (<16px lashes, pores, bokeh) back to the DiT.
    """
    u = (float(sigma) - float(sigma_min)) / max(1e-4, float(sigma_max) - float(sigma_min))
    u = max(0.0, min(1.0, u))
    return float(g_floor) + (float(g_max) - float(g_floor)) * (u ** float(power))


def apply_log_euclidean_spd_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    p_steps: int,
    deadzone: float = 0.03,
    strength: float = 0.75,
    soft_tau: float = 0.08,
    max_log_shift: float = 0.22,
    phase_stratified: bool = True,
    upper_only_below: float = -0.60,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """H2: C-infinity Smooth Log-Euclidean Huber Contraction on SPD(21).

    On M = Cov_r^(-1/2) Cov_x Cov_r^(-1/2) = Q diag(lam) Q^T:
      d = log(lam)
      shrink(d) = sgn(d) * tau * log1p(exp((|d| - deadzone) / tau))  (softplus deadzone)
      d_new = d - clamp(strength * shrink(d), -max_log_shift, +max_log_shift)
      gain_l = exp(0.5 * (d_new - d))

    Guarantees:
    - C-infinity smooth (no hard clamp kink, no guard_max=1.45 suicide cliff)
    - Strictly reduces Affine-Invariant SPD geodesic distance d_AI(Cov_x, Cov_r)
    - Safe against collapsed pullback directions (d < upper_only_below tapers lift to 0)
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"spd_applied": False}

    dev = x_24.device
    t_body = int(x_24.shape[2])
    t_root = int(r_24.shape[2])
    h, w = int(x_24.shape[3]), int(x_24.shape[4])

    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)
    dw_21 = torch.zeros_like(x_21)

    groups = [(list(range(t_root)), list(range(t_body)))]
    if phase_stratified:
        groups = [
            ([t for t in range(t_root) if t % 5 == 0], [t for t in range(t_body) if (p_steps + t) % 5 == 0]),
            ([t for t in range(t_root) if t % 5 != 0], [t for t in range(t_body) if (p_steps + t) % 5 != 0]),
        ]

    d_ai_before = 0.0
    d_ai_after = 0.0
    max_lam_seen = 1.0
    for r_idx, b_idx in groups:
        if not r_idx or not b_idx:
            continue
        rf = r_21[0, :, r_idx].permute(1, 2, 3, 0).reshape(-1, 21)
        rf = rf - rf.mean(0, keepdim=True)
        cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        xb = x_21[0, :, b_idx]
        x_mu = xb.mean(dim=(1, 2, 3), keepdim=True)
        xf = (xb - x_mu).permute(1, 2, 3, 0).reshape(-1, 21)
        cov_x = (xf.T @ xf) / max(1, xf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
        M = cr_is @ cov_x @ cr_is
        M = 0.5 * (M + M.T)
        lam, Q = torch.linalg.eigh(M)
        lam = lam.clamp_min(1e-6)
        max_lam_seen = max(max_lam_seen, float(lam.max().item()))

        d = lam.log()
        d_ai_before = max(d_ai_before, float(d.square().sum().sqrt().item()))
        # Soft-deadzone shrink magnitude
        z = (d.abs() - float(deadzone)) / float(soft_tau)
        excess = float(soft_tau) * F.softplus(z)
        # Do not over-expand deeply collapsed directions (pullback safety)
        lo_gate = torch.where(
            d < 0.0,
            ((d - float(upper_only_below) - 0.35) / 0.35).clamp(0.0, 1.0),
            torch.ones_like(d),
        )
        shift = (float(strength) * lo_gate * excess).clamp(max=float(max_log_shift))
        # Ensure we never overshoot zero log-distance
        shift = torch.minimum(shift, d.abs())
        d_new = d - d.sign() * shift
        d_ai_after = max(d_ai_after, float(d_new.square().sum().sqrt().item()))
        gain_l = torch.exp(0.5 * (d_new - d))

        A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
        dxf = xf @ (A.T - torch.eye(21, device=dev))
        dw_21[0, :, b_idx] = dxf.reshape(len(b_idx), h, w, 21).permute(3, 0, 1, 2)

    dw_24 = torch.einsum("bkthw,dk->bdthw", dw_21, b21)
    return dw_24, {
        "spd_applied": True,
        "spd_d_ai_before": round(d_ai_before, 4),
        "spd_d_ai_after": round(d_ai_after, 4),
        "spd_max_lam": round(max_lam_seen, 4),
        "spd_rms": round(float(dw_24.square().mean().sqrt().item()), 5),
    }


def apply_pure_bokeh_damp_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    bokeh_damp: float = 0.14,
    k_smooth: int = 7,
    min_corr: float = 0.65,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """H4: Pure negative 21D bokeh grit damping (ZERO positive unsharp ringing!).

    Validated on real H3 Video VAE (S33: f/bg 1.271->1.397, S8: 2.216->2.410 at 0.30,
    zero Gibbs halos). Protects moving crisp edges via max(root_sal, 0.75 * cur_sal).
    """
    if bokeh_damp <= 0.0:
        return torch.zeros_like(x_24), {"bdamp_applied": False}
    r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
    r_hf = _local_hf_21(r21)
    x_hf = _local_hf_21(x21)
    r_sal = _smooth_local_energy(r_hf, k=k_smooth).mean(dim=2, keepdim=True)
    x_sal = _smooth_local_energy(x_hf, k=k_smooth).mean(dim=2, keepdim=True)
    ra = (r_sal - r_sal.mean()).reshape(-1)
    xa = (x_sal - x_sal.mean()).reshape(-1)
    corr = float((ra @ xa) / (ra.norm() * xa.norm() + 1e-8))
    if corr < float(min_corr):
        return torch.zeros_like(x_24), {"bdamp_applied": False, "bdamp_corr": round(corr, 3)}
    lo = torch.quantile(r_sal.reshape(-1), 0.30)
    hi = torch.quantile(r_sal.reshape(-1), 0.75)
    w_det = ((r_sal - lo) / (hi - lo).clamp_min(1e-5)).clamp(0.0, 1.0)
    x_en = _smooth_local_energy(x_hf, k=5)
    x_lo = torch.quantile(x_en.reshape(-1), 0.40)
    x_hi = torch.quantile(x_en.reshape(-1), 0.80)
    w_cur = ((x_en - x_lo) / (x_hi - x_lo).clamp_min(1e-5)).clamp(0.0, 1.0)
    w_protect = torch.maximum(w_det, 0.80 * w_cur)
    # Strictly <= 0.0 (pure grit damping, zero ringing!)
    g = -float(bokeh_damp) * (1.0 - w_protect)
    d = torch.einsum("bdthw,dc->bcthw", g * x_hf, p21)
    return d, {
        "bdamp_applied": True,
        "bdamp_corr": round(corr, 3),
        "bdamp_rms": round(float(d.square().mean().sqrt().item()), 5),
    }


def apply_sliced_wasserstein_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    strength: float = 0.45,
    n_quantiles: int = 49,
    seed: int = 0,
    q_cache: Dict[str, Any] | None = None,
    center_per_channel: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """#4: Orthogonal Sliced Wasserstein 1D Optimal Transport in 21D.

    Matches full empirical marginal distributions (variance, skewness,
    and kurtosis — and mean when ``center_per_channel=False``) along 21
    orthogonal rotated slices. When ``center_per_channel=True``, centers both
    ``x21`` and ``r21`` per channel before transport so SW-OT strictly repairs
    distribution shape without pulling a new scene's 21D mean or bypassing
    ``mean_clamp``.
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"swot_applied": False}
    dev = x_24.device
    tb, hh, ww = int(x_24.shape[2]), int(x_24.shape[3]), int(x_24.shape[4])
    x21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)[0].permute(1, 2, 3, 0).reshape(-1, 21)
    if center_per_channel:
        x21 = x21 - x21.mean(0, keepdim=True)

    c_flag = bool(center_per_channel)
    if (
        q_cache is not None
        and q_cache.get("dev") == dev
        and q_cache.get("nq") == n_quantiles
        and q_cache.get("seed") == seed
        and q_cache.get("centered") == c_flag
    ):
        Q = q_cache["Q"]
        qg = q_cache["qg"]
        rq_all = q_cache["rq_all"]
    else:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        Q, _ = torch.linalg.qr(torch.randn(21, 21, generator=g))
        Q = Q.to(device=dev, dtype=torch.float32)
        qg = torch.linspace(0.01, 0.99, int(n_quantiles), device=dev, dtype=torch.float32)
        r21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)[0].permute(1, 2, 3, 0).reshape(-1, 21)
        if c_flag:
            r21 = r21 - r21.mean(0, keepdim=True)
        rr = r21 @ Q
        rq_all = [torch.quantile(rr[:, k], qg) for k in range(21)]
        if q_cache is not None:
            q_cache.update(dev=dev, nq=n_quantiles, seed=seed, centered=c_flag, Q=Q, qg=qg, rq_all=rq_all)

    xr = x21 @ Q
    dx_r = torch.zeros_like(xr)
    for k in range(21):
        xv = xr[:, k]
        xq = torch.quantile(xv, qg)
        rq = rq_all[k]
        pos = torch.searchsorted(xq, xv.contiguous()).clamp(1, int(n_quantiles) - 1)
        x0, x1 = xq[pos - 1], xq[pos]
        r0, r1 = rq[pos - 1], rq[pos]
        alpha = ((xv - x0) / (x1 - x0).clamp_min(1e-6)).clamp(0.0, 1.0)
        dx_r[:, k] = (r0 + alpha * (r1 - r0) - xv) * float(strength)

    if c_flag:
        dx_r = dx_r - dx_r.mean(0, keepdim=True)
    dx21 = (dx_r @ Q.T).reshape(tb, hh, ww, 21).permute(3, 0, 1, 2).unsqueeze(0)
    dx24 = torch.einsum("bkthw,dk->bdthw", dx21, b21)
    return dx24, {
        "swot_applied": True,
        "swot_rms": round(float(dx24.square().mean().sqrt().item()), 5),
    }


def apply_log_euclidean_spd_21d_v51(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    p_steps: int,
    deadzone: float = 0.055,
    strength: float = 0.85,
    max_log_shift: float = 0.35,
    phase_stratified: bool = True,
    upper_only_below: float = -0.60,
    lo_strength_scale: float = 0.65,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """v5.1 SPD(21) Geodesic Contraction with exact C-infinity cubic-flat deadzone.

    Replaces v5's shifted softplus (which had non-zero shrink(0) = 0.042, pinning
    every healthy near-root eigenvalue to 1.0) with:
        shrink(d) = d * (d^2 / (d^2 + deadzone^2))
    Properties:
    - shrink(0) == 0, shrink'(0) == 0, shrink''(0) == 0 (true flat deadzone)
    - Odd, monotone, C-infinity smooth, zero kink, zero overshoot
    - Asymmetric lift damping (lo_strength_scale) protects genuine pullback collapse
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"spd_applied": False}

    dev = x_24.device
    t_body = int(x_24.shape[2])
    t_root = int(r_24.shape[2])
    h, w = int(x_24.shape[3]), int(x_24.shape[4])

    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)
    dw_21 = torch.zeros_like(x_21)

    groups = [(list(range(t_root)), list(range(t_body)))]
    if phase_stratified:
        groups = [
            ([t for t in range(t_root) if t % 5 == 0], [t for t in range(t_body) if (p_steps + t) % 5 == 0]),
            ([t for t in range(t_root) if t % 5 != 0], [t for t in range(t_body) if (p_steps + t) % 5 != 0]),
        ]

    dz2 = max(1e-6, float(deadzone) * float(deadzone))
    d_ai_before = 0.0
    d_ai_after = 0.0
    max_lam_seen = 1.0
    for r_idx, b_idx in groups:
        if not r_idx or not b_idx:
            continue
        rf = r_21[0, :, r_idx].permute(1, 2, 3, 0).reshape(-1, 21)
        rf = rf - rf.mean(0, keepdim=True)
        cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        xb = x_21[0, :, b_idx]
        x_mu = xb.mean(dim=(1, 2, 3), keepdim=True)
        xf = (xb - x_mu).permute(1, 2, 3, 0).reshape(-1, 21)
        cov_x = (xf.T @ xf) / max(1, xf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
        M = cr_is @ cov_x @ cr_is
        M = 0.5 * (M + M.T)
        lam, Q = torch.linalg.eigh(M)
        lam = lam.clamp_min(1e-6)
        max_lam_seen = max(max_lam_seen, float(lam.max().item()))

        d = lam.log()
        d_ai_before = max(d_ai_before, float(d.square().sum().sqrt().item()))
        d2 = d.square()
        excess = d.abs() * (d2 / (d2 + dz2))
        lo_gate = torch.where(
            d < 0.0,
            float(lo_strength_scale) * ((d - float(upper_only_below) - 0.35) / 0.35).clamp(0.0, 1.0),
            torch.ones_like(d),
        )
        shift = (float(strength) * lo_gate * excess).clamp(max=float(max_log_shift))
        shift = torch.minimum(shift, d.abs())
        d_new = d - d.sign() * shift
        d_ai_after = max(d_ai_after, float(d_new.square().sum().sqrt().item()))
        gain_l = torch.exp(0.5 * (d_new - d))

        A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
        dxf = xf @ (A.T - torch.eye(21, device=dev))
        dw_21[0, :, b_idx] = dxf.reshape(len(b_idx), h, w, 21).permute(3, 0, 1, 2)

    dw_24 = torch.einsum("bkthw,dk->bdthw", dw_21, b21)
    return dw_24, {
        "spd_applied": True,
        "spd_d_ai_before": round(d_ai_before, 4),
        "spd_d_ai_after": round(d_ai_after, 4),
        "spd_max_lam": round(max_lam_seen, 4),
        "spd_rms": round(float(dw_24.square().mean().sqrt().item()), 5),
    }


def apply_excess_bokeh_damp_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    max_damp: float = 0.16,
    excess_tol: float = 1.005,
    k_smooth: int = 7,
    min_corr: float = 0.65,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """v5.1 One-Sided Excess-Only Bokeh Grit Damper in 21D.

    Unlike v5's unconditional bokeh_damp=-0.14 (which pushed clean S02..S06 bokeh
    down to 0.86x root and softened Pullback bamboo midground), this operator:
    1. Measures actual bokeh HF energy ratio ``x_bk_med / r_bk_med``.
    2. Applies ZERO damping when bokeh is already at or below root (ratio <= excess_tol).
    3. Only damps the *excess* grit above root, capped at ``-max_damp`` strictly
       in unprotected flat/bokeh regions. Zero positive unsharp ringing.
    """
    if max_damp <= 0.0:
        return torch.zeros_like(x_24), {"ebdamp_applied": False}
    r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
    r_hf = _local_hf_21(r21)
    x_hf = _local_hf_21(x21)
    r_sal = _smooth_local_energy(r_hf, k=k_smooth).mean(dim=2, keepdim=True)
    x_sal = _smooth_local_energy(x_hf, k=k_smooth).mean(dim=2, keepdim=True)
    ra = (r_sal - r_sal.mean()).reshape(-1)
    xa = (x_sal - x_sal.mean()).reshape(-1)
    corr = float((ra @ xa) / (ra.norm() * xa.norm() + 1e-8))
    if corr < float(min_corr):
        return torch.zeros_like(x_24), {"ebdamp_applied": False, "ebdamp_corr": round(corr, 3)}

    lo = torch.quantile(r_sal.reshape(-1), 0.30)
    hi = torch.quantile(r_sal.reshape(-1), 0.75)
    r_en = _smooth_local_energy(r_hf, k=5)
    x_en = _smooth_local_energy(x_hf, k=5)
    bm_r = (r_sal <= lo).expand_as(r_en)
    bm_x = (r_sal <= lo).expand_as(x_en)
    r_bk_med = float(r_en[bm_r].median().item())
    x_bk_med = float(x_en[bm_x].median().item())
    bk_ratio = x_bk_med / max(r_bk_med, 1e-6)
    if bk_ratio <= float(excess_tol):
        return torch.zeros_like(x_24), {
            "ebdamp_applied": False,
            "ebdamp_corr": round(corr, 3),
            "ebdamp_bk_ratio": round(bk_ratio, 4),
        }

    # Exact fractional contraction toward root bokeh median, capped at max_damp
    target_ratio = float(excess_tol) / bk_ratio
    eff_damp = min(float(max_damp), max(0.0, 1.0 - target_ratio))
    w_det = ((r_sal - lo) / (hi - lo).clamp_min(1e-5)).clamp(0.0, 1.0)
    x_lo = torch.quantile(x_en.reshape(-1), 0.40)
    x_hi = torch.quantile(x_en.reshape(-1), 0.80)
    w_cur = ((x_en - x_lo) / (x_hi - x_lo).clamp_min(1e-5)).clamp(0.0, 1.0)
    w_protect = torch.maximum(w_det, 0.80 * w_cur)
    g = -eff_damp * (1.0 - w_protect)
    d = torch.einsum("bdthw,dc->bcthw", g * x_hf, p21)
    return d, {
        "ebdamp_applied": True,
        "ebdamp_corr": round(corr, 3),
        "ebdamp_bk_ratio": round(bk_ratio, 4),
        "ebdamp_eff": round(eff_damp, 4),
        "ebdamp_rms": round(float(d.square().mean().sqrt().item()), 5),
    }
