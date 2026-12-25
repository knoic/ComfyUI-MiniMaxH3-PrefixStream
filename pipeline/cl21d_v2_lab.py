"""Experimental Next-Gen Anti-Degradation Operators (v3 Lab).

Addresses the 6 measured failure modes that persist in v2.8.0 (HR_TalkingHead_3min_v28):
1. D1 Spatial HF Contrast Polarization (flat p10 rises +4.5%, sharp p90 drops -5.8%,
   pixel face/bg sharpness drops 1.54 -> 1.15, r=-0.839 latent / r=-0.483 pixel).
   -> Translation-invariant Quantile-Matched Spatial HF Gain Field in 21D.
2. D2 Off-Diagonal Correlation & Minor-Eigenvalue Drift (corrD 4.8x worse,
   eig06..23 blow up +10%..+28%).
   -> Phase-stratified Spectral-Gated Partial-CORAL (M = Cov_r^-1/2 Cov_w Cov_r^-1/2).
3. D3 Heavy-Tail / Kurtosis Drift (kurt +0.049, r=+0.462).
   -> Soft C1 Huber/tanh tail limiter strictly in 21D minor eigen-directions.
4. D4 Phase Pumping & Temporal Jitter (p0/p4 drops -4.4%, tdiffR rises +14%,
   seam 11->12..14 bursts +20/+24/+27%).
   -> Exact per-phase (0..4) variance/HF lock + minor-subspace temporal HF damping.
5. D5 Spatial Low-Frequency RGB Field Drift (Y_bg -6.0 while Y_face +5.3).
   -> Framing-guarded coarse 2D low-pass 3D-RGB field anchor (zero halo).
6. Seam-exact boundary conditioning.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

try:
    from .anchor_sink import _H3_LATENT_RGB_FACTORS, _H3_RGB_RIDGE_PINV
    from .closed_loop_21d_anchor import _get_21d_operators, _phase_means_21, _split_3band
except (ImportError, ValueError):
    from pipeline.anchor_sink import _H3_LATENT_RGB_FACTORS, _H3_RGB_RIDGE_PINV
    from pipeline.closed_loop_21d_anchor import _get_21d_operators, _phase_means_21, _split_3band


def _sym_sqrt_inv_sqrt(mat: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (mat^(1/2), mat^(-1/2)) for symmetric PSD matrix."""
    evals, evecs = torch.linalg.eigh(mat)
    evals = evals.clamp_min(eps)
    sqrt_e = evals.sqrt()
    inv_sqrt_e = 1.0 / sqrt_e
    m_sqrt = (evecs * sqrt_e.unsqueeze(0)) @ evecs.T
    m_isqrt = (evecs * inv_sqrt_e.unsqueeze(0)) @ evecs.T
    return m_sqrt, m_isqrt


def _local_hf_21(x21: torch.Tensor) -> torch.Tensor:
    """3x3 spatial high-pass in 21D tensor [1, 24, T, H, W]."""
    b, c, t, h, w = x21.shape
    z = x21.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    s3 = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    hf = z - s3
    return hf.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def _smooth_local_energy(hf: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Return smooth per-frame local HF RMS energy map [1, 1, T, H, W]."""
    b, c, t, h, w = hf.shape
    e2 = hf.square().mean(dim=1, keepdim=True)  # [1, 1, T, H, W]
    e2_2d = e2.permute(0, 2, 1, 3, 4).reshape(b * t, 1, h, w)
    pad = k // 2
    sm = F.avg_pool2d(F.pad(e2_2d, (pad, pad, pad, pad), mode="replicate"), k, 1)
    return sm.clamp_min(1e-8).sqrt().reshape(b, t, 1, h, w).permute(0, 2, 1, 3, 4)


def apply_quantile_hf_contrast(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    p_steps: int,
    strength: float = 0.70,
    min_gain: float = 0.86,
    max_gain: float = 1.18,
    smooth_k: int = 5,
    phase_stratified: bool = True,
    keep_only_21d: bool = True,
    energy_guard: float = 0.35,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Translation-invariant quantile-matched local HF gain field.

    Maps each spatial location's smooth local HF energy E(t,h,w) to its empirical
    quantile q in [0,1] and matches Q_body(q) -> Q_root(q) smoothly.
    - Flat regions (low q) gaining spurious mottling/grit get smoothly attenuated.
    - Detailed regions (high q) losing eye/hair/embroidery crispness get restored.
    - 100% translation/pose-invariant (depends only on energy distribution, not coords).
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"qhf_applied": False}

    r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
    r_hf = _local_hf_21(r21)
    x_hf = _local_hf_21(x21)
    r_en = _smooth_local_energy(r_hf, k=smooth_k)
    x_en = _smooth_local_energy(x_hf, k=smooth_k)

    # Framing / global contrast guard: skip if global HF RMS diverged wildly
    r_med = float(r_en.median().item())
    x_med = float(x_en.median().item())
    rel_gap = abs(x_med - r_med) / max(r_med, 1e-6)
    g_guard = 1.0 if rel_gap <= energy_guard else max(0.0, 1.0 - (rel_gap - energy_guard) / 0.25)
    if g_guard <= 1e-4:
        return torch.zeros_like(x_24), {"qhf_applied": False, "qhf_gap": round(rel_gap, 4)}

    q_grid = torch.linspace(0.02, 0.98, 25, device=x_24.device, dtype=torch.float32)
    t_body = int(x_24.shape[2])
    t_root = int(r_24.shape[2])
    gain_map = torch.ones_like(x_en)

    groups = [(True, [t for t in range(t_root) if t % 5 == 0], [t for t in range(t_body) if (p_steps + t) % 5 == 0]),
              (False, [t for t in range(t_root) if t % 5 != 0], [t for t in range(t_body) if (p_steps + t) % 5 != 0])] \
        if phase_stratified else [(None, list(range(t_root)), list(range(t_body)))]

    max_dev = 0.0
    for _, r_idx, b_idx in groups:
        if not r_idx or not b_idx:
            continue
        rv = r_en[0, 0, r_idx].reshape(-1)
        xv = x_en[0, 0, b_idx].reshape(-1)
        rq = torch.quantile(rv, q_grid)
        xq = torch.quantile(xv, q_grid)
        # Piecewise-linear monotone map: for each value in x_en, look up target root energy at same quantile
        # Using searchsorted on sorted xq
        pos = torch.searchsorted(xq, xv.contiguous()).clamp(1, len(q_grid) - 1)
        x0 = xq[pos - 1]
        x1 = xq[pos]
        r0 = rq[pos - 1]
        r1 = rq[pos]
        alpha = ((xv - x0) / (x1 - x0).clamp_min(1e-6)).clamp(0.0, 1.0)
        target_e = r0 + alpha * (r1 - r0)
        # Clamp relative gain to keep textures natural and prevent ringing
        raw_g = (target_e / xv.clamp_min(1e-6)).clamp(min_gain, max_gain)
        eff_g = 1.0 + float(strength) * g_guard * (raw_g - 1.0)
        gain_map[0, 0, b_idx] = eff_g.reshape(len(b_idx), x_24.shape[3], x_24.shape[4])
        max_dev = max(max_dev, float((eff_g - 1.0).abs().max().item()))

    # Smooth the gain map slightly spatially to guarantee zero blocking/ringing
    gm_2d = gain_map.permute(0, 2, 1, 3, 4).reshape(t_body, 1, x_24.shape[3], x_24.shape[4])
    gm_2d = F.avg_pool2d(F.pad(gm_2d, (1, 1, 1, 1), mode="replicate"), 3, 1)
    gain_map = gm_2d.reshape(1, t_body, 1, x_24.shape[3], x_24.shape[4]).permute(0, 2, 1, 3, 4)

    delta = (gain_map - 1.0) * x_hf
    if keep_only_21d:
        delta = torch.einsum("bdthw,dc->bcthw", delta, p21)
    return delta, {"qhf_applied": True, "qhf_gap": round(rel_gap, 4), "qhf_max_dg": round(max_dev, 4)}


def apply_partial_coral_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    p_steps: int,
    keep_top_k: int = 6,
    max_ratio: float = 1.03,
    min_ratio: float = 0.94,
    strength: float = 0.85,
    mode: str = "upper_sym",
    phase_stratified: bool = True,
    guard_max: float = 1.45,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Spectral-Gated Partial-CORAL in 21D subspace.

    Computes M = Cov_r^(-1/2) @ Cov_w @ Cov_r^(-1/2) = Q diag(lam) Q^T.
    Unlike diagonal eigenvalue clamping, this ALSO fixes off-diagonal
    cross-channel correlation rotation (corrD: 0.046 -> 0.220 in v2.8.0!).

    - In the root's top-K high-variance axes, motion/structure is preserved.
    - Across the remaining (or rotated) directions where M's eigenvalues exceed
      max_ratio (inflation/noise coupling) or fall below min_ratio (collapse),
      applies exact matrix-power correction A = Cov_r^(1/2) Q diag(sqrt(t/lam)) Q^T Cov_r^(-1/2).
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"coral_applied": False}

    dev = x_24.device
    t_body = int(x_24.shape[2])
    t_root = int(r_24.shape[2])
    h, w = int(x_24.shape[3]), int(x_24.shape[4])

    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)  # [1, 21, Tr, H, W]
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)  # [1, 21, Tb, H, W]
    dw_21 = torch.zeros_like(x_21)

    groups = [(list(range(t_root)), list(range(t_body)))]
    if phase_stratified:
        groups = [
            ([t for t in range(t_root) if t % 5 == 0], [t for t in range(t_body) if (p_steps + t) % 5 == 0]),
            ([t for t in range(t_root) if t % 5 != 0], [t for t in range(t_body) if (p_steps + t) % 5 != 0]),
        ]

    max_lam_seen = 1.0
    min_lam_seen = 1.0
    for r_idx, b_idx in groups:
        if len(r_idx) < 1 or len(b_idx) < 1:
            continue
        rf = r_21[0, :, r_idx].permute(1, 2, 3, 0).reshape(-1, 21)
        rf = rf - rf.mean(0, keepdim=True)
        cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        xb = x_21[0, :, b_idx]  # [21, nb, H, W]
        x_mu = xb.mean(dim=(1, 2, 3), keepdim=True)
        xf = (xb - x_mu).permute(1, 2, 3, 0).reshape(-1, 21)
        cov_x = (xf.T @ xf) / max(1, xf.shape[0] - 1) + 1e-5 * torch.eye(21, device=dev)

        # Protect top-K variance directions of the root from over-shrinking
        ev_r, evec_r = torch.linalg.eigh(cov_r)
        order = torch.argsort(ev_r, descending=True)
        evec_r = evec_r[:, order]
        ev_r_ord = ev_r[order].clamp_min(1e-6)

        if mode == "full_coral":
            # Full spectral-gated Partial-CORAL on ALL 21 dimensions (two-sided on minor, upper-cap on all)
            cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
            M = cr_is @ cov_x @ cr_is
            M = 0.5 * (M + M.T)
            lam, Q = torch.linalg.eigh(M)
            lam = lam.clamp_min(1e-6)
            lam_t = lam.clamp(min=min_ratio, max=max_ratio)
            max_lam_seen = max(max_lam_seen, float(lam.max().item()))
            min_lam_seen = min(min_lam_seen, float(lam.min().item()))
            # Framing guard: taper off smoothly if scene diverged dramatically (upper OR severe collapse)
            if max_lam_seen > guard_max or min_lam_seen < 0.45:
                cg_hi = 1.0 if max_lam_seen <= guard_max else max(0.0, 1.0 - (max_lam_seen - guard_max) / 0.40)
                cg_lo = 1.0 if min_lam_seen >= 0.45 else max(0.0, (min_lam_seen - 0.25) / 0.20)
                cg = min(cg_hi, cg_lo)
            else:
                cg = 1.0
            eff_s = float(strength) * cg
            gain_l = 1.0 + eff_s * ((lam_t / lam).sqrt().clamp(0.78, 1.08) - 1.0)
            A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
            xf_new = xf @ A.T
            dxf = xf_new - xf
        elif mode == "subspace_coral":
            # Keep top-K eigenvectors of root completely UNTOUCHED (zero rotation/scale on main motion/structure!)
            # Apply FULL Partial-CORAL (fixing BOTH eigenvalues AND off-diagonal correlations!) strictly inside the minor (21-K) subspace
            U_maj = evec_r[:, :keep_top_k]
            U_min = evec_r[:, keep_top_k:]
            k_min = int(U_min.shape[1])
            if k_min == 0:
                continue
            rf_m = rf @ U_min
            xf_m = xf @ U_min
            cov_rm = (rf_m.T @ rf_m) / max(1, rf_m.shape[0] - 1) + 1e-5 * torch.eye(k_min, device=dev)
            cov_xm = (xf_m.T @ xf_m) / max(1, xf_m.shape[0] - 1) + 1e-5 * torch.eye(k_min, device=dev)
            cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_rm, eps=1e-6)
            M = cr_is @ cov_xm @ cr_is
            M = 0.5 * (M + M.T)
            lam, Q = torch.linalg.eigh(M)
            lam = lam.clamp_min(1e-6)
            lam_t = lam.clamp(min=min_ratio, max=max_ratio)
            max_lam_seen = max(max_lam_seen, float(lam.max().item()))
            min_lam_seen = min(min_lam_seen, float(lam.min().item()))
            cg_hi = 1.0 if max_lam_seen <= guard_max else max(0.0, 1.0 - (max_lam_seen - guard_max) / 0.40)
            cg_lo = 1.0 if min_lam_seen >= 0.45 else max(0.0, (min_lam_seen - 0.25) / 0.20)
            cg = min(cg_hi, cg_lo)
            eff_s = float(strength) * cg
            gain_l = 1.0 + eff_s * ((lam_t / lam).sqrt().clamp(0.78, 1.08) - 1.0)
            A_m = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
            # Also dampen cross-covariance between minor and major subspace (Wait: only if inflated!)
            dxf_m = xf_m @ (A_m.T - torch.eye(k_min, device=dev))
            dxf = dxf_m @ U_min.T
        else:
            # upper_sym: full 21D upper-only (plus gentle min on minor)
            cr_s, cr_is = _sym_sqrt_inv_sqrt(cov_r, eps=1e-6)
            M = cr_is @ cov_x @ cr_is
            M = 0.5 * (M + M.T)
            lam, Q = torch.linalg.eigh(M)
            lam = lam.clamp_min(1e-6)
            # Only compress directions above max_ratio (never expand noisy/flat directions unless way below min_ratio)
            lam_t = lam.clamp(max=max_ratio)
            max_lam_seen = max(max_lam_seen, float(lam.max().item()))
            min_lam_seen = min(min_lam_seen, float(lam.min().item()))
            cg_hi = 1.0 if max_lam_seen <= guard_max else max(0.0, 1.0 - (max_lam_seen - guard_max) / 0.40)
            cg_lo = 1.0 if min_lam_seen >= 0.45 else max(0.0, (min_lam_seen - 0.25) / 0.20)
            cg = min(cg_hi, cg_lo)
            eff_s = float(strength) * cg
            gain_l = 1.0 + eff_s * ((lam_t / lam).sqrt().clamp(0.78, 1.00) - 1.0)
            A = cr_s @ ((Q * gain_l.unsqueeze(0)) @ Q.T) @ cr_is
            dxf = xf @ (A.T - torch.eye(21, device=dev))

        dw_21[0, :, b_idx] = dxf.reshape(len(b_idx), h, w, 21).permute(3, 0, 1, 2)

    dw_24 = torch.einsum("bkthw,dk->bdthw", dw_21, b21)
    return dw_24, {
        "coral_applied": True,
        "coral_max_lam": round(max_lam_seen, 4),
        "coral_min_lam": round(min_lam_seen, 4),
    }


def apply_huber_tail_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    keep_top_k: int = 6,
    q_clip: float = 0.995,
    margin: float = 1.08,
    strength: float = 0.70,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """C1-smooth soft tanh limiter on heavy-tail outliers in 21D minor eigenbasis."""
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"tail_applied": False}
    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)
    rf = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
    rmu = rf.mean(0, keepdim=True)
    rc = rf - rmu
    cov_r = (rc.T @ rc) / max(1, rc.shape[0] - 1)
    ev, evec = torch.linalg.eigh(cov_r)
    order = torch.argsort(ev, descending=True)
    evec = evec[:, order]
    r_rot = (rc @ evec).abs()
    thr = torch.quantile(r_rot, q_clip, dim=0) * float(margin)  # [21]

    tb, h, w = int(x_24.shape[2]), int(x_24.shape[3]), int(x_24.shape[4])
    xc = x_21[0].permute(1, 2, 3, 0).reshape(-1, 21) - rmu
    x_rot = xc @ evec
    u_min = x_rot[:, keep_top_k:]
    t_min = thr[keep_top_k:].clamp_min(1e-4).unsqueeze(0)
    # Soft knee above 0.85 * thr using tanh so C1 smooth and never hard-clips
    knee = 0.85 * t_min
    scale = (t_min - knee).clamp_min(1e-4)
    mag = u_min.abs()
    over = mag > knee
    if not bool(over.any()):
        return torch.zeros_like(x_24), {"tail_applied": False, "tail_frac": 0.0}
    soft = knee + scale * torch.tanh((mag - knee).clamp_min(0.0) / scale)
    new_min = torch.where(over, u_min.sign() * soft, u_min)
    dx_rot = torch.zeros_like(x_rot)
    dx_rot[:, keep_top_k:] = (new_min - u_min) * float(strength)
    dx_21 = (dx_rot @ evec.T).reshape(tb, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)
    dx_24 = torch.einsum("bkthw,dk->bdthw", dx_21, b21)
    return dx_24, {"tail_applied": True, "tail_frac": round(float(over.float().mean().item()), 5)}


def apply_temporal_minor_damp_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    b21: torch.Tensor,
    p_steps: int,
    keep_top_k: int = 8,
    max_tdiff_ratio: float = 1.05,
    strength: float = 0.70,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Phase-aware temporal jitter/shimmer damper strictly in 21D minor subspace.

    Preserves coherent motion (top-K eigenvectors + temporal low-pass) while
    capping excess frame-to-frame noise energy in minor directions.
    """
    t_body = int(x_24.shape[2])
    if strength <= 0.0 or t_body < 5:
        return torch.zeros_like(x_24), {"tdamp_applied": False}
    r_21 = torch.einsum("bdthw,dk->bkthw", r_24, b21)
    x_21 = torch.einsum("bdthw,dk->bkthw", x_24, b21)
    rf = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
    rf = rf - rf.mean(0, keepdim=True)
    cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1)
    ev, evec = torch.linalg.eigh(cov_r)
    order = torch.argsort(ev, descending=True)
    evec = evec[:, order]
    U_min = evec[:, keep_top_k:]  # [21, m]
    if U_min.shape[1] == 0:
        return torch.zeros_like(x_24), {"tdamp_applied": False}

    # Project time-sequences onto minor basis [m, T, H, W]
    rm = torch.einsum("bkthw,km->bmthw", r_21, U_min)[0]
    xm = torch.einsum("bkthw,km->bmthw", x_21, U_min)[0]
    # Temporal second difference (captures frame-to-frame jitter/shimmer, zero on linear motion!)
    def _t_hp(z: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(z)
        out[:, 1:-1] = z[:, 1:-1] - 0.5 * (z[:, :-2] + z[:, 2:])
        return out

    rhp = _t_hp(rm)
    xhp = _t_hp(xm)
    r_rms = rhp[:, 1:-1].square().mean(dim=(1, 2, 3)).sqrt().clamp_min(1e-5)
    x_rms = xhp[:, 1:-1].square().mean(dim=(1, 2, 3)).sqrt().clamp_min(1e-5)
    ratio = x_rms / r_rms
    target = ratio.clamp(max=float(max_tdiff_ratio))
    scale = (target / ratio) - 1.0  # <= 0
    if float(scale.abs().max().item()) < 1e-4:
        return torch.zeros_like(x_24), {"tdamp_applied": False, "tdamp_max_r": round(float(ratio.max().item()), 4)}
    dxm = xhp * (scale * float(strength)).view(-1, 1, 1, 1)
    dx_21 = torch.einsum("mthw,km->kthw", dxm, U_min).unsqueeze(0)
    dx_24 = torch.einsum("bkthw,dk->bdthw", dx_21, b21)
    return dx_24, {"tdamp_applied": True, "tdamp_max_r": round(float(ratio.max().item()), 4)}


def apply_quantile_token_21d(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p21: torch.Tensor,
    p_steps: int,
    strength: float = 0.65,
    min_gain: float = 0.88,
    max_gain: float = 1.16,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Per-token 21D norm quantile matching (targets sub-16px micro-detail in H3 16x VAE).

    Each latent token encodes a 16x16 image patch. Sharp eyes/lashes/embroidery have
    higher 21D residual norm ||z - mu|| than flat bokeh/smooth skin. Over 3 minutes,
    flat tokens inflate (grit/mottling) while sharp tokens shrink (blur).
    Matching the empirical norm quantile curve restores patch sharpness contrast
    in a 100% pose/translation-invariant way.
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"qtok_applied": False}
    r21 = torch.einsum("bdthw,dc->bcthw", r_24, p21)
    x21 = torch.einsum("bdthw,dc->bcthw", x_24, p21)
    r_mu = r21.mean(dim=(2, 3, 4), keepdim=True)
    x_mu = x21.mean(dim=(2, 3, 4), keepdim=True)
    rc = r21 - r_mu
    xc = x21 - x_mu
    r_n = rc.square().mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
    x_n = xc.square().mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt()

    r_med = float(r_n.median().item())
    x_med = float(x_n.median().item())
    gap = abs(x_med - r_med) / max(r_med, 1e-6)
    if gap > 0.30:
        return torch.zeros_like(x_24), {"qtok_applied": False, "qtok_gap": round(gap, 4)}
    gg = 1.0 if gap <= 0.15 else max(0.0, 1.0 - (gap - 0.15) / 0.15)

    q_grid = torch.linspace(0.02, 0.98, 25, device=x_24.device, dtype=torch.float32)
    t_body = int(x_24.shape[2])
    t_root = int(r_24.shape[2])
    gain_map = torch.ones_like(x_n)
    for is_p0 in (True, False):
        r_idx = [t for t in range(t_root) if (t % 5 == 0) == is_p0]
        b_idx = [t for t in range(t_body) if ((p_steps + t) % 5 == 0) == is_p0]
        if not r_idx or not b_idx:
            continue
        rv = r_n[0, 0, r_idx].reshape(-1)
        xv = x_n[0, 0, b_idx].reshape(-1)
        rq = torch.quantile(rv, q_grid)
        xq = torch.quantile(xv, q_grid)
        pos = torch.searchsorted(xq, xv.contiguous()).clamp(1, len(q_grid) - 1)
        x0, x1 = xq[pos - 1], xq[pos]
        r0, r1 = rq[pos - 1], rq[pos]
        alpha = ((xv - x0) / (x1 - x0).clamp_min(1e-6)).clamp(0.0, 1.0)
        te = r0 + alpha * (r1 - r0)
        raw_g = (te / xv.clamp_min(1e-6)).clamp(min_gain, max_gain)
        eff_g = 1.0 + float(strength) * gg * (raw_g - 1.0)
        gain_map[0, 0, b_idx] = eff_g.reshape(len(b_idx), x_24.shape[3], x_24.shape[4])

    delta = (gain_map - 1.0) * xc
    delta = torch.einsum("bdthw,dc->bcthw", delta, p21)
    return delta, {"qtok_applied": True, "qtok_gap": round(gap, 4)}


def apply_spatial_rgb_field_anchor(
    x_24: torch.Tensor,
    r_24: torch.Tensor,
    p_steps: int,
    strength: float = 0.65,
    grid_h: int = 3,
    grid_w: int = 2,
    max_shift: float = 0.08,
    same_scene_guard: float = 0.14,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Guarded coarse low-frequency 3D-RGB field anchor.

    Fixes opposing regional exposure/chroma drift (e.g. Y_bg -6.0 while Y_face +5.3)
    that global RootPhoto cannot see. Strictly guarded by 21D scene-similarity so
    camera pans/pullbacks/scene cuts are 100% untouched.
    """
    if strength <= 0.0:
        return torch.zeros_like(x_24), {"srgb_applied": False}
    p21, _, f_mat = _get_21d_operators()
    dev = x_24.device
    p21 = p21.to(dev)
    f_mat = f_mat.to(dev)
    p_mat = _H3_RGB_RIDGE_PINV.to(device=dev, dtype=torch.float32)

    d21 = _phase_means_21(x_24, p_steps % 5, p21) - _phase_means_21(r_24, 0, p21)
    d21_rms = float(d21.square().mean().sqrt().item())
    if d21_rms > same_scene_guard * 1.5:
        return torch.zeros_like(x_24), {"srgb_applied": False, "d21_rms": round(d21_rms, 4)}
    guard = 1.0 if d21_rms <= same_scene_guard else max(0.0, 1.0 - (d21_rms - same_scene_guard) / (same_scene_guard * 0.5))

    r_rgb = torch.einsum("bdthw,dc->bcthw", r_24, f_mat)
    x_rgb = torch.einsum("bdthw,dc->bcthw", x_24, f_mat)
    # Pool temporally (robust median) then spatially to coarse grid
    r_map = r_rgb.mean(dim=2)  # [1, 3, H, W]
    x_map = x_rgb.mean(dim=2)
    h, w = int(x_map.shape[2]), int(x_map.shape[3])
    r_g = F.adaptive_avg_pool2d(r_map, (grid_h, grid_w))
    x_g = F.adaptive_avg_pool2d(x_map, (grid_h, grid_w))
    diff_g = (r_g - x_g).clamp(-max_shift, max_shift)
    # Also check spatial structural match via correlation of r_g and x_g
    rr = (r_g - r_g.mean()).flatten()
    xx = (x_g - x_g.mean()).flatten()
    corr = float(F.cosine_similarity(rr.unsqueeze(0), xx.unsqueeze(0)).item())
    if corr < 0.85:
        return torch.zeros_like(x_24), {"srgb_applied": False, "srgb_corr": round(corr, 3)}
    c_guard = min(1.0, (corr - 0.85) / 0.10)
    # Zero-mean shift (global exposure stays owned by RootPhoto!)
    diff_g = diff_g - diff_g.mean(dim=(-2, -1), keepdim=True)
    # Upsample smoothly with bicubic/bilinear
    field = F.interpolate(diff_g, size=(h, w), mode="bicubic", align_corners=False) * (float(strength) * guard * c_guard)
    delta_rgb = field.unsqueeze(2).expand_as(x_rgb)
    delta_24 = torch.einsum("bcthw,cd->bdthw", delta_rgb, p_mat)
    return delta_24, {"srgb_applied": True, "srgb_corr": round(corr, 3), "srgb_rms": round(float(delta_rgb.square().mean().sqrt().item()), 5)}


def apply_cl21d_v2(
    video_latent: torch.Tensor,
    root_video: torch.Tensor,
    prefix_steps: int,
    *,
    # Base CL21D
    mean_strength: float = 1.0,
    mean_clamp: float = 0.14,
    cov_strength: float = 0.80,
    cov_keep_top_k: int = 6,
    cov_max_ratio: float = 1.04,
    spec_strength: float = 0.45,
    ramp_steps: int = 4,
    # New v2 dimensions
    coral_mode: str = "off",       # "off" | "upper_sym" | "subspace_coral" | "full_coral"
    coral_strength: float = 0.85,
    coral_max_ratio: float = 1.03,
    coral_min_ratio: float = 0.94,
    coral_phase_strat: bool = True,
    qhf_strength: float = 0.0,     # Quantile-matched spatial HF contrast
    qhf_min_gain: float = 0.86,
    qhf_max_gain: float = 1.18,
    qhf_smooth_k: int = 5,
    qtok_strength: float = 0.0,    # Per-token 21D norm quantile contrast (sub-16px!)
    wavelock_strength: float = 0.0, # Zero-leakage 2D FFT cosine-ring spectral anchor
    tail_strength: float = 0.0,    # Soft Huber tail limiter
    tail_q_clip: float = 0.995,
    tdamp_strength: float = 0.0,   # Temporal minor-subspace jitter damper
    tdamp_max_ratio: float = 1.05,
    srgb_strength: float = 0.0,    # Guarded coarse spatial 3D-RGB field anchor
    same_scene_verified: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Apply composable CL21D v2 anti-degradation stack without mutating inputs."""
    dev = video_latent.device
    orig_dtype = video_latent.dtype
    p_steps = max(0, int(prefix_steps))
    r_t = int(root_video.shape[2])
    r_clean = root_video[:, :, : max(5, r_t - 5)].to(device=dev, dtype=torch.float32)
    v_body = video_latent[:, :, p_steps:].to(dtype=torch.float32)
    body_t = int(v_body.shape[2])

    p21, b21, f_mat = _get_21d_operators()
    p21, b21, f_mat = p21.to(dev), b21.to(dev), f_mat.to(dev)

    r_rgb = torch.einsum("bdthw,dc->bcthw", r_clean, f_mat)
    v_rgb = torch.einsum("bdthw,dc->bcthw", v_body, f_mat)
    luma_gap = float((v_rgb.median() - r_rgb.median()).abs().item())
    guard = 1.0 if luma_gap <= 0.35 else max(0.0, 1.0 - (luma_gap - 0.35) / 0.25)
    if guard <= 1e-4:
        return video_latent, {"applied": False, "reason": "luma_gap"}

    delta_21 = torch.zeros_like(v_body)
    stats: Dict[str, Any] = {"applied": True, "luma_gap": round(luma_gap, 4)}
    m_guard = 1.0

    # 1. Exact phase-aligned 21D mean contraction
    if mean_strength > 0.0:
        mu_r = _phase_means_21(r_clean, 0, p21)
        mu_v = _phase_means_21(v_body, p_steps % 5, p21)
        d = mu_v - mu_r
        d_rms = float(d.square().mean().sqrt().item())
        m_guard = 1.0 if (same_scene_verified or d_rms <= 0.18) else max(0.0, 1.0 - (d_rms - 0.18) / 0.20)
        d_eff = d.clamp(-mean_clamp, mean_clamp) if mean_clamp > 0.0 else d
        idx = torch.arange(body_t, device=dev)
        shift = (d_eff * mean_strength * guard * m_guard)[:, (idx + p_steps) % 5].transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
        delta_21 = delta_21 - shift
        stats["mean_d_rms"] = round(d_rms, 5)

    # 2. Covariance / Partial-CORAL
    if coral_mode != "off" and coral_strength > 0.0:
        work = v_body + delta_21
        dc, cs = apply_partial_coral_21d(
            work, r_clean, b21, p_steps=p_steps,
            keep_top_k=cov_keep_top_k, max_ratio=coral_max_ratio, min_ratio=coral_min_ratio,
            strength=coral_strength * guard * m_guard, mode=coral_mode, phase_stratified=coral_phase_strat,
        )
        delta_21 = delta_21 + dc
        stats.update(cs)
    elif cov_strength > 0.0:
        work = v_body + delta_21
        r_21 = torch.einsum("bdthw,dk->bkthw", r_clean, b21)
        w_21 = torch.einsum("bdthw,dk->bkthw", work, b21)
        r_flat = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
        r_flat = r_flat - r_flat.mean(0, keepdim=True)
        cov_r = (r_flat.T @ r_flat) / max(1, r_flat.shape[0] - 1)
        ev_r, evec_r = torch.linalg.eigh(cov_r)
        order = torch.argsort(ev_r, descending=True)
        ev_r, evec_r = ev_r[order].clamp_min(1e-6), evec_r[:, order]
        w_mu = w_21.mean(dim=(2, 3, 4), keepdim=True)
        w_c = (w_21 - w_mu)[0].permute(1, 2, 3, 0).reshape(-1, 21)
        z_rot = w_c @ evec_r
        var_w = z_rot.square().mean(0).clamp_min(1e-6)
        ratio = var_w / ev_r
        target_ratio = ratio.clone()
        target_ratio[cov_keep_top_k:] = ratio[cov_keep_top_k:].clamp(max=float(cov_max_ratio))
        scale_dir = torch.sqrt(target_ratio / ratio)
        r_max_min = float(ratio[cov_keep_top_k:].max().item())
        c_guard = 1.0 if r_max_min <= 1.60 else max(0.0, 1.0 - (r_max_min - 1.60) / 0.60)
        scale_dir = 1.0 + cov_strength * guard * c_guard * (scale_dir - 1.0)
        dw_21 = (z_rot * (scale_dir - 1.0)) @ evec_r.T
        dw_5d = dw_21.reshape(body_t, int(v_body.shape[3]), int(v_body.shape[4]), 21).permute(3, 0, 1, 2).unsqueeze(0)
        delta_21 = delta_21 + torch.einsum("bkthw,dk->bdthw", dw_5d, b21)

    # 3. Spatial spectral anchor: Wavelock-21D (FFT rings) or classic 3-band box
    if wavelock_strength > 0.0:
        try:
            from .wavelock_21d import apply_wavelock_21d
        except (ImportError, ValueError):
            from pipeline.wavelock_21d import apply_wavelock_21d
        dwl, wls = apply_wavelock_21d(
            v_body + delta_21, r_clean, p21, p_steps=p_steps,
            strength=float(wavelock_strength) * guard * m_guard,
            ring_caps=((0.93, 1.02), (0.94, 1.02), (0.97, 1.12), (0.98, 1.15)),
        )
        delta_21 = delta_21 + dwl
        stats.update(wls)
    elif spec_strength > 0.0:
        work = v_body + delta_21
        r21 = torch.einsum("bdthw,dc->bcthw", r_clean, p21)
        w21 = torch.einsum("bdthw,dc->bcthw", work, p21)
        rlf, rmid, rhf = _split_3band(r21)
        wlf, wmid, whf = _split_3band(w21)
        _rms = lambda t: t.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4)
        lf_s = (_rms(rlf) / _rms(wlf)).clamp(0.92, 1.06)
        mid_s = (_rms(rmid) / _rms(wmid)).clamp(0.94, 1.15)
        hf_s = (_rms(rhf) / _rms(whf)).clamp(0.94, 1.15)
        ds = (
            (lf_s - 1.0).view(1, 24, 1, 1, 1) * wlf
            + (mid_s - 1.0).view(1, 24, 1, 1, 1) * wmid
            + (hf_s - 1.0).view(1, 24, 1, 1, 1) * whf
        ) * (spec_strength * guard * m_guard)
        delta_21 = delta_21 + torch.einsum("bdthw,dc->bcthw", ds, p21)

    # 4. NEW D1: Quantile-Matched Spatial HF Contrast
    if qhf_strength > 0.0:
        dq, qs = apply_quantile_hf_contrast(
            v_body + delta_21, r_clean, p21, p_steps=p_steps,
            strength=qhf_strength * guard * m_guard,
            min_gain=qhf_min_gain, max_gain=qhf_max_gain, smooth_k=qhf_smooth_k,
        )
        delta_21 = delta_21 + dq
        stats.update(qs)

    # 4b. NEW D1b: Per-token 21D norm quantile contrast (sub-16px micro-detail!)
    if qtok_strength > 0.0:
        dqt, qts = apply_quantile_token_21d(
            v_body + delta_21, r_clean, p21, p_steps=p_steps,
            strength=qtok_strength * guard * m_guard,
        )
        delta_21 = delta_21 + dqt
        stats.update(qts)

    # 5. NEW D3: Soft Huber Tail Limiter
    if tail_strength > 0.0:
        dt, ts = apply_huber_tail_21d(
            v_body + delta_21, r_clean, b21,
            keep_top_k=cov_keep_top_k, q_clip=tail_q_clip,
            strength=tail_strength * guard * m_guard,
        )
        delta_21 = delta_21 + dt
        stats.update(ts)

    # 6. NEW D4: Temporal Minor-Subspace Jitter Damper
    if tdamp_strength > 0.0:
        dd, ds_t = apply_temporal_minor_damp_21d(
            v_body + delta_21, r_clean, b21, p_steps=p_steps,
            max_tdiff_ratio=tdamp_max_ratio, strength=tdamp_strength * guard * m_guard,
        )
        delta_21 = delta_21 + dd
        stats.update(ds_t)

    # Project strictly to 21D
    delta_21 = torch.einsum("bdthw,dc->bcthw", delta_21, p21)

    # 7. NEW D5: Guarded Coarse Spatial 3D-RGB Field Anchor (orthogonal to 21D!)
    delta_rgb24 = torch.zeros_like(v_body)
    if srgb_strength > 0.0:
        dr, rs = apply_spatial_rgb_field_anchor(
            v_body, r_clean, p_steps=p_steps, strength=srgb_strength * guard,
        )
        delta_rgb24 = dr
        stats.update(rs)

    # Smooth cosine seam ramp
    ramp_n = min(max(1, int(ramp_steps)), body_t)
    u = torch.linspace(0.0, 1.0, steps=ramp_n + 1, device=dev, dtype=torch.float32)[1:]
    w_r = 0.5 * (1.0 - torch.cos(math.pi * u))
    if body_t > ramp_n:
        w_r = torch.cat([w_r, torch.ones(body_t - ramp_n, device=dev, dtype=torch.float32)], dim=0)
    delta_total = (delta_21 + delta_rgb24) * w_r.view(1, 1, body_t, 1, 1)

    out = video_latent.clone()
    out[:, :, p_steps:] = (v_body + delta_total).to(dtype=orig_dtype)
    stats["rms_d24"] = round(float(delta_total.square().mean().sqrt().item()), 5)
    return out, stats
