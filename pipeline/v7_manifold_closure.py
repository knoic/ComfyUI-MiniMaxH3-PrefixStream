"""PrefixStream v2.10.0 (v7) Full-Trajectory Manifold Closure Operators.

Targets four residual multi-minute degradation axes uncovered by the v2.9.0
forensic and 48-block DiT X-Ray audit:
1. Bidirectional 21D CORAL with Anti-Collapse Eigen-Floor:
   Caps inflated 21D covariance eigenvalues (lam > 1.04) while gently lifting
   collapsed minor 21D texture directions (0.30 < lam < 0.92, gain <= 1.22),
   preventing long-chain manifold dimensionality collapse (21lamMn 0.53 -> 0.61+).
2. Cross-Subspace 3D-RGB x 21D Regression Residual Alignment:
   Aligns the linear regression slope B = Cov(RGB)^{-1} Cov(RGB, 21D) strictly
   inside the orthogonal 21D subspace (0.000 leakage into 3D-RGB).
3. Phase-Stratified (p0..p4) 21D Variance Balance:
   Restores inter-frame (phases 1..4) vs keyframe (phase 0) 21D energy balance
   across H3's 5-step (1,4,4,4,4) VAE cycle.
4. Guarded 3D-RGB Chroma/Saturation Restoration (Cb/Cr only, zero Y shift):
   Prevents long-chain skin/chroma washout (SatCtr 72.5 -> 66) while strictly
   gating on same-scene 21D + luma similarity so pullbacks & scene cuts auto-bypass.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .subspace_ops import (
        Root21DCache,
        cosine_seam_ramp,
        get_subspace_ops,
        get_ycc_matrices,
        phase_means_21,
        quintic_seam_ramp,
    )
    from .cbcr_cross_cov import DEFAULT_CBCR_CROSS_STRENGTH, apply_cbcr_cross_cov_alignment
    from .detail_trajectory import apply_detail_trajectory_21d_y
    from .rgb_spectral_anchor import DEFAULT_RGB_SPEC_STRENGTH, apply_rgb_spectral_anchor
    from .spectral_slope_21d import apply_spectral_slope_guard
    from .tail_rank_guard import (
        DEFAULT_BORDER_HF_STRENGTH,
        DEFAULT_FIREFLY_SIGMA,
        DEFAULT_TAIL_RANK_STRENGTH,
        apply_border_hf_clamp_21d,
        apply_firefly_soft_clamp_21d,
        apply_tail_rank_guard_21d,
    )
    from .v6_sthf_lab import apply_rgb3d_sthf_damp
except (ImportError, ValueError):
    from pipeline.subspace_ops import (
        Root21DCache,
        cosine_seam_ramp,
        get_subspace_ops,
        get_ycc_matrices,
        phase_means_21,
        quintic_seam_ramp,
    )
    from pipeline.cbcr_cross_cov import DEFAULT_CBCR_CROSS_STRENGTH, apply_cbcr_cross_cov_alignment
    from pipeline.detail_trajectory import apply_detail_trajectory_21d_y
    from pipeline.rgb_spectral_anchor import DEFAULT_RGB_SPEC_STRENGTH, apply_rgb_spectral_anchor
    from pipeline.spectral_slope_21d import apply_spectral_slope_guard
    from pipeline.tail_rank_guard import (
        DEFAULT_BORDER_HF_STRENGTH,
        DEFAULT_FIREFLY_SIGMA,
        DEFAULT_TAIL_RANK_STRENGTH,
        apply_border_hf_clamp_21d,
        apply_firefly_soft_clamp_21d,
        apply_tail_rank_guard_21d,
    )
    from pipeline.v6_sthf_lab import apply_rgb3d_sthf_damp

DEFAULT_V7_EIGEN_STRENGTH = 0.70
DEFAULT_V7_CROSS_STRENGTH = 0.50
DEFAULT_V7_P0P4_STRENGTH = 0.50
DEFAULT_V7_RGB_BOIL_STRENGTH = 0.65
DEFAULT_V7_CHROMA_STRENGTH = 0.55
DEFAULT_V7_FINAL_STEP_GAIN = 0.42
DEFAULT_V7_OUTER_CHROMA_STRENGTH = 0.55
DEFAULT_V7_SLOPE_GUARD_STRENGTH = 1.0
DEFAULT_V7_CHROMA_FIELD_STRENGTH = 0.55
DEFAULT_V7_Y_STD_CAP_STRENGTH = 0.55
DEFAULT_V7_Y_MAX_RATIO = 1.015
DEFAULT_V7_CELL_CHROMA_MAX_RATIO = 1.04
DEFAULT_V7_CBCR_CROSS_STRENGTH = DEFAULT_CBCR_CROSS_STRENGTH
# v2.12 anti-degradation additions (empirically targeted from forensic FFT/eigen/seam audit)
DEFAULT_V7_RGB_SPEC_STRENGTH = DEFAULT_RGB_SPEC_STRENGTH
DEFAULT_V7_TAIL_RANK_STRENGTH = DEFAULT_TAIL_RANK_STRENGTH
DEFAULT_V7_BORDER_HF_STRENGTH = DEFAULT_BORDER_HF_STRENGTH
DEFAULT_V7_FIREFLY_SIGMA = DEFAULT_FIREFLY_SIGMA
DEFAULT_V7_RAMP_STEPS = 6
DEFAULT_V7_RAMP_MODE = "quintic"


def _get_subspace_ops(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return get_subspace_ops(device)


def apply_v7_manifold_closure(
    video_latent: torch.Tensor,
    root_video: torch.Tensor,
    prefix_steps: int,
    eigen_strength: float = DEFAULT_V7_EIGEN_STRENGTH,
    eigen_min_gain: float = 0.82,
    eigen_max_gain: float = 1.24,
    eigen_upper_cap: bool = True,
    cross_strength: float = DEFAULT_V7_CROSS_STRENGTH,
    p0_p4_strength: float = DEFAULT_V7_P0P4_STRENGTH,
    rgb_boil_strength: float = DEFAULT_V7_RGB_BOIL_STRENGTH,
    chroma_strength: float = DEFAULT_V7_CHROMA_STRENGTH,
    slope_guard_strength: float = DEFAULT_V7_SLOPE_GUARD_STRENGTH,
    chroma_field_strength: float = DEFAULT_V7_CHROMA_FIELD_STRENGTH,
    y_std_cap_strength: float = DEFAULT_V7_Y_STD_CAP_STRENGTH,
    cbcr_cross_strength: float = DEFAULT_V7_CBCR_CROSS_STRENGTH,
    rgb_spec_strength: float = 0.0,
    tail_rank_strength: float = 0.0,
    border_hf_strength: float = 0.0,
    firefly_sigma: float = 0.0,
    detail_strength: float = 0.0,
    ramp_steps: int = 4,
    ramp_mode: str = "cosine",
    same_scene_verified: bool = False,
    root_cache: Optional[Root21DCache] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Apply guarded v2.10.0 manifold closure strictly on generated body steps."""
    skip: Dict[str, Any] = {"v7_applied": False}
    if not torch.is_tensor(video_latent) or not torch.is_tensor(root_video):
        return video_latent, skip
    if (
        video_latent.ndim != 5
        or root_video.ndim != 5
        or tuple(video_latent.shape[:2]) != (1, 24)
        or tuple(root_video.shape[:2]) != (1, 24)
        or tuple(video_latent.shape[3:]) != tuple(root_video.shape[3:])
    ):
        return video_latent, skip

    p_steps = max(0, int(prefix_steps or 0))
    body_t = int(video_latent.shape[2]) - p_steps
    r_t = int(root_video.shape[2])
    if body_t < 5 or r_t < 5:
        return video_latent, skip
    if max(
        eigen_strength,
        cross_strength,
        p0_p4_strength,
        rgb_boil_strength,
        chroma_strength,
        slope_guard_strength,
        chroma_field_strength,
        y_std_cap_strength,
        cbcr_cross_strength,
        rgb_spec_strength,
        tail_rank_strength,
        border_hf_strength,
        firefly_sigma,
        detail_strength,
    ) <= 0.0:
        return video_latent, skip

    dev = video_latent.device
    orig_dtype = video_latent.dtype
    use_cache = root_cache is not None and root_cache.shape_hw == (int(root_video.shape[3]), int(root_video.shape[4]))
    r_clean = root_cache.r_clean(dev) if use_cache else root_video[:, :, : max(5, r_t - 5)].to(device=dev, dtype=torch.float32)
    body = video_latent[:, :, p_steps:].to(dtype=torch.float32)
    if not (bool(torch.isfinite(r_clean).all()) and bool(torch.isfinite(body).all())):
        return video_latent, skip

    p21, b21, f_mat, p_mat = get_subspace_ops(dev)

    # Dual scene-change / pullback guard (luma median + phase-aligned 21D mean drift)
    r_rgb = root_cache.r_rgb(dev) if use_cache else torch.einsum("bdthw,dc->bcthw", r_clean, f_mat)
    r_rgb_med = root_cache.r_rgb_median(dev) if use_cache else r_rgb.median()
    v_rgb = torch.einsum("bdthw,dc->bcthw", body, f_mat)
    luma_gap = float((v_rgb.median() - r_rgb_med).abs().item())
    l_guard = 1.0 if luma_gap <= 0.35 else max(0.0, 1.0 - (luma_gap - 0.35) / 0.25)
    if l_guard <= 1e-4:
        return video_latent, {"v7_applied": False, "reason": "luma_gap", "luma_gap": round(luma_gap, 4)}

    if body_t >= 5 and int(r_clean.shape[2]) >= 5:
        mu_r_ph = root_cache.mu_r_21(dev) if use_cache else phase_means_21(r_clean, 0, p21)
        mu_v_ph = phase_means_21(body, p_steps % 5, p21)
        d21_rms = float((mu_v_ph - mu_r_ph).square().mean().sqrt().item())
    else:
        r21_mu = root_cache.r21_mean_vec(dev) if use_cache else torch.einsum("bdthw,dk->bkthw", r_clean, b21).mean(dim=(0, 2, 3, 4))
        v21_mu = torch.einsum("bdthw,dk->bkthw", body, b21).mean(dim=(0, 2, 3, 4))
        d21_rms = float((v21_mu - r21_mu).square().mean().sqrt().item())
    m_guard = 1.0 if (same_scene_verified or d21_rms <= 0.18) else max(0.0, 1.0 - (d21_rms - 0.18) / 0.20)
    g_eff = l_guard * m_guard
    if g_eff <= 1e-4:
        return video_latent, {"v7_applied": False, "reason": "d21_guard", "d21_rms": round(d21_rms, 4)}

    t_b, h, w = body_t, int(body.shape[3]), int(body.shape[4])
    eye21 = torch.eye(21, device=dev, dtype=torch.float32)
    delta_24 = torch.zeros_like(body)
    stats: Dict[str, Any] = {"v7_applied": True, "g_eff": round(g_eff, 3)}

    # 1. Bidirectional 21D CORAL with anti-collapse eigen-floor
    if float(eigen_strength) > 0.0 and h >= 4 and w >= 4:
        if use_cache:
            _, _, cr_s, cr_is = root_cache.cov_r_full(dev)
        else:
            r21 = torch.einsum("bdthw,dk->bkthw", r_clean, b21)
            rf = r21[0].permute(1, 2, 3, 0).reshape(-1, 21)
            rf = rf - rf.mean(0, keepdim=True)
            cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * eye21
            ev_r, q_r = torch.linalg.eigh(cov_r)
            ev_r = ev_r.clamp_min(1e-6)
            cr_s = q_r @ torch.diag(ev_r.sqrt()) @ q_r.T
            cr_is = q_r @ torch.diag(ev_r.rsqrt()) @ q_r.T

        x21 = torch.einsum("bdthw,dk->bkthw", body, b21)
        xf = x21[0].permute(1, 2, 3, 0).reshape(-1, 21)
        xf_c = xf - xf.mean(0, keepdim=True)
        cov_x = (xf_c.T @ xf_c) / max(1, xf_c.shape[0] - 1) + 1e-5 * eye21
        mat = cr_is @ cov_x @ cr_is
        lam, q_m = torch.linalg.eigh(0.5 * (mat + mat.T))
        lam = lam.clamp_min(1e-6)

        g_hi = (
            (lam.clamp(max=1.04) / lam).sqrt().clamp(float(eigen_min_gain), 1.0)
            if eigen_upper_cap
            else torch.ones_like(lam)
        )
        g_lo = (lam.clamp(min=0.92) / lam).sqrt().clamp(1.0, float(eigen_max_gain))
        lo_gate = ((lam - 0.30) / 0.15).clamp(0.0, 1.0)
        raw_g = torch.where(lam >= 1.0, g_hi, 1.0 + lo_gate * (g_lo - 1.0))
        gain_l = 1.0 + (float(eigen_strength) * g_eff) * (raw_g - 1.0)
        a_mat = cr_s @ ((q_m * gain_l.unsqueeze(0)) @ q_m.T) @ cr_is
        dx21 = (xf_c @ (a_mat.T - eye21)).reshape(t_b, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)
        delta_24 = delta_24 + torch.einsum("bkthw,dk->bdthw", dx21, b21)
        stats["v7_lam_mx"] = round(float(lam.max().item()), 3)
        stats["v7_lam_mn"] = round(float(lam.min().item()), 3)

    # 2. Cross-Subspace 3D-RGB x 21D regression residual alignment (strictly in 21D)
    if float(cross_strength) > 0.0 and h >= 4 and w >= 4:
        cur = body + delta_24
        if use_cache:
            b_r = root_cache.b_r_cross(dev)
        else:
            rr = r_rgb[0].permute(1, 2, 3, 0).reshape(-1, 3)
            r21_f = torch.einsum("bdthw,dk->bkthw", r_clean, b21)[0].permute(1, 2, 3, 0).reshape(-1, 21)
            rr_c, r21_c = rr - rr.mean(0, keepdim=True), r21_f - r21_f.mean(0, keepdim=True)
            cov_rr = (rr_c.T @ rr_c) / max(1, rr_c.shape[0] - 1) + 1e-4 * torch.eye(3, device=dev)
            b_r = torch.linalg.solve(cov_rr, (rr_c.T @ r21_c) / max(1, rr_c.shape[0] - 1))

        vr = torch.einsum("bdthw,dc->bcthw", cur, f_mat)[0].permute(1, 2, 3, 0).reshape(-1, 3)
        v21_f = torch.einsum("bdthw,dk->bkthw", cur, b21)[0].permute(1, 2, 3, 0).reshape(-1, 21)
        vr_c, v21_c = vr - vr.mean(0, keepdim=True), v21_f - v21_f.mean(0, keepdim=True)
        cov_vr = (vr_c.T @ vr_c) / max(1, vr_c.shape[0] - 1) + 1e-4 * torch.eye(3, device=dev)
        b_v = torch.linalg.solve(cov_vr, (vr_c.T @ v21_c) / max(1, vr_c.shape[0] - 1))

        db = (b_r - b_v).clamp(-0.35, 0.35)
        dx21 = (vr_c @ db * (float(cross_strength) * g_eff)).reshape(t_b, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)
        delta_24 = delta_24 + torch.einsum("bkthw,dk->bdthw", dx21, b21)

    # 3. Phase p0..p4 21D within-channel centered variance balance
    if float(p0_p4_strength) > 0.0 and t_b >= 10:
        cur = body + delta_24
        x21 = torch.einsum("bdthw,dk->bkthw", cur, b21)
        if use_cache:
            r_p_std = root_cache.r_p_std_centered(dev)
        else:
            r21 = torch.einsum("bdthw,dk->bkthw", r_clean, b21)
            r_p_std = []
            for p in range(5):
                r_sl = r21[:, :, p::5]
                if r_sl.shape[2] == 0:
                    r_p_std.append(torch.tensor(1e-4, device=dev, dtype=torch.float32))
                else:
                    r_mu = r_sl.mean(dim=(0, 2, 3, 4), keepdim=True)
                    r_p_std.append((r_sl - r_mu).square().mean().sqrt().clamp_min(1e-4))
        dx21 = torch.zeros_like(x21)
        for p in range(5):
            idx_p = [t for t in range(t_b) if (p_steps + t) % 5 == p]
            if len(idx_p) < 2:
                continue
            sl = x21[:, :, idx_p]
            mu = sl.mean(dim=(0, 2, 3, 4), keepdim=True)
            st = (sl - mu).square().mean().sqrt().clamp_min(1e-4)
            ratio = (r_p_std[p] / st).clamp(0.95, 1.06)
            sc = 1.0 + (float(p0_p4_strength) * g_eff) * (ratio - 1.0)
            dx21[:, :, idx_p] = (sc - 1.0) * (sl - mu)
        delta_24 = delta_24 + torch.einsum("bkthw,dk->bdthw", dx21, b21)

    # 4. Zero-mean 3D-RGB temporal HF boil damper (strictly 0 on static crisp edges)
    if float(rgb_boil_strength) > 0.0 and t_b >= 4 and h >= 8 and w >= 8:
        drgb, _ = apply_rgb3d_sthf_damp(
            body + delta_24,
            r_clean,
            p21,
            f_mat,
            p_mat,
            boil_strength=float(rgb_boil_strength) * g_eff,
            bokeh_strength=0.0,
            boil_tol=1.02,
        )
        delta_24 = delta_24 + drgb

    # 5. Guarded 3D-RGB Cb/Cr chroma/saturation restoration (leaves Y untouched!)
    if float(chroma_strength) > 0.0:
        m_ycc, m_rgb = get_ycc_matrices(dev)
        cur_rgb = torch.einsum("bdthw,dc->bcthw", body + delta_24, f_mat)
        if use_cache:
            r_ycc_mu, r_ycc_std = root_cache.r_ycc_stats(dev)
        else:
            r_ycc = torch.einsum("bcthw,kc->bkthw", r_rgb, m_ycc)
            r_ycc_mu = r_ycc[0].mean(dim=(1, 2, 3))
            r_ycc_std = r_ycc[0].std(dim=(1, 2, 3)).clamp_min(1e-4)
        v_ycc = torch.einsum("bcthw,kc->bkthw", cur_rgb, m_ycc)
        d_ycc = torch.zeros_like(v_ycc)
        for ch in (1, 2):
            rm = r_ycc_mu[ch]
            vm = v_ycc[:, ch].mean()
            rs = r_ycc_std[ch]
            vs = v_ycc[:, ch].std().clamp_min(1e-4)
            dm = (rm - vm).clamp(-0.04, 0.04)
            sc = (rs / vs).clamp(0.96, 1.12)
            d_ycc[:, ch] = (float(chroma_strength) * g_eff) * ((sc - 1.0) * (v_ycc[:, ch] - vm) + dm)
        d_rgb = torch.einsum("bkthw,ck->bcthw", d_ycc, m_rgb)
        delta_24 = delta_24 + torch.einsum("bcthw,cd->bdthw", d_rgb, p_mat)

    # 5b. v2.11.0 Coarse 3x3 Cb/Cr spatial chroma field & one-sided Y-std cap
    #     Fixes center skin washout vs border oversaturation and S-curve contrast creep.
    #     v2.12 fix: reuse cached r_ycc & enforce exact zero post-scale Cb/Cr spatial mean shift.
    if (float(chroma_field_strength) > 0.0 or float(y_std_cap_strength) > 0.0) and h >= 6 and w >= 6:
        m_ycc, m_rgb = get_ycc_matrices(dev)
        cur_rgb = torch.einsum("bdthw,dc->bcthw", body + delta_24, f_mat)
        v_ycc = torch.einsum("bcthw,kc->bkthw", cur_rgb, m_ycc)
        r_ycc = root_cache.r_ycc(dev) if use_cache else torch.einsum("bcthw,kc->bkthw", r_rgb, m_ycc)
        d_ycc = torch.zeros_like(v_ycc)
        cf_s = float(chroma_field_strength) * g_eff
        ys_s = float(y_std_cap_strength) * g_eff
        if ys_s > 0.0:
            r_ystd = float(r_ycc[:, 0].std().clamp_min(1e-4).item())
            v_ystd = float(v_ycc[:, 0].std().clamp_min(1e-4).item())
            y_rat = v_ystd / r_ystd
            if y_rat > DEFAULT_V7_Y_MAX_RATIO:
                v_ymu = v_ycc[:, 0].mean()
                y_sc = 1.0 + ys_s * ((DEFAULT_V7_Y_MAX_RATIO / y_rat) - 1.0)
                d_ycc[:, 0] = (y_sc - 1.0) * (v_ycc[:, 0] - v_ymu)
                stats["v7_y_cap_sc"] = round(y_sc, 4)
        if cf_s > 0.0:
            for ch in (1, 2):
                r_mu = r_ycc[:, ch].mean()
                v_mu = v_ycc[:, ch].mean()
                r_sd = F.adaptive_avg_pool2d((r_ycc[:, ch] - r_mu).square().mean(1, keepdim=True), (3, 3)).clamp_min(1e-6).sqrt()
                v_sd = F.adaptive_avg_pool2d((v_ycc[:, ch] - v_mu).square().mean(1, keepdim=True), (3, 3)).clamp_min(1e-6).sqrt()
                rat_c = v_sd / r_sd
                tgt_c = rat_c.clamp(0.96, DEFAULT_V7_CELL_CHROMA_MAX_RATIO)
                g_3x3 = (tgt_c / rat_c).clamp(0.80, 1.14)
                g_map = F.interpolate(g_3x3, size=(h, w), mode="bilinear", align_corners=False)
                eff_g = 1.0 + cf_s * (g_map - 1.0)
                dc_ch = (eff_g.squeeze(1) - 1.0) * (v_ycc[:, ch] - v_mu)
                d_ycc[:, ch] = dc_ch - dc_ch.mean(dim=(-2, -1), keepdim=True)
        d_rgb = torch.einsum("bkthw,ck->bcthw", d_ycc, m_rgb)
        delta_24 = delta_24 + torch.einsum("bcthw,cd->bdthw", d_rgb, p_mat)

    # 5c. v2.11.0 Guarded Cb/Cr-only YCbCr 3x3 cross-covariance alignment
    #     Fixes chroma gamut shear (Cb,Cr) and shadow/highlight tint split (Y->Cb/Cr)
    #     with exact zero Y luma shift, zero mean shift, and zero 21D leak.
    if float(cbcr_cross_strength) > 0.0 and h >= 4 and w >= 4:
        d_cc, st_cc = apply_cbcr_cross_cov_alignment(
            body + delta_24,
            r_rgb,
            strength=float(cbcr_cross_strength) * g_eff,
        )
        delta_24 = delta_24 + d_cc
        stats.update(st_cc)

    # 6. v2.11/v2.12 Separable (pi, pi) checkerboard damper (mid/fine handled by detail_trajectory when active)
    use_dt = float(detail_strength) > 0.0
    if float(slope_guard_strength) > 0.0 and h >= 8 and w >= 8:
        sg_scale = float(slope_guard_strength) * g_eff
        d_sg, st_sg = apply_spectral_slope_guard(
            body + delta_24,
            r_clean,
            hh_strength=0.78 * sg_scale,
            mid21_strength=(0.0 if use_dt else 0.55 * sg_scale),
            rgb_mid_strength=0.0,
            hh_ycc_strength=0.70 * sg_scale,
            hh_tol=1.01,
            mid21_tol=0.97,
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_sg
        stats.update(st_sg)

    # 6b. Multi-band zero-DC, zero-Cb/Cr, checkerboard-free detail restoration
    if use_dt and h >= 8 and w >= 8:
        ds = float(detail_strength) * g_eff
        d_dt, st_dt = apply_detail_trajectory_21d_y(
            body + delta_24,
            r_clean,
            mid21_strength=0.75 * ds,
            fine21_strength=0.70 * ds,
            y_mid_strength=0.65 * ds,
            y_fine_strength=0.60 * ds,
            mid21_max_gain=1.28,
            fine21_max_gain=1.24,
            y_mid_max_gain=1.26,
            y_fine_max_gain=1.22,
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_dt
        stats.update(st_dt)

    # 7. v2.12 Pure 3D-RGB 2D-FFT Radial Spectral-Slope & Nyquist-Shelf Anchor
    if float(rgb_spec_strength) > 0.0 and h >= 12 and w >= 12:
        d_rs, st_rs = apply_rgb_spectral_anchor(
            body + delta_24,
            r_rgb,
            strength=float(rgb_spec_strength) * g_eff,
            allow_chroma=True,
            root_cache=root_cache if use_cache else None,
            use_saliency_gate=(not same_scene_verified),
        )
        delta_24 = delta_24 + d_rs
        stats.update(st_rs)

    # 8. v2.13 Generalized Partial-CORAL tail-subspace cap (runs AFTER mid21/rgb_spec per R1 vs R2 A/B)
    if float(tail_rank_strength) > 0.0 and h >= 4 and w >= 4:
        d_tr, st_tr = apply_tail_rank_guard_21d(
            body + delta_24,
            r_clean,
            strength=float(tail_rank_strength) * g_eff,
            scale_invariant=False,
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_tr
        stats.update(st_tr)

    # 8. v2.12 2-pixel border 21D HF clamp (prevents causal-conv padding creep)
    if float(border_hf_strength) > 0.0 and h >= 8 and w >= 8:
        d_bd, st_bd = apply_border_hf_clamp_21d(
            body + delta_24,
            r_clean,
            strength=float(border_hf_strength) * g_eff,
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_bd
        stats.update(st_bd)

    # 9. v2.12 C1-smooth 21D HF firefly outlier suppressor (>4.5x local RMS)
    if float(firefly_sigma) > 0.0 and h >= 6 and w >= 6:
        d_ff, st_ff = apply_firefly_soft_clamp_21d(body + delta_24, sigma_mult=float(firefly_sigma))
        delta_24 = delta_24 + d_ff
        stats.update(st_ff)

    if not bool(torch.isfinite(delta_24).all()):
        return video_latent, {"v7_applied": False, "reason": "nonfinite"}

    if ramp_mode == "quintic":
        w_r = quintic_seam_ramp(t_b, ramp_steps, dev)
    else:
        w_r = cosine_seam_ramp(t_b, ramp_steps, dev)
    delta_24 = delta_24 * w_r.view(1, 1, t_b, 1, 1)

    out = video_latent.clone()
    out[:, :, p_steps:] = (body + delta_24).to(dtype=orig_dtype)
    stats["v7_rms_d24"] = round(float(delta_24.square().mean().sqrt().item()), 5)
    return out, stats
