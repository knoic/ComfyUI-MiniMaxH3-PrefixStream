"""Scene-Invariant Moving-Camera Anti-Degradation Guard for One-Take (v2.10.0).

Unlike static-camera Talking Head mode (where global 21D means, spatial 3x2 fields,
and RGB medians are valid invariants), a continuously moving Steadicam One-Take
walks across completely different lighting, color palettes, and compositions
(e.g. indoor inn -> sunlit market -> whitewashed alley -> emerald bamboo forest).

This module applies the following guards when ``one_take_scene_match == False``:
1. Zero-Mean Spatial-HF 21D Eigenvalue Conditioning:
   Operates exclusively on 3x3 spatial HF (``x_hf = x_21 - avg3x3(x_21)``) strictly
   inside the orthogonal 21D subspace (0.000 RGB color/exposure leak, 0.000 macro
   framing pullback). Caps runaway HF blotch eigenvalues (lam > 1.30) and gently
   lifts collapsed minor texture modes (0.15 < lam < 0.80, max gain 1.18) to stop
   multi-shot sharpness collapse (LapPx 301 -> 71).
2. Spatio-Temporal HF Boil Suppression (21D + Zero-Mean 3D-RGB):
   Uses the 2nd temporal difference ``boil[t] = x_hf[t] - 0.5*(x_hf[t-1] + x_hf[t+1])``,
   which vanishes for temporally affine signals at fixed coordinates. A moving
   texture can also trigger this filter. Experimental motion protection checks
   whether symmetric local shifts explain the changes.
3. Strictly preserves the protected prefix bit-exact with a 4-step cosine seam ramp.
"""
from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .motion_evidence import protect_motion
    from .subspace_ops import (
        Root21DCache,
        apply_outer_sample_stream,
        cosine_seam_ramp,
        extract_video_tensor,
        get_subspace_ops,
        get_ycc_matrices,
        quintic_seam_ramp,
        split_hf_3x3,
    )
    from .detail_trajectory import apply_detail_trajectory_21d_y
    from .rgb_spectral_anchor import apply_rgb_spectral_anchor
    from .spectral_slope_21d import DEFAULT_RGB_MID_STRENGTH, apply_spectral_slope_guard
    from .tail_rank_guard import (
        apply_border_hf_clamp_21d,
        apply_firefly_soft_clamp_21d,
        apply_tail_rank_guard_21d,
    )
    from .v5_lab import sigma_anneal_gain
    from .v6_sthf_lab import apply_hf_boil_coral_21d, apply_rgb3d_sthf_damp
except (ImportError, ValueError):
    from pipeline.motion_evidence import protect_motion
    from pipeline.subspace_ops import (
        Root21DCache,
        apply_outer_sample_stream,
        cosine_seam_ramp,
        extract_video_tensor,
        get_subspace_ops,
        get_ycc_matrices,
        quintic_seam_ramp,
        split_hf_3x3,
    )
    from pipeline.detail_trajectory import apply_detail_trajectory_21d_y
    from pipeline.rgb_spectral_anchor import apply_rgb_spectral_anchor
    from pipeline.spectral_slope_21d import DEFAULT_RGB_MID_STRENGTH, apply_spectral_slope_guard
    from pipeline.tail_rank_guard import (
        apply_border_hf_clamp_21d,
        apply_firefly_soft_clamp_21d,
        apply_tail_rank_guard_21d,
    )
    from pipeline.v5_lab import sigma_anneal_gain
    from pipeline.v6_sthf_lab import apply_hf_boil_coral_21d, apply_rgb3d_sthf_damp

logger = logging.getLogger("minimax_prefix_stream")

ONETAKE_INVARIANT_WRAPPER_KEY = "minimax_h3_onetake_invariant_guard"
DEFAULT_OT_HF_EIGEN_STRENGTH = 0.65
DEFAULT_OT_BOIL21_STRENGTH = 0.65
DEFAULT_OT_RGB_BOIL_STRENGTH = 0.55
DEFAULT_OT_SLOPE_GUARD_STRENGTH = 1.0
DEFAULT_OT_PHASE_BAL_STRENGTH = 0.55
DEFAULT_OT_INLOOP_G_MAX = 0.48
DEFAULT_OT_INLOOP_G_FLOOR = 0.24


def _extract_video_tensor(obj: Any) -> Optional[torch.Tensor]:
    return extract_video_tensor(obj)


def _get_subspace_ops(device: torch.device):
    return get_subspace_ops(device)


def _split_hf_21(x21: torch.Tensor) -> torch.Tensor:
    return split_hf_3x3(x21)


def apply_scene_invariant_onetake_guard(
    video_latent: torch.Tensor,
    ref_video: Any,
    prefix_steps: int,
    hf_eigen_strength: float = DEFAULT_OT_HF_EIGEN_STRENGTH,
    boil21_strength: float = DEFAULT_OT_BOIL21_STRENGTH,
    rgb_boil_strength: float = DEFAULT_OT_RGB_BOIL_STRENGTH,
    slope_guard_strength: float = DEFAULT_OT_SLOPE_GUARD_STRENGTH,
    phase_bal_strength: float = DEFAULT_OT_PHASE_BAL_STRENGTH,
    tail_rank_strength: float = 0.0,
    border_hf_strength: float = 0.0,
    rgb_spec_strength: float = 0.0,
    firefly_sigma: float = 0.0,
    detail_strength: float = 1.0,
    hf_max_ratio: float = 1.28,
    hf_min_ratio: float = 0.82,
    hf_max_gain: float = 1.18,
    hf_min_gain: float = 0.84,
    ramp_steps: int = 4,
    ramp_mode: str = "cosine",
    root_cache: Optional[Root21DCache] = None,
    motion_protection: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Regularize only the generated body. Motion protection is opt-in for A/B runs."""
    skip: Dict[str, Any] = {"ot_inv_applied": False}
    if not torch.is_tensor(video_latent):
        return video_latent, skip
    r_raw = _extract_video_tensor(ref_video)
    if (
        r_raw is None
        or video_latent.ndim != 5
        or r_raw.ndim != 5
        or tuple(video_latent.shape[:2]) != (1, 24)
        or tuple(r_raw.shape[:2]) != (1, 24)
        or tuple(video_latent.shape[3:]) != tuple(r_raw.shape[3:])
    ):
        return video_latent, skip

    p_steps = max(0, int(prefix_steps or 0))
    body_t = int(video_latent.shape[2]) - p_steps
    r_t = int(r_raw.shape[2])
    h, w = int(video_latent.shape[3]), int(video_latent.shape[4])
    if body_t < 4 or r_t < 5 or h < 8 or w < 8:
        return video_latent, skip

    dev = video_latent.device
    orig_dtype = video_latent.dtype
    use_cache = root_cache is not None and root_cache.shape_hw == (h, w)
    r_clean = root_cache.r_clean(dev) if use_cache else r_raw[:, :, : max(5, r_t - 5)].to(device=dev, dtype=torch.float32)
    body = video_latent[:, :, p_steps:].to(dtype=torch.float32)
    if not (bool(torch.isfinite(r_clean).all()) and bool(torch.isfinite(body).all())):
        return video_latent, skip

    p21, b21, f_mat, p_mat = get_subspace_ops(dev)
    eye21 = torch.eye(21, device=dev, dtype=torch.float32)
    delta_24 = torch.zeros_like(body)
    stats: Dict[str, Any] = {"ot_inv_applied": True}

    # 1. Zero-Mean Spatial-HF 21D Eigenvalue Conditioning (0.000 color/composition pullback!)
    if float(hf_eigen_strength) > 0.0:
        if use_cache:
            cr_s, cr_is = root_cache.cov_r_hf_full(dev)
        else:
            r_hf = _split_hf_21(torch.einsum("bdthw,dk->bkthw", r_clean, b21))
            rf = r_hf[0].permute(1, 2, 3, 0).reshape(-1, 21)
            rf = rf - rf.mean(0, keepdim=True)
            cov_r = (rf.T @ rf) / max(1, rf.shape[0] - 1) + 1e-5 * eye21
            ev_r, q_r = torch.linalg.eigh(cov_r)
            ev_r = ev_r.clamp_min(1e-6)
            cr_s = q_r @ torch.diag(ev_r.sqrt()) @ q_r.T
            cr_is = q_r @ torch.diag(ev_r.rsqrt()) @ q_r.T

        x_hf = _split_hf_21(torch.einsum("bdthw,dk->bkthw", body, b21))

        xf = x_hf[0].permute(1, 2, 3, 0).reshape(-1, 21)
        xf_c = xf - xf.mean(0, keepdim=True)
        cov_x = (xf_c.T @ xf_c) / max(1, xf_c.shape[0] - 1) + 1e-5 * eye21
        mat = cr_is @ cov_x @ cr_is
        lam, q_m = torch.linalg.eigh(0.5 * (mat + mat.T))
        lam = lam.clamp_min(1e-6)

        # True scale-invariant normalization by median eigenvalue so moving across arbitrary
        # scene texture complexities (sky 0.4x -> room 1.0x -> bamboo forest 2.5x -> dense
        # foliage 4.0x) yields exact gain=1.000 on isotropic scenes while fixing anisotropy/collapse!
        med_lam = max(1e-4, float(lam.median().item()))
        lam_rel = lam / med_lam
        g_hi = (lam_rel.clamp(max=float(hf_max_ratio)) / lam_rel).sqrt().clamp(float(hf_min_gain), 1.0)
        g_lo = (lam_rel.clamp(min=float(hf_min_ratio)) / lam_rel).sqrt().clamp(1.0, float(hf_max_gain))
        lo_gate = ((lam_rel - 0.12) / 0.15).clamp(0.0, 1.0)
        raw_g = torch.where(lam_rel >= 1.0, g_hi, 1.0 + lo_gate * (g_lo - 1.0))
        gain_l = 1.0 + float(hf_eigen_strength) * (raw_g - 1.0)
        a_mat = cr_s @ ((q_m * gain_l.unsqueeze(0)) @ q_m.T) @ cr_is
        dx21 = (xf_c @ (a_mat.T - eye21)).reshape(body_t, h, w, 21).permute(3, 0, 1, 2).unsqueeze(0)
        delta_24 = delta_24 + torch.einsum("bkthw,dk->bdthw", dx21, b21)
        stats["ot_hf_lam_mx"] = round(float(lam_rel.max().item()), 3)
        stats["ot_hf_lam_mn"] = round(float(lam_rel.min().item()), 3)

    spatial_delta = delta_24 if motion_protection else None
    # 2. 21D HF temporal boil cap.
    if float(boil21_strength) > 0.0:
        dhb, hbst = apply_hf_boil_coral_21d(
            body + delta_24,
            r_clean,
            b21,
            strength=float(boil21_strength),
            max_ratio=1.10,
            min_gain=0.76,
        )
        delta_24 = delta_24 + dhb
        stats.update(hbst)

    # 3. Zero-mean 3D-RGB temporal boil cap without bokeh damping.
    if float(rgb_boil_strength) > 0.0:
        drgb, rgb_stats = apply_rgb3d_sthf_damp(
            body + delta_24,
            r_clean,
            p21,
            f_mat,
            p_mat,
            boil_strength=float(rgb_boil_strength),
            bokeh_strength=0.0,
            boil_tol=1.08,
        )
        delta_24 = delta_24 + drgb
        if motion_protection:
            stats.update(rgb_stats)

    withdrawn = None
    if spatial_delta is not None and (stats.get("hfboil_applied") or stats.get("rgb3d_sthf_applied")):
        temporal = delta_24 - spatial_delta
        protected = protect_motion(body + spatial_delta, temporal)
        withdrawn = temporal - protected
        stats["ot_motion_rms"] = float(withdrawn.square().mean().sqrt())

    # 4. v2.11/v2.12 Scale-invariant (pi, pi) checkerboard damper (mid/fine handled by detail_trajectory when active)
    if float(slope_guard_strength) > 0.0:
        sg_s = float(slope_guard_strength)
        use_dt = float(detail_strength) > 0.0
        d_sg, st_sg = apply_spectral_slope_guard(
            body + delta_24,
            r_clean,
            hh_strength=0.78 * sg_s,
            mid21_strength=(0.0 if use_dt else 0.55 * sg_s),
            rgb_mid_strength=(0.0 if use_dt else DEFAULT_RGB_MID_STRENGTH * sg_s),
            hh_ycc_strength=0.0,
            hh_tol=1.01,
            mid21_tol=0.97,
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_sg
        stats.update(st_sg)

    # 5. Scene-invariant p0..p4 inter-frame vs keyframe variance balance (21D + zero-mean Y)
    #    Prevents the 4.8 Hz VAE pumping collapse observed on 11/11 One-Take shots (p1..p4/p0 -3%..-9.6%).
    if float(phase_bal_strength) > 0.0 and body_t >= 10 and int(r_clean.shape[2]) >= 10:
        pb_s = min(1.0, float(phase_bal_strength))
        p_off = p_steps % 5
        cur_b = body + delta_24
        # 5a. Orthogonal 21D phase ratios (relative to shot's own p0 -> 100% scene-contrast invariant)
        r21_p = torch.einsum("bdthw,dk->bkthw", r_clean, b21)
        x21_p = torch.einsum("bdthw,dk->bkthw", cur_b, b21)
        r21_s0 = r21_p[:, :, 0::5].std().clamp_min(1e-5)
        x21_s0 = x21_p[:, :, (-p_off) % 5 :: 5].std().clamp_min(1e-5)
        dz21 = torch.zeros_like(x21_p)
        any_pb21 = False
        for ph in (1, 2, 3, 4):
            idx_b = (ph - p_off) % 5
            r_rat = float((r21_p[:, :, ph::5].std() / r21_s0).item())
            x_sl = x21_p[:, :, idx_b::5]
            x_rat = float((x_sl.std() / x21_s0).item())
            if abs(x_rat / max(r_rat, 1e-4) - 1.0) > 0.015:
                g = max(0.92, min(1.09, 1.0 + pb_s * (r_rat / max(x_rat, 1e-4) - 1.0)))
                x_mu = x_sl.mean(dim=(3, 4), keepdim=True)
                dz21[:, :, idx_b::5] = (g - 1.0) * (x_sl - x_mu)
                any_pb21 = True
        if any_pb21:
            delta_24 = delta_24 + torch.einsum("bkthw,dk->bdthw", dz21, b21)
            cur_b = body + delta_24
        # 5b. Zero-mean Y phase ratios (exact 0 Cb/Cr shift, exact 0 Y mean shift)
        m_ycc, m_rgb = get_ycc_matrices(dev)
        ry_p = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", r_clean, f_mat), m_ycc)[:, 0]
        xy_p = torch.einsum("bcthw,kc->bkthw", torch.einsum("bdthw,dc->bcthw", cur_b, f_mat), m_ycc)[:, 0]
        ry_s0 = ry_p[:, 0::5].std().clamp_min(1e-5)
        xy_s0 = xy_p[:, (-p_off) % 5 :: 5].std().clamp_min(1e-5)
        dy_p = torch.zeros_like(xy_p)
        any_pby = False
        for ph in (1, 2, 3, 4):
            idx_b = (ph - p_off) % 5
            r_rat = float((ry_p[:, ph::5].std() / ry_s0).item())
            x_sl = xy_p[:, idx_b::5]
            x_rat = float((x_sl.std() / xy_s0).item())
            if abs(x_rat / max(r_rat, 1e-4) - 1.0) > 0.015:
                g = max(0.92, min(1.09, 1.0 + pb_s * (r_rat / max(x_rat, 1e-4) - 1.0)))
                x_mu = x_sl.mean(dim=(2, 3), keepdim=True)
                dy_p[:, idx_b::5] = (g - 1.0) * (x_sl - x_mu)
                any_pby = True
        if any_pby:
            dycc = torch.zeros((1, 3, body_t, h, w), device=dev, dtype=torch.float32)
            dycc[:, 0] = dy_p
            drgb = torch.einsum("bkthw,ck->bcthw", dycc, m_rgb)
            delta_24 = delta_24 + torch.einsum("bcthw,cd->bdthw", drgb, p_mat)
        if any_pb21 or any_pby:
            stats["ot_phase_bal_applied"] = True

    if withdrawn is not None:
        delta_24 = delta_24 - withdrawn

    # 5c. Multi-band zero-DC, zero-Cb/Cr, checkerboard-free detail restoration
    if float(detail_strength) > 0.0 and h >= 8 and w >= 8:
        ds = float(detail_strength)
        d_dt, st_dt = apply_detail_trajectory_21d_y(
            body + delta_24,
            r_clean,
            mid21_strength=0.95 * ds,
            fine21_strength=0.85 * ds,
            y_mid_strength=0.20 * ds,
            y_fine_strength=0.65 * ds,
            y_mid_max_gain=1.12,
            y_fine_max_gain=1.28,
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_dt
        stats.update(st_dt)

    # 6. v2.13 Generalized Partial-CORAL tail-subspace cap (runs AFTER slope guard per R1 vs R2 A/B;
    #    catches off-diagonal cross-mode explosions like wlam_max=7.03 while preserving top-6!)
    if float(tail_rank_strength) > 0.0:
        d_tr, st_tr = apply_tail_rank_guard_21d(
            body + delta_24,
            r_clean,
            tol=1.12,
            strength=float(tail_rank_strength),
            min_gain=0.70,
            scale_invariant=True,
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_tr
        stats.update(st_tr)

    # 7. v2.12 2-pixel border 21D HF clamp (prevents causal-conv padding creep on pullbacks)
    if float(border_hf_strength) > 0.0:
        d_bd, st_bd = apply_border_hf_clamp_21d(
            body + delta_24,
            r_clean,
            strength=float(border_hf_strength),
            root_cache=root_cache if use_cache else None,
        )
        delta_24 = delta_24 + d_bd
        stats.update(st_bd)

    # 8. v2.12 Saliency-gated Y-only 3D-RGB radial PSD anchor (exact zero color/DC shift)
    if float(rgb_spec_strength) > 0.0 and h >= 12 and w >= 12:
        r_rgb_ref = root_cache.r_rgb(dev) if use_cache else torch.einsum("bdthw,dc->bcthw", r_clean, f_mat)
        d_rs, st_rs = apply_rgb_spectral_anchor(
            body + delta_24,
            r_rgb_ref,
            strength=float(rgb_spec_strength),
            allow_chroma=False,
            root_cache=root_cache if use_cache else None,
            use_saliency_gate=True,
        )
        delta_24 = delta_24 + d_rs
        stats.update(st_rs)

    # 9. v2.12 C1-smooth 21D HF firefly outlier suppressor
    if float(firefly_sigma) > 0.0:
        d_ff, st_ff = apply_firefly_soft_clamp_21d(body + delta_24, sigma_mult=float(firefly_sigma))
        delta_24 = delta_24 + d_ff
        stats.update(st_ff)

    if not bool(torch.isfinite(delta_24).all()):
        return video_latent, {"ot_inv_applied": False, "reason": "nonfinite"}

    w_r = quintic_seam_ramp(body_t, ramp_steps, dev) if ramp_mode == "quintic" else cosine_seam_ramp(body_t, ramp_steps, dev)
    delta_24 = delta_24 * w_r.view(1, 1, body_t, 1, 1)

    out = video_latent.clone()
    out[:, :, p_steps:] = (body + delta_24).to(dtype=orig_dtype)
    stats["ot_inv_rms"] = round(float(delta_24.square().mean().sqrt().item()), 5)
    return out, stats


def attach_onetake_invariant_guard_wrapper(
    model_patcher: Any,
    ref_video: Any,
    prefix_steps: int,
    enabled: bool = True,
    hf_eigen_strength: float = DEFAULT_OT_HF_EIGEN_STRENGTH,
    boil21_strength: float = DEFAULT_OT_BOIL21_STRENGTH,
    rgb_boil_strength: float = DEFAULT_OT_RGB_BOIL_STRENGTH,
    tail_rank_strength: float = 0.0,
    border_hf_strength: float = 0.0,
    rgb_spec_strength: float = 0.0,
    firefly_sigma: float = 4.5,
    detail_strength: float = 1.0,
    ramp_steps: int = 6,
    ramp_mode: str = "quintic",
    early_tail_rank: bool = False,
    motion_protection: bool = True,
) -> Any:
    """Attach (or clear) zero-extra-NFE InLoop Scene-Invariant One-Take Guard."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP
        dm_key = WrappersMP.DIFFUSION_MODEL
        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        dm_key = "diffusion_model"
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, ONETAKE_INVARIANT_WRAPPER_KEY)
        cloned.remove_wrappers_with_key(outer_key, ONETAKE_INVARIANT_WRAPPER_KEY)

    r_raw = _extract_video_tensor(ref_video)
    p_steps = max(0, int(prefix_steps or 0))
    if not enabled or r_raw is None or p_steps <= 0 or int(r_raw.shape[2]) < 5:
        return cloned

    ref_cpu = r_raw.detach().cpu().contiguous().clone()
    root_cache = Root21DCache(ref_cpu)
    run_state: ContextVar[Any] = ContextVar("h3_ot_inv_state", default=None)

    def _diffusion(executor, x, timestep, context, transformer_options, minimax_payload=None, denoise_mask=None, **kw):
        out = executor(
            x, timestep, context, transformer_options,
            minimax_payload=minimax_payload, denoise_mask=denoise_mask, **kw,
        )
        st = run_state.get()
        if st is None or not st["active"]:
            return out
        sigma = float(timestep.flatten()[0]) / 1000.0
        grid = st["grid"]
        i = min(range(len(grid)), key=lambda j: abs(grid[j] - sigma))
        if abs(grid[i] - sigma) > 5e-3 or i <= st["last_idx"]:
            return out
        st["last_idx"] = i
        # Preserve earliest layout/camera-forming steps (sigma > 0.94) bit-identical.
        # For mid-early steps (0.75 < sigma <= 0.94), run ONLY strictly top-6-preserving,
        # zero-RGB-leak orthogonal tail-rank + checkerboard + firefly guards (zero camera shift!).
        if i < 1 or i >= len(grid) - 1 or sigma <= 1e-4 or sigma > 0.94:
            return out
        is_early_ortho = bool(sigma > 0.75)
        if is_early_ortho and not early_tail_rank:
            return out
        try:
            with torch.no_grad():
                v_cur = out[0].float()
                x0_cur = x[0].float() - sigma * v_cur
                if int(x0_cur.shape[2]) <= p_steps + 4:
                    return out
                is_final = bool(st.get("ends_clean", True) and i == len(grid) - 2)
                if int(x0_cur.shape[3]) != int(ref_cpu.shape[3]) or int(x0_cur.shape[4]) != int(ref_cpu.shape[4]):
                    return out
                if is_early_ortho:
                    x0_corr, ost = apply_scene_invariant_onetake_guard(
                        x0_cur,
                        ref_cpu,
                        prefix_steps=p_steps,
                        hf_eigen_strength=0.0,
                        boil21_strength=0.0,
                        rgb_boil_strength=0.0,
                        slope_guard_strength=0.0,
                        phase_bal_strength=0.0,
                        tail_rank_strength=tail_rank_strength,
                        border_hf_strength=border_hf_strength,
                        rgb_spec_strength=0.0,
                        firefly_sigma=firefly_sigma,
                        ramp_steps=ramp_steps,
                        ramp_mode=ramp_mode,
                        root_cache=root_cache,
                        motion_protection=False,
                    )
                    gain = 0.22
                else:
                    x0_corr, ost = apply_scene_invariant_onetake_guard(
                        x0_cur,
                        ref_cpu,
                        prefix_steps=p_steps,
                        hf_eigen_strength=(0.0 if is_final else hf_eigen_strength),
                        boil21_strength=boil21_strength,
                        rgb_boil_strength=rgb_boil_strength,
                        tail_rank_strength=tail_rank_strength,
                        border_hf_strength=border_hf_strength,
                        rgb_spec_strength=rgb_spec_strength,
                        firefly_sigma=firefly_sigma,
                        detail_strength=detail_strength,
                        ramp_steps=ramp_steps,
                        ramp_mode=ramp_mode,
                        root_cache=root_cache,
                        motion_protection=motion_protection,
                    )
                    gain = sigma_anneal_gain(sigma, g_max=0.52, g_floor=0.30)
                if ost.get("ot_inv_applied"):
                    dx0 = (x0_corr - x0_cur) * gain
                    dx0[:, :, :p_steps] = 0.0
                    new_v = out[0].clone()
                    new_v[:, :, p_steps:] = (v_cur[:, :, p_steps:] - dx0[:, :, p_steps:] / sigma).to(out[0].dtype)
                    out = [new_v, *out[1:]]
                    logger.info(
                        "[OneTake-Invariant%s] step=%d sigma=%.3f gain=%.2f rms_dx0=%.4f hf_lam=%s/%s tr_mx=%s",
                        "-EarlyOrtho" if is_early_ortho else "",
                        i + 1, sigma, gain,
                        float(dx0[:, :, p_steps:].square().mean().sqrt().item()),
                        ost.get("ot_hf_lam_mx", "-"), ost.get("ot_hf_lam_mn", "-"),
                        ost.get("tr_tail_mx", "-"),
                    )
        except Exception as exc:
            logger.warning("[OneTake-Invariant] fallback: %s", exc)
        return out

    def _outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        try:
            from .two_pass import is_final_sigma_grid
        except (ImportError, ValueError):
            from pipeline.two_pass import is_final_sigma_grid
        solver = getattr(getattr(sampler, "sampler_function", None), "__name__", "unknown")
        grid = sigmas.detach().double().cpu().tolist() if (torch.is_tensor(sigmas) and sigmas.ndim == 1) else []
        ends_clean = is_final_sigma_grid(sigmas)
        tok = run_state.set({
            "grid": grid,
            "active": (solver == "sample_euler" and len(grid) >= 3),
            "last_idx": -1,
            "ends_clean": ends_clean,
        })
        try:
            out = executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        finally:
            run_state.reset(tok)
        if not ends_clean:
            logger.debug("[OneTake-Invariant] Intermediate pass (sigma_end>0); skipping outer guard")
            return out
        try:
            out, ost = apply_outer_sample_stream(
                out,
                kwargs,
                stream_idx=0,
                fn=lambda vid: apply_scene_invariant_onetake_guard(
                    vid,
                    ref_cpu,
                    prefix_steps=p_steps,
                    hf_eigen_strength=0.45,
                    boil21_strength=0.50,
                    rgb_boil_strength=0.45,
                    tail_rank_strength=tail_rank_strength,
                    border_hf_strength=border_hf_strength,
                    rgb_spec_strength=rgb_spec_strength,
                    firefly_sigma=firefly_sigma,
                    detail_strength=0.85 * float(detail_strength),
                    ramp_steps=ramp_steps,
                    ramp_mode=ramp_mode,
                    root_cache=root_cache,
                    motion_protection=motion_protection,
                ),
            )
            if ost.get("ot_inv_applied"):
                logger.info(
                    "[OneTake-Invariant Outer] rms=%.5f hf_lam=%s/%s",
                    ost.get("ot_inv_rms", 0.0),
                    ost.get("ot_hf_lam_mx", "-"), ost.get("ot_hf_lam_mn", "-"),
                )
        except Exception as exc:
            logger.warning("[OneTake-Invariant] OUTER_SAMPLE fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, ONETAKE_INVARIANT_WRAPPER_KEY, _diffusion)
        cloned.add_wrapper_with_key(outer_key, ONETAKE_INVARIANT_WRAPPER_KEY, _outer)
    return cloned


DEFAULT_OT_SEAM_BLOCKS: Tuple[int, ...] = (6, 8, 10, 12, 14, 16)
DEFAULT_OT_ID_BLOCKS: Tuple[int, ...] = (22, 26, 30, *range(31, 48))
DEFAULT_OT_SEAM_TAIL_BOOST: float = 1.00
DEFAULT_OT_CHAR_AC_BAL: float = 1.35
DEFAULT_OT_REF2A_BAL: float = 1.12


ONETAKE_ATTN_ACTIVE_KEY = "minimax_h3_onetake_attn_active"


def attach_onetake_seam_identity_attn_wrapper(
    model_patcher: Any,
    prefix_steps: int,
    enabled: bool = True,
    seam_blocks: Tuple[int, ...] = DEFAULT_OT_SEAM_BLOCKS,
    id_blocks: Tuple[int, ...] = DEFAULT_OT_ID_BLOCKS,
    seam_tail_boost: float = DEFAULT_OT_SEAM_TAIL_BOOST,
    seam_steps: int = 2,
    char_ac_balance: float = DEFAULT_OT_CHAR_AC_BAL,
    ref2a_balance: float = DEFAULT_OT_REF2A_BAL,
) -> Any:
    """FastStream-safe One-Take Seam Continuity Lock + AC-Only Identity & Ref2A Attention.

    1. Seam Continuity Lock (blocks 6..16): strictly on the first ``seam_steps`` (2)
       generated transition steps ``[prefix_steps : prefix_steps + 2]``, boosts attention
       to the trailing 3 parent prefix steps (``seam_tail_boost=1.55``) to prevent
       mid-take seam hard cuts while leaving the body ``[prefix_steps + 2 :]`` 100% free.
    2. Moving-Scene AC-Only Character Identity + Native Ref2A (blocks 14..47):
       NEVER attenuates the trailing prefix (``tail_scale=1.0``), boosts external
       ``char_sheet`` strictly with ``dc_retain=0.0`` (pure AC face/hair/costume, zero
       backdrop lighting leak) on body queries, and boosts native ``ref_audio`` (``Ref2A``)
       on non-seam audio queries so character voice timbre persists across scenes.
    """
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    if not hasattr(cloned, "model_options") or not isinstance(cloned.model_options, dict):
        return cloned
    try:
        cloned.model_options = dict(cloned.model_options)
    except AttributeError:
        pass
    topts = dict(cloned.model_options.get("transformer_options") or {})
    prev_ov = topts.get("optimized_attention_override")
    had_ot = bool(prev_ov is not None and getattr(prev_ov, "_minimax_h3_onetake_attn_override", False))
    while prev_ov is not None and getattr(prev_ov, "_minimax_h3_onetake_attn_override", False):
        prev_ov = getattr(prev_ov, "_minimax_prev_override", None)
    try:
        from .attn_compat import is_anchor_lighting_override
    except (ImportError, ValueError):
        from pipeline.attn_compat import is_anchor_lighting_override

    if enabled:
        # Subsume lighting override cleanly so blocks 31-47 aren't double-processed
        while is_anchor_lighting_override(prev_ov):
            prev_ov = getattr(prev_ov, "_minimax_prev_override", None)

    p_steps = int(prefix_steps or 0)
    if not enabled or p_steps < 3:
        had_key = ONETAKE_ATTN_ACTIVE_KEY in topts
        if had_ot or had_key:
            topts[ONETAKE_ATTN_ACTIVE_KEY] = False
            if had_ot:
                if prev_ov is not None:
                    topts["optimized_attention_override"] = prev_ov
                else:
                    topts.pop("optimized_attention_override", None)
            cloned.model_options["transformer_options"] = topts
        return cloned

    try:
        from .anchor_sink import _KEYSTONE_BLEND_SLICE, _classify_head_forcing_balances
        from .attn_compat import (
            attach_override_compat_attrs,
            call_attention_fallback,
            extract_block_preferred_attentions,
            pause_malloc_graph,
            resolve_head_chunks,
        )
        from .midblock_attn_sink import _sdpa_with_lse, split_ref_and_audio_segments
    except (ImportError, ValueError):
        from pipeline.anchor_sink import _KEYSTONE_BLEND_SLICE, _classify_head_forcing_balances
        from pipeline.attn_compat import (
            attach_override_compat_attrs,
            call_attention_fallback,
            extract_block_preferred_attentions,
            pause_malloc_graph,
            resolve_head_chunks,
        )
        from pipeline.midblock_attn_sink import _sdpa_with_lse, split_ref_and_audio_segments

    seam_set = set(int(b) for b in seam_blocks)
    id_set = set(int(b) for b in id_blocks)
    active_blocks = seam_set | id_set
    active_key = ONETAKE_ATTN_ACTIVE_KEY
    p_seam_n = max(1, int(seam_steps))
    block_cache: Dict[int, torch.Tensor] = {}
    lse_disabled: Dict[str, Any] = {"flag": False}
    block_prefs = extract_block_preferred_attentions(cloned)

    def _fallback(func, q, k, v, heads, *args, b_idx: Optional[int] = None, **kwargs):
        return call_attention_fallback(
            func,
            q,
            k,
            v,
            heads,
            *args,
            prev_override=prev_ov,
            block_prefs=block_prefs,
            b_idx=b_idx,
            **kwargs,
        )

    def _override(
        func, q, k, v, heads,
        mask=None, attn_precision=None,
        skip_reshape=False, skip_output_reshape=False,
        transformer_options=None, **kw,
    ):
        t_opts = transformer_options if isinstance(transformer_options, dict) else {}
        explicit_b = t_opts.get("block_index", None)
        if (
            explicit_b is None
            or int(explicit_b) not in active_blocks
            or not skip_reshape
            or mask is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
            or not t_opts.get(active_key, True)
            or lse_disabled.get("flag", False)
        ):
            return _fallback(
                func, q, k, v, heads,
                b_idx=(int(explicit_b) if explicit_b is not None else None),
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        b_idx = int(explicit_b)
        layout = t_opts.get("minimax_h3_layout")
        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        lt = int(layout.signature[1])
        video_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if video_seg is None or lt <= p_steps + p_seam_n or int(video_seg[1]) > int(q.shape[2]):
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )
        va, vb, _ = video_seg
        ft = (vb - va) // lt
        if ft <= 0:
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        dev, dtype = q.device, q.dtype
        _, h_all, s_len, hd = q.shape
        scale = float(hd) ** -0.5

        do_seam = (b_idx in seam_set) and (float(seam_tail_boost) > 1.0 + 1e-3)
        do_id = (b_idx in id_set) and (float(char_ac_balance) > 1.0 + 1e-3 or float(ref2a_balance) > 1.0 + 1e-3)
        out_hnd = None
        lse_failed = False
        with pause_malloc_graph():
            char_i, r2v_i, r2a_i = split_ref_and_audio_segments(layout, ft, dev)
            if not do_seam and (char_i is None and r2v_i is None and r2a_i is None):
                lse_failed = True
            else:
                tail_n = min(3, p_steps)
                ci_tail = torch.arange(va + (p_steps - tail_n) * ft, va + p_steps * ft, device=dev, dtype=torch.long)
                ci_early = torch.arange(va, va + (p_steps - tail_n) * ft, device=dev, dtype=torch.long)
                seam_q0 = va + p_steps * ft
                seam_q1 = va + (p_steps + p_seam_n) * ft
                body_q0 = seam_q1
                body_q1 = vb

                # Head-role gating for AC-only character sheet boost (local motion heads stay gentle 1.04)
                char_bal_h = None
                if do_id and char_i is not None and char_i.numel() > 0 and body_q1 > body_q0:
                    cached = block_cache.get(b_idx)
                    if cached is None or cached.device != dev or int(cached.shape[1]) != h_all:
                        cached = _classify_head_forcing_balances(
                            q, k, v, char_i, ci_tail, ci_early, (body_q0, body_q1),
                            anchor_bal=max(1.65, float(char_ac_balance) * 1.25),
                            memory_bal=float(char_ac_balance),
                            local_bal=1.04,
                        )
                        block_cache[b_idx] = cached
                    char_bal_h = cached

                # Audio Ref2A boost on mid/late blocks (never touches seam audio!)
                a_q_range = None
                if do_id and b_idx >= 18 and r2a_i is not None and r2a_i.numel() > 0 and float(ref2a_balance) > 1.0 + 1e-3:
                    aud_seg = next((s for s in layout.segments if s[2] == "audio"), None)
                    if aud_seg is not None:
                        aa, ab, _ = aud_seg
                        a_len = ab - aa
                        a_pref = int(round(a_len * (p_steps / float(lt))))
                        a_guard = max(2, int(round(a_len * (p_seam_n / float(lt)))))
                        if a_pref >= 4 and a_pref + a_guard < a_len:
                            a_q_range = (aa + a_pref + a_guard, ab)

                n_chunks = resolve_head_chunks(t_opts, h_all, s_len)
                sizes = [h_all // n_chunks + (1 if i < h_all % n_chunks else 0) for i in range(n_chunks)]
                out_hnd = None if n_chunks == 1 else torch.empty((1, h_all, s_len, hd), dtype=dtype, device=dev)
                hs = 0
                for sz in sizes:
                    he = hs + sz
                    qg, kg, vg = q[:, hs:he], k[:, hs:he], v[:, hs:he]
                    base = _sdpa_with_lse(qg, kg, vg, scale)
                    if base is None:
                        lse_failed = True
                        break
                    o_full, lse_full = base

                    # 1. Seam Continuity Lock: boost q_seam -> trailing parent prefix ci_tail!
                    if do_seam and seam_q1 > seam_q0:
                        qs_sub = qg[:, :, seam_q0:seam_q1]
                        ls_sub = lse_full[:, :, seam_q0:seam_q1]
                        os_base = o_full[:, :, seam_q0:seam_q1].float()
                        rt = _sdpa_with_lse(qs_sub, kg.index_select(2, ci_tail), vg.index_select(2, ci_tail), scale)
                        if rt is not None:
                            oT, lseT = rt
                            pT = torch.exp((lseT - ls_sub).clamp(max=0.0)).unsqueeze(-1)
                            # Taper across seam_steps: step 0 gets full boost, step 1 gets 50% boost
                            w_step = torch.linspace(1.0, 0.5, steps=p_seam_n, device=dev, dtype=torch.float32)
                            w_tok = w_step.repeat_interleave(ft).view(1, 1, p_seam_n * ft, 1)
                            dT = (float(seam_tail_boost) - 1.0) * w_tok * pT
                            o_full[:, :, seam_q0:seam_q1] = ((os_base + dT * oT.float()) / (1.0 + dT).clamp_min(1e-4)).to(dtype)

                    # 2. Body AC-Only Character Identity Boost (dc_retain=0.0, tail_scale=1.0 -> zero cut / zero color leak!)
                    if char_bal_h is not None and body_q1 > body_q0:
                        qb_sub = qg[:, :, body_q0:body_q1]
                        lb_sub = lse_full[:, :, body_q0:body_q1]
                        ob_base = o_full[:, :, body_q0:body_q1].float()
                        rc = _sdpa_with_lse(qb_sub, kg.index_select(2, char_i), vg.index_select(2, char_i), scale)
                        if rc is not None:
                            oC, lseC = rc
                            pC = torch.exp((lseC - lb_sub).clamp(max=0.0)).unsqueeze(-1)
                            dC = (char_bal_h[:, hs:he] - 1.0) * pC
                            adj_c = (ob_base + dC * oC.float()) / (1.0 + dC).clamp_min(1e-4)
                            diff_c = adj_c - ob_base
                            n_fr = (body_q1 - body_q0) // ft
                            if n_fr * ft == (body_q1 - body_q0):
                                fpc = max(1, _KEYSTONE_BLEND_SLICE // ft)
                                for f0 in range(0, n_fr, fpc):
                                    f1 = min(n_fr, f0 + fpc)
                                    r0, r1 = f0 * ft, f1 * ft
                                    dv = diff_c[:, :, r0:r1].view(1, sz, f1 - f0, ft, hd)
                                    diff_c[:, :, r0:r1] = (dv - dv.mean(dim=3, keepdim=True)).view(1, sz, r1 - r0, hd)
                            o_full[:, :, body_q0:body_q1] = (ob_base + diff_c).to(dtype)

                    # 3. Same-scene Ref2V boost (when present on settled shots, dc_retain=1.0!)
                    if do_id and r2v_i is not None and r2v_i.numel() > 0 and body_q1 > body_q0:
                        qb_sub = qg[:, :, body_q0:body_q1]
                        lb_sub = lse_full[:, :, body_q0:body_q1]
                        ob_cur = o_full[:, :, body_q0:body_q1].float()
                        rr = _sdpa_with_lse(qb_sub, kg.index_select(2, r2v_i), vg.index_select(2, r2v_i), scale)
                        if rr is not None:
                            oR, lseR = rr
                            pR = torch.exp((lseR - lb_sub).clamp(max=0.0)).unsqueeze(-1)
                            dR = (1.40 - 1.0) * pR
                            o_full[:, :, body_q0:body_q1] = ((ob_cur + dR * oR.float()) / (1.0 + dR).clamp_min(1e-4)).to(dtype)

                    # 4. Native Ref2A boost on non-seam audio queries (keeps character voice timbre clean across scenes!)
                    if a_q_range is not None:
                        aq0, aq1 = a_q_range
                        aq_sub = qg[:, :, aq0:aq1]
                        alse_sub = lse_full[:, :, aq0:aq1]
                        ao_base = o_full[:, :, aq0:aq1].float()
                        ra = _sdpa_with_lse(aq_sub, kg.index_select(2, r2a_i), vg.index_select(2, r2a_i), scale)
                        if ra is not None:
                            oA, lseA = ra
                            pA = torch.exp((lseA - alse_sub).clamp(max=0.0)).unsqueeze(-1)
                            dA = (float(ref2a_balance) - 1.0) * pA
                            o_full[:, :, aq0:aq1] = ((ao_base + dA * oA.float()) / (1.0 + dA).clamp_min(1e-4)).to(dtype)

                    if n_chunks == 1:
                        out_hnd = o_full if o_full.dtype == dtype else o_full.to(dtype)
                    else:
                        out_hnd[:, hs:he] = o_full.to(dtype)
                    del o_full, lse_full
                    hs = he

        if lse_failed or out_hnd is None:
            return _fallback(
                func, q, k, v, heads,
                b_idx=b_idx,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kw,
            )

        if skip_output_reshape:
            return out_hnd
        return out_hnd.transpose(1, 2).reshape(1, s_len, h_all * hd)

    def _passthrough_pred(q, k, v, heads, kwargs):
        t_opts = kwargs.get("transformer_options")
        t_opts = t_opts if isinstance(t_opts, dict) else {}
        explicit_b = t_opts.get("block_index", None)
        b_idx = int(explicit_b) if explicit_b is not None else None
        is_pt = (
            b_idx is None
            or b_idx not in active_blocks
            or not kwargs.get("skip_reshape", False)
            or kwargs.get("mask", None) is not None
            or q.ndim != 4
            or int(q.shape[0]) != 1
            or not t_opts.get(active_key, True)
            or lse_disabled.get("flag", False)
        )
        return is_pt, b_idx

    _override._minimax_h3_onetake_attn_override = True
    _override._minimax_h3_lighting_override = True
    _override._minimax_prev_override = prev_ov
    attach_override_compat_attrs(
        _override,
        prev_ov,
        block_prefs=block_prefs,
        passthrough_predicate=_passthrough_pred,
    )
    topts[ONETAKE_ATTN_ACTIVE_KEY] = True
    topts["optimized_attention_override"] = _override
    cloned.model_options["transformer_options"] = topts
    logger.info(
        "[OneTake-SeamID-Attn] attached (seam_boost=%.2f on %d blocks, char_ac=%.2f, r2a=%.2f on %d blocks)",
        seam_tail_boost, len(seam_set), char_ac_balance, ref2a_balance, len(id_set),
    )
    return cloned

