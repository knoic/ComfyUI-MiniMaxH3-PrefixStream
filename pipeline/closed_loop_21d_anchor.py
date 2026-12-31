"""Closed-loop orthogonal 21D post-sample anchor with framing-change guards.

Runs inside ``WrappersMP.OUTER_SAMPLE`` strictly in the 21D subspace orthogonal to
the measured 3D linear RGB basis of ``minimax_h3_video_vae_fp16``
(``_H3_LATENT_RGB_FACTORS``), leaving 3D-RGB exposure/color untouched (handled by
``root_photo_anchor``) and preserving the protected prefix bit-exact.

Three cooperating corrections with a smooth cosine seam ramp:
1. Phase-aligned (0..4) 21D median-weighted mean contraction (per-channel clamped)
   with a 21D framing-change taper guard.
2. One-sided minor-eigenvector diagonal variance cap on the root 21D covariance
   eigenbasis (keeps top-K motion/structure directions untouched and never rotates
   or shrinks under-inflated directions), with a minor-ratio framing guard.
3. Three-band spatial spectral anchor (LF / MID / HF) inside the 21D subspace.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .subspace_ops import (
        Root21DCache,
        apply_outer_sample_stream,
        cosine_seam_ramp,
        extract_video_tensor,
        get_subspace_ops,
        phase_means_21,
        quintic_seam_ramp,
        split_3band,
    )
except (ImportError, ValueError):
    from pipeline.subspace_ops import (
        Root21DCache,
        apply_outer_sample_stream,
        cosine_seam_ramp,
        extract_video_tensor,
        get_subspace_ops,
        phase_means_21,
        quintic_seam_ramp,
        split_3band,
    )

logger = logging.getLogger("minimax_prefix_stream")

CLOSED_LOOP_21D_WRAPPER_KEY = "minimax_h3_closed_loop_21d_anchor"
INLOOP_CL21D_WRAPPER_KEY = "minimax_h3_inloop_cl21d_anchor"
DEFAULT_CL21D_MEAN_STRENGTH = 1.0
DEFAULT_CL21D_MEAN_CLAMP = 0.14
DEFAULT_CL21D_COV_STRENGTH = 0.80
DEFAULT_CL21D_COV_KEEP_TOP_K = 6
DEFAULT_CL21D_COV_MAX_RATIO = 1.04
DEFAULT_CL21D_SPEC_STRENGTH = 0.45
DEFAULT_CL21D_RAMP_STEPS = 4
# v3 proven defaults (50s 5-way champion: v3_InLoop_WL)
DEFAULT_CL21D_CORAL_STRENGTH = 0.85
DEFAULT_CL21D_CORAL_MAX_RATIO = 1.03
DEFAULT_CL21D_WAVELOCK_STRENGTH = 0.75
DEFAULT_CL21D_QHF_STRENGTH = 0.95
DEFAULT_CL21D_TAIL_STRENGTH = 0.75
DEFAULT_CL21D_TDAMP_STRENGTH = 0.75
DEFAULT_INLOOP_CL21D_GAIN = 0.55
DEFAULT_INLOOP_CL21D_STEPS = (1, 2, 3, 4, 5)
# v4 proven defaults (S33 & S8 champion: V4C_1_NoOutCORAL)
DEFAULT_CL21D_CORAL_MIN_GAIN = 0.80
DEFAULT_CL21D_OUTER_CORAL_STRENGTH = 0.0
DEFAULT_CL21D_BQHF_STRENGTH = 1.0
DEFAULT_CL21D_SFIELD21_STRENGTH = 0.50
DEFAULT_CL21D_TDTOP_STRENGTH = 0.45
DEFAULT_CL21D_TDTOP_MAX_RATIO = 1.06
# v5/v6 proven defaults:
# H1 sigma-anneal + CORAL-v4 (InLoop) + SW-OT (0.60, InLoop) + Excess-Only BDamp (InLoop)
# + v6 ST-HF-CORAL-21D (HF-Boil + Region-HF-CORAL) + Zero-Mean 3D-RGB ST-HF (InLoop)
DEFAULT_CL21D_SPD_STRENGTH = 0.85
DEFAULT_CL21D_SPD_MAX_LOG_SHIFT = 0.35
DEFAULT_CL21D_BDAMP_STRENGTH = 0.14
DEFAULT_CL21D_EBDAMP_MAX = 0.16
DEFAULT_CL21D_SWOT_STRENGTH = 0.60
DEFAULT_INLOOP_H1_G_MAX = 0.68
DEFAULT_INLOOP_H1_G_FLOOR = 0.32
DEFAULT_CL21D_HFBOIL_STRENGTH = 0.70
DEFAULT_CL21D_OUTER_HFBOIL_STRENGTH = 0.42
DEFAULT_CL21D_RHF_BK_STRENGTH = 0.70
DEFAULT_CL21D_RHF_DT_STRENGTH = 0.60
DEFAULT_CL21D_RGB3D_BOIL_STRENGTH = 0.65
DEFAULT_CL21D_RGB3D_BOKEH_STRENGTH = 0.55


def _extract_video_tensor(obj: Any) -> Optional[torch.Tensor]:
    return extract_video_tensor(obj)


def _get_21d_operators() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached CPU float32 ``(p21 [24,24], b21 [24,21], f_mat [24,3])``."""
    p21, b21, f_mat, _ = get_subspace_ops(torch.device("cpu"))
    return p21, b21, f_mat


def _phase_means_21(x: torch.Tensor, offset: int, p21: torch.Tensor) -> torch.Tensor:
    return phase_means_21(x, offset, p21)


def _split_3band(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return split_3band(x)


def apply_closed_loop_21d_anchor(
    video_latent: torch.Tensor,
    root_video: Any,
    prefix_steps: int,
    mean_strength: float = DEFAULT_CL21D_MEAN_STRENGTH,
    mean_clamp: float = DEFAULT_CL21D_MEAN_CLAMP,
    cov_strength: float = DEFAULT_CL21D_COV_STRENGTH,
    cov_keep_top_k: int = DEFAULT_CL21D_COV_KEEP_TOP_K,
    cov_max_ratio: float = DEFAULT_CL21D_COV_MAX_RATIO,
    spec_strength: float = DEFAULT_CL21D_SPEC_STRENGTH,
    ramp_steps: int = DEFAULT_CL21D_RAMP_STEPS,
    same_scene_verified: bool = False,
    v3_mode: bool = False,
    v4_mode: bool = False,
    coral_strength: Optional[float] = None,
    v5_mode: bool = False,
    swot_strength: float = 0.0,
    swot_seed: int = 0,
    bdamp_strength: float = 0.0,
    v6_mode: bool = False,
    ebdamp_max: float = 0.0,
    hfboil_strength: float = 0.0,
    rhf_bk_strength: float = 0.0,
    rhf_dt_strength: float = 0.0,
    rgb3d_boil_strength: float = 0.0,
    rgb3d_bokeh_strength: float = 0.0,
    root_cache: Optional[Root21DCache] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Apply closed-loop orthogonal 21D mean, minor-cov, and 3-band spectral anchoring.

    Returns ``(video_out, stats)`` without mutating ``video_latent``.
    """
    skip_stats: Dict[str, Any] = {"applied": False, "max_d24": 0.0, "rms_d24": 0.0}
    if not torch.is_tensor(video_latent):
        return video_latent, skip_stats
    r_raw = _extract_video_tensor(root_video)
    p_steps = max(0, int(prefix_steps or 0))
    if (
        r_raw is None
        or video_latent.ndim != 5
        or r_raw.ndim != 5
        or tuple(video_latent.shape[:2]) != (1, 24)
        or tuple(r_raw.shape[:2]) != (1, 24)
        or tuple(video_latent.shape[3:]) != tuple(r_raw.shape[3:])
    ):
        return video_latent, skip_stats

    body_t = int(video_latent.shape[2]) - p_steps
    r_t = int(r_raw.shape[2])
    if body_t < 5 or r_t < 5:
        return video_latent, skip_stats

    mean_s = max(0.0, float(mean_strength or 0.0))
    cov_s = max(0.0, float(cov_strength or 0.0))
    spec_s = max(0.0, float(spec_strength or 0.0))
    if mean_s <= 0.0 and cov_s <= 0.0 and spec_s <= 0.0:
        return video_latent, skip_stats

    dev = video_latent.device
    orig_dtype = video_latent.dtype
    use_cache = root_cache is not None and root_cache.shape_hw == (int(r_raw.shape[3]), int(r_raw.shape[4]))
    r_clean = root_cache.r_clean(dev) if use_cache else r_raw[:, :, : max(5, r_t - 5)].to(device=dev, dtype=torch.float32)
    v_body = video_latent[:, :, p_steps:].to(dtype=torch.float32)
    if not (bool(torch.isfinite(r_clean).all()) and bool(torch.isfinite(v_body).all())):
        return video_latent, skip_stats

    p21, b21, f_mat, p_mat = get_subspace_ops(dev)

    # 3D-RGB scene-cut guard
    r_rgb_med = root_cache.r_rgb_median(dev) if use_cache else torch.einsum("bdthw,dc->bcthw", r_clean, f_mat).median()
    v_rgb = torch.einsum("bdthw,dc->bcthw", v_body, f_mat)
    luma_gap = float((v_rgb.median() - r_rgb_med).abs().item())
    guard = 1.0 if luma_gap <= 0.35 else max(0.0, 1.0 - (luma_gap - 0.35) / 0.25)
    if guard <= 1e-4:
        return video_latent, {"applied": False, "reason": "luma_gap", "luma_gap": round(luma_gap, 4)}

    delta_21 = torch.zeros_like(v_body)
    stats: Dict[str, Any] = {"applied": True, "luma_gap": round(luma_gap, 4)}

    # Phase-aligned 21D mean drift (used for both mean contraction and similar-luma scene-cut guarding)
    mu_r = root_cache.mu_r_21(dev) if use_cache else _phase_means_21(r_clean, 0, p21)
    mu_v = _phase_means_21(v_body, p_steps % 5, p21)
    d_mu_21 = mu_v - mu_r  # [1, 5, 24]
    d_rms = float(d_mu_21.square().mean().sqrt().item())
    m_guard = 1.0 if (same_scene_verified or d_rms <= 0.18) else max(0.0, 1.0 - (d_rms - 0.18) / 0.20)
    scene_g = 1.0 if (same_scene_verified or d_rms <= 0.24) else max(0.0, 1.0 - (d_rms - 0.24) / 0.20)
    eff_scene = guard * scene_g
    stats["mean_d_rms"] = round(d_rms, 5)
    stats["mean_guard"] = round(m_guard, 3)
    stats["scene_guard"] = round(scene_g, 3)
    if eff_scene <= 1e-4 and (mean_s <= 0.0 or m_guard <= 1e-4):
        return video_latent, {
            "applied": False,
            "reason": "d21_scene_guard",
            "luma_gap": round(luma_gap, 4),
            "mean_d_rms": round(d_rms, 5),
        }

    # 1. Exact phase-aligned 21D mean contraction with framing-change guard and per-channel clamp
    if mean_s > 0.0 and m_guard > 1e-4:
        clamp_val = max(0.0, float(mean_clamp))
        d_eff = d_mu_21.clamp(-clamp_val, clamp_val) if clamp_val > 0.0 else d_mu_21
        idx = torch.arange(body_t, device=dev)
        shift = (d_eff * mean_s * guard * m_guard)[:, (idx + p_steps) % 5].transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
        delta_21 = delta_21 - shift

    # 1b. v4 zero-mean coarse (3x2) spatial field anchor strictly in 21D
    if bool(v4_mode) and eff_scene > 1e-4 and int(v_body.shape[3]) >= 8 and int(v_body.shape[4]) >= 8:
        try:
            from .v4_lab import apply_spatial_21d_field_anchor
        except (ImportError, ValueError):
            from pipeline.v4_lab import apply_spatial_21d_field_anchor
        dsf, sfs = apply_spatial_21d_field_anchor(
            v_body + delta_21, r_clean, p21,
            strength=DEFAULT_CL21D_SFIELD21_STRENGTH * eff_scene,
            same_scene_verified=bool(same_scene_verified),
        )
        delta_21 = delta_21 + dsf
        stats.update(sfs)

    # 2. v6 CORAL-v4+SW-OT / v5 SPD geodesic / v4 non-suiciding CORAL / v3 Partial-CORAL / legacy diagonal cap
    use_v6 = bool(v6_mode) and int(v_body.shape[3]) >= 4 and int(v_body.shape[4]) >= 4
    use_v5 = (not use_v6) and bool(v5_mode) and int(v_body.shape[3]) >= 4 and int(v_body.shape[4]) >= 4
    use_v4 = (bool(v4_mode) or use_v5 or use_v6) and int(v_body.shape[3]) >= 4 and int(v_body.shape[4]) >= 4
    use_coral = bool(v3_mode) and not use_v4 and cov_s > 0.0 and int(v_body.shape[3]) >= 4 and int(v_body.shape[4]) >= 4
    if use_v6:
        eff_coral_s = DEFAULT_CL21D_CORAL_STRENGTH if coral_strength is None else float(coral_strength)
        if eff_coral_s > 0.0 and eff_scene > 1e-4:
            try:
                from .v4_lab import apply_partial_coral_v4
            except (ImportError, ValueError):
                from pipeline.v4_lab import apply_partial_coral_v4
            dc, cs = apply_partial_coral_v4(
                v_body + delta_21, r_clean, b21, p_steps=p_steps,
                max_ratio=DEFAULT_CL21D_CORAL_MAX_RATIO,
                strength=eff_coral_s * eff_scene,
                min_gain=DEFAULT_CL21D_CORAL_MIN_GAIN,
                upper_only=False,
            )
            delta_21 = delta_21 + dc
            stats.update(cs)
        if float(swot_strength) > 0.0 and (guard * m_guard) > 1e-4:
            try:
                from .v5_lab import apply_sliced_wasserstein_21d
            except (ImportError, ValueError):
                from pipeline.v5_lab import apply_sliced_wasserstein_21d
            q_cache = root_cache.swot_cache(int(swot_seed), 49, True) if use_cache else None
            dsw, sws = apply_sliced_wasserstein_21d(
                v_body + delta_21, r_clean, b21,
                strength=float(swot_strength) * guard * m_guard,
                seed=int(swot_seed),
                q_cache=q_cache,
                center_per_channel=True,
            )
            delta_21 = delta_21 + dsw
            stats.update(sws)
    elif use_v5:
        eff_spd_s = DEFAULT_CL21D_SPD_STRENGTH if coral_strength is None else float(coral_strength)
        if eff_spd_s > 0.0 and eff_scene > 1e-4:
            try:
                from .v5_lab import apply_log_euclidean_spd_21d
            except (ImportError, ValueError):
                from pipeline.v5_lab import apply_log_euclidean_spd_21d
            dc, cs = apply_log_euclidean_spd_21d(
                v_body + delta_21, r_clean, b21, p_steps=p_steps,
                strength=eff_spd_s * eff_scene,
                max_log_shift=DEFAULT_CL21D_SPD_MAX_LOG_SHIFT,
            )
            delta_21 = delta_21 + dc
            stats.update(cs)
        if float(swot_strength) > 0.0 and (guard * m_guard) > 1e-4:
            try:
                from .v5_lab import apply_sliced_wasserstein_21d
            except (ImportError, ValueError):
                from pipeline.v5_lab import apply_sliced_wasserstein_21d
            q_cache = root_cache.swot_cache(int(swot_seed), 49, True) if use_cache else None
            dsw, sws = apply_sliced_wasserstein_21d(
                v_body + delta_21, r_clean, b21,
                strength=float(swot_strength) * guard * m_guard,
                seed=int(swot_seed),
                q_cache=q_cache,
                center_per_channel=True,
            )
            delta_21 = delta_21 + dsw
            stats.update(sws)
    elif use_v4:
        eff_coral_s = DEFAULT_CL21D_CORAL_STRENGTH if coral_strength is None else float(coral_strength)
        if eff_coral_s > 0.0 and eff_scene > 1e-4:
            try:
                from .v4_lab import apply_partial_coral_v4
            except (ImportError, ValueError):
                from pipeline.v4_lab import apply_partial_coral_v4
            dc, cs = apply_partial_coral_v4(
                v_body + delta_21, r_clean, b21, p_steps=p_steps,
                max_ratio=DEFAULT_CL21D_CORAL_MAX_RATIO,
                strength=eff_coral_s * eff_scene,
                min_gain=DEFAULT_CL21D_CORAL_MIN_GAIN,
                upper_only=False,
            )
            delta_21 = delta_21 + dc
            stats.update(cs)
    elif use_coral:
        try:
            from .cl21d_v2_lab import apply_partial_coral_21d
        except (ImportError, ValueError):
            from pipeline.cl21d_v2_lab import apply_partial_coral_21d
        work = v_body + delta_21
        dc, cs = apply_partial_coral_21d(
            work, r_clean, b21, p_steps=p_steps,
            keep_top_k=int(cov_keep_top_k),
            max_ratio=DEFAULT_CL21D_CORAL_MAX_RATIO,
            min_ratio=0.95,
            strength=DEFAULT_CL21D_CORAL_STRENGTH * guard * m_guard,
            mode="full_coral",
            phase_stratified=True,
        )
        delta_21 = delta_21 + dc
        stats.update(cs)
    elif cov_s > 0.0:
        work = v_body + delta_21
        keep_top_k = max(0, min(21, int(cov_keep_top_k)))
        if keep_top_k < 21:
            if use_cache:
                ev_r, evec_r, _, _ = root_cache.cov_r_full(dev)
            else:
                r_21 = torch.einsum("bdthw,dk->bkthw", r_clean, b21)  # [1, 21, Tr, H, W]
                r_flat = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
                r_flat = r_flat - r_flat.mean(0, keepdim=True)
                cov_r = (r_flat.T @ r_flat) / max(1, r_flat.shape[0] - 1)
                ev_r, evec_r = torch.linalg.eigh(cov_r)
                order = torch.argsort(ev_r, descending=True)
                ev_r = ev_r[order].clamp_min(1e-6)
                evec_r = evec_r[:, order]

            w_21 = torch.einsum("bdthw,dk->bkthw", work, b21)     # [1, 21, Tb, H, W]
            w_mu = w_21.mean(dim=(2, 3, 4), keepdim=True)
            w_c = (w_21 - w_mu)[0].permute(1, 2, 3, 0).reshape(-1, 21)
            z_rot = w_c @ evec_r
            var_w = z_rot.square().mean(0).clamp_min(1e-6)
            ratio = var_w / ev_r

            target_ratio = ratio.clone()
            target_ratio[keep_top_k:] = ratio[keep_top_k:].clamp(max=float(cov_max_ratio))
            scale_dir = torch.sqrt(target_ratio / ratio)

            r_max_min = float(ratio[keep_top_k:].max().item())
            c_guard = 1.0 if r_max_min <= 1.60 else max(0.0, 1.0 - (r_max_min - 1.60) / 0.60)
            scale_dir = 1.0 + cov_s * eff_scene * c_guard * (scale_dir - 1.0)

            dz_rot = z_rot * (scale_dir - 1.0)
            dw_21 = dz_rot @ evec_r.T
            dw_5d = dw_21.reshape(body_t, int(v_body.shape[3]), int(v_body.shape[4]), 21).permute(3, 0, 1, 2).unsqueeze(0)
            dw_24 = torch.einsum("bkthw,dk->bdthw", dw_5d, b21)
            delta_21 = delta_21 + dw_24
            stats["cov_max_ratio"] = round(r_max_min, 4)
            stats["cov_min_ratio"] = round(float(ratio[keep_top_k:].min().item()), 4)
            stats["cov_guard"] = round(c_guard, 3)

    # 3. Spatial spectral anchor: v4 Wavelock+BokehQHF / v3 Wavelock+QHF / legacy 3-band box
    if (bool(v3_mode) or bool(v4_mode)) and spec_s > 0.0 and int(v_body.shape[3]) >= 8 and int(v_body.shape[4]) >= 8:
        try:
            from .wavelock_21d import apply_wavelock_21d
            from .cl21d_v2_lab import apply_quantile_hf_contrast
        except (ImportError, ValueError):
            from pipeline.wavelock_21d import apply_wavelock_21d
            from pipeline.cl21d_v2_lab import apply_quantile_hf_contrast
        wl_g = eff_scene if bool(v4_mode) else (guard * m_guard)
        if wl_g > 1e-4:
            dwl, wls = apply_wavelock_21d(
                v_body + delta_21, r_clean, p21, p_steps=p_steps,
                strength=DEFAULT_CL21D_WAVELOCK_STRENGTH * wl_g,
                ring_caps=((0.93, 1.02), (0.94, 1.02), (0.97, 1.12), (0.98, 1.15)),
            )
            delta_21 = delta_21 + dwl
            stats.update(wls)
            if bool(v4_mode):
                try:
                    from .v4_lab import apply_bokeh_safe_qhf
                except (ImportError, ValueError):
                    from pipeline.v4_lab import apply_bokeh_safe_qhf
                dq, qs = apply_bokeh_safe_qhf(
                    v_body + delta_21, r_clean, p21, p_steps=p_steps,
                    strength=DEFAULT_CL21D_BQHF_STRENGTH * eff_scene,
                )
            else:
                dq, qs = apply_quantile_hf_contrast(
                    v_body + delta_21, r_clean, p21, p_steps=p_steps,
                    strength=DEFAULT_CL21D_QHF_STRENGTH * guard * m_guard,
                    min_gain=0.80, max_gain=1.25, smooth_k=5,
                )
            delta_21 = delta_21 + dq
            stats.update(qs)
            if float(ebdamp_max) > 0.0:
                try:
                    from .v5_lab import apply_excess_bokeh_damp_21d
                except (ImportError, ValueError):
                    from pipeline.v5_lab import apply_excess_bokeh_damp_21d
                dbd, bds = apply_excess_bokeh_damp_21d(
                    v_body + delta_21, r_clean, p21,
                    max_damp=float(ebdamp_max) * eff_scene,
                    excess_tol=1.005,
                )
                delta_21 = delta_21 + dbd
                stats.update(bds)
            elif float(bdamp_strength) > 0.0:
                try:
                    from .v5_lab import apply_pure_bokeh_damp_21d
                except (ImportError, ValueError):
                    from pipeline.v5_lab import apply_pure_bokeh_damp_21d
                dbd, bds = apply_pure_bokeh_damp_21d(
                    v_body + delta_21, r_clean, p21,
                    bokeh_damp=float(bdamp_strength) * eff_scene,
                )
                delta_21 = delta_21 + dbd
                stats.update(bds)
            if float(rhf_bk_strength) > 0.0 or float(rhf_dt_strength) > 0.0:
                try:
                    from .v6_sthf_lab import apply_region_hf_coral_21d
                except (ImportError, ValueError):
                    from pipeline.v6_sthf_lab import apply_region_hf_coral_21d
                drhf, rhfs = apply_region_hf_coral_21d(
                    v_body + delta_21, r_clean, p21, b21,
                    bokeh_strength=float(rhf_bk_strength) * eff_scene,
                    detail_strength=float(rhf_dt_strength) * eff_scene,
                )
                delta_21 = delta_21 + drhf
                stats.update(rhfs)
    elif spec_s > 0.0:
        work = v_body + delta_21
        r21 = root_cache.r24_21(dev) if use_cache else torch.einsum("bdthw,dc->bcthw", r_clean, p21)
        w21 = torch.einsum("bdthw,dc->bcthw", work, p21)
        rlf, rmid, rhf = _split_3band(r21)
        wlf, wmid, whf = _split_3band(w21)

        def _rms(t: torch.Tensor) -> torch.Tensor:
            return t.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4)

        r_lf, r_mid, r_hf = _rms(rlf), _rms(rmid), _rms(rhf)
        v_lf, v_mid, v_hf = _rms(wlf), _rms(wmid), _rms(whf)
        lf_s = (r_lf / v_lf).clamp(0.92, 1.06)
        mid_s = (r_mid / v_mid).clamp(0.94, 1.15)
        hf_s = (r_hf / v_hf).clamp(0.94, 1.15)
        ds = (
            (lf_s - 1.0).view(1, 24, 1, 1, 1) * wlf
            + (mid_s - 1.0).view(1, 24, 1, 1, 1) * wmid
            + (hf_s - 1.0).view(1, 24, 1, 1, 1) * whf
        ) * (spec_s * guard * m_guard)
        ds21 = torch.einsum("bdthw,dc->bcthw", ds, p21)
        delta_21 = delta_21 + ds21
        stats["spec_rms"] = round(float(ds21.square().mean().sqrt().item()), 5)

    # 4. v3/v4 Huber-Tail outlier limiter & temporal shimmer dampers
    if (bool(v3_mode) or bool(v4_mode)) and cov_s > 0.0:
        tg = eff_scene if bool(v4_mode) else (guard * m_guard)
        if tg > 1e-4:
            try:
                from .cl21d_v2_lab import apply_huber_tail_21d, apply_temporal_minor_damp_21d
            except (ImportError, ValueError):
                from pipeline.cl21d_v2_lab import apply_huber_tail_21d, apply_temporal_minor_damp_21d
            dt, ts = apply_huber_tail_21d(
                v_body + delta_21, r_clean, b21,
                keep_top_k=int(cov_keep_top_k), q_clip=0.990,
                strength=DEFAULT_CL21D_TAIL_STRENGTH * tg,
            )
            delta_21 = delta_21 + dt
            stats.update(ts)
            dd, ds_t = apply_temporal_minor_damp_21d(
                v_body + delta_21, r_clean, b21, p_steps=p_steps,
                max_tdiff_ratio=1.03, strength=DEFAULT_CL21D_TDAMP_STRENGTH * tg,
            )
            delta_21 = delta_21 + dd
            stats.update(ds_t)
            if bool(v4_mode):
                try:
                    from .v4_lab import apply_temporal_top_damp_21d
                except (ImportError, ValueError):
                    from pipeline.v4_lab import apply_temporal_top_damp_21d
                dtp, dtps = apply_temporal_top_damp_21d(
                    v_body + delta_21, r_clean, b21,
                    max_td2_ratio=DEFAULT_CL21D_TDTOP_MAX_RATIO,
                    strength=DEFAULT_CL21D_TDTOP_STRENGTH * eff_scene,
                    max_axes=21,
                )
                delta_21 = delta_21 + dtp
                stats.update(dtps)
            if float(hfboil_strength) > 0.0:
                try:
                    from .v6_sthf_lab import apply_hf_boil_coral_21d
                except (ImportError, ValueError):
                    from pipeline.v6_sthf_lab import apply_hf_boil_coral_21d
                dhb, hbs = apply_hf_boil_coral_21d(
                    v_body + delta_21, r_clean, b21,
                    strength=float(hfboil_strength) * eff_scene,
                )
                delta_21 = delta_21 + dhb
                stats.update(hbs)

    # Cosine seam ramp across the start of the generated body
    w_r = quintic_seam_ramp(body_t, max(int(ramp_steps), 6), dev) if bool(v6_mode) else cosine_seam_ramp(body_t, ramp_steps, dev)
    delta_21 = delta_21 * w_r.view(1, 1, body_t, 1, 1)

    # Final projection guarantees zero leakage into the 3D linear RGB subspace for all 21D operators
    delta_21 = torch.einsum("bdthw,dc->bcthw", delta_21, p21)
    # Optional zero-mean 3D-RGB ST-HF boil & chromatic bokeh damper (strictly zero global RGB shift)
    if eff_scene > 1e-4 and (float(rgb3d_boil_strength) > 0.0 or float(rgb3d_bokeh_strength) > 0.0):
        try:
            from .v6_sthf_lab import apply_rgb3d_sthf_damp
        except (ImportError, ValueError):
            from pipeline.v6_sthf_lab import apply_rgb3d_sthf_damp
        drgb, rsts = apply_rgb3d_sthf_damp(
            v_body + delta_21, r_clean, p21, f_mat, p_mat,
            boil_strength=float(rgb3d_boil_strength) * eff_scene,
            bokeh_strength=float(rgb3d_bokeh_strength) * eff_scene,
        )
        delta_21 = delta_21 + drgb * w_r.view(1, 1, body_t, 1, 1)
        stats.update(rsts)
    if not bool(torch.isfinite(delta_21).all()):
        return video_latent, {"applied": False, "reason": "nonfinite"}

    max_d24 = float(delta_21.abs().max().item())
    rms_d24 = float(delta_21.square().mean().sqrt().item())
    if max_d24 <= 0.0:
        return video_latent, {"applied": False, "reason": "noop", "luma_gap": round(luma_gap, 4)}

    out = video_latent.clone()
    out[:, :, p_steps:] = (v_body + delta_21).to(dtype=orig_dtype)
    stats["max_d24"] = round(max_d24, 5)
    stats["rms_d24"] = round(rms_d24, 5)
    return out, stats


def attach_closed_loop_21d_anchor_wrapper(
    model_patcher: Any,
    root_video: Any,
    prefix_steps: int,
    enabled: bool = True,
    mean_strength: float = DEFAULT_CL21D_MEAN_STRENGTH,
    mean_clamp: float = DEFAULT_CL21D_MEAN_CLAMP,
    cov_strength: float = DEFAULT_CL21D_COV_STRENGTH,
    cov_keep_top_k: int = DEFAULT_CL21D_COV_KEEP_TOP_K,
    cov_max_ratio: float = DEFAULT_CL21D_COV_MAX_RATIO,
    spec_strength: float = DEFAULT_CL21D_SPEC_STRENGTH,
    ramp_steps: int = DEFAULT_CL21D_RAMP_STEPS,
    same_scene_verified: bool = False,
    v3_mode: bool = True,
    v4_mode: bool = True,
    coral_strength: float = DEFAULT_CL21D_OUTER_CORAL_STRENGTH,
    v5_mode: bool = False,
    bdamp_strength: float = 0.0,
    v6_mode: bool = True,
    hfboil_strength: float = DEFAULT_CL21D_OUTER_HFBOIL_STRENGTH,
    v7_outer_chroma: float = 0.55,
) -> Any:
    """Attach (or clear when disabled) the closed-loop 21D OUTER_SAMPLE wrapper."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(outer_key, CLOSED_LOOP_21D_WRAPPER_KEY)

    r_raw = _extract_video_tensor(root_video)
    if not enabled or r_raw is None or int(r_raw.shape[2]) < 5:
        return cloned

    root_v_cpu = r_raw.detach().cpu().contiguous().clone()
    root_cache = Root21DCache(root_v_cpu)
    p_steps = max(0, int(prefix_steps or 0))
    p_mean_s = float(mean_strength)
    p_mean_c = float(mean_clamp)
    p_cov_s = float(cov_strength)
    p_cov_k = int(cov_keep_top_k)
    p_cov_r = float(cov_max_ratio)
    p_spec_s = float(spec_strength)
    p_ramp = max(1, int(ramp_steps))
    p_verified = bool(same_scene_verified)
    p_v3 = bool(v3_mode)
    p_v4 = bool(v4_mode)
    p_v5 = bool(v5_mode)
    p_v6 = bool(v6_mode)
    p_coral_s = float(coral_strength)
    p_bdamp = float(bdamp_strength)
    p_hfboil = float(hfboil_strength)
    p_v7_chroma = float(v7_outer_chroma)

    def _apply_outer(vid: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        vid, stats = apply_closed_loop_21d_anchor(
            vid,
            root_v_cpu,
            prefix_steps=p_steps,
            mean_strength=p_mean_s,
            mean_clamp=p_mean_c,
            cov_strength=p_cov_s,
            cov_keep_top_k=p_cov_k,
            cov_max_ratio=p_cov_r,
            spec_strength=p_spec_s,
            ramp_steps=p_ramp,
            same_scene_verified=p_verified,
            v3_mode=p_v3,
            v4_mode=p_v4,
            coral_strength=p_coral_s,
            v5_mode=p_v5,
            swot_strength=0.0,
            bdamp_strength=p_bdamp if p_v5 else 0.0,
            v6_mode=p_v6,
            ebdamp_max=0.0,
            hfboil_strength=p_hfboil if p_v6 else 0.0,
            rhf_bk_strength=0.0,
            rhf_dt_strength=0.0,
            rgb3d_boil_strength=0.0,
            rgb3d_bokeh_strength=0.0,
            root_cache=root_cache,
        )
        if p_v6 and p_v7_chroma > 0.0:
            try:
                from .v7_manifold_closure import apply_v7_manifold_closure
            except (ImportError, ValueError):
                from pipeline.v7_manifold_closure import apply_v7_manifold_closure
            vid, _ = apply_v7_manifold_closure(
                vid,
                root_v_cpu,
                prefix_steps=p_steps,
                eigen_strength=0.0,
                cross_strength=0.0,
                p0_p4_strength=0.0,
                rgb_boil_strength=0.0,
                chroma_strength=p_v7_chroma,
                slope_guard_strength=1.0,
                detail_strength=0.60,
                ramp_steps=p_ramp,
                same_scene_verified=p_verified,
                root_cache=root_cache,
            )
        return vid, stats

    def _outer_wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            from .two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        except (ImportError, ValueError):
            from pipeline.two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        if not is_final_sigma_grid(extract_sigmas_from_outer_args(args, kwargs)):
            logger.debug("[ClosedLoop21D] Intermediate pass (sigma_end>0); skipping outer closure")
            return out
        try:
            out, stats = apply_outer_sample_stream(out, kwargs, stream_idx=0, fn=_apply_outer)
            if stats.get("applied"):
                logger.info(
                    "[ClosedLoop21D] mean_d_rms=%.4f cov_max=%.3f max_d24=%.4f rms_d24=%.4f",
                    stats.get("mean_d_rms", 0.0),
                    stats.get("cov_max_ratio", 0.0),
                    stats.get("max_d24", 0.0),
                    stats.get("rms_d24", 0.0),
                )
            else:
                logger.debug("[ClosedLoop21D] Skipped: %s", stats.get("reason", "guard"))
        except Exception as exc:
            logger.warning("[ClosedLoop21D] OUTER_SAMPLE fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, CLOSED_LOOP_21D_WRAPPER_KEY, _outer_wrapper)
    return cloned


def attach_inloop_cl21d_wrapper(
    model_patcher: Any,
    root_video: Any,
    prefix_steps: int,
    enabled: bool = True,
    step_gain: float = DEFAULT_INLOOP_CL21D_GAIN,
    active_steps: Tuple[int, ...] = DEFAULT_INLOOP_CL21D_STEPS,
    same_scene_verified: bool = False,
    v4_mode: bool = True,
    coral_strength: float = DEFAULT_CL21D_CORAL_STRENGTH,
    v5_mode: bool = False,
    use_h1_anneal: bool = True,
    swot_strength: float = DEFAULT_CL21D_SWOT_STRENGTH,
    bdamp_strength: float = 0.0,
    v6_mode: bool = True,
    ebdamp_max: float = DEFAULT_CL21D_EBDAMP_MAX,
    hfboil_strength: float = DEFAULT_CL21D_HFBOIL_STRENGTH,
    rhf_bk_strength: float = DEFAULT_CL21D_RHF_BK_STRENGTH,
    rhf_dt_strength: float = DEFAULT_CL21D_RHF_DT_STRENGTH,
    rgb3d_boil_strength: float = DEFAULT_CL21D_RGB3D_BOIL_STRENGTH,
    rgb3d_bokeh_strength: float = DEFAULT_CL21D_RGB3D_BOKEH_STRENGTH,
    v7_final_step_closure: bool = True,
    v7_final_step_gain: float = 0.42,
    v12_rgb_spec_strength: float = 0.0,
    v12_tail_rank_strength: float = 0.0,
    v12_border_hf_strength: float = 0.60,
    v12_firefly_sigma: float = 4.5,
    v12_ramp_steps: int = 6,
    v12_ramp_mode: str = "quintic",
) -> Any:
    """Attach (or clear) zero-extra-NFE Projected Flow Matching CL21D-v3 wrapper.

    Projects intermediate Euler clean predictions ``x0_hat = x_t - sigma * v_t``
    onto the orthogonal 21D clean manifold so final steps render crisp detail,
    silky bokeh, and aligned seams natively.
    """
    from contextvars import ContextVar

    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        diff_key = WrappersMP.DIFFUSION_MODEL
        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        diff_key = "diffusion_model"
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(diff_key, INLOOP_CL21D_WRAPPER_KEY)
        cloned.remove_wrappers_with_key(outer_key, INLOOP_CL21D_WRAPPER_KEY)

    r_raw = _extract_video_tensor(root_video)
    p_steps = max(0, int(prefix_steps or 0))
    if not enabled or r_raw is None or p_steps <= 0 or float(step_gain or 0.0) <= 0.0 or int(r_raw.shape[2]) < 5:
        return cloned

    root_cpu = r_raw.detach().cpu().contiguous().clone()
    root_cache = Root21DCache(root_cpu)
    act_set = set(int(i) for i in active_steps)
    p_gain = float(step_gain)
    p_verified = bool(same_scene_verified)
    p_v4 = bool(v4_mode)
    p_v5 = bool(v5_mode)
    p_v6 = bool(v6_mode)
    p_coral_s = float(coral_strength)
    p_bdamp = float(bdamp_strength)
    p_ebdamp = float(ebdamp_max)
    p_hfboil = float(hfboil_strength)
    p_rhf_bk = float(rhf_bk_strength)
    p_rhf_dt = float(rhf_dt_strength)
    p_rgb3d_bl = float(rgb3d_boil_strength)
    p_rgb3d_bk = float(rgb3d_bokeh_strength)
    p_h1 = bool(use_h1_anneal)
    p_swot = float(swot_strength)
    p_v7_final = bool(v7_final_step_closure)
    p_v7_gain = float(v7_final_step_gain)
    p_v12_rgb_spec = float(v12_rgb_spec_strength)
    p_v12_tail_rank = float(v12_tail_rank_strength)
    p_v12_bdr_hf = float(v12_border_hf_strength)
    p_v12_ff_sig = float(v12_firefly_sigma)
    p_v12_ramp_n = int(v12_ramp_steps)
    p_v12_ramp_mode = str(v12_ramp_mode)
    run_state: ContextVar[Any] = ContextVar("h3_inloop_cl21d_state", default=None)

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
        if i >= len(grid) - 1 or sigma <= 1e-4:
            return out
        is_final_v7 = bool(
            p_v7_final
            and p_v6
            and p_v7_gain > 0.0
            and st.get("ends_clean", True)
            and i == len(grid) - 2
            and (i not in act_set or sigma < 0.55)
        )
        use_low_sigma_v7 = bool(
            p_v7_final
            and p_v6
            and p_v7_gain > 0.0
            and sigma > 0.03
            and (is_final_v7 or (i in act_set and sigma < 0.45))
        )
        if i not in act_set and not is_final_v7:
            return out
        try:
            with torch.no_grad():
                v_cur = out[0].float()
                x0_cur = x[0].float() - sigma * v_cur
                if int(x0_cur.shape[2]) <= p_steps + 4 or tuple(x0_cur.shape[3:]) != tuple(root_cpu.shape[3:]):
                    return out
                if use_low_sigma_v7:
                    try:
                        from .v7_manifold_closure import apply_v7_manifold_closure
                    except (ImportError, ValueError):
                        from pipeline.v7_manifold_closure import apply_v7_manifold_closure
                    # Low-sigma / Pass-2 refine / final step: strictly edge-preserving operators ONLY
                    # (zero CORAL contraction -> zero compounding sharpness loss or texture softening!).
                    x0_corr, v7st = apply_v7_manifold_closure(
                        x0_cur,
                        root_cpu,
                        prefix_steps=p_steps,
                        eigen_strength=0.0,
                        cross_strength=0.35,
                        p0_p4_strength=0.40,
                        rgb_boil_strength=0.60,
                        chroma_strength=0.45,
                        rgb_spec_strength=p_v12_rgb_spec,
                        tail_rank_strength=p_v12_tail_rank * 0.70,
                        border_hf_strength=p_v12_bdr_hf,
                        firefly_sigma=p_v12_ff_sig,
                        detail_strength=0.75,
                        ramp_steps=p_v12_ramp_n,
                        ramp_mode=p_v12_ramp_mode,
                        same_scene_verified=p_verified,
                        root_cache=root_cache,
                    )
                    if v7st.get("v7_applied"):
                        eff_v7_gain = p_v7_gain * min(1.0, max(0.25, sigma / 0.35))
                        dx0 = (x0_corr - x0_cur) * eff_v7_gain
                        dx0[:, :, :p_steps] = 0.0
                        new_v = out[0].clone()
                        new_v[:, :, p_steps:] = (v_cur[:, :, p_steps:] - dx0[:, :, p_steps:] / sigma).to(out[0].dtype)
                        out = [new_v, *out[1:]]
                        logger.info(
                            "[InLoop-V7-%s] step=%d sigma=%.3f gain=%.2f rms_dx0=%.4f",
                            "Final" if is_final_v7 else "LowSigma",
                            i + 1, sigma, eff_v7_gain,
                            float(dx0[:, :, p_steps:].square().mean().sqrt().item()),
                        )
                    return out
                x0_corr, cst = apply_closed_loop_21d_anchor(
                    x0_cur,
                    root_cpu,
                    prefix_steps=p_steps,
                    same_scene_verified=p_verified,
                    v3_mode=True,
                    v4_mode=p_v4,
                    coral_strength=p_coral_s,
                    v5_mode=p_v5,
                    swot_strength=p_swot if (p_v5 or p_v6) else 0.0,
                    swot_seed=i,
                    bdamp_strength=p_bdamp if (p_v5 and not p_v6) else 0.0,
                    v6_mode=p_v6,
                    ebdamp_max=p_ebdamp if p_v6 else 0.0,
                    hfboil_strength=p_hfboil if p_v6 else 0.0,
                    rhf_bk_strength=p_rhf_bk if p_v6 else 0.0,
                    rhf_dt_strength=p_rhf_dt if p_v6 else 0.0,
                    rgb3d_boil_strength=p_rgb3d_bl if p_v6 else 0.0,
                    rgb3d_bokeh_strength=p_rgb3d_bk if p_v6 else 0.0,
                    root_cache=root_cache,
                )
                # v2.10.0: Apply bidirectional eigen-floor + cross-subspace + p0/p4 + chroma IN-LOOP
                # during steps 1..5 so DiT natively renders razor-sharp detail on the final step!
                if cst.get("applied") and p_v7_final and p_v6:
                    try:
                        from .v7_manifold_closure import apply_v7_manifold_closure
                    except (ImportError, ValueError):
                        from pipeline.v7_manifold_closure import apply_v7_manifold_closure
                    x0_corr, _ = apply_v7_manifold_closure(
                        x0_corr,
                        root_cpu,
                        prefix_steps=p_steps,
                        eigen_strength=0.45,
                        eigen_upper_cap=False,
                        cross_strength=0.45,
                        p0_p4_strength=0.45,
                        rgb_boil_strength=0.0,
                        chroma_strength=0.45,
                        rgb_spec_strength=p_v12_rgb_spec,
                        tail_rank_strength=p_v12_tail_rank,
                        border_hf_strength=p_v12_bdr_hf,
                        firefly_sigma=p_v12_ff_sig,
                        detail_strength=0.75,
                        ramp_steps=p_v12_ramp_n,
                        ramp_mode=p_v12_ramp_mode,
                        same_scene_verified=p_verified,
                        root_cache=root_cache,
                    )
                if cst.get("applied"):
                    if (p_v5 or p_v6) and p_h1:
                        try:
                            from .v5_lab import sigma_anneal_gain
                        except (ImportError, ValueError):
                            from pipeline.v5_lab import sigma_anneal_gain
                        eff_gain = sigma_anneal_gain(sigma, g_max=DEFAULT_INLOOP_H1_G_MAX, g_floor=DEFAULT_INLOOP_H1_G_FLOOR)
                    else:
                        eff_gain = p_gain
                    dx0 = (x0_corr - x0_cur) * eff_gain
                    dx0[:, :, :p_steps] = 0.0
                    new_v = out[0].clone()
                    new_v[:, :, p_steps:] = (v_cur[:, :, p_steps:] - dx0[:, :, p_steps:] / sigma).to(out[0].dtype)
                    out = [new_v, *out[1:]]
                    logger.info(
                        "[InLoop-CL21D-%s] step=%d sigma=%.3f gain=%.2f rms_dx0=%.4f max_lam=%s",
                        "v6" if p_v6 else ("v5" if p_v5 else ("v4" if p_v4 else "v3")),
                        i + 1, sigma, eff_gain, float(dx0[:, :, p_steps:].square().mean().sqrt().item()),
                        cst.get("spd_max_lam", cst.get("coral_v4_max_lam", "-")),
                    )
        except Exception as exc:
            logger.warning("[InLoop-CL21D-v3] fallback: %s", exc)
        return out

    def _outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        try:
            from .two_pass import is_final_sigma_grid
        except (ImportError, ValueError):
            from pipeline.two_pass import is_final_sigma_grid
        solver = getattr(getattr(sampler, "sampler_function", None), "__name__", "unknown")
        grid = sigmas.detach().double().cpu().tolist() if (torch.is_tensor(sigmas) and sigmas.ndim == 1) else []
        state = {
            "grid": grid,
            "active": (solver == "sample_euler" and len(grid) >= 3),
            "last_idx": -1,
            "ends_clean": is_final_sigma_grid(sigmas),
        }
        tok = run_state.set(state)
        try:
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        finally:
            run_state.reset(tok)

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(diff_key, INLOOP_CL21D_WRAPPER_KEY, _diffusion)
        cloned.add_wrapper_with_key(outer_key, INLOOP_CL21D_WRAPPER_KEY, _outer)
    return cloned
