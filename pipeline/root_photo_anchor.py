"""Pure 3D-RGB low-frequency photometric root anchor with same-sign highlight guard.

Corrects progressive exposure/luminance darkening and mild saturation compression
strictly inside the measured 3D linear RGB subspace of ``minimax_h3_video_vae_fp16``
(``_H3_LATENT_RGB_FACTORS`` / ``_H3_RGB_RIDGE_PINV``), leaving the 21D orthogonal
texture/geometry/motion subspace untouched (zero perturbation) and preserving the
protected prefix bit-exact.

Two safety guards prevent false correction on non-darkening transitions:
1. Same-sign highlight guard: shifts/scales only when median (``q50``) and
   highlight (``q90``) move in the same direction relative to the scene root,
   preventing wash-out on wide pullbacks where shadows drop while sky/highlights rise.
2. Scene-cut / large lighting-change guard: tapers to zero as ``mean(|q50_v - q50_r|)``
   grows from ``0.35`` to ``0.60``.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch

try:
    from .subspace_ops import (
        apply_outer_sample_stream,
        cosine_seam_ramp,
        extract_video_tensor,
        get_subspace_ops,
        phase_means_21,
    )
except (ImportError, ValueError):
    from pipeline.subspace_ops import (
        apply_outer_sample_stream,
        cosine_seam_ramp,
        extract_video_tensor,
        get_subspace_ops,
        phase_means_21,
    )

logger = logging.getLogger("minimax_prefix_stream")

ROOT_PHOTO_ANCHOR_WRAPPER_KEY = "minimax_h3_root_photo_anchor"
PASS2_PHOTO_ANCHOR_WRAPPER_KEY = "minimax_h3_pass2_photo_anchor"
DEFAULT_ROOT_PHOTO_STRENGTH = 0.75
DEFAULT_PASS2_PHOTO_STRENGTH = 0.85
DEFAULT_ROOT_PHOTO_RAMP_STEPS = 10
DEFAULT_SPATIAL_FIELD_STRENGTH = 0.75


def _extract_video_tensor(obj: Any) -> Optional[torch.Tensor]:
    return extract_video_tensor(obj)


def _apply_seam_adaptive_ramp(
    w: torch.Tensor,
    v_rgb: torch.Tensor,
    ref_q50_by_p0: Dict[bool, torch.Tensor],
    body_def_by_p0: Dict[bool, float],
    p_steps: int,
    ramp_steps: int,
    left_edge: bool = True,
    right_edge: bool = False,
) -> torch.Tensor:
    body_t = int(v_rgb.shape[2])
    rn = min(max(0, int(ramp_steps)), body_t)
    if rn <= 0 or not ref_q50_by_p0:
        return w
    q_half = torch.tensor(0.50, device=v_rgb.device, dtype=torch.float32)

    def _lift_step(t_idx: int) -> None:
        is_p0 = ((p_steps + t_idx) % 5 == 0)
        if is_p0 not in ref_q50_by_p0:
            return
        step_q50 = torch.quantile(v_rgb[0, :, t_idx].reshape(3, -1), q_half, dim=1)
        step_def = float((ref_q50_by_p0[is_p0] - step_q50).mean().item())
        b_def = body_def_by_p0[is_p0]
        if abs(b_def) > 1e-4 and (step_def * b_def) > 0.0:
            actual_frac = min(1.0, max(0.0, step_def / b_def))
            if actual_frac > float(w[t_idx].item()):
                w[t_idx] = actual_frac

    if left_edge:
        for t_idx in range(rn):
            _lift_step(t_idx)
    if right_edge:
        for offset in range(rn):
            _lift_step(body_t - 1 - offset)
    return w


def apply_pure_3d_rgb_photo_anchor(
    video_latent: torch.Tensor,
    root_video: Any,
    prefix_steps: int,
    strength: float = DEFAULT_ROOT_PHOTO_STRENGTH,
    ramp_steps: int = DEFAULT_ROOT_PHOTO_RAMP_STEPS,
    same_scene_verified: bool = False,
    spatial_field_strength: float = DEFAULT_SPATIAL_FIELD_STRENGTH,
    seam_adaptive: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Apply same-sign highlight-guarded pure 3D-RGB photometric anchoring.

    Returns ``(video_out, stats)`` without mutating ``video_latent``.
    """
    skip_stats: Dict[str, Any] = {"applied": False, "mean_drgb": 0.0, "max_d24": 0.0}
    eff_base_str = float(strength or 0.0)
    p_steps = max(0, int(prefix_steps or 0))
    if eff_base_str <= 0.0 or not torch.is_tensor(video_latent):
        return video_latent, skip_stats
    r_raw = _extract_video_tensor(root_video)
    if (
        r_raw is None
        or video_latent.ndim != 5
        or r_raw.ndim != 5
        or tuple(video_latent.shape[:2]) != (1, 24)
        or tuple(r_raw.shape[:2]) != (1, 24)
        or tuple(video_latent.shape[3:]) != tuple(r_raw.shape[3:])
    ):
        return video_latent, skip_stats
    if int(video_latent.shape[2]) <= p_steps or int(r_raw.shape[2]) < 5:
        return video_latent, skip_stats

    device = video_latent.device
    orig_dtype = video_latent.dtype
    r_t = int(r_raw.shape[2])
    r_clean = r_raw[:, :, : max(5, r_t - 5)].to(device=device, dtype=torch.float32)
    v_body = video_latent[:, :, p_steps:].to(dtype=torch.float32)
    if not (bool(torch.isfinite(r_clean).all()) and bool(torch.isfinite(v_body).all())):
        return video_latent, skip_stats

    body_t = int(v_body.shape[2])
    p21, _, f_mat, p_mat = get_subspace_ops(device)

    r_rgb = torch.einsum("bdthw,dc->bcthw", r_clean, f_mat)  # [1, 3, Tr, H, W]
    v_rgb = torch.einsum("bdthw,dc->bcthw", v_body, f_mat)  # [1, 3, Tb, H, W]

    q_levels = torch.tensor([0.10, 0.50, 0.90], device=device, dtype=torch.float32)
    delta_rgb = torch.zeros_like(v_rgb)
    applied_any = False
    ref_q50_by_p0: Dict[bool, torch.Tensor] = {}
    body_def_by_p0: Dict[bool, float] = {}

    # 21D scene-change guard matching closed_loop_21d_anchor so cross-scene transitions
    # with similar average luminance (e.g. corridor -> bamboo forest) never inherit root color casts.
    scene_guard = 1.0
    d21_rms_cached: Optional[float] = None
    if not same_scene_verified and int(r_clean.shape[2]) >= 5 and body_t >= 5:
        d21 = phase_means_21(v_body, p_steps % 5, p21) - phase_means_21(r_clean, 0, p21)
        d21_rms_cached = float(d21.square().mean().sqrt().item())
        scene_guard = 1.0 if d21_rms_cached <= 0.18 else max(0.0, 1.0 - (d21_rms_cached - 0.18) / 0.20)
        if scene_guard <= 1e-4:
            return video_latent, skip_stats

    phase_entries = []
    phase_ok = True
    for is_p0 in (True, False):
        b_idx = [t for t in range(body_t) if (((p_steps + t) % 5 == 0) == is_p0)]
        if not b_idx:
            continue
        r_idx = [t for t in range(int(r_rgb.shape[2])) if ((t % 5 == 0) == is_p0)]
        if not r_idx:
            phase_ok = False
            break

        qr = torch.quantile(r_rgb[0, :, r_idx].reshape(3, -1), q_levels, dim=1)  # [3, 3]
        qv = torch.quantile(v_rgb[0, :, b_idx].reshape(3, -1), q_levels, dim=1)  # [3, 3]
        q10_r, q50_r, q90_r = qr[0], qr[1], qr[2]
        q10_v, q50_v, q90_v = qv[0], qv[1], qv[2]

        luma_gap = float((q50_v - q50_r).abs().mean().item())
        eff_str = eff_base_str * scene_guard
        if luma_gap > 0.35:
            eff_str *= max(0.0, 1.0 - (luma_gap - 0.35) / 0.25)
        if eff_str <= 1e-4:
            phase_ok = False
            break

        d_mid = q50_r - q50_v
        d_hi = q90_r - q90_v
        # Require all 3 RGB channels to move in the same luminance direction and taper on
        # chromatic divergence so cross-color scenes never get single-channel casts (e.g. R+B↑, G=0).
        same_pos = (d_mid > 0.0) & (d_hi > 0.0)
        same_neg = (d_mid < 0.0) & (d_hi < 0.0)
        if not (bool(same_pos.all()) or bool(same_neg.all())):
            phase_ok = False
            break
        chroma_gap = max(
            float((d_mid - d_mid.mean()).abs().max().item()),
            float((d_hi - d_hi.mean()).abs().max().item()),
        )
        if chroma_gap > 0.04:
            eff_str *= max(0.0, 1.0 - (chroma_gap - 0.04) / 0.04)
        if eff_str <= 1e-4:
            phase_ok = False
            break
        phase_entries.append({
            "is_p0": is_p0,
            "b_idx": b_idx,
            "q10_r": q10_r,
            "q50_r": q50_r,
            "q90_r": q90_r,
            "q10_v": q10_v,
            "q50_v": q50_v,
            "q90_v": q90_v,
            "d_mid": d_mid,
            "d_hi": d_hi,
            "same_pos": same_pos,
            "same_neg": same_neg,
            "eff_str": eff_str,
        })

    if phase_ok and phase_entries:
        all_pos = all(bool(e["same_pos"].all()) for e in phase_entries)
        all_neg = all(bool(e["same_neg"].all()) for e in phase_entries)
        shared_eff_str = min(e["eff_str"] for e in phase_entries)
        if (all_pos or all_neg) and shared_eff_str > 1e-4:
            for e in phase_entries:
                same_pos = e["same_pos"]
                same_neg = e["same_neg"]
                same_sign = same_pos | same_neg
                d_mid = e["d_mid"]
                d_hi = e["d_hi"]
                raw_shift = torch.where(
                    same_pos,
                    torch.minimum(d_mid, d_hi).clamp(0.0, 0.18),
                    torch.where(same_neg, torch.maximum(d_mid, d_hi).clamp(-0.18, 0.0), torch.zeros_like(d_mid)),
                )
                # Suppress independent-channel cyan/magenta casts caused by unequal d_hi / d_mid across R/G/B.
                rs_mean = raw_shift.mean()
                raw_shift = rs_mean + (raw_shift - rs_mean).clamp(-0.008, 0.008)
                span_r = (e["q90_r"] - e["q10_r"]).clamp_min(1e-3)
                span_v = (e["q90_v"] - e["q10_v"]).clamp_min(1e-3)
                raw_scale = torch.where(same_sign, (span_r / span_v).clamp(0.92, 1.12), torch.ones_like(d_mid))
                sc_mean = raw_scale.mean()
                raw_scale = (sc_mean + (raw_scale - sc_mean).clamp(-0.03, 0.03)).clamp(0.92, 1.12)
                scale = (1.0 + shared_eff_str * (raw_scale - 1.0)).view(1, 3, 1, 1, 1)
                shift = (shared_eff_str * raw_shift).view(1, 3, 1, 1, 1)
                q50_v_view = e["q50_v"].view(1, 3, 1, 1, 1)
                b_idx = e["b_idx"]
                delta_rgb[:, :, b_idx] = (scale - 1.0) * (v_rgb[:, :, b_idx] - q50_v_view) + shift
                applied_any = True
                ref_q50_by_p0[e["is_p0"]] = e["q50_r"]
                body_def_by_p0[e["is_p0"]] = float(d_mid.mean().item())

    if not applied_any:
        # Still check zero-mean spatial field anchor only on closely matched same-scene frames
        sfs_only = float(spatial_field_strength or 0.0)
        if sfs_only <= 0.0 or scene_guard <= 1e-4 or int(v_rgb.shape[3]) < 6 or int(v_rgb.shape[4]) < 4:
            return video_latent, skip_stats

    # Guarded zero-mean coarse 3x2 spatial 3D-RGB field anchor (fixes opposing
    # regional exposure drift like Y_bg -6.0 vs Y_face +5.3 without halos or casts).
    sfs = float(spatial_field_strength or 0.0)
    if sfs > 0.0 and scene_guard > 1e-4 and int(v_rgb.shape[3]) >= 6 and int(v_rgb.shape[4]) >= 4:
        import torch.nn.functional as F
        if not same_scene_verified and d21_rms_cached is not None:
            sf_scene = 1.0 if d21_rms_cached <= 0.14 else max(0.0, 1.0 - (d21_rms_cached - 0.14) / 0.07)
        else:
            sf_scene = scene_guard
        if sf_scene > 1e-4:
            r_map = r_rgb.mean(dim=2)
            v_map = (v_rgb + delta_rgb).mean(dim=2)
            r_g = F.adaptive_avg_pool2d(r_map, (3, 2))
            v_g = F.adaptive_avg_pool2d(v_map, (3, 2))
            rr = (r_g - r_g.mean()).flatten()
            vv = (v_g - v_g.mean()).flatten()
            corr = float(F.cosine_similarity(rr.unsqueeze(0), vv.unsqueeze(0)).item())
            if corr >= 0.85:
                c_guard = min(1.0, (corr - 0.85) / 0.10)
                diff_g = (r_g - v_g).clamp(-0.08, 0.08)
                diff_g = diff_g - diff_g.mean(dim=(-2, -1), keepdim=True)
                # Keep coarse spatial anchoring luminance-dominant so per-cell R/G/B drift never paints color casts.
                diff_g_luma = diff_g.mean(dim=1, keepdim=True)
                diff_g = diff_g_luma + (diff_g - diff_g_luma).clamp(-0.008, 0.008)
                field = F.interpolate(
                    diff_g, size=(int(v_rgb.shape[3]), int(v_rgb.shape[4])), mode="bicubic", align_corners=False
                ) * (eff_base_str * sfs * sf_scene * c_guard)
                delta_rgb = delta_rgb + field.unsqueeze(2).expand_as(v_rgb)
                applied_any = True

    if not applied_any:
        return video_latent, skip_stats

    w = cosine_seam_ramp(body_t, ramp_steps, device)
    if seam_adaptive:
        w = _apply_seam_adaptive_ramp(
            w, v_rgb, ref_q50_by_p0, body_def_by_p0, p_steps=p_steps, ramp_steps=ramp_steps, left_edge=True
        )
    delta_rgb = delta_rgb * w.view(1, 1, body_t, 1, 1)

    delta_24 = torch.einsum("bcthw,cd->bdthw", delta_rgb, p_mat)
    out = video_latent.clone()
    out[:, :, p_steps:] = (v_body + delta_24).to(dtype=orig_dtype)
    d_rgb_ch = delta_rgb.mean(dim=(0, 2, 3, 4))
    stats = {
        "applied": True,
        "mean_drgb": float(delta_rgb.mean().item()),
        "mean_drgb_vec": (float(d_rgb_ch[0].item()), float(d_rgb_ch[1].item()), float(d_rgb_ch[2].item())),
        "max_d24": float(delta_24.abs().max().item()),
    }
    return out, stats


def attach_root_photo_anchor_wrapper(
    model_patcher: Any,
    root_video: Any,
    prefix_steps: int,
    strength: float = DEFAULT_ROOT_PHOTO_STRENGTH,
    ramp_steps: int = DEFAULT_ROOT_PHOTO_RAMP_STEPS,
    same_scene_verified: bool = False,
    seam_adaptive: bool = True,
) -> Any:
    """Attach (or clear when disabled) the pure 3D-RGB photometric anchor OUTER_SAMPLE wrapper."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(outer_key, ROOT_PHOTO_ANCHOR_WRAPPER_KEY)

    r_raw = _extract_video_tensor(root_video)
    if r_raw is None or float(strength or 0.0) <= 0.0 or int(r_raw.shape[2]) < 5:
        return cloned

    root_v_cpu = r_raw.detach().cpu().contiguous().clone()
    p_steps = max(0, int(prefix_steps or 0))
    p_str = float(strength)
    p_ramp = max(1, int(ramp_steps))
    p_verified = bool(same_scene_verified)
    p_seam_adaptive = bool(seam_adaptive)

    def _outer_wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            from .two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        except (ImportError, ValueError):
            from pipeline.two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        if not is_final_sigma_grid(extract_sigmas_from_outer_args(args, kwargs)):
            logger.debug("[Root Photo Anchor] Intermediate pass (sigma_end>0); skipping outer anchor")
            return out
        try:
            out, stats = apply_outer_sample_stream(
                out,
                kwargs,
                stream_idx=0,
                fn=lambda vid: apply_pure_3d_rgb_photo_anchor(
                    vid,
                    root_v_cpu,
                    prefix_steps=p_steps,
                    strength=p_str,
                    ramp_steps=p_ramp,
                    same_scene_verified=p_verified,
                    seam_adaptive=p_seam_adaptive,
                ),
            )
            if stats.get("applied"):
                vec = stats.get("mean_drgb_vec")
                if vec is not None:
                    logger.info(
                        "[Root Photo Anchor] mean_dRGB=%+.4f (%+.4f,%+.4f,%+.4f) max_d24=%.4f",
                        stats["mean_drgb"],
                        vec[0],
                        vec[1],
                        vec[2],
                        stats["max_d24"],
                    )
                else:
                    logger.info(
                        "[Root Photo Anchor] mean_dRGB=%+.4f max_d24=%.4f",
                        stats["mean_drgb"],
                        stats["max_d24"],
                    )
            else:
                logger.debug("[Root Photo Anchor] Skipped (framing/scene-cut guard or incompatible shape)")
        except Exception as exc:
            logger.warning("[Root Photo Anchor] OUTER_SAMPLE fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, ROOT_PHOTO_ANCHOR_WRAPPER_KEY, _outer_wrapper)
    return cloned


def apply_pass2_exposure_preserve(
    video_latent: torch.Tensor,
    ref_video: Any,
    prefix_steps: int = 0,
    end_steps: Optional[int] = None,
    strength: float = DEFAULT_PASS2_PHOTO_STRENGTH,
    ramp_steps: int = 4,
    seam_adaptive: bool = True,
    ref_phases: Optional[Tuple[int, ...]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Preserve exposure/tone from a clean reference latent strictly inside the 3D-RGB subspace.

    Supports cross-resolution ``ref_video`` (e.g. Pass-1 clean latent anchoring Pass-2 HD output)
    without spatial resizing/blur and leaves the orthogonal 21D texture/geometry subspace untouched.
    Uses a two-segment piecewise-linear tonal curve anchored at ``q50`` so shadow/midtone crush
    is lifted cleanly without blowing out highlights.
    """
    skip_stats: Dict[str, Any] = {"applied": False, "mean_drgb": 0.0, "max_d24": 0.0}
    eff_base_str = float(strength or 0.0)
    if eff_base_str <= 0.0 or not torch.is_tensor(video_latent):
        return video_latent, skip_stats
    r_raw = _extract_video_tensor(ref_video)
    if (
        r_raw is None
        or video_latent.ndim != 5
        or r_raw.ndim != 5
        or tuple(video_latent.shape[:2]) != (1, 24)
        or tuple(r_raw.shape[:2]) != (1, 24)
        or int(r_raw.shape[2]) < 1
    ):
        return video_latent, skip_stats

    total_t = int(video_latent.shape[2])
    p_steps = max(0, int(prefix_steps or 0))
    e_steps = total_t if end_steps is None else min(total_t, int(end_steps))
    if e_steps <= p_steps:
        return video_latent, skip_stats

    device = video_latent.device
    orig_dtype = video_latent.dtype
    r_t = int(r_raw.shape[2])
    if ref_phases is not None and len(ref_phases) == r_t:
        r_clean = r_raw.to(device=device, dtype=torch.float32)
        r_phase_list = [int(p) % 5 for p in ref_phases]
    else:
        r_clean = (r_raw[:, :, : max(5, r_t - 5)] if r_t >= 10 else r_raw).to(device=device, dtype=torch.float32)
        r_phase_list = [t % 5 for t in range(int(r_clean.shape[2]))]
    v_body = video_latent[:, :, p_steps:e_steps].to(dtype=torch.float32)
    if not (bool(torch.isfinite(r_clean).all()) and bool(torch.isfinite(v_body).all())):
        return video_latent, skip_stats

    body_t = int(v_body.shape[2])
    _, _, f_mat, p_mat = get_subspace_ops(device)
    r_rgb = torch.einsum("bdthw,dc->bcthw", r_clean, f_mat)
    v_rgb = torch.einsum("bdthw,dc->bcthw", v_body, f_mat)

    q_levels = torch.tensor([0.10, 0.50, 0.90], device=device, dtype=torch.float32)
    delta_rgb = torch.zeros_like(v_rgb)
    applied_any = False
    ref_q50_by_p0: Dict[bool, torch.Tensor] = {}
    body_def_by_p0: Dict[bool, float] = {}

    phase_entries = []
    for is_p0 in (True, False):
        b_idx = [t for t in range(body_t) if (((p_steps + t) % 5 == 0) == is_p0)]
        if not b_idx:
            continue
        r_idx = [t for t, ph in enumerate(r_phase_list) if ((ph == 0) == is_p0)]
        if not r_idx:
            return video_latent, skip_stats

        qr = torch.quantile(r_rgb[0, :, r_idx].reshape(3, -1), q_levels, dim=1)
        qv = torch.quantile(v_rgb[0, :, b_idx].reshape(3, -1), q_levels, dim=1)
        q10_r, q50_r, q90_r = qr[0], qr[1], qr[2]
        q10_v, q50_v, q90_v = qv[0], qv[1], qv[2]

        d_mid = q50_r - q50_v
        luma_gap = float((q50_v - q50_r).abs().mean().item())
        eff_str = eff_base_str
        if luma_gap > 0.35:
            eff_str *= max(0.0, 1.0 - (luma_gap - 0.35) / 0.25)
        chroma_gap = float((d_mid - d_mid.mean()).abs().max().item())
        if chroma_gap > 0.08:
            eff_str *= max(0.0, 1.0 - (chroma_gap - 0.08) / 0.08)
        phase_entries.append({
            "is_p0": is_p0,
            "b_idx": b_idx,
            "q10_r": q10_r,
            "q50_r": q50_r,
            "q90_r": q90_r,
            "q10_v": q10_v,
            "q50_v": q50_v,
            "q90_v": q90_v,
            "d_mid": d_mid,
            "eff_str": eff_str,
        })

    if not phase_entries:
        return video_latent, skip_stats
    shared_eff_str = min(e["eff_str"] for e in phase_entries)
    if shared_eff_str <= 1e-4:
        return video_latent, skip_stats

    for e in phase_entries:
        b_idx = e["b_idx"]
        q10_r, q50_r, q90_r = e["q10_r"], e["q50_r"], e["q90_r"]
        q10_v, q50_v, q90_v = e["q10_v"], e["q50_v"], e["q90_v"]
        d_mid = e["d_mid"]
        mid_shift = d_mid.clamp(-0.22, 0.22).view(1, 3, 1, 1, 1)
        slope_lo = ((q50_r - q10_r).clamp_min(1e-3) / (q50_v - q10_v).clamp_min(1e-3)).clamp(0.85, 1.15).view(1, 3, 1, 1, 1)
        slope_hi = ((q90_r - q50_r).clamp_min(1e-3) / (q90_v - q50_v).clamp_min(1e-3)).clamp(0.85, 1.15).view(1, 3, 1, 1, 1)
        q50_v_view = q50_v.view(1, 3, 1, 1, 1)
        x_b = v_rgb[:, :, b_idx]
        centered = x_b - q50_v_view
        slope = torch.where(centered <= 0.0, slope_lo, slope_hi)
        delta_rgb[:, :, b_idx] = shared_eff_str * ((slope - 1.0) * centered + mid_shift)
        applied_any = True
        ref_q50_by_p0[e["is_p0"]] = q50_r
        body_def_by_p0[e["is_p0"]] = float(d_mid.mean().item())

    if not applied_any:
        return video_latent, skip_stats

    w = torch.ones((body_t,), device=device, dtype=torch.float32)
    if p_steps > 0:
        w = w * cosine_seam_ramp(body_t, ramp_steps, device)
    if e_steps < total_t:
        w = w * torch.flip(cosine_seam_ramp(body_t, ramp_steps, device), dims=[0])
    if seam_adaptive and (p_steps > 0 or e_steps < total_t):
        w = _apply_seam_adaptive_ramp(
            w,
            v_rgb,
            ref_q50_by_p0,
            body_def_by_p0,
            p_steps=p_steps,
            ramp_steps=ramp_steps,
            left_edge=(p_steps > 0),
            right_edge=(e_steps < total_t),
        )
    delta_rgb = delta_rgb * w.view(1, 1, body_t, 1, 1)

    delta_24 = torch.einsum("bcthw,cd->bdthw", delta_rgb, p_mat)
    out = video_latent.clone()
    out[:, :, p_steps:e_steps] = (v_body + delta_24).to(dtype=orig_dtype)
    d_rgb_ch = delta_rgb.mean(dim=(0, 2, 3, 4))
    stats = {
        "applied": True,
        "mean_drgb": float(delta_rgb.mean().item()),
        "mean_drgb_vec": (float(d_rgb_ch[0].item()), float(d_rgb_ch[1].item()), float(d_rgb_ch[2].item())),
        "max_d24": float(delta_24.abs().max().item()),
    }
    return out, stats


def attach_pass2_exposure_preserve_wrapper(
    model_patcher: Any,
    ref_video: Any,
    prefix_steps: int = 0,
    end_steps: Optional[int] = None,
    strength: float = DEFAULT_PASS2_PHOTO_STRENGTH,
    ramp_steps: int = 4,
    ref_phases: Optional[Tuple[int, ...]] = None,
) -> Any:
    """Attach (or clear when disabled) the Pass-2 3D-RGB exposure preservation OUTER_SAMPLE wrapper."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(outer_key, PASS2_PHOTO_ANCHOR_WRAPPER_KEY)

    r_raw = _extract_video_tensor(ref_video)
    if r_raw is None or float(strength or 0.0) <= 0.0 or int(r_raw.shape[2]) < 1:
        return cloned

    ref_v_cpu = r_raw.detach().cpu().contiguous().clone()
    p_steps = max(0, int(prefix_steps or 0))
    p_end = None if end_steps is None else int(end_steps)
    p_str = float(strength)
    p_ramp = max(1, int(ramp_steps))
    p_ref_phases = tuple(int(p) % 5 for p in ref_phases) if ref_phases is not None else None

    def _outer_wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            from .two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        except (ImportError, ValueError):
            from pipeline.two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        if not is_final_sigma_grid(extract_sigmas_from_outer_args(args, kwargs)):
            logger.debug("[Pass2 Exposure Anchor] Intermediate pass (sigma_end>0); skipping outer anchor")
            return out
        try:
            out, stats = apply_outer_sample_stream(
                out,
                kwargs,
                stream_idx=0,
                fn=lambda vid: apply_pass2_exposure_preserve(
                    vid,
                    ref_v_cpu,
                    prefix_steps=p_steps,
                    end_steps=p_end,
                    strength=p_str,
                    ramp_steps=p_ramp,
                    ref_phases=p_ref_phases,
                ),
            )
            if stats.get("applied"):
                logger.info(
                    "[Pass2 Exposure Anchor] mean_dRGB=%+.4f max_d24=%.4f",
                    stats["mean_drgb"],
                    stats["max_d24"],
                )
            else:
                logger.debug("[Pass2 Exposure Anchor] Skipped (chroma guard or incompatible shape)")
        except Exception as exc:
            logger.warning("[Pass2 Exposure Anchor] OUTER_SAMPLE fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, PASS2_PHOTO_ANCHOR_WRAPPER_KEY, _outer_wrapper)
    return cloned
