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
    from .anchor_sink import _H3_LATENT_RGB_FACTORS, _H3_RGB_RIDGE_PINV
except (ImportError, ValueError):
    from pipeline.anchor_sink import _H3_LATENT_RGB_FACTORS, _H3_RGB_RIDGE_PINV

logger = logging.getLogger("minimax_prefix_stream")

ROOT_PHOTO_ANCHOR_WRAPPER_KEY = "minimax_h3_root_photo_anchor"
DEFAULT_ROOT_PHOTO_STRENGTH = 0.75
DEFAULT_ROOT_PHOTO_RAMP_STEPS = 10
DEFAULT_SPATIAL_FIELD_STRENGTH = 0.75


def _extract_video_tensor(obj: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, dict) and "samples" in obj:
        samples = obj["samples"]
        if torch.is_tensor(samples) and not getattr(samples, "is_nested", False):
            return samples
        if hasattr(samples, "unbind"):
            return samples.unbind()[0]
    return None


def apply_pure_3d_rgb_photo_anchor(
    video_latent: torch.Tensor,
    root_video: Any,
    prefix_steps: int,
    strength: float = DEFAULT_ROOT_PHOTO_STRENGTH,
    ramp_steps: int = DEFAULT_ROOT_PHOTO_RAMP_STEPS,
    same_scene_verified: bool = False,
    spatial_field_strength: float = DEFAULT_SPATIAL_FIELD_STRENGTH,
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
    f_mat = _H3_LATENT_RGB_FACTORS.to(device=device, dtype=torch.float32)  # [24, 3]
    p_mat = _H3_RGB_RIDGE_PINV.to(device=device, dtype=torch.float32)  # [3, 24]

    r_rgb = torch.einsum("bdthw,dc->bcthw", r_clean, f_mat)  # [1, 3, Tr, H, W]
    v_rgb = torch.einsum("bdthw,dc->bcthw", v_body, f_mat)  # [1, 3, Tb, H, W]

    q_levels = torch.tensor([0.10, 0.50, 0.90], device=device, dtype=torch.float32)
    delta_rgb = torch.zeros_like(v_rgb)
    applied_any = False

    # 21D scene-change guard matching closed_loop_21d_anchor so cross-scene transitions
    # with similar average luminance (e.g. corridor -> bamboo forest) never inherit root color casts.
    u_rgb, _ = torch.linalg.qr(f_mat)
    p21 = torch.eye(24, device=device, dtype=torch.float32) - u_rgb @ u_rgb.T

    def _phase_means_21(x: torch.Tensor, offset: int) -> torch.Tensor:
        vals = x.float().mean((-2, -1)).transpose(1, 2)
        n = int(vals.shape[1]) // 5
        if n < 1:
            return torch.zeros((1, 5, 24), device=x.device, dtype=torch.float32)
        cycles = vals[:, : 5 * n].reshape(vals.shape[0], n, 5, 24).roll(offset, 2)
        center = cycles.median(1, keepdim=True).values
        dist = (cycles - center).square().mean(-1, keepdim=True).sqrt()
        w_m = (0.15 / dist.clamp_min(1e-6)).clamp_max(1.0) if n > 2 else torch.ones_like(dist)
        return ((cycles * w_m).sum(1) / w_m.sum(1)) @ p21

    scene_guard = 1.0
    if not same_scene_verified and int(r_clean.shape[2]) >= 5 and body_t >= 5:
        d21 = _phase_means_21(v_body, p_steps % 5) - _phase_means_21(r_clean, 0)
        d21_rms = float(d21.square().mean().sqrt().item())
        scene_guard = 1.0 if d21_rms <= 0.18 else max(0.0, 1.0 - (d21_rms - 0.18) / 0.20)
        if scene_guard <= 1e-4:
            return video_latent, skip_stats

    for is_p0 in (True, False):
        r_idx = [t for t in range(int(r_rgb.shape[2])) if ((t % 5 == 0) == is_p0)]
        b_idx = [t for t in range(body_t) if (((p_steps + t) % 5 == 0) == is_p0)]
        if not r_idx or not b_idx:
            continue

        qr = torch.quantile(r_rgb[0, :, r_idx].reshape(3, -1), q_levels, dim=1)  # [3, 3]
        qv = torch.quantile(v_rgb[0, :, b_idx].reshape(3, -1), q_levels, dim=1)  # [3, 3]
        q10_r, q50_r, q90_r = qr[0], qr[1], qr[2]
        q10_v, q50_v, q90_v = qv[0], qv[1], qv[2]

        luma_gap = float((q50_v - q50_r).abs().mean().item())
        eff_str = eff_base_str * scene_guard
        if luma_gap > 0.35:
            eff_str *= max(0.0, 1.0 - (luma_gap - 0.35) / 0.25)
        if eff_str <= 1e-4:
            continue

        d_mid = q50_r - q50_v
        d_hi = q90_r - q90_v
        # Require all 3 RGB channels to move in the same luminance direction and taper on
        # chromatic divergence so cross-color scenes never get single-channel casts (e.g. R+B↑, G=0).
        same_pos = (d_mid > 0.0) & (d_hi > 0.0)
        same_neg = (d_mid < 0.0) & (d_hi < 0.0)
        if not (bool(same_pos.all()) or bool(same_neg.all())):
            continue
        chroma_gap = float((d_mid - d_mid.mean()).abs().max().item())
        if chroma_gap > 0.06:
            eff_str *= max(0.0, 1.0 - (chroma_gap - 0.06) / 0.06)
        if eff_str <= 1e-4:
            continue
        same_sign = same_pos | same_neg

        raw_shift = torch.where(
            same_pos,
            torch.minimum(d_mid, d_hi).clamp(0.0, 0.18),
            torch.where(same_neg, torch.maximum(d_mid, d_hi).clamp(-0.18, 0.0), torch.zeros_like(d_mid)),
        )
        span_r = (q90_r - q10_r).clamp_min(1e-3)
        span_v = (q90_v - q10_v).clamp_min(1e-3)
        raw_scale = torch.where(same_sign, (span_r / span_v).clamp(0.92, 1.12), torch.ones_like(d_mid))
        scale = (1.0 + eff_str * (raw_scale - 1.0)).view(1, 3, 1, 1, 1)
        shift = (eff_str * raw_shift).view(1, 3, 1, 1, 1)
        q50_v_view = q50_v.view(1, 3, 1, 1, 1)
        delta_rgb[:, :, b_idx] = (scale - 1.0) * (v_rgb[:, :, b_idx] - q50_v_view) + shift
        applied_any = True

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
        if not same_scene_verified and int(r_clean.shape[2]) >= 5 and body_t >= 5:
            d21_f = _phase_means_21(v_body, p_steps % 5) - _phase_means_21(r_clean, 0)
            d21_rms_f = float(d21_f.square().mean().sqrt().item())
            sf_scene = 1.0 if d21_rms_f <= 0.14 else max(0.0, 1.0 - (d21_rms_f - 0.14) / 0.07)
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
                field = F.interpolate(
                    diff_g, size=(int(v_rgb.shape[3]), int(v_rgb.shape[4])), mode="bicubic", align_corners=False
                ) * (eff_base_str * sfs * sf_scene * c_guard)
                delta_rgb = delta_rgb + field.unsqueeze(2).expand_as(v_rgb)
                applied_any = True

    if not applied_any:
        return video_latent, skip_stats

    ramp_n = min(max(1, int(ramp_steps)), body_t)
    u = torch.linspace(0.0, 1.0, steps=ramp_n + 1, device=device, dtype=torch.float32)[1:]
    w = 0.5 * (1.0 - torch.cos(torch.pi * u))
    if body_t > ramp_n:
        w = torch.cat([w, torch.ones(body_t - ramp_n, device=device, dtype=torch.float32)], dim=0)
    delta_rgb = delta_rgb * w.view(1, 1, body_t, 1, 1)

    delta_24 = torch.einsum("bcthw,cd->bdthw", delta_rgb, p_mat)
    out = video_latent.clone()
    out[:, :, p_steps:] = (v_body + delta_24).to(dtype=orig_dtype)
    stats = {
        "applied": True,
        "mean_drgb": float(delta_rgb.mean().item()),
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

    def _outer_wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            shapes = kwargs.get("latent_shapes", None)
            multi = shapes is not None and len(shapes) > 1
            if multi:
                import comfy.utils

                parts = [p.clone() for p in comfy.utils.unpack_latents(out, shapes)]
            else:
                parts = [out.clone()]
            parts[0], stats = apply_pure_3d_rgb_photo_anchor(
                parts[0],
                root_v_cpu,
                prefix_steps=p_steps,
                strength=p_str,
                ramp_steps=p_ramp,
                same_scene_verified=p_verified,
            )
            if stats.get("applied"):
                logger.info(
                    "[Root Photo Anchor] mean_dRGB=%+.4f max_d24=%.4f",
                    stats["mean_drgb"],
                    stats["max_d24"],
                )
            else:
                logger.debug("[Root Photo Anchor] Skipped (framing/scene-cut guard or incompatible shape)")
            if multi:
                import comfy.utils

                out = comfy.utils.pack_latents(parts)[0]
            else:
                out = parts[0]
        except Exception as exc:
            logger.warning("[Root Photo Anchor] OUTER_SAMPLE fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, ROOT_PHOTO_ANCHOR_WRAPPER_KEY, _outer_wrapper)
    return cloned
