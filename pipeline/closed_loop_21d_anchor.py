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
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .anchor_sink import _H3_LATENT_RGB_FACTORS
except (ImportError, ValueError):
    from pipeline.anchor_sink import _H3_LATENT_RGB_FACTORS

logger = logging.getLogger("minimax_prefix_stream")

CLOSED_LOOP_21D_WRAPPER_KEY = "minimax_h3_closed_loop_21d_anchor"
DEFAULT_CL21D_MEAN_STRENGTH = 1.0
DEFAULT_CL21D_MEAN_CLAMP = 0.14
DEFAULT_CL21D_COV_STRENGTH = 0.80
DEFAULT_CL21D_COV_KEEP_TOP_K = 6
DEFAULT_CL21D_COV_MAX_RATIO = 1.04
DEFAULT_CL21D_SPEC_STRENGTH = 0.45
DEFAULT_CL21D_RAMP_STEPS = 4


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


def _get_21d_operators() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return CPU float32 ``(p21 [24,24], b21 [24,21], f_mat [24,3])``."""
    f_mat = _H3_LATENT_RGB_FACTORS.detach().float().cpu()
    u_rgb, _ = torch.linalg.qr(f_mat)
    p21 = torch.eye(24, dtype=torch.float32) - u_rgb @ u_rgb.T
    evals, evecs = torch.linalg.eigh(p21)
    b21 = evecs[:, evals > 0.5].contiguous()
    return p21, b21, f_mat


def _phase_means_21(x: torch.Tensor, offset: int, p21: torch.Tensor) -> torch.Tensor:
    vals = x.float().mean((-2, -1)).transpose(1, 2)  # [1, T, 24]
    n = int(vals.shape[1]) // 5
    if n < 1:
        return torch.zeros((1, 5, 24), device=x.device, dtype=torch.float32)
    cycles = vals[:, : 5 * n].reshape(vals.shape[0], n, 5, 24).roll(offset, 2)
    center = cycles.median(1, keepdim=True).values
    dist = (cycles - center).square().mean(-1, keepdim=True).sqrt()
    w = (0.15 / dist.clamp_min(1e-6)).clamp_max(1.0) if n > 2 else torch.ones_like(dist)
    return ((cycles * w).sum(1) / w.sum(1)) @ p21.to(vals)


def _split_3band(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, c, t, h, w = x.shape
    z = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    s3 = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    s7 = F.avg_pool2d(F.pad(z, (3, 3, 3, 3), mode="replicate"), 7, 1)
    lf = s7 - s7.mean(dim=(-2, -1), keepdim=True)
    mid = s3 - s7
    hf = z - s3
    return (
        lf.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
        mid.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
        hf.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
    )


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
    r_clean = r_raw[:, :, : max(5, r_t - 5)].to(device=dev, dtype=torch.float32)
    v_body = video_latent[:, :, p_steps:].to(dtype=torch.float32)
    if not (bool(torch.isfinite(r_clean).all()) and bool(torch.isfinite(v_body).all())):
        return video_latent, skip_stats

    p21, b21, f_mat = _get_21d_operators()
    p21 = p21.to(dev)
    b21 = b21.to(dev)
    f_mat = f_mat.to(dev)

    # 3D-RGB scene-cut guard
    r_rgb = torch.einsum("bdthw,dc->bcthw", r_clean, f_mat)
    v_rgb = torch.einsum("bdthw,dc->bcthw", v_body, f_mat)
    luma_gap = float((v_rgb.median() - r_rgb.median()).abs().item())
    guard = 1.0 if luma_gap <= 0.35 else max(0.0, 1.0 - (luma_gap - 0.35) / 0.25)
    if guard <= 1e-4:
        return video_latent, {"applied": False, "reason": "luma_gap", "luma_gap": round(luma_gap, 4)}

    delta_21 = torch.zeros_like(v_body)
    stats: Dict[str, Any] = {"applied": True, "luma_gap": round(luma_gap, 4)}
    m_guard = 1.0

    # 1. Exact phase-aligned 21D mean contraction with framing-change guard and per-channel clamp
    if mean_s > 0.0:
        mu_r = _phase_means_21(r_clean, 0, p21)
        mu_v = _phase_means_21(v_body, p_steps % 5, p21)
        d = mu_v - mu_r  # [1, 5, 24]
        d_rms = float(d.square().mean().sqrt().item())
        m_guard = 1.0 if (same_scene_verified or d_rms <= 0.18) else max(0.0, 1.0 - (d_rms - 0.18) / 0.20)
        clamp_val = max(0.0, float(mean_clamp))
        d_eff = d.clamp(-clamp_val, clamp_val) if clamp_val > 0.0 else d
        idx = torch.arange(body_t, device=dev)
        shift = (d_eff * mean_s * guard * m_guard)[:, (idx + p_steps) % 5].transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
        delta_21 = delta_21 - shift
        stats["mean_d_rms"] = round(d_rms, 5)
        stats["mean_guard"] = round(m_guard, 3)

    # 2. One-sided minor-eigenvector diagonal variance cap on root 21D covariance basis
    if cov_s > 0.0:
        work = v_body + delta_21
        keep_top_k = max(0, min(21, int(cov_keep_top_k)))
        if keep_top_k < 21:
            r_21 = torch.einsum("bdthw,dk->bkthw", r_clean, b21)  # [1, 21, Tr, H, W]
            w_21 = torch.einsum("bdthw,dk->bkthw", work, b21)     # [1, 21, Tb, H, W]
            r_flat = r_21[0].permute(1, 2, 3, 0).reshape(-1, 21)
            r_flat = r_flat - r_flat.mean(0, keepdim=True)
            cov_r = (r_flat.T @ r_flat) / max(1, r_flat.shape[0] - 1)
            ev_r, evec_r = torch.linalg.eigh(cov_r)
            order = torch.argsort(ev_r, descending=True)
            ev_r = ev_r[order].clamp_min(1e-6)
            evec_r = evec_r[:, order]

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
            scale_dir = 1.0 + cov_s * guard * c_guard * (scale_dir - 1.0)

            dz_rot = z_rot * (scale_dir - 1.0)
            dw_21 = dz_rot @ evec_r.T
            dw_5d = dw_21.reshape(body_t, int(v_body.shape[3]), int(v_body.shape[4]), 21).permute(3, 0, 1, 2).unsqueeze(0)
            dw_24 = torch.einsum("bkthw,dk->bdthw", dw_5d, b21)
            delta_21 = delta_21 + dw_24
            stats["cov_max_ratio"] = round(r_max_min, 4)
            stats["cov_min_ratio"] = round(float(ratio[keep_top_k:].min().item()), 4)
            stats["cov_guard"] = round(c_guard, 3)

    # 3. Three-band spatial spectral anchor inside 21D subspace
    if spec_s > 0.0:
        work = v_body + delta_21
        r21 = torch.einsum("bdthw,dc->bcthw", r_clean, p21)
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

    # Cosine seam ramp across the start of the generated body
    ramp_n = min(max(1, int(ramp_steps)), body_t)
    u = torch.linspace(0.0, 1.0, steps=ramp_n + 1, device=dev, dtype=torch.float32)[1:]
    w_r = 0.5 * (1.0 - torch.cos(math.pi * u))
    if body_t > ramp_n:
        w_r = torch.cat([w_r, torch.ones(body_t - ramp_n, device=dev, dtype=torch.float32)], dim=0)
    delta_21 = delta_21 * w_r.view(1, 1, body_t, 1, 1)

    # Final projection guarantees zero leakage into the 3D linear RGB subspace
    delta_21 = torch.einsum("bdthw,dc->bcthw", delta_21, p21)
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
    p_steps = max(0, int(prefix_steps or 0))
    p_mean_s = float(mean_strength)
    p_mean_c = float(mean_clamp)
    p_cov_s = float(cov_strength)
    p_cov_k = int(cov_keep_top_k)
    p_cov_r = float(cov_max_ratio)
    p_spec_s = float(spec_strength)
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
            parts[0], stats = apply_closed_loop_21d_anchor(
                parts[0],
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
            )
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
            if multi:
                import comfy.utils

                out = comfy.utils.pack_latents(parts)[0]
            else:
                out = parts[0]
        except Exception as exc:
            logger.warning("[ClosedLoop21D] OUTER_SAMPLE fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, CLOSED_LOOP_21D_WRAPPER_KEY, _outer_wrapper)
    return cloned
