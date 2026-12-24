"""In-loop 21D universal drift and 3-band spatial spectral root anchor.

Operates strictly inside the 21D subspace orthogonal to the measured 3D linear RGB
basis of ``minimax_h3_video_vae_fp16`` (``_H3_LATENT_RGB_FACTORS``), leaving 3D RGB
exposure/color untouched (handled separately by ``root_photo_anchor``) and keeping
the protected prefix bit-exact.

Two components run on verified middle-late monotonic Euler steps:
1. Phase-wise (0..4) 21D mean drift subtraction with cosine/coarse-motion gating
   (scene-cut safe) and bounded per-phase RMS correction.
2. Three-band spatial spectral equalization (LF / MID / HF) in the 21D subspace:
   one-sided caps ch 14..23 LF inflation while restoring mild ch 0..13 LF, MID
   (facial contour) and HF (eye/skin detail) collapse toward the clean scene root.
"""

import logging
from contextvars import ContextVar
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .anchor_sink import _H3_LATENT_RGB_FACTORS
    from .refresh_auto import sigma_plan
except (ImportError, ValueError):
    from pipeline.anchor_sink import _H3_LATENT_RGB_FACTORS
    from pipeline.refresh_auto import sigma_plan

logger = logging.getLogger("minimax_prefix_stream")

UNI21D_WRAPPER_KEY = "minimax_h3_uni21d_spectral_anchor"
DEFAULT_UNI21D_GAIN = 0.75
DEFAULT_UNI21D_DEADZONE = 0.008
DEFAULT_UNI21D_MAX_RMS = 0.22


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


def _phase_means_21(x: torch.Tensor, offset: int, p21: torch.Tensor) -> torch.Tensor:
    values = x.float().mean((-2, -1)).transpose(1, 2)  # [B, T, 24]
    n = int(values.shape[1]) // 5
    cycles = values[:, : 5 * n].reshape(values.shape[0], n, 5, 24).roll(offset, 2)
    center = cycles.median(1, keepdim=True).values
    distance = (cycles - center).square().mean(-1, keepdim=True).sqrt()
    weight = (0.15 / distance.clamp_min(1e-6)).clamp_max(1.0) if n > 2 else torch.ones_like(distance)
    return ((cycles * weight).sum(1) / weight.sum(1)) @ p21.to(values)


def _split_3band(x21_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # [B, 24, T, H, W] -> lf (mean-removed), mid, hf each [B, 24, T, H, W]
    b, c, t, h, w = x21_5d.shape
    x = x21_5d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    s3 = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    s7 = F.avg_pool2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), 7, 1)
    lf = s7 - s7.mean(dim=(-2, -1), keepdim=True)
    mid = s3 - s7
    hf = x - s3
    return (
        lf.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
        mid.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
        hf.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4),
    )


def compute_uni21d_baseline(root_video: Any) -> Optional[Dict[str, torch.Tensor]]:
    """Precompute CPU float32 21D phase-mean and 3-band spectral baselines from scene root."""
    r_raw = _extract_video_tensor(root_video)
    if r_raw is None or r_raw.ndim != 5 or tuple(r_raw.shape[:2]) != (1, 24) or int(r_raw.shape[2]) < 5:
        return None
    r_t = int(r_raw.shape[2])
    r_clean = r_raw[:, :, : max(5, r_t - 5)].detach().float().cpu().contiguous()
    if not bool(torch.isfinite(r_clean).all()):
        return None

    u_rgb, _ = torch.linalg.qr(_H3_LATENT_RGB_FACTORS.detach().float().cpu())
    p21 = torch.eye(24, dtype=torch.float32) - u_rgb @ u_rgb.T
    mu_r = _phase_means_21(r_clean, 0, p21)
    r21 = torch.einsum("cd,bdthw->bcthw", p21, r_clean)
    r_lf, r_mid, r_hf = _split_3band(r21)
    return {
        "p21": p21,
        "mu_r": mu_r,
        "r_lf": r_lf.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4),
        "r_mid": r_mid.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4),
        "r_hf": r_hf.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4),
        "shape_hw": torch.tensor([int(r_clean.shape[3]), int(r_clean.shape[4])], dtype=torch.long),
    }


def compute_uni21d_step_correction(
    x0_body: torch.Tensor,
    baseline: Dict[str, torch.Tensor],
    prefix_steps: int,
    prev_state: Optional[Tuple[torch.Tensor, torch.Tensor]],
    gain: float = DEFAULT_UNI21D_GAIN,
    step_weight: float = 1.0,
    same_scene_verified: bool = False,
) -> Tuple[Optional[torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Dict[str, Any]]:
    """Compute one step's 21D orthogonal x0 correction delta (v_new = v - delta_x0 / sigma)."""
    skip_stats: Dict[str, Any] = {"applied": False, "phases": 0, "mean_rms": 0.0, "spec_rms": 0.0}
    if x0_body.ndim != 5 or int(x0_body.shape[1]) != 24 or int(x0_body.shape[2]) < 5:
        dummy = torch.zeros(1, device=x0_body.device)
        return None, (dummy, dummy), skip_stats

    dev = x0_body.device
    x0_f = x0_body.float()
    p21 = baseline["p21"].to(dev)
    mu_r = baseline["mu_r"].to(dev)
    p_steps = int(prefix_steps)

    d = _phase_means_21(x0_f, p_steps % 5, p21) - mu_r
    coarse = F.adaptive_avg_pool3d(x0_f, (3, 4, 4))

    is_consec = prev_state is not None and prev_state[0].shape == d.shape and prev_state[1].shape == coarse.shape
    if is_consec:
        prev_d, prev_coarse = prev_state
        cos = F.cosine_similarity(d, prev_d, dim=-1)
        diff = (coarse - prev_coarse).square().flatten(1).mean(1)
        relative = diff / coarse.square().flatten(1).mean(1).clamp_min(1e-6)
        gate = (cos >= 0.65) & (relative[:, None] < 0.30) & torch.isfinite(d).all(-1)
    else:
        gate = torch.zeros_like(d[..., 0], dtype=torch.bool)

    new_prev = (d.detach(), coarse.detach())
    d_rms = float(d.square().mean().sqrt().item())
    scene_guard = 1.0 if (same_scene_verified or d_rms <= 0.18) else max(0.0, 1.0 - (d_rms - 0.18) / 0.20)
    eff_gain = float(gain) * scene_guard
    w = float(step_weight) * scene_guard
    if not is_consec or eff_gain <= 0.0 or w <= 0.0 or not bool(gate.any()):
        return None, new_prev, skip_stats

    rms = d.square().mean(-1, keepdim=True).sqrt()
    scale_m = (eff_gain * (rms - DEFAULT_UNI21D_DEADZONE).clamp_min(0.0)).clamp_max(
        DEFAULT_UNI21D_MAX_RMS
    ) / rms.clamp_min(1e-6)
    change = torch.where(gate.unsqueeze(-1), d * scale_m, torch.zeros_like(d))

    t_body = int(x0_f.shape[2])
    idx = torch.arange(t_body, device=dev)
    ramp = ((idx + 1).float() / 5.0).clamp(0.25, 1.0).view(1, 1, t_body, 1, 1)
    mean_shift = change[:, (idx + p_steps) % 5].transpose(1, 2).unsqueeze(-1).unsqueeze(-1)

    x0_21 = torch.einsum("cd,bdthw->bcthw", p21, x0_f)
    lf, mid, hf = _split_3band(x0_21)
    v_lf = lf.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4)
    v_mid = mid.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4)
    v_hf = hf.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-4)
    r_lf = baseline["r_lf"].to(dev)
    r_mid = baseline["r_mid"].to(dev)
    r_hf = baseline["r_hf"].to(dev)

    lf_s = torch.ones(24, device=dev, dtype=torch.float32)
    lf_s[:14] = 1.0 + 0.30 * ((r_lf[:14] / v_lf[:14]).clamp(0.96, 1.06) - 1.0)
    lf_s[14:] = 1.0 + 0.50 * ((r_lf[14:] / v_lf[14:]).clamp(0.85, 1.00) - 1.0)
    mid_s = 1.0 + 0.45 * ((r_mid / v_mid).clamp(0.95, 1.15) - 1.0)
    hf_s = 1.0 + 0.35 * ((r_hf / v_hf).clamp(0.95, 1.12) - 1.0)
    delta_spec = (
        (lf_s - 1.0).view(1, 24, 1, 1, 1) * lf
        + (mid_s - 1.0).view(1, 24, 1, 1, 1) * mid
        + (hf_s - 1.0).view(1, 24, 1, 1, 1) * hf
    )
    delta_spec_21 = torch.einsum("cd,bdthw->bcthw", p21, delta_spec)

    delta_x0 = (-mean_shift + delta_spec_21) * ramp * w
    if not bool(torch.isfinite(delta_x0).all()):
        return None, new_prev, skip_stats

    stats = {
        "applied": True,
        "phases": int(gate.sum().item()),
        "mean_rms": float((mean_shift * ramp * w).square().mean().sqrt().item()),
        "spec_rms": float((delta_spec_21 * ramp * w).square().mean().sqrt().item()),
    }
    return delta_x0, new_prev, stats


def attach_uni21d_spectral_anchor_wrapper(
    model_patcher: Any,
    root_video: Any,
    prefix_steps: int,
    gain: float = DEFAULT_UNI21D_GAIN,
    same_scene_verified: bool = False,
) -> Any:
    """Attach (or clear when disabled) the Uni21D + 3-band spectral DIFFUSION/OUTER wrappers."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        diff_key = WrappersMP.DIFFUSION_MODEL
        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        diff_key = "diffusion_model"
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(diff_key, UNI21D_WRAPPER_KEY)
        cloned.remove_wrappers_with_key(outer_key, UNI21D_WRAPPER_KEY)

    p_steps = max(0, int(prefix_steps or 0))
    eff_gain = float(gain or 0.0)
    if root_video is None or eff_gain <= 0.0 or p_steps <= 0:
        return cloned

    baseline = compute_uni21d_baseline(root_video)
    if baseline is None:
        return cloned

    expected_hw = tuple(baseline["shape_hw"].tolist())
    run_state: ContextVar[Any] = ContextVar("h3_uni21d_run_state", default=None)

    def _diffusion(
        executor,
        x,
        timestep,
        context,
        transformer_options,
        minimax_payload=None,
        denoise_mask=None,
        **kw,
    ):
        st = run_state.get()
        if st is None or st["warned"]:
            return executor(
                x,
                timestep,
                context,
                transformer_options,
                minimax_payload=minimax_payload,
                denoise_mask=denoise_mask,
                **kw,
            )

        if (
            not isinstance(x, (list, tuple))
            or x[0].ndim != 5
            or tuple(x[0].shape[:2]) != (1, 24)
            or tuple(x[0].shape[3:]) != expected_hw
            or int(x[0].shape[2]) < p_steps + 5
            or denoise_mask is None
            or not bool((denoise_mask[:, :, :p_steps] == 0).all() & (denoise_mask[:, :, p_steps:] == 1).all())
        ):
            st["warned"] = True
            logger.warning("[Uni21D Spec] Nonstandard layout or mask; bypassing prediction correction")
            return executor(
                x,
                timestep,
                context,
                transformer_options,
                minimax_payload=minimax_payload,
                denoise_mask=denoise_mask,
                **kw,
            )

        out = executor(
            x,
            timestep,
            context,
            transformer_options,
            minimax_payload=minimax_payload,
            denoise_mask=denoise_mask,
            **kw,
        )

        if not st["correct"]:
            return out

        sigma = float(timestep.flatten()[0]) / 1000.0
        n = len(st["weights"])
        i = min(range(n), key=lambda j: abs(st["grid"][j] - sigma))
        if i != st["last_idx"] + 1 or abs(st["grid"][i] - sigma) > 1e-4:
            st["correct"] = False
            logger.warning("[Uni21D Spec] Extra or off-grid call; bypassing further corrections")
            return out
        st["last_idx"] = i
        if i >= n - 1 or sigma <= 1e-4:
            return out

        try:
            with torch.no_grad():
                v_body = out[0][:, :, p_steps:].float()
                x0_body = x[0][:, :, p_steps:].float() - sigma * v_body
                delta_x0, new_prev, stats = compute_uni21d_step_correction(
                    x0_body,
                    baseline,
                    prefix_steps=p_steps,
                    prev_state=st["prev"],
                    gain=eff_gain,
                    step_weight=st["weights"][i],
                    same_scene_verified=bool(same_scene_verified),
                )
                st["prev"] = new_prev
                if delta_x0 is not None:
                    new_v = out[0].clone()
                    new_v[:, :, p_steps:] = (v_body - delta_x0 / sigma).to(out[0].dtype)
                    out = [new_v, *out[1:]]
                    logger.info(
                        "[Uni21D Spec] step=%d sigma=%.4f phases=%d mean_rms=%.4f spec_rms=%.4f",
                        i + 1,
                        sigma,
                        stats["phases"],
                        stats["mean_rms"],
                        stats["spec_rms"],
                    )
        except Exception as exc:
            st["correct"] = False
            logger.warning("[Uni21D Spec] Correction fallback: %s", exc)
        return out

    def _outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        shapes = kwargs.get("latent_shapes")
        solver = getattr(getattr(sampler, "sampler_function", None), "__name__", "unknown")
        plan = sigma_plan(sigmas) if (torch.is_tensor(sigmas) and sigmas.ndim == 1) else None
        if not shapes or len(shapes) < 1 or len(shapes[0]) != 5 or plan is None:
            logger.debug("[Uni21D Spec] Unsupported layout or sigma grid; bypassing")
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)

        _, weights = plan
        can_correct = solver == "sample_euler" and any(w > 0.0 for w in weights)
        if not can_correct:
            logger.info("[Uni21D Spec] solver=%s; prediction correction bypassed", solver)

        orig_prefix = None
        if can_correct:
            try:
                import comfy.utils

                orig_prefix = comfy.utils.unpack_latents(latent_image, shapes)[0][:, :, :p_steps].clone()
            except Exception:
                orig_prefix = None

        state = {
            "grid": sigmas.detach().double().cpu().tolist(),
            "weights": weights,
            "correct": can_correct,
            "prev": None,
            "last_idx": -1,
            "warned": False,
        }
        token = run_state.set(state)
        try:
            result = executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        finally:
            run_state.reset(token)

        if orig_prefix is not None and not state["warned"]:
            try:
                import comfy.utils

                parts = list(comfy.utils.unpack_latents(result, shapes))
                parts[0] = parts[0].clone()
                parts[0][:, :, :p_steps] = orig_prefix.to(parts[0])
                result = comfy.utils.pack_latents(parts)[0]
            except Exception as exc:
                logger.warning("[Uni21D Spec] Prefix restore fallback: %s", exc)
        return result

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(diff_key, UNI21D_WRAPPER_KEY, _diffusion)
        cloned.add_wrapper_with_key(outer_key, UNI21D_WRAPPER_KEY, _outer)
    return cloned
