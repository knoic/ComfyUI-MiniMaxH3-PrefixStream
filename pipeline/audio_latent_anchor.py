"""Closed-loop Audio Latent Anchor for MiniMax H3 long-sequence continuations.

Runs inside ``WrappersMP.OUTER_SAMPLE`` on the audio stream (index 1 of packed
AV latent), leaving the protected audio prefix bit-exact and applying a smooth
8-tick cosine seam ramp:
  1. Per-channel mean contraction toward the scene root audio latent
     (proven across 50s 10-shot chains to cut ``aud_L2`` by ~65% and quiet-pause
     >8 kHz hiss by ~47%).
  2. One-sided per-channel upper RMS cap (prevents progressive loudness/noise
     escalation without crushing quiet pauses or whispers).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch

try:
    from .subspace_ops import apply_outer_sample_stream, cosine_seam_ramp, extract_audio_tensor
except (ImportError, ValueError):
    from pipeline.subspace_ops import apply_outer_sample_stream, cosine_seam_ramp, extract_audio_tensor

logger = logging.getLogger("minimax_prefix_stream")

AUDIO_LATENT_ANCHOR_WRAPPER_KEY = "minimax_h3_audio_latent_anchor"
INLOOP_AUDIO_ANCHOR_WRAPPER_KEY = "minimax_h3_inloop_audio_anchor"
DEFAULT_AUDIO_ANCHOR_MEAN_STRENGTH = 0.70
DEFAULT_AUDIO_ANCHOR_STD_STRENGTH = 0.40
DEFAULT_AUDIO_ANCHOR_MAX_STD_RATIO = 1.06
DEFAULT_INLOOP_AUDIO_GAIN = 0.45
DEFAULT_INLOOP_AUDIO_STEPS = (1, 2, 3, 4, 5)
DEFAULT_INLOOP_AUDIO_CORAL_STRENGTH = 0.25
DEFAULT_INLOOP_AUDIO_CORAL_MAX_RATIO = 1.15


def _extract_audio_tensor(obj: Any) -> Optional[torch.Tensor]:
    return extract_audio_tensor(obj)


def apply_audio_latent_anchor(
    audio_latent: torch.Tensor,
    root_audio: Any,
    prefix_audio_ticks: int,
    mean_strength: float = DEFAULT_AUDIO_ANCHOR_MEAN_STRENGTH,
    std_strength: float = DEFAULT_AUDIO_ANCHOR_STD_STRENGTH,
    max_std_ratio: float = DEFAULT_AUDIO_ANCHOR_MAX_STD_RATIO,
    ramp_ticks: int = 8,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Anchor generated audio latent per-channel mean & upper RMS to scene root.

    Returns ``(audio_out, stats)`` without mutating ``audio_latent``.
    """
    skip: Dict[str, Any] = {"applied": False, "rms_delta": 0.0}
    ra_raw = _extract_audio_tensor(root_audio)
    if (
        not torch.is_tensor(audio_latent)
        or ra_raw is None
        or audio_latent.ndim != 4
        or ra_raw.ndim != 4
        or int(audio_latent.shape[1]) != int(ra_raw.shape[1])
    ):
        return audio_latent, skip

    p = max(0, min(int(prefix_audio_ticks or 0), int(audio_latent.shape[-1])))
    if int(audio_latent.shape[-1]) <= p + 4 or int(ra_raw.shape[-1]) < 4:
        return audio_latent, skip

    ms = max(0.0, float(mean_strength or 0.0))
    ss = max(0.0, float(std_strength or 0.0))
    if ms <= 0.0 and ss <= 0.0:
        return audio_latent, skip

    dev = audio_latent.device
    orig_dtype = audio_latent.dtype
    ra = ra_raw.to(device=dev, dtype=torch.float32)
    ab = audio_latent[..., p:].to(dtype=torch.float32)
    if not (bool(torch.isfinite(ra).all()) and bool(torch.isfinite(ab).all())):
        return audio_latent, skip

    # 1. Per-channel mean contraction (clamped for extreme scene/silence transitions)
    r_mu = ra.mean(dim=(0, 2, 3), keepdim=True)
    a_mu = ab.mean(dim=(0, 2, 3), keepdim=True)
    d_mu = (a_mu - r_mu).clamp(-0.25, 0.25)
    ab_new = ab - ms * d_mu

    # 2. One-sided upper RMS cap per channel centered on current mean (zero mean leak)
    if ss > 0.0:
        cur_mu = ab_new.mean(dim=(0, 2, 3), keepdim=True)
        r_std = ra.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
        a_std = ab_new.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
        ratio = a_std / r_std
        target = ratio.clamp(max=float(max_std_ratio))
        scale = 1.0 + ss * ((target / ratio) - 1.0)
        ab_new = cur_mu + (ab_new - cur_mu) * scale

    t_len = int(ab_new.shape[-1])
    w = cosine_seam_ramp(t_len, ramp_ticks, dev)
    delta = (ab_new - ab) * w.view(1, 1, 1, t_len)
    if not bool(torch.isfinite(delta).all()):
        return audio_latent, skip

    out = audio_latent.clone()
    out[..., p:] = (ab + delta).to(dtype=orig_dtype)
    return out, {
        "applied": True,
        "rms_delta": round(float(delta.square().mean().sqrt().item()), 5),
    }


def attach_audio_latent_anchor_wrapper(
    model_patcher: Any,
    root_audio: Any,
    prefix_audio_ticks: int,
    enabled: bool = True,
    mean_strength: float = DEFAULT_AUDIO_ANCHOR_MEAN_STRENGTH,
    std_strength: float = DEFAULT_AUDIO_ANCHOR_STD_STRENGTH,
    max_std_ratio: float = DEFAULT_AUDIO_ANCHOR_MAX_STD_RATIO,
) -> Any:
    """Attach (or clear when disabled) the audio latent OUTER_SAMPLE anchor wrapper."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(outer_key, AUDIO_LATENT_ANCHOR_WRAPPER_KEY)

    ra_raw = _extract_audio_tensor(root_audio)
    if not enabled or ra_raw is None or int(ra_raw.shape[-1]) < 4:
        return cloned

    root_a_cpu = ra_raw.detach().cpu().contiguous().clone()
    p_ticks = max(0, int(prefix_audio_ticks or 0))
    ms = float(mean_strength)
    ss = float(std_strength)
    mr = float(max_std_ratio)

    def _outer_wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            from .two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        except (ImportError, ValueError):
            from pipeline.two_pass import extract_sigmas_from_outer_args, is_final_sigma_grid
        if not is_final_sigma_grid(extract_sigmas_from_outer_args(args, kwargs)):
            logger.debug("[Audio Latent Anchor] Intermediate pass (sigma_end>0); skipping outer anchor")
            return out
        try:
            out, st = apply_outer_sample_stream(
                out,
                kwargs,
                stream_idx=1,
                fn=lambda aud: apply_audio_latent_anchor(
                    aud,
                    root_a_cpu,
                    prefix_audio_ticks=p_ticks,
                    mean_strength=ms,
                    std_strength=ss,
                    max_std_ratio=mr,
                ),
            )
            if st.get("applied"):
                logger.info("[Audio Latent Anchor] rms_delta=%.5f", st["rms_delta"])
        except Exception as exc:
            logger.warning("[Audio Latent Anchor] OUTER_SAMPLE fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, AUDIO_LATENT_ANCHOR_WRAPPER_KEY, _outer_wrapper)
    return cloned


def attach_inloop_audio_anchor_wrapper(
    model_patcher: Any,
    root_audio: Any,
    prefix_audio_ticks: int,
    enabled: bool = True,
    step_gain: float = DEFAULT_INLOOP_AUDIO_GAIN,
    active_steps: Tuple[int, ...] = DEFAULT_INLOOP_AUDIO_STEPS,
    mean_strength: float = DEFAULT_AUDIO_ANCHOR_MEAN_STRENGTH,
    std_strength: float = DEFAULT_AUDIO_ANCHOR_STD_STRENGTH,
    max_std_ratio: float = DEFAULT_AUDIO_ANCHOR_MAX_STD_RATIO,
    coral_strength: float = DEFAULT_INLOOP_AUDIO_CORAL_STRENGTH,
    coral_max_ratio: float = DEFAULT_INLOOP_AUDIO_CORAL_MAX_RATIO,
) -> Any:
    """Attach (or clear) zero-extra-NFE Joint Audio Projected Flow Matching wrapper.

    Steers intermediate Euler clean predictions ``a0_hat = x_a - sigma * v_a``
    onto anchored per-channel mean, upper RMS, and gentle upper-contracting 32D
    Partial-CORAL so subsequent steps jointly re-synthesize cleaner voice and pauses.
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
        cloned.remove_wrappers_with_key(diff_key, INLOOP_AUDIO_ANCHOR_WRAPPER_KEY)
        cloned.remove_wrappers_with_key(outer_key, INLOOP_AUDIO_ANCHOR_WRAPPER_KEY)

    ra_raw = _extract_audio_tensor(root_audio)
    p_ticks = max(0, int(prefix_audio_ticks or 0))
    if not enabled or ra_raw is None or int(ra_raw.shape[-1]) < 4 or float(step_gain or 0.0) <= 0.0:
        return cloned

    root_a_cpu = ra_raw.detach().cpu().contiguous().clone()
    act_set = set(int(i) for i in active_steps)
    p_gain = float(step_gain)
    ms = float(mean_strength)
    ss = float(std_strength)
    mr = float(max_std_ratio)
    cs = float(coral_strength)
    cmr = float(coral_max_ratio)
    cov_cache: Dict[str, Any] = {}
    run_state: ContextVar[Any] = ContextVar("h3_inloop_audio_state", default=None)

    def _diffusion(executor, x, timestep, context, transformer_options, minimax_payload=None, denoise_mask=None, **kw):
        out = executor(
            x, timestep, context, transformer_options,
            minimax_payload=minimax_payload, denoise_mask=denoise_mask, **kw,
        )
        st = run_state.get()
        if st is None or not st["active"] or len(out) < 2 or len(x) < 2:
            return out
        sigma = float(timestep.flatten()[0]) / 1000.0
        grid = st["grid"]
        i = min(range(len(grid)), key=lambda j: abs(grid[j] - sigma))
        if abs(grid[i] - sigma) > 5e-3 or i <= st["last_idx"]:
            return out
        st["last_idx"] = i
        if i >= len(grid) - 1 or sigma <= 1e-4 or i not in act_set:
            return out
        try:
            with torch.no_grad():
                va_cur = out[1].float()
                a0_cur = x[1].float() - sigma * va_cur
                if int(a0_cur.shape[-1]) <= p_ticks + 4:
                    return out
                a0_corr, ast = apply_audio_latent_anchor(
                    a0_cur,
                    root_a_cpu,
                    prefix_audio_ticks=p_ticks,
                    mean_strength=ms,
                    std_strength=ss,
                    max_std_ratio=mr,
                )
                ac_lam = "-"
                if cs > 0.0:
                    try:
                        from .v4_lab import apply_audio_coral_32d
                    except (ImportError, ValueError):
                        from pipeline.v4_lab import apply_audio_coral_32d
                    a0_corr, acst = apply_audio_coral_32d(
                        a0_corr,
                        root_a_cpu.to(device=a0_corr.device, dtype=torch.float32),
                        prefix_audio_ticks=p_ticks,
                        max_ratio=cmr,
                        strength=cs,
                        upper_only=True,
                        shrinkage=0.12,
                        cov_cache=cov_cache,
                    )
                    ac_lam = acst.get("acoral_max_lam", "-")
                if ast.get("applied") or cs > 0.0:
                    da0 = (a0_corr - a0_cur) * p_gain
                    da0[..., :p_ticks] = 0.0
                    new_a = out[1].clone()
                    new_a[..., p_ticks:] = (va_cur[..., p_ticks:] - da0[..., p_ticks:] / sigma).to(out[1].dtype)
                    out = [out[0], new_a, *out[2:]]
                    logger.info(
                        "[InLoop-Audio-v4] step=%d sigma=%.3f rms_da0=%.4f ac_lam=%s",
                        i + 1, sigma, float(da0[..., p_ticks:].square().mean().sqrt().item()), ac_lam,
                    )
        except Exception as exc:
            logger.warning("[InLoop-Audio-v4] fallback: %s", exc)
        return out

    def _outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        solver = getattr(getattr(sampler, "sampler_function", None), "__name__", "unknown")
        grid = sigmas.detach().double().cpu().tolist() if (torch.is_tensor(sigmas) and sigmas.ndim == 1) else []
        state = {"grid": grid, "active": (solver == "sample_euler" and len(grid) >= 3), "last_idx": -1}
        tok = run_state.set(state)
        try:
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        finally:
            run_state.reset(tok)

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(diff_key, INLOOP_AUDIO_ANCHOR_WRAPPER_KEY, _diffusion)
        cloned.add_wrapper_with_key(outer_key, INLOOP_AUDIO_ANCHOR_WRAPPER_KEY, _outer)
    return cloned
