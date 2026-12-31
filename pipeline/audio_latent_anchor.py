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


def _time_shift_sigma(sigma: float, from_shift: float, to_shift: float) -> float:
    """Closed-form schedule mapping matching ``comfy/ldm/minimax/model.py``."""
    s = float(sigma)
    fv = float(from_shift)
    tv = float(to_shift)
    denom_base = fv + s * (1.0 - fv)
    if abs(denom_base) <= 1e-12:
        return s
    base = s / denom_base
    denom_out = 1.0 + (tv - 1.0) * base
    if abs(denom_out) <= 1e-12:
        return s
    return tv * base / denom_out


def _resolve_audio_sigma(
    sigma_v: float,
    transformer_options: Any,
    minimax_payload: Any,
    model_patcher: Any = None,
) -> float:
    """Resolve the audio stream's own sigma from the video sigma and model shift config."""
    t_opts = transformer_options if isinstance(transformer_options, dict) else {}
    payload = minimax_payload if isinstance(minimax_payload, dict) else {}
    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    default_sv = float(getattr(dm, "sigma_shift_video", 12.0)) if dm is not None else 12.0
    default_sa = float(getattr(dm, "sigma_shift_audio", 3.0)) if dm is not None else 3.0
    has_opt_sv = "minimax_h3_sigma_shift_video" in t_opts
    has_opt_sa = "minimax_h3_sigma_shift_audio" in t_opts
    shift_v = float(t_opts.get("minimax_h3_sigma_shift_video", default_sv))
    shift_a = float(t_opts.get("minimax_h3_sigma_shift_audio", default_sa))
    if "audio_scale" in payload:
        scale = float(payload.get("audio_scale", 1.0))
        if abs(scale - 1.0) <= 1e-6:
            return float(sigma_v)
        if dm is None and not has_opt_sv and not has_opt_sa and scale > 0.0:
            return _time_shift_sigma(sigma_v, scale, 1.0)
        return _time_shift_sigma(sigma_v, shift_v, shift_a)
    if has_opt_sv or has_opt_sa:
        return _time_shift_sigma(sigma_v, shift_v, shift_a)
    return float(sigma_v)


def _zero_masked_audio_delta(da0: torch.Tensor, p_ticks: int, audio_denoise_mask: Any) -> torch.Tensor:
    """Zero ``da0`` on locked prefix ticks and any masked/feathered audio positions."""
    da0[..., :p_ticks] = 0.0
    if torch.is_tensor(audio_denoise_mask):
        mask = audio_denoise_mask.to(device=da0.device, dtype=torch.float32)
        while mask.ndim < da0.ndim:
            mask = mask.unsqueeze(0)
        try:
            mask_b = mask.expand_as(da0)
            da0 = torch.where(mask_b >= 0.999, da0, torch.zeros_like(da0))
        except RuntimeError:
            pass
    return da0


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
        sigma_v = float(timestep.flatten()[0]) / 1000.0
        grid = st["grid"]
        i = min(range(len(grid)), key=lambda j: abs(grid[j] - sigma_v))
        if abs(grid[i] - sigma_v) > 5e-3 or i <= st["last_idx"]:
            return out
        st["last_idx"] = i
        if i >= len(grid) - 1 or sigma_v <= 1e-4 or i not in act_set:
            return out
        sigma_a = _resolve_audio_sigma(sigma_v, transformer_options, minimax_payload, cloned)
        if sigma_a <= 1e-4:
            return out
        try:
            with torch.no_grad():
                va_cur = out[1].float()
                a0_cur = x[1].float() - sigma_a * va_cur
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
                    da0 = _zero_masked_audio_delta((a0_corr - a0_cur) * p_gain, p_ticks, kw.get("audio_denoise_mask"))
                    new_a = out[1].clone()
                    new_a[..., p_ticks:] = (va_cur[..., p_ticks:] - da0[..., p_ticks:] / sigma_a).to(out[1].dtype)
                    out = [out[0], new_a, *out[2:]]
                    logger.info(
                        "[InLoop-Audio-v4] step=%d sigma_v=%.3f sigma_a=%.3f rms_da0=%.4f ac_lam=%s",
                        i + 1, sigma_v, sigma_a, float(da0[..., p_ticks:].square().mean().sqrt().item()), ac_lam,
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


SPEECH_SAFE_AUDIO_WRAPPER_KEY = "minimax_h3_speech_safe_audio_stabilizer"
DEFAULT_SS_AUD_DC_DEADZONE = 0.04
DEFAULT_SS_AUD_DC_STRENGTH = 0.45
DEFAULT_SS_AUD_DC_CLAMP = 0.14
DEFAULT_SS_AUD_CORR_TOL = 1.16
DEFAULT_SS_AUD_CORR_STRENGTH = 0.25
DEFAULT_SS_AUD_CH_STD_TOL = 1.08
DEFAULT_SS_AUD_CH_STD_STRENGTH = 0.45
DEFAULT_SS_AUD_CH_STD_MIN_GAIN = 0.80
DEFAULT_SS_AUD_QUIET_D2_TOL = 1.05
DEFAULT_SS_AUD_QUIET_D2_STRENGTH = 0.45
DEFAULT_SS_AUD_QUIET_RMS_TOL = 1.05
DEFAULT_SS_AUD_QUIET_RMS_STRENGTH = 0.35


def apply_speech_safe_audio_stabilizer(
    audio_latent: torch.Tensor,
    root_audio: Any,
    prefix_audio_ticks: int,
    dc_deadzone: float = DEFAULT_SS_AUD_DC_DEADZONE,
    dc_strength: float = DEFAULT_SS_AUD_DC_STRENGTH,
    dc_clamp: float = DEFAULT_SS_AUD_DC_CLAMP,
    corr_tol: float = DEFAULT_SS_AUD_CORR_TOL,
    corr_strength: float = DEFAULT_SS_AUD_CORR_STRENGTH,
    ch_std_tol: float = DEFAULT_SS_AUD_CH_STD_TOL,
    ch_std_strength: float = DEFAULT_SS_AUD_CH_STD_STRENGTH,
    ch_std_min_gain: float = DEFAULT_SS_AUD_CH_STD_MIN_GAIN,
    quiet_d2_tol: float = DEFAULT_SS_AUD_QUIET_D2_TOL,
    quiet_d2_strength: float = DEFAULT_SS_AUD_QUIET_D2_STRENGTH,
    quiet_rms_tol: float = DEFAULT_SS_AUD_QUIET_RMS_TOL,
    quiet_rms_strength: float = DEFAULT_SS_AUD_QUIET_RMS_STRENGTH,
    ramp_ticks: int = 8,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Speech-preserving 32D audio latent drift & quiet-tick roughness stabilizer.

    Designed to coexist cleanly with native ``Ref2A`` without introducing v2.8's
    unconditional-std speech harshness:
      1. Deadzoned per-channel DC mean contraction (stops BigVGAN asymmetry drift).
      2. Quiet-tick-only upper RMS + temporal HF roughness (``d2``) damping on
         low-energy pause ticks (``<= q30``); active speech (``>= q45``) stays
         untouched by the quiet-tick branch.
      3. Gentle deadzoned upper-only 32D correlation-eigenvalue cap (stops
         ``aCorr`` 0.67-0.80 manifold drift while preserving vocal dynamics).
      4. Prefix ticks remain bit-exact with a smooth cosine seam ramp.
    """
    skip: Dict[str, Any] = {"ss_aud_applied": False}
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
    if int(audio_latent.shape[-1]) <= p + 8 or int(ra_raw.shape[-1]) < 8:
        return audio_latent, skip

    dev = audio_latent.device
    orig_dtype = audio_latent.dtype
    ra = ra_raw.to(device=dev, dtype=torch.float32)
    ab = audio_latent[..., p:].to(dtype=torch.float32)
    if not (bool(torch.isfinite(ra).all()) and bool(torch.isfinite(ab).all())):
        return audio_latent, skip

    c_dim = int(ab.shape[1])
    t_len = int(ab.shape[-1])
    delta = torch.zeros_like(ab)
    stats: Dict[str, Any] = {"ss_aud_applied": False}

    # 1. Deadzoned per-channel DC mean drift anchor
    if float(dc_strength) > 0.0:
        r_mu = ra.mean(dim=(0, 2, 3), keepdim=True)
        a_mu = ab.mean(dim=(0, 2, 3), keepdim=True)
        d_mu = a_mu - r_mu
        dz = max(0.0, float(dc_deadzone))
        excess = torch.sign(d_mu) * (d_mu.abs() - dz).clamp_min(0.0)
        shift = (float(dc_strength) * excess).clamp(-float(dc_clamp), float(dc_clamp))
        if float(shift.abs().max().item()) > 1e-5:
            delta = delta - shift
            stats["ss_aud_dc_max"] = round(float(shift.abs().max().item()), 4)
            stats["ss_aud_applied"] = True

    cur = ab + delta

    # 2. Gentle deadzoned upper-only 32D correlation-eigenvalue cap (zero mean shift)
    if float(corr_strength) > 0.0:
        rf = ra[0].reshape(c_dim, -1).T  # [Nr, C]
        af = cur[0].reshape(c_dim, -1).T  # [Nb, C]
        if rf.shape[0] >= c_dim * 2 and af.shape[0] >= c_dim * 2:
            eye_c = torch.eye(c_dim, device=dev, dtype=torch.float32)
            rf_c = rf - rf.mean(0, keepdim=True)
            af_c = af - af.mean(0, keepdim=True)
            r_sd = rf_c.std(0, keepdim=True).clamp_min(1e-4)
            a_sd = af_c.std(0, keepdim=True).clamp_min(1e-4)
            # Work in correlation space so overall volume/prosody stays preserved!
            rn = rf_c / r_sd
            an = af_c / a_sd
            corr_r = (rn.T @ rn) / max(1, rn.shape[0] - 1) + 0.08 * eye_c
            corr_a = (an.T @ an) / max(1, an.shape[0] - 1) + 0.08 * eye_c
            ev_r, q_r = torch.linalg.eigh(0.5 * (corr_r + corr_r.T))
            ev_r = ev_r.clamp_min(1e-4)
            cr_s = (q_r * ev_r.sqrt().unsqueeze(0)) @ q_r.T
            cr_is = (q_r * ev_r.rsqrt().unsqueeze(0)) @ q_r.T
            m_mid = cr_is @ corr_a @ cr_is
            lam, q_m = torch.linalg.eigh(0.5 * (m_mid + m_mid.T))
            lam = lam.clamp_min(1e-5)
            max_lam = float(lam.max().item())
            if max_lam > float(corr_tol):
                g_hi = (lam.clamp(max=float(corr_tol)) / lam).sqrt().clamp(0.78, 1.0)
                gain_l = 1.0 + min(1.0, float(corr_strength)) * (g_hi - 1.0)
                a_mat = cr_s @ ((q_m * gain_l.unsqueeze(0)) @ q_m.T) @ cr_is
                d_an = an @ (a_mat.T - eye_c)
                d_af = (d_an * a_sd).T.reshape(1, c_dim, cur.shape[2], t_len)
                # Zero spatial-temporal mean leak
                d_af = d_af - d_af.mean(dim=(0, 2, 3), keepdim=True)
                delta = delta + d_af
                cur = ab + delta
                stats["ss_aud_corr_mx"] = round(max_lam, 3)
                stats["ss_aud_applied"] = True

    # 2b. One-sided per-channel deadzoned upper-std cap (targets runaway channels like 21/22/26, zero mean leak)
    if float(ch_std_strength) > 0.0:
        cur_mu = cur.mean(dim=(0, 2, 3), keepdim=True)
        r_sd_c = ra.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
        a_sd_c = cur.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
        sd_rat = a_sd_c / r_sd_c
        sd_mx = float(sd_rat.max().item())
        if sd_mx > float(ch_std_tol):
            tgt_sd = sd_rat.clamp(max=float(ch_std_tol))
            g_sd = (1.0 + min(1.0, float(ch_std_strength)) * ((tgt_sd / sd_rat) - 1.0)).clamp(float(ch_std_min_gain), 1.0)
            d_sd = (g_sd - 1.0) * (cur - cur_mu)
            delta = delta + d_sd
            cur = ab + delta
            stats["ss_aud_ch_sd_mx"] = round(sd_mx, 3)
            stats["ss_aud_applied"] = True

    # 3. Quiet-tick-only upper RMS & temporal HF roughness (d2) damper
    if (float(quiet_d2_strength) > 0.0 or float(quiet_rms_strength) > 0.0) and t_len >= 12:
        t_rms_r = ra[0].square().mean(dim=(0, 1)).sqrt()  # [Tr]
        t_rms_a = cur[0].square().mean(dim=(0, 1)).sqrt()  # [Tb]
        q_lo = torch.quantile(t_rms_a, 0.30)
        q_hi = torch.quantile(t_rms_a, 0.45)
        q_span = (q_hi - q_lo).clamp_min(1e-4)
        quiet_w = ((q_hi - t_rms_a) / q_span).clamp(0.0, 1.0)  # 1 on pause ticks, 0 on active speech
        if float(quiet_w.sum().item()) >= 3.0:
            q_w_r = (t_rms_r <= torch.quantile(t_rms_r, 0.30)).float()
            # 3a. Quiet-tick HF roughness (2nd temporal difference)
            if float(quiet_d2_strength) > 0.0 and int(ra.shape[-1]) >= 8:
                r_d2 = ra[..., 1:-1] - 0.5 * (ra[..., :-2] + ra[..., 2:])
                a_d2 = cur[..., 1:-1] - 0.5 * (cur[..., :-2] + cur[..., 2:])
                rw_1d = q_w_r[1:-1].view(1, -1)
                aw_1d = quiet_w[1:-1].view(1, -1)
                aw_in = quiet_w[1:-1].view(1, 1, 1, -1)
                r_qd2 = float(((r_d2.square().mean(dim=(1, 2)) * rw_1d).sum() / rw_1d.sum().clamp_min(1.0)).clamp_min(1e-8).sqrt().item())
                a_qd2 = float(((a_d2.square().mean(dim=(1, 2)) * aw_1d).sum() / aw_1d.sum().clamp_min(1.0)).clamp_min(1e-8).sqrt().item())
                if r_qd2 > 1e-4 and a_qd2 > r_qd2 * float(quiet_d2_tol):
                    damp = min(0.45, float(quiet_d2_strength) * (1.0 - (r_qd2 * float(quiet_d2_tol)) / a_qd2))
                    dd = torch.zeros_like(cur)
                    dd[..., 1:-1] = -0.5 * damp * aw_in * a_d2
                    delta = delta + dd
                    cur = ab + delta
                    stats["ss_aud_qd2_r"] = round(a_qd2 / r_qd2, 3)
                    stats["ss_aud_qd2_damp"] = round(damp, 4)
                    stats["ss_aud_applied"] = True
            # 3b. Quiet-tick upper RMS cap (leaves active speech >= q45 untouched)
            if float(quiet_rms_strength) > 0.0:
                rq_rms = float(((t_rms_r.square() * q_w_r).sum() / q_w_r.sum().clamp_min(1.0)).clamp_min(1e-8).sqrt().item())
                aq_rms = float(((t_rms_a.square() * quiet_w).sum() / quiet_w.sum().clamp_min(1.0)).clamp_min(1e-8).sqrt().item())
                if rq_rms > 1e-4 and aq_rms > rq_rms * float(quiet_rms_tol):
                    g_tgt = max(0.75, (rq_rms * float(quiet_rms_tol)) / aq_rms)
                    g_eff = 1.0 + min(1.0, float(quiet_rms_strength)) * (g_tgt - 1.0)
                    tick_g = 1.0 + (g_eff - 1.0) * quiet_w
                    d_qrms = cur * (tick_g.view(1, 1, 1, t_len) - 1.0)
                    delta = delta + d_qrms
                    stats["ss_aud_qrms_r"] = round(aq_rms / rq_rms, 3)
                    stats["ss_aud_applied"] = True

    if not stats["ss_aud_applied"] or not bool(torch.isfinite(delta).all()):
        return audio_latent, skip

    w = cosine_seam_ramp(t_len, ramp_ticks, dev)
    delta = delta * w.view(1, 1, 1, t_len)
    out = audio_latent.clone()
    out[..., p:] = (ab + delta).to(dtype=orig_dtype)
    stats["ss_aud_rms_d"] = round(float(delta.square().mean().sqrt().item()), 5)
    return out, stats


def attach_speech_safe_audio_wrapper(
    model_patcher: Any,
    root_audio: Any,
    prefix_audio_ticks: int,
    enabled: bool = True,
    step_gain: float = 0.35,
    active_steps: Tuple[int, ...] = (1, 2, 3, 4, 5),
    apply_outer: bool = True,
    dc_deadzone: float = DEFAULT_SS_AUD_DC_DEADZONE,
    dc_strength: float = DEFAULT_SS_AUD_DC_STRENGTH,
    corr_tol: float = DEFAULT_SS_AUD_CORR_TOL,
    corr_strength: float = DEFAULT_SS_AUD_CORR_STRENGTH,
    ch_std_tol: float = DEFAULT_SS_AUD_CH_STD_TOL,
    ch_std_strength: float = DEFAULT_SS_AUD_CH_STD_STRENGTH,
) -> Any:
    """Attach (or clear) Speech-Safe 32D Audio Latent Stabilizer (InLoop + Outer)."""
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
        cloned.remove_wrappers_with_key(diff_key, SPEECH_SAFE_AUDIO_WRAPPER_KEY)
        cloned.remove_wrappers_with_key(outer_key, SPEECH_SAFE_AUDIO_WRAPPER_KEY)

    ra_raw = _extract_audio_tensor(root_audio)
    p_ticks = max(0, int(prefix_audio_ticks or 0))
    if not enabled or ra_raw is None or int(ra_raw.shape[-1]) < 8:
        return cloned

    root_a_cpu = ra_raw.detach().cpu().contiguous().clone()
    act_set = set(int(i) for i in active_steps)
    p_gain = float(step_gain)
    ss_kw = dict(
        dc_deadzone=float(dc_deadzone),
        dc_strength=float(dc_strength),
        corr_tol=float(corr_tol),
        corr_strength=float(corr_strength),
        ch_std_tol=float(ch_std_tol),
        ch_std_strength=float(ch_std_strength),
    )
    run_state: ContextVar[Any] = ContextVar("h3_ss_aud_state", default=None)

    def _diffusion(executor, x, timestep, context, transformer_options, minimax_payload=None, denoise_mask=None, **kw):
        out = executor(
            x, timestep, context, transformer_options,
            minimax_payload=minimax_payload, denoise_mask=denoise_mask, **kw,
        )
        st = run_state.get()
        if st is None or not st["active"] or len(out) < 2 or len(x) < 2:
            return out
        sigma_v = float(timestep.flatten()[0]) / 1000.0
        grid = st["grid"]
        i = min(range(len(grid)), key=lambda j: abs(grid[j] - sigma_v))
        if abs(grid[i] - sigma_v) > 5e-3 or i <= st["last_idx"]:
            return out
        st["last_idx"] = i
        if i >= len(grid) - 1 or sigma_v <= 1e-4 or i not in act_set:
            return out
        sigma_a = _resolve_audio_sigma(sigma_v, transformer_options, minimax_payload, cloned)
        if sigma_a <= 1e-4:
            return out
        try:
            with torch.no_grad():
                va_cur = out[1].float()
                a0_cur = x[1].float() - sigma_a * va_cur
                if int(a0_cur.shape[-1]) <= p_ticks + 8:
                    return out
                a0_corr, ast = apply_speech_safe_audio_stabilizer(a0_cur, root_a_cpu, p_ticks, **ss_kw)
                if ast.get("ss_aud_applied"):
                    da0 = _zero_masked_audio_delta((a0_corr - a0_cur) * p_gain, p_ticks, kw.get("audio_denoise_mask"))
                    new_a = out[1].clone()
                    new_a[..., p_ticks:] = (va_cur[..., p_ticks:] - da0[..., p_ticks:] / sigma_a).to(out[1].dtype)
                    out = [out[0], new_a, *out[2:]]
                    logger.info(
                        "[SS-Audio-InLoop] step=%d sigma_v=%.3f sigma_a=%.3f rms_da0=%.5f corr_mx=%s qd2=%s",
                        i + 1, sigma_v, sigma_a, float(da0[..., p_ticks:].square().mean().sqrt().item()),
                        ast.get("ss_aud_corr_mx", "-"), ast.get("ss_aud_qd2_r", "-"),
                    )
        except Exception as exc:
            logger.warning("[SS-Audio-InLoop] fallback: %s", exc)
        return out

    def _outer(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        try:
            from .two_pass import is_final_sigma_grid
        except (ImportError, ValueError):
            from pipeline.two_pass import is_final_sigma_grid
        solver = getattr(getattr(sampler, "sampler_function", None), "__name__", "unknown")
        grid = sigmas.detach().double().cpu().tolist() if (torch.is_tensor(sigmas) and sigmas.ndim == 1) else []
        ends_clean = is_final_sigma_grid(sigmas)
        state = {"grid": grid, "active": (solver == "sample_euler" and len(grid) >= 3 and p_gain > 0.0), "last_idx": -1}
        tok = run_state.set(state)
        try:
            out = executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        finally:
            run_state.reset(tok)
        if apply_outer and ends_clean:
            try:
                out, st = apply_outer_sample_stream(
                    out,
                    kwargs,
                    stream_idx=1,
                    fn=lambda aud: apply_speech_safe_audio_stabilizer(aud, root_a_cpu, p_ticks, **ss_kw),
                )
                if st.get("ss_aud_applied"):
                    logger.info("[SS-Audio-Outer] rms_d=%.5f corr_mx=%s", st.get("ss_aud_rms_d", 0.0), st.get("ss_aud_corr_mx", "-"))
            except Exception as exc:
                logger.warning("[SS-Audio-Outer] fallback: %s", exc)
        return out

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(diff_key, SPEECH_SAFE_AUDIO_WRAPPER_KEY, _diffusion)
        cloned.add_wrapper_with_key(outer_key, SPEECH_SAFE_AUDIO_WRAPPER_KEY, _outer)
    return cloned
