"""Global exact audio-tick grid helpers and sub-tick Audio RoPE compensation.

Provides three cooperating pieces for drift-free MiniMax H3 continuations:
1. ``build_audio_phase_shifted_layout`` — non-mutating copy of ``PackedLayout``
   shifting only ``audio`` and ``cond_audio`` RoPE time coordinates by the
   exact sub-tick remainder ``delta = A_start - F_start * (40 / 24)``.
2. ``attach_audio_rope_phase_wrapper`` — keyed ``WrappersMP.DIFFUSION_MODEL``
   wrapper that applies (or clears, when shift is 0) the sub-tick RoPE shift.
3. ``align_audio_waveform_to_windows`` — monotonic C0-continuous piecewise
   linear resampling fallback for legacy archives decoded continuously.
"""

import copy
import logging
from typing import Any, Dict, Sequence, Tuple

import torch

logger = logging.getLogger("minimax_prefix_stream")

FPS = 24.0
AUDIO_HZ = 40.0
AUDIO_ROPE_PHASE_WRAPPER_KEY = "minimax_h3_audio_rope_phase"


def build_audio_phase_shifted_layout(layout: Any, audio_rope_shift: float) -> Any:
    """Return a non-mutating copy of PackedLayout with audio RoPE shifted.

    Shifts only ``"audio"`` and ``"cond_audio"`` segment time coordinates
    (column 0 of ``position_ids``) in ``float64`` precision so target audio
    matches the exact global video frame timeline down to sub-tick phase.
    """
    shift = float(audio_rope_shift or 0.0)
    if layout is None or abs(shift) < 1e-6:
        return layout
    if not hasattr(layout, "position_ids") or not hasattr(layout, "segments"):
        return layout

    shifted = copy.copy(layout)
    pos = layout.position_ids.clone()
    if pos.dtype != torch.float64:
        pos = pos.to(dtype=torch.float64)
    for a, b, kind in layout.segments:
        if kind in ("audio", "cond_audio"):
            pos[a:b, 0] = pos[a:b, 0] + shift
    shifted.position_ids = pos
    return shifted


def _build_audio_rope_phase_wrapper(audio_rope_shift: float):
    shift = float(audio_rope_shift)
    layout_cache: Dict[Tuple[Any, ...], Any] = {}

    def _wrapper(
        executor,
        x,
        timestep,
        context,
        transformer_options={},
        minimax_payload=None,
        denoise_mask=None,
        audio_denoise_mask=None,
        **kwargs,
    ):
        eff_payload = minimax_payload
        if isinstance(minimax_payload, dict):
            layout = minimax_payload.get("layout")
            if layout is None and isinstance(x, (list, tuple)) and len(x) >= 2:
                try:
                    import comfy.ldm.minimax.model as h3_model

                    vx, ax = x[0], x[1]
                    lat_h = ((int(vx.shape[3]) + 1) // 2) * 2
                    lat_w = ((int(vx.shape[4]) + 1) // 2) * 2
                    layout = h3_model.PackedLayout(
                        int(context.shape[1]),
                        int(vx.shape[2]),
                        lat_h,
                        lat_w,
                        int(ax.shape[-1]),
                        keyframes=minimax_payload.get("keyframes"),
                        refs=minimax_payload.get("refs"),
                    )
                except Exception:
                    layout = None

            if layout is not None and hasattr(layout, "position_ids") and hasattr(layout, "segments"):
                cache_key = (id(layout), shift)
                shifted_layout = layout_cache.get(cache_key)
                if shifted_layout is None:
                    shifted_layout = build_audio_phase_shifted_layout(layout, shift)
                    if len(layout_cache) >= 16:
                        layout_cache.clear()
                    layout_cache[cache_key] = shifted_layout
                eff_payload = dict(minimax_payload)
                eff_payload["layout"] = shifted_layout

        return executor(
            x,
            timestep,
            context,
            transformer_options,
            minimax_payload=eff_payload,
            denoise_mask=denoise_mask,
            audio_denoise_mask=audio_denoise_mask,
            **kwargs,
        )

    return _wrapper


def attach_audio_rope_phase_wrapper(model_patcher: Any, audio_rope_shift: float) -> Any:
    """Attach (or clear when shift == 0) the sub-tick Audio RoPE phase wrapper."""
    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP

        dm_key = WrappersMP.DIFFUSION_MODEL
    except Exception:
        dm_key = "diffusion_model"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, AUDIO_ROPE_PHASE_WRAPPER_KEY)

    shift = float(audio_rope_shift or 0.0)
    if abs(shift) < 1e-6:
        return cloned

    wrapper = _build_audio_rope_phase_wrapper(shift)
    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, AUDIO_ROPE_PHASE_WRAPPER_KEY, wrapper)
    return cloned


def align_audio_waveform_to_windows(
    waveform: torch.Tensor,
    window_video_frames: Sequence[int],
    window_audio_ticks: Sequence[int],
    sample_rate: int = 32000,
    fps: float = FPS,
) -> torch.Tensor:
    """Piecewise C0-continuous waveform alignment mapping window audio ticks to exact video durations.

    Maps each window's cumulative audio ticks linearly onto its cumulative
    exact pixel-frame duration so legacy chains with rounded per-shot ticks
    regain sub-millisecond audio-video sync across every join without drops.
    """
    if not torch.is_tensor(waveform) or waveform.shape[-1] <= 1:
        return waveform
    if len(window_video_frames) != len(window_audio_ticks) or not window_video_frames:
        return waveform

    win_v = [max(0, int(v)) for v in window_video_frames]
    win_a = [max(0, int(a)) for a in window_audio_ticks]
    total_frames = sum(win_v)
    total_ticks = sum(win_a)
    if total_frames <= 0 or total_ticks <= 0:
        return waveform

    exact_samples = int(round(total_frames / float(fps) * int(sample_rate)))
    if exact_samples <= 0:
        return waveform[..., :0]

    l_in = int(waveform.shape[-1])
    if exact_samples == 1:
        return waveform[..., :1].clone()

    # Build cumulative breakpoints: destination in [0, exact_samples], source in [0, l_in]
    # Note: map sample index i -> source sample coordinate proportional to ticks / total_ticks
    # with endpoint (exact_samples - 1) -> (l_in - 1) so no boundary extrapolation occurs.
    src_scale = float(l_in) / float(total_ticks)
    dst_scale = float(exact_samples) / float(total_frames)
    max_src = float(l_in - 1)

    dst_pts = [0]
    src_pts = [0.0]
    cum_f = 0
    cum_a = 0
    for vf, at in zip(win_v, win_a):
        if vf <= 0 and at <= 0:
            continue
        cum_f += vf
        cum_a += at
        dst_pts.append(int(round(cum_f * dst_scale)))
        src_pts.append(min(max_src, float(cum_a) * src_scale))
    dst_pts[-1] = exact_samples
    src_pts[-1] = max_src

    idx_f = torch.empty(exact_samples, dtype=torch.float64, device=waveform.device)
    for k in range(len(dst_pts) - 1):
        d0 = dst_pts[k]
        d1 = dst_pts[k + 1]
        if d1 <= d0:
            continue
        s0 = src_pts[k]
        s1 = src_pts[k + 1]
        span = float(d1 - d0)
        offsets = torch.arange(d1 - d0, dtype=torch.float64, device=waveform.device)
        idx_f[d0:d1] = s0 + (offsets / span) * (s1 - s0)

    idx_f = idx_f.clamp(0.0, max_src)
    i0 = idx_f.floor().to(dtype=torch.long).clamp(0, l_in - 1)
    i1 = (i0 + 1).clamp(0, l_in - 1)
    frac = (idx_f - i0.to(dtype=torch.float64)).to(dtype=waveform.dtype)

    if waveform.ndim == 1:
        y0 = waveform.index_select(0, i0)
        y1 = waveform.index_select(0, i1)
        return y0 + (y1 - y0) * frac

    view_shape = [1] * (waveform.ndim - 1) + [exact_samples]
    frac_b = frac.view(*view_shape)
    y0 = waveform.index_select(-1, i0)
    y1 = waveform.index_select(-1, i1)
    return y0 + (y1 - y0) * frac_b
