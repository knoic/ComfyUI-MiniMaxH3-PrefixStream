"""Non-destructive dual-end closed-loop ring seam refinement in MiniMax H3 latent space.

Cuts a phase-aligned window spanning the closing tail and opening head of a closed loop
(`tail_steps % 5 == 0`, `(tail_steps + head_steps) % 5 == 2`), applies a tail-biased,
head-preserving raised-cosine `denoise_mask` / `audio_denoise_mask` so outer anchors
(including `head[2:]` on the opening shot) stay bit-exact while the core straddling
`F[-1] | F[0]` jointly diffuses on one continuous timeline, and writes the refined
segments back into a cloned latent pair without touching Clip Bin files.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

try:
    from engine.h3_grid import latent_steps_to_pixel_frames
    from pipeline.continuation_orchestrator import (
        clear_all_continuation_wrappers,
        pack_nested_streams,
        unpack_av_streams,
    )
except (ImportError, ValueError):
    from ..engine.h3_grid import latent_steps_to_pixel_frames
    from .continuation_orchestrator import (
        clear_all_continuation_wrappers,
        pack_nested_streams,
        unpack_av_streams,
    )

logger = logging.getLogger("prefixstream.loop_ring_refine")

FPS = 24.0
AUDIO_HZ = 40.0

# Ordered descending: (tail_steps, head_steps, lock_left, lock_right, core_left, core_right)
# Every spec guarantees tail_steps % 5 == 0 and (tail_steps + head_steps) % 5 == 2.
# Tail-biased & head-preserving: absorbs wrap convergence primarily on the closing tail while
# keeping head[2:] bit-exact locked (only head[0]=1.0 core and head[1]=0.5 ramp are open),
# preventing front-seam head darkening without introducing a hard 0-ramp discontinuity.
RING_WINDOW_SPECS: Tuple[Tuple[int, int, int, int, int, int], ...] = (
    (15, 17, 5, 15, 5, 1),  # 32 steps (107f): tail=51f (85 audio ticks), head=56f (head[2:] locked)
    (10, 12, 3, 10, 3, 1),  # 22 steps (73f):  tail=34f, head=39f (head[2:] locked)
    (5, 7, 1, 5, 2, 1),     # 12 steps (39f):  tail=17f, head=22f (head[2:] locked)
)


def resolve_ring_seam_window(body_v_steps: int) -> Optional[Dict[str, int]]:
    """Select the largest phase-aligned dual-end ring window fitting in `body_v_steps`."""
    total = int(body_v_steps or 0)
    if total < 15:
        return None
    for tail_steps, head_steps, lock_left, lock_right, core_left, core_right in RING_WINDOW_SPECS:
        win_steps = tail_steps + head_steps
        if win_steps <= total:
            tail_frames = latent_steps_to_pixel_frames(tail_steps)
            win_frames = latent_steps_to_pixel_frames(win_steps)
            head_frames = win_frames - tail_frames
            tail_audio_ticks = int(round(tail_frames * AUDIO_HZ / FPS))
            win_audio_ticks = int(round(win_frames * AUDIO_HZ / FPS))
            return {
                "tail_steps": tail_steps,
                "head_steps": head_steps,
                "win_steps": win_steps,
                "lock_left": lock_left,
                "lock_right": lock_right,
                "core_left": core_left,
                "core_right": core_right,
                "core_half": core_right,
                "tail_frames": tail_frames,
                "head_frames": head_frames,
                "win_frames": win_frames,
                "tail_audio_ticks": tail_audio_ticks,
                "head_audio_ticks": win_audio_ticks - tail_audio_ticks,
                "win_audio_ticks": win_audio_ticks,
            }
    return None


def _fill_bell_1d(
    length: int,
    lock_left: int,
    core_lo: int,
    core_hi: int,
    lock_right_start: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a 1D float32 bell mask with exact 0.0 outer locks, 1.0 core, and raised-cosine ramps."""
    m = torch.zeros(length, dtype=torch.float32, device=device)
    c_lo = max(0, min(length, int(core_lo)))
    c_hi = max(c_lo, min(length, int(core_hi)))
    l_end = max(0, min(c_lo, int(lock_left)))
    r_start = max(c_hi, min(length, int(lock_right_start)))
    if c_hi > c_lo:
        m[c_lo:c_hi] = 1.0
    n_l = c_lo - l_end
    if n_l > 0:
        idx = torch.arange(n_l, dtype=torch.float32, device=device)
        m[l_end:c_lo] = 0.5 * (1.0 - torch.cos(math.pi * (idx + 1.0) / float(n_l + 1)))
    n_r = r_start - c_hi
    if n_r > 0:
        idx = torch.arange(n_r, dtype=torch.float32, device=device)
        m[c_hi:r_start] = 0.5 * (1.0 + torch.cos(math.pi * (idx + 1.0) / float(n_r + 1)))
    return m


def build_ring_seam_masks(
    win_v_shape: Tuple[int, ...],
    win_a_shape: Optional[Tuple[int, ...]],
    spec: Dict[str, int],
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build matching video `(1,1,T,H,W)` and optional audio `(1,1,C,A)` bell denoise masks."""
    win_steps = int(spec["win_steps"])
    tail_steps = int(spec["tail_steps"])
    lock_left = int(spec["lock_left"])
    lock_right = int(spec["lock_right"])
    core_left = int(spec.get("core_left", spec.get("core_half", 1)))
    core_right = int(spec.get("core_right", spec.get("core_half", 1)))
    core_lo = tail_steps - core_left
    core_hi = tail_steps + core_right
    right_lock_start = win_steps - lock_right

    b_sz = max(1, int(win_v_shape[0]))
    h, w = int(win_v_shape[3]), int(win_v_shape[4])
    v_1d = _fill_bell_1d(win_steps, lock_left, core_lo, core_hi, right_lock_start, device=device)
    v_mask = v_1d.view(1, 1, win_steps, 1, 1).expand(b_sz, 1, win_steps, h, w).contiguous()

    a_mask: Optional[torch.Tensor] = None
    if win_a_shape is not None and len(win_a_shape) == 4:
        a_b = max(1, int(win_a_shape[0]))
        ch = int(win_a_shape[2])
        win_a_ticks = int(win_a_shape[3])

        def _step_to_tick(step: int) -> int:
            return min(win_a_ticks, max(0, int(round(latent_steps_to_pixel_frames(step) * AUDIO_HZ / FPS))))

        a_1d = _fill_bell_1d(
            win_a_ticks,
            _step_to_tick(lock_left),
            _step_to_tick(core_lo),
            _step_to_tick(core_hi),
            _step_to_tick(right_lock_start),
            device=device,
        )
        a_mask = a_1d.view(1, 1, 1, win_a_ticks).expand(a_b, 1, ch, win_a_ticks).contiguous()
    return v_mask, a_mask


def prepare_ring_conditioning(
    positive: Any,
    negative: Any = None,
) -> Tuple[List[Any], List[Any]]:
    """Strip full-timeline keyframes while keeping text prompts and reference blocks."""
    clean_pos: List[Any] = []
    for item in (positive or ()):
        if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
            emb, extra = item
            cleaned_extra = {k: v for k, v in extra.items() if k != "minimax_keyframes"}
            clean_pos.append([emb, cleaned_extra])
        else:
            clean_pos.append(item)

    if negative:
        clean_neg = list(negative)
    else:
        clean_neg = [
            [torch.zeros_like(item[0]), {}]
            for item in clean_pos
            if isinstance(item, (list, tuple)) and len(item) >= 1 and torch.is_tensor(item[0])
        ]
    return clean_pos, clean_neg


def _prepare_local_noise(
    win_v: torch.Tensor,
    win_a: Optional[torch.Tensor],
    seed: int,
) -> Any:
    gen = torch.Generator("cpu").manual_seed(int(seed))
    nv = torch.randn(win_v.shape, generator=gen, dtype=torch.float32).to(dtype=win_v.dtype)
    if win_a is None:
        return nv
    na = torch.randn(win_a.shape, generator=gen, dtype=torch.float32).to(dtype=win_a.dtype)
    return pack_nested_streams(nv, na)


def refine_closed_loop_ring_seam(
    combined_v: torch.Tensor,
    combined_a: Optional[torch.Tensor],
    body_v_start: int = 0,
    body_a_start: int = 0,
    model: Any = None,
    positive: Any = None,
    *,
    negative: Any = None,
    denoise: float = 0.45,
    steps: int = 4,
    seed: int = 0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    sample_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """Run non-destructive dual-end latent refinement straddling a closed loop seam."""
    if model is None or not positive or float(denoise or 0.0) <= 0.0:
        return combined_v, combined_a, {"applied": False, "reason": "disabled"}
    if combined_v is None or not torch.is_tensor(combined_v) or combined_v.ndim != 5:
        return combined_v, combined_a, {"applied": False, "reason": "invalid_video_latent"}

    total_t = int(combined_v.shape[2])
    v_start = int(body_v_start or 0)
    a_start = max(0, int(body_a_start or 0))
    body_t = total_t - v_start
    if v_start < 0 or v_start % 5 != 0 or body_t <= 0 or body_t % 5 != 0:
        return combined_v, combined_a, {"applied": False, "reason": "unaligned_loop_bounds"}

    spec = resolve_ring_seam_window(body_t)
    if spec is None:
        return combined_v, combined_a, {"applied": False, "reason": "loop_too_short"}

    tail_steps = int(spec["tail_steps"])
    head_steps = int(spec["head_steps"])
    win_steps = int(spec["win_steps"])
    lock_left = int(spec["lock_left"])
    lock_right = int(spec["lock_right"])
    tail_a_ticks = int(spec["tail_audio_ticks"])
    head_a_ticks = int(spec["head_audio_ticks"])
    win_a_ticks = int(spec["win_audio_ticks"])

    win_v = torch.cat([combined_v[:, :, -tail_steps:], combined_v[:, :, v_start:v_start + head_steps]], dim=2).clone()
    use_audio = (
        combined_a is not None
        and torch.is_tensor(combined_a)
        and combined_a.ndim == 4
        and int(combined_a.shape[-1]) - a_start >= win_a_ticks
    )
    win_a = (
        torch.cat([combined_a[..., -tail_a_ticks:], combined_a[..., a_start:a_start + head_a_ticks]], dim=-1).clone()
        if use_audio
        else None
    )
    use_dummy_audio = (win_a is None and sample_fn is None)
    sample_a = (
        torch.zeros((int(win_v.shape[0]), 32, 2, win_a_ticks), device=win_v.device, dtype=win_v.dtype)
        if use_dummy_audio
        else win_a
    )

    v_mask, a_mask = build_ring_seam_masks(
        tuple(win_v.shape),
        tuple(sample_a.shape) if sample_a is not None else None,
        spec,
        device=win_v.device,
    )
    if use_dummy_audio and a_mask is not None:
        a_mask = torch.zeros_like(a_mask)
    seam_l1_before = float((win_v[:, :, tail_steps - 1] - win_v[:, :, tail_steps]).abs().mean().item())

    try:
        clean_model = clear_all_continuation_wrappers(model.clone()) if hasattr(model, "clone") else model
        clean_pos, clean_neg = prepare_ring_conditioning(positive, negative)
        if sample_a is not None and a_mask is not None:
            latent_image = pack_nested_streams(win_v, sample_a)
            noise_mask = pack_nested_streams(v_mask, a_mask)
        else:
            latent_image = win_v
            noise_mask = v_mask

        if sample_fn is not None:
            noise = _prepare_local_noise(win_v, win_a, int(seed))
            sampled = sample_fn(
                clean_model,
                noise,
                int(steps),
                1.0,
                str(sampler_name),
                str(scheduler),
                clean_pos,
                clean_neg,
                latent_image,
                denoise=float(denoise),
                noise_mask=noise_mask,
                seed=int(seed),
            )
        else:
            import comfy.sample

            noise = comfy.sample.prepare_noise(latent_image, int(seed))
            sampled = comfy.sample.sample(
                clean_model,
                noise,
                int(steps),
                1.0,
                str(sampler_name),
                str(scheduler),
                clean_pos,
                clean_neg,
                latent_image,
                denoise=float(denoise),
                noise_mask=noise_mask,
                seed=int(seed),
            )

        ref_v, ref_a = unpack_av_streams({"samples": sampled})
        if ref_v is None or tuple(ref_v.shape) != tuple(win_v.shape):
            raise ValueError(f"Unexpected video latent shape from ring refine: {None if ref_v is None else tuple(ref_v.shape)}")
        if not bool(torch.isfinite(ref_v).all().item()):
            raise ValueError("Non-finite values in refined ring video latent")

        # Enforce bit-exact outer locked anchors to prevent rounding drift at splice points.
        ref_v = ref_v.to(device=win_v.device, dtype=win_v.dtype).clone()
        ref_v[:, :, :lock_left] = win_v[:, :, :lock_left]
        ref_v[:, :, win_steps - lock_right:] = win_v[:, :, win_steps - lock_right:]

        audio_refined = False
        if use_audio and win_a is not None and a_mask is not None and ref_a is not None:
            if tuple(ref_a.shape) != tuple(win_a.shape):
                raise ValueError(f"Unexpected audio latent shape from ring refine: {tuple(ref_a.shape)}")
            if not bool(torch.isfinite(ref_a).all().item()):
                raise ValueError("Non-finite values in refined ring audio latent")
            ref_a = ref_a.to(device=win_a.device, dtype=win_a.dtype).clone()
            lock_a = (a_mask.to(device=win_a.device) == 0.0)
            ref_a = torch.where(lock_a, win_a, ref_a)
            audio_refined = True

        out_v = combined_v.clone()
        out_v[:, :, -tail_steps:] = ref_v[:, :, :tail_steps].to(device=out_v.device, dtype=out_v.dtype)
        out_v[:, :, v_start:v_start + head_steps] = ref_v[:, :, tail_steps:].to(device=out_v.device, dtype=out_v.dtype)

        out_a = combined_a
        if audio_refined and combined_a is not None:
            out_a = combined_a.clone()
            out_a[..., -tail_a_ticks:] = ref_a[..., :tail_a_ticks].to(device=out_a.device, dtype=out_a.dtype)
            out_a[..., a_start:a_start + head_a_ticks] = ref_a[..., tail_a_ticks:].to(device=out_a.device, dtype=out_a.dtype)

        seam_l1_after = float((ref_v[:, :, tail_steps - 1] - ref_v[:, :, tail_steps]).abs().mean().item())
        logger.info(
            "[Ring Seam Refine] win=%d steps (tail=%d, head=%d) denoise=%.2f steps=%d seed=%d "
            "audio=%s | latent_seam_l1: %.5f -> %.5f",
            win_steps,
            tail_steps,
            head_steps,
            float(denoise),
            int(steps),
            int(seed),
            audio_refined,
            seam_l1_before,
            seam_l1_after,
        )
        return out_v, out_a, {
            "applied": True,
            "window_steps": win_steps,
            "tail_steps": tail_steps,
            "head_steps": head_steps,
            "denoise": float(denoise),
            "steps": int(steps),
            "seed": int(seed),
            "seam_l1_before": seam_l1_before,
            "seam_l1_after": seam_l1_after,
            "audio_refined": audio_refined,
        }
    except Exception as exc:
        if (
            (hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError))
            or "out of memory" in str(exc).lower()
        ):
            raise
        try:
            import comfy.model_management as mm

            if isinstance(exc, mm.InterruptProcessingException):
                raise
        except ImportError:
            pass
        logger.warning("[Ring Seam Refine] Skipped due to error: %s", exc)
        return combined_v, combined_a, {"applied": False, "reason": str(exc)}
