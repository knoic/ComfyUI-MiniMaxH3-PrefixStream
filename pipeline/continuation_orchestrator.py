"""Cohesive orchestration helpers for Native Masked AV continuation & Pass 2 preparation.

Extracted from ``nodes.py`` so node classes stay thin while keeping all
anchor, Ref2V, Ref2A, RefreshV2, ClosedLoop21D, RootPhoto, One-Take, and
Two-Pass wrapper wiring in one cohesive, testable module.
"""
from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    from ..engine.continuation_state import ROOT_SPECTRAL_BASELINE_KEY, SINK_ANCHORS_KEY, TAIL_OVERSHOOT_KEY
    from ..engine.h3_grid import KVCacheConfig, latent_steps_to_pixel_frames
    from .anchor_sink import (
        DEEP_SINK_GAP_FRAMES,
        DEFAULT_KEYSTONE_BALANCE,
        DEFAULT_KEYSTONE_TAIL_AUG,
        DEFAULT_LATE_LOCK_RATIO,
        ONE_TAKE_MODE,
        TALKING_HEAD_MODE,
        attach_anchor_sink_wrapper,
        attach_bridge_anchor_wrapper,
        attach_fixed_shot_keystone_wrapper,
        clear_anchor_sink_patches,
        extract_root_spectral_baseline,
        inject_sink_anchor_keyframes,
        _pad_keyframe_spatial,
        is_deep_sink_mode,
        is_fixed_shot_keystone_mode,
        make_bridge_outer_sample_wrapper,
        match_keystone_spatial,
        parse_anchor_sink_count,
        select_active_sink_anchors,
    )
    from .loop_guidance import (
        DEFAULT_LOOP_PHOTO_RAMP_STRENGTH,
        DEFAULT_LOOP_STRENGTH,
        attach_loop_convergence_wrapper,
        clear_loop_convergence_patches,
        resolve_seamless_loop_params,
    )
    from .native_masked_av import AUDIO_HZ, FPS
    from .audio_latent_anchor import (
        attach_audio_latent_anchor_wrapper,
        attach_inloop_audio_anchor_wrapper,
        attach_speech_safe_audio_wrapper,
    )
    from .audio_sync import attach_audio_rope_phase_wrapper
    from .closed_loop_21d_anchor import (
        attach_closed_loop_21d_anchor_wrapper,
        attach_inloop_cl21d_wrapper,
    )
    from .detail_trajectory import restore_prefix_detail_copy_only
    from .midblock_attn_sink import attach_midblock_attn_sink_wrapper
    from .one_take import should_refresh
    from .one_take_guard import (
        attach_onetake_invariant_guard_wrapper,
        attach_onetake_seam_identity_attn_wrapper,
    )
    from .ref2v_latent_inject import (
        append_root_multikey_ref,
        append_root_video_ref,
        has_external_video_reference,
        is_root_ref2v_enabled,
    )
    from .refresh_v2 import RefreshV2, select_quiet_window
    from .root_photo_anchor import (
        DEFAULT_PASS2_PHOTO_STRENGTH,
        DEFAULT_ROOT_PHOTO_STRENGTH,
        attach_pass2_exposure_preserve_wrapper,
        attach_root_photo_anchor_wrapper,
    )
    from .root_ref2a import append_root_audio_ref
    from .tail_overshoot_filter import (
        DEFAULT_OVERSHOOT_KEEP_RECENT,
        DEFAULT_OVERSHOOT_TAIL_STEPS,
        DEFAULT_OVERSHOOT_THRESHOLD,
        TAIL_OVERSHOOT_RESTORE_KEY,
        TAIL_OVERSHOOT_WRAPPER_KEY,
        TailForecastBuffer,
        attach_prefix_restore_outer_wrapper,
        attach_tail_forecast_recorder_wrapper,
        filter_prefix_tail_overshoot,
        resolve_child_tail_overshoot_payload,
    )
    from .two_pass import (
        PASS1_VIDEO_KEY,
        PASS2_AUDIO_MODES,
        TWO_PASS_CTX_KEY,
        adapt_conditioning_for_pass2,
        clear_model_two_pass_ctx,
        clear_pass_tracker_wrapper,
        get_model_two_pass_ctx,
        resize_video_latent,
        resolve_pass2_latent_hw,
        upscale_video_latent,
    )
    from .uni21d_spectral_anchor import (
        DEFAULT_UNI21D_GAIN,
        attach_uni21d_spectral_anchor_wrapper,
    )
except (ImportError, ValueError):
    from engine.continuation_state import ROOT_SPECTRAL_BASELINE_KEY, SINK_ANCHORS_KEY, TAIL_OVERSHOOT_KEY
    from engine.h3_grid import KVCacheConfig, latent_steps_to_pixel_frames
    from pipeline.anchor_sink import (
        DEEP_SINK_GAP_FRAMES,
        DEFAULT_KEYSTONE_BALANCE,
        DEFAULT_KEYSTONE_TAIL_AUG,
        DEFAULT_LATE_LOCK_RATIO,
        ONE_TAKE_MODE,
        TALKING_HEAD_MODE,
        attach_anchor_sink_wrapper,
        attach_bridge_anchor_wrapper,
        attach_fixed_shot_keystone_wrapper,
        clear_anchor_sink_patches,
        extract_root_spectral_baseline,
        inject_sink_anchor_keyframes,
        _pad_keyframe_spatial,
        is_deep_sink_mode,
        is_fixed_shot_keystone_mode,
        make_bridge_outer_sample_wrapper,
        match_keystone_spatial,
        parse_anchor_sink_count,
        select_active_sink_anchors,
    )
    from pipeline.loop_guidance import (
        DEFAULT_LOOP_PHOTO_RAMP_STRENGTH,
        DEFAULT_LOOP_STRENGTH,
        attach_loop_convergence_wrapper,
        clear_loop_convergence_patches,
        resolve_seamless_loop_params,
    )
    from pipeline.native_masked_av import AUDIO_HZ, FPS
    from pipeline.audio_latent_anchor import (
        attach_audio_latent_anchor_wrapper,
        attach_inloop_audio_anchor_wrapper,
        attach_speech_safe_audio_wrapper,
    )
    from pipeline.audio_sync import attach_audio_rope_phase_wrapper
    from pipeline.closed_loop_21d_anchor import (
        attach_closed_loop_21d_anchor_wrapper,
        attach_inloop_cl21d_wrapper,
    )
    from pipeline.detail_trajectory import restore_prefix_detail_copy_only
    from pipeline.midblock_attn_sink import attach_midblock_attn_sink_wrapper
    from pipeline.one_take import should_refresh
    from pipeline.one_take_guard import (
        attach_onetake_invariant_guard_wrapper,
        attach_onetake_seam_identity_attn_wrapper,
    )
    from pipeline.ref2v_latent_inject import (
        append_root_multikey_ref,
        append_root_video_ref,
        has_external_video_reference,
        is_root_ref2v_enabled,
    )
    from pipeline.refresh_v2 import RefreshV2, select_quiet_window
    from pipeline.root_photo_anchor import (
        DEFAULT_PASS2_PHOTO_STRENGTH,
        DEFAULT_ROOT_PHOTO_STRENGTH,
        attach_pass2_exposure_preserve_wrapper,
        attach_root_photo_anchor_wrapper,
    )
    from pipeline.root_ref2a import append_root_audio_ref
    from pipeline.tail_overshoot_filter import (
        DEFAULT_OVERSHOOT_KEEP_RECENT,
        DEFAULT_OVERSHOOT_TAIL_STEPS,
        DEFAULT_OVERSHOOT_THRESHOLD,
        TAIL_OVERSHOOT_RESTORE_KEY,
        TAIL_OVERSHOOT_WRAPPER_KEY,
        TailForecastBuffer,
        attach_prefix_restore_outer_wrapper,
        attach_tail_forecast_recorder_wrapper,
        filter_prefix_tail_overshoot,
        resolve_child_tail_overshoot_payload,
    )
    from pipeline.two_pass import (
        PASS1_VIDEO_KEY,
        PASS2_AUDIO_MODES,
        TWO_PASS_CTX_KEY,
        adapt_conditioning_for_pass2,
        clear_model_two_pass_ctx,
        clear_pass_tracker_wrapper,
        get_model_two_pass_ctx,
        resize_video_latent,
        resolve_pass2_latent_hw,
        upscale_video_latent,
    )
    from pipeline.uni21d_spectral_anchor import (
        DEFAULT_UNI21D_GAIN,
        attach_uni21d_spectral_anchor_wrapper,
    )

logger = logging.getLogger("minimax_prefix_stream")


def pack_av_latent(
    video: torch.Tensor,
    audio: Optional[torch.Tensor] = None,
    original_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pack video and audio tensors back into an H3 latent dict matching ComfyUI conventions."""
    out = dict(original_dict) if original_dict is not None else {}
    if audio is None:
        out["samples"] = video
        return out
    try:
        import comfy.nested_tensor

        out["samples"] = comfy.nested_tensor.NestedTensor([video, audio])
    except (ImportError, AttributeError):
        out["samples"] = (video, audio)
    return out


def pack_nested_streams(video: torch.Tensor, audio: torch.Tensor) -> Any:
    """Pack two H3 streams without importing ComfyUI during standalone tests."""
    try:
        import comfy.nested_tensor

        return comfy.nested_tensor.NestedTensor((video, audio))
    except (ImportError, AttributeError):
        return (video, audio)


def unpack_av_streams(latent_dict: Optional[Dict[str, Any]]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract ``(video_5d, audio_4d)`` from an H3 LATENT dictionary."""
    if not isinstance(latent_dict, dict) or "samples" not in latent_dict:
        return None, None
    samples = latent_dict["samples"]
    if torch.is_tensor(samples) and not getattr(samples, "is_nested", False):
        return samples, None
    if hasattr(samples, "unbind"):
        parts = samples.unbind()
        v = parts[0] if len(parts) >= 1 and torch.is_tensor(parts[0]) else None
        a = parts[1] if len(parts) >= 2 and torch.is_tensor(parts[1]) else None
        return v, a
    if isinstance(samples, (list, tuple)):
        v = samples[0] if len(samples) >= 1 and torch.is_tensor(samples[0]) else None
        a = samples[1] if len(samples) >= 2 and torch.is_tensor(samples[1]) else None
        return v, a
    return None, None


def resize_sink_bank(sink_bank: Any, target_hw: Tuple[int, int]) -> List[Dict[str, Any]]:
    """Return a non-mutating copy of ``sink_bank`` with latents resized to ``target_hw`` when needed."""
    if not sink_bank:
        return []
    th, tw = int(target_hw[0]), int(target_hw[1])
    resized: List[Dict[str, Any]] = []
    for item in sink_bank:
        if not isinstance(item, dict) or item.get("latent") is None:
            continue
        lat = item["latent"]
        if torch.is_tensor(lat) and lat.ndim == 5 and tuple(lat.shape[3:]) != (th, tw):
            item_copy = dict(item)
            item_copy["latent"] = resize_video_latent(lat, th, tw)
            resized.append(item_copy)
        else:
            resized.append(item)
    return resized


def clear_all_continuation_wrappers(model_patcher: Any) -> Any:
    """Remove all PrefixStream continuation wrappers and patches on a cloned ModelPatcher."""
    if model_patcher is None:
        return model_patcher
    m = clear_pass_tracker_wrapper(model_patcher)
    m = clear_model_two_pass_ctx(m)
    m = clear_loop_convergence_patches(m)
    m = clear_anchor_sink_patches(m)
    try:
        from comfy.patcher_extension import WrappersMP

        dm_key = WrappersMP.DIFFUSION_MODEL
        outer_key = WrappersMP.OUTER_SAMPLE
    except Exception:
        dm_key = "diffusion_model"
        outer_key = "outer_sample"
    if hasattr(m, "remove_wrappers_with_key"):
        for wk in (dm_key, outer_key):
            m.remove_wrappers_with_key(wk, "h3_refresh_v2")
    m = attach_audio_rope_phase_wrapper(m, 0.0)
    m = attach_uni21d_spectral_anchor_wrapper(m, None, 0, 0.0)
    m = attach_closed_loop_21d_anchor_wrapper(m, None, 0, enabled=False)
    m = attach_inloop_cl21d_wrapper(m, None, 0, enabled=False)
    m = attach_audio_latent_anchor_wrapper(m, None, 0, enabled=False)
    m = attach_inloop_audio_anchor_wrapper(m, None, 0, enabled=False)
    m = attach_speech_safe_audio_wrapper(m, None, 0, enabled=False)
    m = attach_midblock_attn_sink_wrapper(m, 0, enabled=False)
    m = attach_onetake_invariant_guard_wrapper(m, None, 0, enabled=False)
    m = attach_onetake_seam_identity_attn_wrapper(m, 0, enabled=False)
    m = attach_root_photo_anchor_wrapper(m, None, 0, 0.0)
    m = attach_pass2_exposure_preserve_wrapper(m, None, 0, strength=0.0)
    if hasattr(m, "remove_wrappers_with_key"):
        for wk in (dm_key, outer_key):
            m.remove_wrappers_with_key(wk, TAIL_OVERSHOOT_WRAPPER_KEY)
            m.remove_wrappers_with_key(wk, TAIL_OVERSHOOT_RESTORE_KEY)
    return m


def add_loop_keyframe(
    conditioning,
    right_video,
    keep_steps,
    left_video=None,
    middle=None,
    *,
    exact_wrap: bool = True,
    right_audio=None,
    guide_steps: int = 1,
    left_audio=None,
    left_guide_steps: int = 1,
    right_phase: int = 0,
):
    """Place phase-zero visual (and optional multi-frame AV clip) guides for a closing shot.

    By default (`exact_wrap=True`), anchors `right_video[:, :, r_offset:r_offset + eff_steps]`
    at `anchor_frames = latent_steps_to_pixel_frames(keep_steps + r_offset)` (where
    `r_offset = (5 - right_phase) % 5` aligns non-zero bridge cut points to the next exact
    phase-0 token) instead of `anchor_frames - 1`, eliminating the 1-frame freeze/stutter.

    When `guide_steps >= 2`, snaps down to the largest valid H3 clip guide length in
    `(12, 7, 2, 1)` (39f / 22f / 5f / 1f) that fits in `right_video[:, :, r_offset:]`,
    and attaches the matching `right_audio` slice when provided.

    When `left_video` is provided, anchors the last phase-0 step `index = (lead - 1) // 5 * 5`
    at its exact RoPE origin `latent_steps_to_pixel_frames(index)` with length snapped to
    `(2, 1)` according to `left_guide_steps` (and optional matching `left_audio` slice).
    """
    r_phase = int(right_phase or 0) % 5
    r_offset = (5 - r_phase) % 5
    anchor_step = int(keep_steps) + r_offset
    if not conditioning or right_video is None or anchor_step % 5 != 0 or r_offset >= int(right_video.shape[2]):
        return conditioning
    keep_frames = latent_steps_to_pixel_frames(int(keep_steps))
    anchor_frames = latent_steps_to_pixel_frames(anchor_step)
    last = anchor_frames if exact_wrap else (anchor_frames - 1)
    right_sub = right_video[:, :, r_offset:]
    avail_steps = int(right_sub.shape[2])
    req_steps = max(1, int(guide_steps or 1))
    eff_steps = next((s for s in (12, 7, 2, 1) if s <= min(req_steps, avail_steps)), 1)
    right_slice = right_sub[:, :, :eff_steps]
    right_audio_slice = None
    if (
        right_audio is not None
        and torch.is_tensor(right_audio)
        and right_audio.ndim == 4
        and eff_steps >= 2
        and int(right_audio.shape[-1]) > 0
    ):
        skip_ticks = (
            max(0, round(anchor_frames * AUDIO_HZ / FPS) - round(keep_frames * AUDIO_HZ / FPS))
            if r_offset > 0
            else 0
        )
        avail_ticks = int(right_audio.shape[-1]) - skip_ticks
        if avail_ticks > 0:
            eff_ticks = min(
                avail_ticks,
                round(latent_steps_to_pixel_frames(eff_steps) * AUDIO_HZ / FPS),
            )
            if eff_ticks > 0:
                right_audio_slice = right_audio[..., skip_ticks:skip_ticks + eff_ticks].detach().float().cpu().clone()

    anchors = []
    if left_video is not None and left_video.shape[2] >= 2:
        lead = int(left_video.shape[2])
        first = latent_steps_to_pixel_frames(lead)
        # A native 17k+5 prefix ends in a four-frame token. Anchor the last phase-0
        # step at its own exact RoPE origin to prevent 5-frame coordinate drift.
        index = (lead - 1) // 5 * 5
        left_frame = latent_steps_to_pixel_frames(index)
        l_avail = lead - index
        l_req = max(1, int(left_guide_steps or 1))
        l_eff = next((s for s in (2, 1) if s <= min(l_req, l_avail)), 1)
        left_audio_slice = None
        if (
            left_audio is not None
            and torch.is_tensor(left_audio)
            and left_audio.ndim == 4
            and l_eff >= 2
            and int(left_audio.shape[-1]) > 0
        ):
            l_tick_start = round(left_frame * AUDIO_HZ / FPS)
            l_ticks = round(latent_steps_to_pixel_frames(l_eff) * AUDIO_HZ / FPS)
            if l_ticks > 0 and l_tick_start + l_ticks <= int(left_audio.shape[-1]):
                left_audio_slice = left_audio[..., l_tick_start:l_tick_start + l_ticks].detach().float().cpu().clone()
        anchors.append((left_frame, left_video[:, :, index:index + l_eff], left_audio_slice))
        if middle is not None and last - first >= 34:
            anchors.append((round((first + last) / 2), middle, None))
    anchors.append((last, right_slice, right_audio_slice))
    prepared = []
    for frame, image, aud in anchors:
        entry = {
            "resolved_frame_index": frame,
            "_minimax_loop_anchor": True,
            "latent": _pad_keyframe_spatial(image.detach().float().cpu().clone()),
        }
        if aud is not None:
            entry["audio_latent"] = aud
        prepared.append(entry)
    out = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)
        guides = [kf for kf in (extra.get("minimax_keyframes") or []) if not kf.get("_minimax_loop_anchor")]
        for guide in prepared:
            frame = guide["resolved_frame_index"]
            if not any(kf.get("latent") is not None and abs(kf.get("resolved_frame_index", 0) - frame) <= 4
                       for kf in guides):
                guides.append(dict(guide))
        updated["minimax_keyframes"] = guides
        out.append([embedding, updated])
    return out


def trim_seamless_bridge_right_tail(
    keep_steps: int,
    right_v: Optional[torch.Tensor],
    right_a: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Trim redundant frozen right-tail steps while keeping all 5 VAE phases and `% 5 == 2` grid.

    Returns `(right_v_trim, right_a_trim)` with `5 <= trim_r <= 9` when `right_v` is longer.
    The full untrimmed `right_v`/`right_a` should still be passed to `add_loop_keyframe`.
    """
    if right_v is None or not torch.is_tensor(right_v) or right_v.ndim != 5:
        return right_v, right_a
    k_steps = int(keep_steps)
    trim_r = ((2 - (k_steps % 5)) % 5) + 5
    if int(right_v.shape[2]) < 10 or int(right_v.shape[2]) <= trim_r:
        return right_v, right_a
    rv_trim = right_v[:, :, :trim_r].clone()
    ra_trim = right_a
    if right_a is not None and torch.is_tensor(right_a) and right_a.ndim == 4 and int(right_a.shape[-1]) > 0:
        trim_frames = latent_steps_to_pixel_frames(k_steps + trim_r) - latent_steps_to_pixel_frames(k_steps)
        trim_ticks = min(int(right_a.shape[-1]), max(1, round(trim_frames * AUDIO_HZ / FPS)))
        ra_trim = right_a[..., :trim_ticks].clone()
    return rv_trim, ra_trim


def build_bridge_exposure_ref(
    video_5d: torch.Tensor,
    lead_steps: int,
    keep_steps: int,
    fallback_video: Optional[torch.Tensor] = None,
    use_left: bool = True,
    use_right: bool = True,
    extra_right_video: Optional[torch.Tensor] = None,
    extra_right_phase: Optional[int] = None,
) -> Tuple[Optional[torch.Tensor], Optional[Tuple[int, ...]]]:
    """Collect clean bridge anchor slices with their true H3 5-step phases."""
    parts: List[torch.Tensor] = []
    phases: List[int] = []
    lead_n = max(0, int(lead_steps or 0))
    total_t = int(video_5d.shape[2]) if (video_5d is not None and torch.is_tensor(video_5d) and video_5d.ndim == 5) else 0
    keep_n = min(total_t, max(lead_n, int(keep_steps or 0)))
    if use_left and lead_n > 0 and lead_n <= total_t:
        parts.append(video_5d[:, :, :lead_n])
        phases.extend(t % 5 for t in range(lead_n))
    if use_right and keep_n < total_t:
        parts.append(video_5d[:, :, keep_n:])
        phases.extend((keep_n + t) % 5 for t in range(total_t - keep_n))
    elif (
        use_right
        and extra_right_video is not None
        and torch.is_tensor(extra_right_video)
        and extra_right_video.ndim == 5
        and int(extra_right_video.shape[2]) > 0
        and (not parts or tuple(extra_right_video.shape[3:]) == tuple(parts[0].shape[3:]))
    ):
        r_ph = int(keep_n if extra_right_phase is None else extra_right_phase) % 5
        parts.append(extra_right_video.to(device=video_5d.device, dtype=video_5d.dtype))
        phases.extend((r_ph + t) % 5 for t in range(int(extra_right_video.shape[2])))
    if parts:
        return torch.cat(parts, dim=2), tuple(phases)
    if (
        fallback_video is not None
        and torch.is_tensor(fallback_video)
        and fallback_video.ndim == 5
        and lead_n < keep_n
        and keep_n <= int(fallback_video.shape[2])
    ):
        return (
            fallback_video[:, :, lead_n:keep_n],
            tuple((lead_n + t) % 5 for t in range(keep_n - lead_n)),
        )
    return None, None


def attach_native_av_continuation_wrappers(
    model: Any,
    out_cond: Any,
    masked_latent: Dict[str, Any],
    out_v: torch.Tensor,
    out_a: Optional[torch.Tensor],
    video_mask: torch.Tensor,
    audio_mask: torch.Tensor,
    target_latent: Optional[Dict[str, Any]],
    cfg: Any,
    prefix_steps: int,
    prefix_frames: int,
    curr_global_origin: int,
    global_audio_start_tick: int,
    prefix_audio_ticks: int,
    audio_rope_shift: float,
    sink_bank: Any,
    root_spectral: Any,
    scene_root: Optional[torch.Tensor],
    gliding_root: Optional[torch.Tensor],
    rolling_promoted: bool,
    verified_same_rolled: bool,
    one_take_scene_match: bool,
    one_take_same_framing: bool,
    one_take_framing: Optional[float],
    th_root_audio: Optional[torch.Tensor],
    parent_tail5: Optional[torch.Tensor] = None,
    sink_bank_persist: Any = None,
    root_spectral_persist: Any = None,
    allow_refresh_v2: bool = True,
    parent_tail_overshoot: Optional[Dict[str, Any]] = None,
    parent_source_total_steps: Optional[int] = None,
    record_tail_overshoot: bool = True,
    log_prefix: str = "",
    hooks: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Any, Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Shared anti-degradation & conditioning anchor wiring for Pass 1 and Pass 2."""
    hk = hooks or {}
    fn_audio_rope = hk.get("attach_audio_rope_phase_wrapper", attach_audio_rope_phase_wrapper)
    fn_keystone = hk.get("attach_fixed_shot_keystone_wrapper", attach_fixed_shot_keystone_wrapper)
    fn_anchor_sink = hk.get("attach_anchor_sink_wrapper", attach_anchor_sink_wrapper)
    fn_uni21d = hk.get("attach_uni21d_spectral_anchor_wrapper", attach_uni21d_spectral_anchor_wrapper)
    fn_cl21d = hk.get("attach_closed_loop_21d_anchor_wrapper", attach_closed_loop_21d_anchor_wrapper)
    fn_inloop_cl21d = hk.get("attach_inloop_cl21d_wrapper", attach_inloop_cl21d_wrapper)
    fn_root_photo = hk.get("attach_root_photo_anchor_wrapper", attach_root_photo_anchor_wrapper)
    fn_aud_anchor = hk.get("attach_audio_latent_anchor_wrapper", attach_audio_latent_anchor_wrapper)
    fn_inloop_aud = hk.get("attach_inloop_audio_anchor_wrapper", attach_inloop_audio_anchor_wrapper)
    fn_ss_aud = hk.get("attach_speech_safe_audio_wrapper", attach_speech_safe_audio_wrapper)
    fn_midblock = hk.get("attach_midblock_attn_sink_wrapper", attach_midblock_attn_sink_wrapper)
    fn_ot_inv = hk.get("attach_onetake_invariant_guard_wrapper", attach_onetake_invariant_guard_wrapper)
    fn_ot_seam = hk.get("attach_onetake_seam_identity_attn_wrapper", attach_onetake_seam_identity_attn_wrapper)
    cls_refresh_v2 = hk.get("RefreshV2", RefreshV2)

    sink_mode = getattr(cfg, "anchor_sink_mode", "Off")
    tail_aug = max(0.0, min(0.25, float(getattr(cfg, "tail_noise_aug", 0.0) or 0.0)))
    spectral_clamp = max(0.0, min(1.0, float(getattr(cfg, "spectral_clamp_strength", 0.0) or 0.0)))
    feature_guard = max(0.0, min(1.0, float(getattr(cfg, "dit_feature_guard", 0.0) or 0.0)))
    ref_balance = max(1.0, min(2.5, float(getattr(cfg, "ref_lighting_balance", 1.0) or 1.0)))
    has_ext_ref_video = has_external_video_reference(out_cond)
    lp = f"{log_prefix} " if log_prefix else ""

    model = fn_audio_rope(model, audio_rope_shift)
    model = attach_pass2_exposure_preserve_wrapper(model, None, 0, strength=0.0)

    use_clean_root_stack = (
        is_root_ref2v_enabled(sink_mode)
        and scene_root is not None
        and not has_ext_ref_video
        and spectral_clamp <= 0.0
        and not is_fixed_shot_keystone_mode(sink_mode)
    )
    eff_feature_guard = 0.0 if use_clean_root_stack else feature_guard

    persist_sinks = sink_bank_persist if sink_bank_persist is not None else sink_bank
    persist_spec = root_spectral_persist if root_spectral_persist is not None else root_spectral

    if is_fixed_shot_keystone_mode(sink_mode) and sink_bank:
        original_slot0 = out_v[:, :, 0:1].clone()
        keystone_lat = match_keystone_spatial(sink_bank[0]["latent"], out_v)
        out_v[:, :, 0:1] = keystone_lat.to(device=out_v.device, dtype=out_v.dtype)
        video_mask[:, :, 0:1] = 0.0
        masked_latent = pack_av_latent(out_v, out_a, target_latent)
        masked_latent["noise_mask"] = pack_nested_streams(video_mask, audio_mask)
        masked_latent["minimax_prefix_frames"] = int(prefix_frames)
        masked_latent["minimax_global_origin_frame"] = int(curr_global_origin)
        masked_latent["minimax_global_audio_start_tick"] = int(global_audio_start_tick)
        masked_latent["minimax_prefix_audio_ticks"] = int(prefix_audio_ticks)
        masked_latent[SINK_ANCHORS_KEY] = persist_sinks
        if persist_spec:
            masked_latent[ROOT_SPECTRAL_BASELINE_KEY] = persist_spec

        pt5_cpu = (
            parent_tail5[:, :, -5:].detach().cpu().contiguous().clone()
            if (parent_tail5 is not None and int(parent_tail5.shape[2]) >= 5)
            else None
        )
        eff_tail_aug = tail_aug if tail_aug > 0.0 else DEFAULT_KEYSTONE_TAIL_AUG
        model = fn_keystone(
            model,
            clean_video_prefix=out_v,
            original_slot0=original_slot0,
            parent_tail5=pt5_cpu,
            prefix_steps=int(prefix_steps),
            tail_noise_aug=eff_tail_aug,
            keystone_balance=DEFAULT_KEYSTONE_BALANCE,
            tail_capstone_latent=keystone_lat,
            late_lock_ratio=DEFAULT_LATE_LOCK_RATIO,
            root_spectral_baseline=root_spectral,
            spectral_clamp_strength=spectral_clamp,
            dit_feature_guard=feature_guard,
            ref_lighting_balance=ref_balance,
        )
        logger.info(
            "%s[Fixed Shot Keystone] Replaced slot 0 with Segment 1 frame 0 | prefix_steps=%d | skip_first_tail_aug=%.3f | lighting_balance=x%.1f | join_match=%s | late_lock_capstone=%.2f | spectral_clamp=%.2f | dit_guard=%.2f | ref_light=x%.1f",
            lp,
            int(prefix_steps),
            eff_tail_aug,
            DEFAULT_KEYSTONE_BALANCE,
            pt5_cpu is not None,
            DEFAULT_LATE_LOCK_RATIO,
            spectral_clamp,
            feature_guard,
            ref_balance,
        )
    else:
        anchor_count = parse_anchor_sink_count(sink_mode)
        deep_sink = is_deep_sink_mode(sink_mode)
        effective_origin = 0
        active_anchors = []
        if anchor_count > 0 and sink_bank:
            if has_ext_ref_video:
                logger.info(
                    "%s[Anchor Sink%s] External ref_video detected; skipping FL2VA cond anchor injection "
                    "to avoid end-frame pose snapping while keeping spectral clamp / DiT guard / tail aug active.",
                    lp,
                    " Deep60s+" if deep_sink else "",
                )
            else:
                target_frames = latent_steps_to_pixel_frames(int(out_v.shape[2]))
                ctx_steps = int(prefix_steps)
                seam_ref = out_v[:, :, max(0, ctx_steps - 1) : ctx_steps] if (deep_sink and ctx_steps > 0) else None
                active_anchors, effective_origin = select_active_sink_anchors(
                    sink_bank,
                    anchor_count=anchor_count,
                    global_origin_frame=curr_global_origin,
                    target_frames=target_frames,
                    relative_gap_frames=(DEEP_SINK_GAP_FRAMES if deep_sink else None),
                    reference_latent=seam_ref,
                )
                if active_anchors:
                    out_cond = inject_sink_anchor_keyframes(out_cond, active_anchors)
        if effective_origin > 0 or tail_aug > 0.0 or spectral_clamp > 0.0 or eff_feature_guard > 0.0 or ref_balance > 1.0 + 1e-4:
            model = fn_anchor_sink(
                model,
                clean_video_prefix=out_v,
                prefix_steps=int(prefix_steps),
                effective_origin_frame=effective_origin,
                tail_noise_aug=tail_aug,
                root_spectral_baseline=root_spectral,
                spectral_clamp_strength=spectral_clamp,
                dit_feature_guard=eff_feature_guard,
                ref_lighting_balance=ref_balance,
            )
            logger.info(
                "%s[Anchor Sink%s] Active=%d root anchor(s) at frames=%s (src=%s) | global_origin=%df (effective=%df) | tail_noise_aug=%.3f | spectral_clamp=%.2f | dit_guard=%.2f | ref_light=x%.1f",
                lp,
                " Deep60s+" if deep_sink else "",
                len(active_anchors),
                [a["frame_index"] for a in active_anchors],
                [a.get("source_frame_index", a["frame_index"]) for a in active_anchors],
                curr_global_origin,
                effective_origin,
                tail_aug,
                spectral_clamp,
                eff_feature_guard,
                ref_balance,
            )

    will_use_uni21d = (
        is_root_ref2v_enabled(sink_mode)
        and scene_root is not None
        and not has_ext_ref_video
        and not (tail_aug or spectral_clamp or cfg.video_context_denoise)
    )

    if allow_refresh_v2 and sink_mode in (TALKING_HEAD_MODE, ONE_TAKE_MODE):
        one_take = sink_mode == ONE_TAKE_MODE
        if tail_aug or spectral_clamp or cfg.video_context_denoise:
            logger.warning("%s[Refresh] Skipped: turn off tail noise, clamp and context denoise", lp)
        elif one_take and (has_ext_ref_video or int(prefix_steps) < 7):
            logger.info("%s[One-Take] Keeping native history for video references or short overlaps", lp)
        else:
            if scene_root is None:
                logger.warning("%s[Refresh] No usable Clip Bin scene root; keeping native history", lp)
            elif (
                not one_take
                or (verified_same_rolled and int(prefix_steps) >= 12)
                or should_refresh(scene_root, out_v[:, :, : int(prefix_steps)])
            ):
                quiet_start = None
                if sink_mode == TALKING_HEAD_MODE and th_root_audio is not None:
                    try:
                        span_q = min(int(prefix_steps), int(scene_root.shape[2])) - 2
                        quiet_start = select_quiet_window(scene_root, th_root_audio, span=span_q)
                        if quiet_start is not None:
                            logger.info("%s[Refresh] Selected quieter phase-0 root window start=%d (span=%d)", lp, quiet_start, span_q)
                    except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as exc:
                        logger.debug("%s[Refresh] Quiet window selection skipped: %s", lp, exc)
                        quiet_start = None
                (model,) = cls_refresh_v2().patch(
                    model,
                    masked_latent,
                    {"samples": scene_root},
                    2,
                    0,
                    False,
                    "0",
                    root_start=quiet_start if quiet_start is not None else -1,
                    phase_drift="Off" if (one_take or will_use_uni21d) else "C",
                )

    if is_root_ref2v_enabled(sink_mode) and scene_root is not None:
        if has_ext_ref_video:
            logger.info("%s[Ref2V-Latent] External ref_video detected; skipping implicit scene-root video ref.", lp)
            model = fn_uni21d(model, None, 0, 0.0)
        elif sink_mode == ONE_TAKE_MODE and not one_take_same_framing:
            logger.info(
                "%s[One-Take] Framing changed (framing=%.3f < 0.90); skipping Ref2V-Latent and Uni21D to prevent pullback.",
                lp,
                one_take_framing,
            )
            model = fn_uni21d(model, None, 0, 0.0)
        else:
            if sink_mode == TALKING_HEAD_MODE:
                out_cond, mk_info = append_root_multikey_ref(out_cond, scene_root, target_video=out_v)
                if mk_info is not None:
                    logger.info(
                        "%s[Ref2V-MultiKey] Appended cycle [%d:%d] + p0 keys=%s (%d ref steps) for mode=%s",
                        lp,
                        mk_info.get("video_start", mk_info.get("start_step", 0)),
                        mk_info.get("video_start", mk_info.get("start_step", 0))
                        + mk_info.get("video_steps", mk_info.get("ref_steps", 0)),
                        mk_info.get("p0_keys", []),
                        mk_info.get("total_ref_steps", mk_info.get("ref_steps", 0)),
                        sink_mode,
                    )
                if sink_mode == TALKING_HEAD_MODE and th_root_audio is not None:
                    out_cond, r2a_info = append_root_audio_ref(out_cond, th_root_audio)
                    if r2a_info is not None:
                        logger.info(
                            "%s[Ref2A-Latent] Appended native scene-root audio ref [%d:%d] (%d ticks) for mode=%s",
                            lp,
                            r2a_info["start_tick"],
                            r2a_info["end_tick"],
                            r2a_info["ref_ticks"],
                            sink_mode,
                        )
            elif rolling_promoted:
                logger.info("%s[One-Take Rolling] Skipping Ref2V-Latent on promoted scene root.", lp)
            else:
                out_cond, ref2v_info = append_root_video_ref(out_cond, scene_root, target_video=out_v)
                if ref2v_info is not None:
                    logger.info(
                        "%s[Ref2V-Latent] Appended tail scene-root video ref [%d:%d] (%d steps) for mode=%s",
                        lp,
                        ref2v_info["start_step"],
                        ref2v_info["end_step"],
                        ref2v_info["ref_steps"],
                        sink_mode,
                    )
            if will_use_uni21d:
                model = fn_uni21d(
                    model,
                    scene_root,
                    prefix_steps=int(prefix_steps),
                    gain=DEFAULT_UNI21D_GAIN,
                    same_scene_verified=verified_same_rolled,
                )
            else:
                model = fn_uni21d(model, None, 0, 0.0)
    else:
        model = fn_uni21d(model, None, 0, 0.0)

    if scene_root is not None and not has_ext_ref_video and spectral_clamp <= 0.0 and one_take_scene_match:
        if not is_fixed_shot_keystone_mode(sink_mode):
            model = fn_cl21d(
                model,
                scene_root,
                prefix_steps=int(prefix_steps),
                enabled=True,
                same_scene_verified=verified_same_rolled,
            )
            model = fn_inloop_cl21d(
                model,
                scene_root,
                prefix_steps=int(prefix_steps),
                enabled=True,
                same_scene_verified=verified_same_rolled,
            )
            model = fn_root_photo(
                model,
                scene_root,
                prefix_steps=int(prefix_steps),
                strength=1.0,
                ramp_steps=4,
                same_scene_verified=verified_same_rolled,
            )
            model = fn_aud_anchor(model, None, 0, enabled=False)
            model = fn_inloop_aud(model, None, 0, enabled=False)
            model = fn_ss_aud(
                model,
                th_root_audio,
                prefix_audio_ticks=int(prefix_audio_ticks),
                enabled=(
                    th_root_audio is not None
                    and int(prefix_audio_ticks) >= 4
                    and (sink_mode == TALKING_HEAD_MODE or one_take_scene_match)
                ),
            )
        elif is_root_ref2v_enabled(sink_mode):
            model = fn_cl21d(model, None, 0, enabled=False)
            model = fn_inloop_cl21d(model, None, 0, enabled=False)
            model = fn_aud_anchor(model, None, 0, enabled=False)
            model = fn_inloop_aud(model, None, 0, enabled=False)
            model = fn_ss_aud(model, None, 0, enabled=False)
            model = fn_root_photo(
                model,
                scene_root,
                prefix_steps=int(prefix_steps),
                strength=DEFAULT_ROOT_PHOTO_STRENGTH,
            )
        else:
            model = fn_cl21d(model, None, 0, enabled=False)
            model = fn_inloop_cl21d(model, None, 0, enabled=False)
            model = fn_aud_anchor(model, None, 0, enabled=False)
            model = fn_inloop_aud(model, None, 0, enabled=False)
            model = fn_ss_aud(model, None, 0, enabled=False)
            model = fn_root_photo(model, None, 0, 0.0)
    else:
        if sink_mode == ONE_TAKE_MODE and not one_take_scene_match:
            logger.info(
                "%s[One-Take] Scene changed (framing=%.3f < 0.65); skipping ClosedLoop21D and RootPhoto.",
                lp,
                one_take_framing,
            )
        model = fn_cl21d(model, None, 0, enabled=False)
        model = fn_inloop_cl21d(model, None, 0, enabled=False)
        model = fn_aud_anchor(model, None, 0, enabled=False)
        model = fn_inloop_aud(model, None, 0, enabled=False)
        # Moving One-Take scenes still suffer severe 32D audio drift (|dmu| 0.21-0.49,
        # ch_std 1.15-1.33, aCorr 0.54-0.82); apply conservative scene-safe SS-Audio.
        use_ot_ss_aud = bool(
            sink_mode == ONE_TAKE_MODE
            and th_root_audio is not None
            and int(prefix_audio_ticks) >= 4
            and spectral_clamp <= 0.0
        )
        model = fn_ss_aud(
            model,
            th_root_audio if use_ot_ss_aud else None,
            prefix_audio_ticks=int(prefix_audio_ticks),
            enabled=use_ot_ss_aud,
            dc_deadzone=0.06,
            dc_strength=0.30,
            corr_tol=1.20,
            corr_strength=0.22,
            ch_std_tol=1.10,
            ch_std_strength=0.40,
        )
        model = fn_midblock(model, 0, enabled=False)
        model = fn_ot_inv(model, None, 0, enabled=False)
        model = fn_ot_seam(model, 0, enabled=False)
        if (
            has_ext_ref_video
            and scene_root is not None
            and spectral_clamp <= 0.0
            and one_take_scene_match
            and not is_fixed_shot_keystone_mode(sink_mode)
        ):
            model = fn_root_photo(
                model,
                scene_root,
                prefix_steps=int(prefix_steps),
                strength=0.85,
                ramp_steps=4,
                same_scene_verified=False,
            )
        else:
            model = fn_root_photo(model, None, 0, 0.0)

    use_ot_invariant = bool(
        sink_mode == ONE_TAKE_MODE
        and not one_take_scene_match
        and (gliding_root is not None or scene_root is not None)
        and not has_ext_ref_video
        and spectral_clamp <= 0.0
        and int(prefix_steps) >= 4
    )
    model = fn_ot_inv(
        model,
        ref_video=(gliding_root if gliding_root is not None else scene_root),
        prefix_steps=int(prefix_steps),
        enabled=use_ot_invariant,
    )
    model = fn_midblock(
        model,
        prefix_steps=int(prefix_steps),
        audio_tail_scale=1.0,
        unified_split_av=True,
        enabled=(
            sink_mode == TALKING_HEAD_MODE
            and not is_fixed_shot_keystone_mode(sink_mode)
            and not has_ext_ref_video
            and ref_balance > 1.0 + 1e-4
            and int(prefix_steps) >= 4
        ),
    )
    model = fn_ot_seam(
        model,
        prefix_steps=int(prefix_steps),
        enabled=False,
    )

    # Zero-NFE copy-only prefix conditioning filters (restores exact unedited prefix on output)
    p_steps_int = int(prefix_steps)
    pref_modified = False
    raw_prefix = None
    cur_pref = None
    if p_steps_int >= 4 and int(out_v.shape[2]) >= p_steps_int:
        raw_prefix = out_v[:, :, :p_steps_int].detach().clone()
        cur_pref = raw_prefix
        if parent_tail_overshoot is not None:
            ov_payload = resolve_child_tail_overshoot_payload(
                parent_tail_overshoot,
                prefix_steps=p_steps_int,
                target_hw=(int(out_v.shape[3]), int(out_v.shape[4])),
                source_total_steps=parent_source_total_steps,
            )
            if ov_payload is not None:
                filtered_pref, ov_stats = filter_prefix_tail_overshoot(
                    cur_pref,
                    ov_payload["x0_prev"],
                    ov_payload["x0_last"],
                    strength=1.0,
                    keep_recent=DEFAULT_OVERSHOOT_KEEP_RECENT,
                    threshold=DEFAULT_OVERSHOOT_THRESHOLD,
                )
                if ov_stats.get("overshoot_applied"):
                    cur_pref = filtered_pref
                    pref_modified = True
                    logger.info(
                        "%s[TailOvershoot] Applied copy-only prefix filter | steps=%d keep_recent=%d rel_delta=%.5f max_delta=%.5f (exact prefix restored on save)",
                        lp, p_steps_int, DEFAULT_OVERSHOOT_KEEP_RECENT,
                        float(ov_stats.get("rel_delta", 0.0)), float(ov_stats.get("max_delta", 0.0)),
                    )
                else:
                    logger.debug(
                        "%s[TailOvershoot] Skipped (%s) | rel_delta=%.5f",
                        lp, ov_stats.get("reason", "noop"), float(ov_stats.get("rel_delta", 0.0)),
                    )
        ref_root_pd = gliding_root if gliding_root is not None else scene_root
        if use_ot_invariant and ref_root_pd is not None:
            sharp_pref, pd_stats = restore_prefix_detail_copy_only(cur_pref, ref_root_pd)
            if pd_stats.get("dt_applied"):
                cur_pref = sharp_pref
                pref_modified = True
                logger.info(
                    "%s[PrefixDetail] Applied copy-only prefix restore | steps=%d g21=(%.3f,%.3f) gY=(%.3f,%.3f) rms=%.5f (exact prefix restored on save)",
                    lp, p_steps_int,
                    float(pd_stats.get("dt_g_m21", 1.0)), float(pd_stats.get("dt_g_f21", 1.0)),
                    float(pd_stats.get("dt_g_mY", 1.0)), float(pd_stats.get("dt_g_fY", 1.0)),
                    float(pd_stats.get("dt_rms", 0.0)),
                )
        if pref_modified:
            out_v = out_v.clone()
            out_v[:, :, :p_steps_int] = cur_pref.to(device=out_v.device, dtype=out_v.dtype)
            masked_latent = pack_av_latent(out_v, out_a, masked_latent)

    # Always restore hard-locked video and audio prefix ticks bit-exact after sampling
    # (prevents 1-ULP ComfyUI sampler/carry drift even when copy-only filters are no-ops).
    v_ctx_denoise = float(getattr(cfg, "video_context_denoise", 0.0) or 0.0)
    video_locked = bool(
        p_steps_int >= 4
        and raw_prefix is not None
        and v_ctx_denoise <= 1e-6
        and (
            not torch.is_tensor(video_mask)
            or video_mask.ndim != 5
            or int(video_mask.shape[2]) < p_steps_int
            or float(video_mask[:, :, :p_steps_int].max().item()) <= 1e-6
        )
    )
    hard_a_ticks = 0
    raw_audio_prefix = None
    p_aud_int = max(0, int(prefix_audio_ticks or 0))
    if (
        p_aud_int >= 4
        and torch.is_tensor(out_a)
        and out_a.ndim == 4
        and int(out_a.shape[-1]) >= p_aud_int
        and torch.is_tensor(audio_mask)
        and audio_mask.ndim == 4
        and int(audio_mask.shape[-1]) >= p_aud_int
    ):
        a_locked_mask = (audio_mask[..., :p_aud_int].reshape(-1, p_aud_int).max(dim=0).values <= 1e-6)
        unlocked = (~a_locked_mask).nonzero(as_tuple=False)
        hard_a_ticks = int(unlocked[0].item()) if unlocked.numel() > 0 else p_aud_int
        if hard_a_ticks >= 4:
            raw_audio_prefix = out_a[..., :hard_a_ticks].detach().clone()
        else:
            hard_a_ticks = 0

    if pref_modified or video_locked or hard_a_ticks >= 4:
        model = attach_prefix_restore_outer_wrapper(
            model,
            raw_prefix if (pref_modified or video_locked) else None,
            p_steps_int if (pref_modified or video_locked) else 0,
            clean_audio_prefix=raw_audio_prefix,
            prefix_audio_ticks=hard_a_ticks,
            enabled=True,
        )
    else:
        model = attach_prefix_restore_outer_wrapper(model, None, 0, enabled=False)

    # Passively record this clip's pre-final Euler tail x0 forecasts for the next segment (0 extra NFE)
    if record_tail_overshoot:
        rec_steps = max(DEFAULT_OVERSHOOT_TAIL_STEPS, p_steps_int)
        model = attach_tail_forecast_recorder_wrapper(model, TailForecastBuffer(tail_steps=rec_steps), enabled=True)
    else:
        model = attach_tail_forecast_recorder_wrapper(model, None, enabled=False)

    return model, out_cond, masked_latent, out_v, video_mask


def prepare_second_pass_from_ctx(
    model: Any,
    conditioning: Any,
    first_pass_latent: Dict[str, Any],
    upscale_model: Optional[Any] = None,
    pass2_model: Optional[Any] = None,
    pass2_context_latent: Optional[Dict[str, Any]] = None,
    upscale_factor: float = 1.5,
    width: int = 0,
    height: int = 0,
    audio_mode: str = PASS2_AUDIO_MODES[0],
    hooks: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Prepare Pass-1 AV latent, conditioning, and model for High-Res / Refine Pass 2."""
    if not isinstance(first_pass_latent, dict):
        raise ValueError("MiniMaxSecondPassPrepare: 'first_pass_latent' requires an H3 LATENT dict.")
    v1, a1 = unpack_av_streams(first_pass_latent)
    if v1 is None or v1.ndim != 5:
        raise ValueError("MiniMaxSecondPassPrepare: 'first_pass_latent' requires a 5D video latent stream.")

    ctx = get_model_two_pass_ctx(model) or first_pass_latent.get(TWO_PASS_CTX_KEY) or {}
    rt = ctx.get("runtime") or {}
    pass1_ended_clean = bool(rt["ended_clean"]) if rt.get("ended_clean") is not None else True

    base_model = pass2_model if pass2_model is not None else model

    if first_pass_latent.get("minimax_edit") is not None:
        out_model = clear_pass_tracker_wrapper(base_model)
        out_model = clear_model_two_pass_ctx(out_model)
        out_latent = dict(first_pass_latent)
        out_latent.pop(TWO_PASS_CTX_KEY, None)
        logger.info("[Second Pass] Mask-edit crop detected; passing through at full resolution without upscaling.")
        return (out_model, conditioning, out_latent)

    src_h, src_w = int(v1.shape[3]), int(v1.shape[4])
    parent_hw = ctx.get("parent_hw")
    explicit_p2_ctx_v = None
    if isinstance(pass2_context_latent, dict):
        explicit_p2_ctx_v, _ = unpack_av_streams(pass2_context_latent)
        if explicit_p2_ctx_v is not None and explicit_p2_ctx_v.ndim == 5:
            if parent_hw is None:
                parent_hw = (int(explicit_p2_ctx_v.shape[3]), int(explicit_p2_ctx_v.shape[4]))
        else:
            explicit_p2_ctx_v = None
    target_h, target_w = resolve_pass2_latent_hw(
        src_h,
        src_w,
        width=width,
        height=height,
        upscale_factor=upscale_factor,
        parent_hw=parent_hw,
    )
    is_upscaling = (target_h, target_w) != (src_h, src_w)

    v2 = upscale_video_latent(v1, target_h, target_w, upscale_model=upscale_model) if is_upscaling else v1.clone()
    a2 = a1.clone() if a1 is not None else None

    video_mask = torch.ones((1, 1, v2.shape[2], target_h, target_w), device=v2.device, dtype=torch.float32)
    is_bridge = bool(ctx.get("is_bridge"))
    p_steps = int(ctx.get("prefix_steps", 0) or 0)
    cfg = ctx.get("cfg") or KVCacheConfig()

    appended_bridge_meta: Optional[Dict[str, Any]] = None
    effective_keep_ticks = int(ctx.get("keep_ticks", 0) or 0)
    if is_bridge:
        lead_steps = int(ctx.get("lead_steps", 0) or 0)
        keep_steps = int(ctx.get("keep_steps", v2.shape[2]))
        lv_hi = ctx.get("left_video_hi")
        if lead_steps > 0 and lv_hi is not None and lead_steps <= v2.shape[2]:
            lv_hi_aligned = resize_video_latent(lv_hi, target_h, target_w)
            v2[:, :, :lead_steps] = lv_hi_aligned.to(device=v2.device, dtype=v2.dtype)
            video_mask[:, :, :lead_steps] = 0.0
        rv_hi = ctx.get("right_video_hi")
        rv_hi_aligned = None
        if rv_hi is not None:
            rv_hi_aligned = resize_video_latent(rv_hi, target_h, target_w)
            if keep_steps < v2.shape[2]:
                need_r = int(v2.shape[2]) - keep_steps
                rv_restore = rv_hi_aligned[:, :, :need_r]
                v2[:, :, keep_steps:keep_steps + int(rv_restore.shape[2])] = rv_restore.to(device=v2.device, dtype=v2.dtype)
                video_mask[:, :, keep_steps:keep_steps + int(rv_restore.shape[2])] = 0.0
            elif keep_steps == int(v2.shape[2]) and ctx.get("append_right_for_pass2"):
                rv_avail = int(rv_hi_aligned.shape[2])
                if ctx.get("loop_mode") == "Seamless Loop" and ctx.get("use_loop_keyframe"):
                    r_target = ((2 - keep_steps % 5) % 5) + 5
                    if rv_avail < r_target:
                        r_target = (2 - keep_steps % 5) % 5
                    r_n = min(rv_avail, r_target) if r_target > 0 else min(rv_avail, 5)
                else:
                    valid_r = [k for k in range(1, rv_avail + 1) if (keep_steps + k) % 5 == 2]
                    r_n = max(valid_r) if valid_r else rv_avail
                if r_n > 0:
                    v2 = torch.cat([v2, rv_hi_aligned[:, :, :r_n].to(device=v2.device, dtype=v2.dtype)], dim=2)
                    video_mask = torch.cat(
                        [video_mask, torch.zeros((1, 1, r_n, target_h, target_w), device=v2.device, dtype=torch.float32)],
                        dim=2,
                    )
                    if a2 is not None:
                        effective_keep_ticks = int(a2.shape[-1])
                        full_ticks = int(round(latent_steps_to_pixel_frames(int(v2.shape[2])) * AUDIO_HZ / FPS))
                        need_a = max(1, full_ticks - effective_keep_ticks)
                        ra_src = ctx.get("right_audio_guide")
                        if ra_src is not None and torch.is_tensor(ra_src) and int(ra_src.shape[-1]) > 0:
                            take_a = min(need_a, int(ra_src.shape[-1]))
                            ra_part = ra_src[..., :take_a].to(device=a2.device, dtype=a2.dtype)
                            if take_a < need_a:
                                pad = ra_part[..., -1:].expand(*ra_part.shape[:-1], need_a - take_a)
                                ra_part = torch.cat([ra_part, pad], dim=-1)
                        else:
                            ra_part = torch.zeros((a2.shape[0], a2.shape[1], a2.shape[2], need_a), device=a2.device, dtype=a2.dtype)
                        a2 = torch.cat([a2, ra_part], dim=-1)
                    appended_bridge_meta = {
                        "project": ctx.get("project_name"),
                        "left_clip_id": ctx.get("left_clip_id") or "",
                        "rejoin_clip_id": ctx.get("rejoin_clip_id") or "",
                        "left_end_steps": ctx.get("left_end_steps"),
                        "left_end_frames": ctx.get("left_end_frames"),
                        "prefix_frames": int(ctx.get("prefix_frames") or 0),
                        "keep_steps": keep_steps,
                        "keep_frames": latent_steps_to_pixel_frames(keep_steps),
                        "keep_ticks": effective_keep_ticks,
                        "is_loop": bool(ctx.get("is_loop")),
                    }
    elif p_steps > 0 and not ctx.get("is_initial"):
        tail_hi = ctx.get("source_video_tail_hi")
        if tail_hi is None and explicit_p2_ctx_v is not None and int(explicit_p2_ctx_v.shape[2]) >= p_steps:
            tail_hi = explicit_p2_ctx_v[:, :, -p_steps:]
        if tail_hi is not None and p_steps <= v2.shape[2]:
            tail_hi_aligned = resize_video_latent(tail_hi, target_h, target_w)
            v2[:, :, :p_steps] = tail_hi_aligned.to(device=v2.device, dtype=v2.dtype)
        context_denoise = max(0.0, min(1.0, float(getattr(cfg, "video_context_denoise", 0.0) or 0.0)))
        video_mask[:, :, :p_steps] = context_denoise

    audio_mask = None
    lock_all_audio = False
    if a2 is not None:
        if audio_mode == PASS2_AUDIO_MODES[0]:
            lock_all_audio = pass1_ended_clean
        elif audio_mode == PASS2_AUDIO_MODES[1]:
            lock_all_audio = True
        else:
            lock_all_audio = False

        if lock_all_audio:
            audio_mask = torch.zeros((1, 1, a2.shape[2], a2.shape[3]), device=a2.device, dtype=torch.float32)
        else:
            prev_nm = first_pass_latent.get("noise_mask")
            prev_am = None
            if prev_nm is not None:
                _, prev_am = unpack_av_streams({"samples": prev_nm})
            if (
                prev_am is not None
                and prev_am.ndim == 4
                and int(prev_am.shape[-1]) == int(a2.shape[-1])
            ):
                audio_mask = prev_am.to(device=a2.device, dtype=torch.float32).clone()
            else:
                audio_mask = torch.ones((1, 1, a2.shape[2], a2.shape[3]), device=a2.device, dtype=torch.float32)
                if is_bridge:
                    lt = int(ctx.get("lead_ticks", 0) or 0)
                    kt = effective_keep_ticks if effective_keep_ticks > 0 else int(a2.shape[-1])
                    if lt > 0:
                        audio_mask[..., :lt] = 0.0
                    if kt < a2.shape[-1]:
                        audio_mask[..., kt:] = 0.0
                elif p_steps > 0 and ctx.get("audio_mode") != "Native Audio Guide":
                    a_steps = min(int(ctx.get("audio_steps", 0) or 0), int(a2.shape[-1]))
                    feather = max(0, min(int(ctx.get("audio_feather_ticks", 0) or 0), a_steps))
                    hard = a_steps - feather
                    if hard > 0:
                        audio_mask[..., :hard] = 0.0
                    if feather > 0:
                        idx = torch.arange(1, feather + 1, device=a2.device, dtype=torch.float32)
                        audio_mask[..., hard:a_steps] = 0.5 - 0.5 * torch.cos(torch.pi * idx / float(feather))

    has_non_initial_ctx = bool(ctx and not ctx.get("is_initial"))
    out_cond = adapt_conditioning_for_pass2(
        conditioning,
        target_h,
        target_w,
        upscale_model=upscale_model,
        strip_root_ref2v=has_non_initial_ctx,
        strip_sink_anchors=has_non_initial_ctx,
    )

    out_latent = pack_av_latent(v2, a2, first_pass_latent)
    out_latent.pop(TWO_PASS_CTX_KEY, None)
    out_latent.pop(TAIL_OVERSHOOT_KEY, None)
    if appended_bridge_meta is not None and not out_latent.get("minimax_bridge"):
        out_latent["minimax_bridge"] = appended_bridge_meta
    need_video_mask = bool(torch.amin(video_mask).item() < 1.0 - 1e-3)
    need_audio_mask = bool(audio_mask is not None and torch.amin(audio_mask).item() < 1.0 - 1e-3)
    if need_video_mask or need_audio_mask:
        if audio_mask is not None:
            out_latent["noise_mask"] = pack_nested_streams(video_mask, audio_mask)
        else:
            out_latent["noise_mask"] = video_mask
    else:
        out_latent.pop("noise_mask", None)

    if pass1_ended_clean:
        two_pass_mode = "full_refine"
    elif is_upscaling:
        two_pass_mode = "truncated_x0"
    else:
        two_pass_mode = "split_warmup"
    out_latent["minimax_two_pass_mode"] = two_pass_mode

    if is_upscaling and pass1_ended_clean and not out_latent.get("minimax_pass2_upgrade_clip_id"):
        out_latent[PASS1_VIDEO_KEY] = v1.detach().cpu().contiguous().clone()
        out_latent.pop("minimax_pass1_target_hw", None)
    elif is_upscaling and not pass1_ended_clean:
        out_latent.pop(PASS1_VIDEO_KEY, None)
        out_latent["minimax_pass1_target_hw"] = (int(src_h), int(src_w))
    else:
        out_latent.pop(PASS1_VIDEO_KEY, None)
        out_latent.pop("minimax_pass1_target_hw", None)

    out_model = clear_all_continuation_wrappers(base_model)

    if is_bridge:
        lead_steps = int(ctx.get("lead_steps", 0) or 0)
        keep_steps = int(ctx.get("keep_steps", v2.shape[2]))
        tail_aug = max(0.0, min(0.25, float(getattr(cfg, "tail_noise_aug", 0.0) or 0.0)))
        loop_mode = ctx.get("loop_mode", "Original")
        right_phase = int(ctx.get("right_phase", 0) or 0) % 5
        seamless_params = resolve_seamless_loop_params() if loop_mode == "Seamless Loop" else None
        if loop_mode == "Seamless Loop" and ctx.get("use_loop_keyframe") and bool(out_cond) and keep_steps < int(v2.shape[2]):
            keep_ticks = effective_keep_ticks
            lead_ticks = int(ctx.get("lead_ticks", 0) or 0)
            g_steps = int(ctx.get("loop_guide_steps", seamless_params["guide_steps"]))
            use_ag = bool(ctx.get("loop_audio_guide", seamless_params["audio_guide"]))
            use_left_anchor = bool(ctx.get("loop_left_anchor", seamless_params["left_anchor"]))
            r_vid_guide = rv_hi_aligned if (rv_hi_aligned is not None and int(rv_hi_aligned.shape[2]) > 0) else v2[:, :, keep_steps:]
            r_aud_ctx = ctx.get("right_audio_guide")
            r_aud = (
                r_aud_ctx
                if (use_ag and r_aud_ctx is not None and torch.is_tensor(r_aud_ctx))
                else (
                    a2[..., keep_ticks:]
                    if (use_ag and a2 is not None and 0 < keep_ticks < int(a2.shape[-1]))
                    else None
                )
            )
            l_vid = (
                v2[:, :, :lead_steps]
                if (use_left_anchor and lead_steps >= 2 and keep_steps - lead_steps >= 10)
                else None
            )
            l_aud = (
                a2[..., :lead_ticks]
                if (l_vid is not None and use_ag and a2 is not None and 0 < lead_ticks <= int(a2.shape[-1]))
                else None
            )
            out_cond = add_loop_keyframe(
                out_cond,
                r_vid_guide,
                keep_steps,
                left_video=l_vid,
                right_audio=r_aud,
                guide_steps=g_steps,
                left_audio=l_aud,
                left_guide_steps=2,
                right_phase=right_phase,
            )
        elif ctx.get("use_loop_keyframe") and bool(out_cond) and keep_steps < int(v2.shape[2]):
            out_cond = add_loop_keyframe(out_cond, v2[:, :, keep_steps:], keep_steps, right_phase=right_phase)
        spectral_clamp = max(0.0, min(1.0, float(getattr(cfg, "spectral_clamp_strength", 0.0) or 0.0)))
        feature_guard = max(0.0, min(1.0, float(getattr(cfg, "dit_feature_guard", 0.0) or 0.0)))
        ref_balance = max(1.0, min(2.5, float(getattr(cfg, "ref_lighting_balance", 1.0) or 1.0)))
        if pass1_ended_clean:
            feature_guard = 0.0
            ref_balance = min(ref_balance, 1.15)
        root_spec_hi = ctx.get("root_spectral_hi")
        if root_spec_hi is not None and parent_hw != (target_h, target_w) and ctx.get("right_video_hi") is not None:
            rv_resized = resize_video_latent(ctx["right_video_hi"], target_h, target_w)
            root_spec_p2 = extract_root_spectral_baseline(rv_resized)
        else:
            root_spec_p2 = root_spec_hi
        sink_mode_bridge = str(getattr(cfg, "anchor_sink_mode", "Off (Default)") or "Off (Default)")
        scene_root_hi = ctx.get("scene_root_hi")
        if (loop_mode == "Original" and is_root_ref2v_enabled(sink_mode_bridge)
                and not has_external_video_reference(out_cond) and scene_root_hi is not None):
            sr_p2 = resize_video_latent(scene_root_hi, target_h, target_w)
            out_cond, _ = append_root_video_ref(out_cond, sr_p2, target_video=v2)
        eff_bridge_ref_bal = 1.0 if loop_mode == "Seamless Loop" else ref_balance
        if tail_aug > 0.0 or spectral_clamp > 0.0 or feature_guard > 0.0 or eff_bridge_ref_bal > 1.0 + 1e-4:
            out_model = attach_bridge_anchor_wrapper(
                out_model,
                clean_video_prefix=v2,
                lead_steps=lead_steps,
                keep_steps=keep_steps,
                tail_noise_aug=tail_aug,
                root_spectral_baseline=root_spec_p2,
                spectral_clamp_strength=spectral_clamp,
                dit_feature_guard=feature_guard,
                ref_lighting_balance=eff_bridge_ref_bal,
                include_ref_img=False,
            )
        if loop_mode == "Seamless Loop" and lead_steps < keep_steps:
            sp_conv = float(seamless_params["convergence_strength"])
            sp_photo = float(seamless_params["photo_strength"])
            eff_p2_conv = (1.0 + 0.5 * (sp_conv - 1.0)) if pass1_ended_clean else sp_conv
            # Native SageAttention/FA K-steering on structural + lighting blocks + L->R photometric ramp.
            if lead_steps > 0 and keep_steps < int(v2.shape[2]) and (eff_p2_conv > 1.0 + 1e-4 or ref_balance > 1.0 + 1e-4):
                out_model = attach_loop_convergence_wrapper(
                    out_model,
                    lead_steps=lead_steps,
                    keep_steps=keep_steps,
                    strength=eff_p2_conv,
                    lighting_balance=ref_balance,
                )
            if spectral_clamp <= 0.0 and keep_steps < int(v2.shape[2]) and sp_photo > 1e-4:
                try:
                    from comfy.patcher_extension import WrappersMP
                    outer_key = WrappersMP.OUTER_SAMPLE
                except ImportError:
                    outer_key = "outer_sample"
                outer_wrapper = make_bridge_outer_sample_wrapper(
                    lead_steps=lead_steps,
                    keep_steps=keep_steps,
                    strength=sp_photo,
                )
                if hasattr(out_model, "add_wrapper_with_key"):
                    out_model.add_wrapper_with_key(outer_key, "minimax_h3_bridge_calib_outer", outer_wrapper)
                elif hasattr(out_model, "add_wrapper"):
                    out_model.add_wrapper(outer_key, outer_wrapper)
        elif loop_mode == "Original" and pass1_ended_clean and spectral_clamp <= 0.0 and lead_steps < keep_steps:
            left_is_p2 = ctx.get("left_hi_is_p2")
            right_is_p2 = ctx.get("right_hi_is_p2")
            has_left_ref = lead_steps > 0
            has_right_ref = keep_steps < int(v2.shape[2]) or (ctx.get("right_video_hi") is not None)
            use_left_ref = True
            use_right_ref = True
            if (
                has_left_ref
                and has_right_ref
                and isinstance(left_is_p2, bool)
                and isinstance(right_is_p2, bool)
                and left_is_p2 != right_is_p2
            ):
                use_left_ref = left_is_p2
                use_right_ref = right_is_p2
            extra_rv = None
            if use_right_ref and keep_steps >= int(v2.shape[2]) and ctx.get("right_video_hi") is not None:
                extra_rv = resize_video_latent(ctx["right_video_hi"], target_h, target_w)
            bridge_photo_ref, bridge_photo_phases = build_bridge_exposure_ref(
                v2,
                lead_steps,
                keep_steps,
                fallback_video=v1,
                use_left=use_left_ref,
                use_right=use_right_ref,
                extra_right_video=extra_rv,
                extra_right_phase=ctx.get("right_ref_phase"),
            )
            if bridge_photo_ref is not None:
                out_model = attach_pass2_exposure_preserve_wrapper(
                    out_model,
                    bridge_photo_ref,
                    prefix_steps=lead_steps,
                    end_steps=keep_steps,
                    strength=DEFAULT_PASS2_PHOTO_STRENGTH,
                    ramp_steps=4,
                    ref_phases=bridge_photo_phases,
                )
    elif has_non_initial_ctx and p_steps > 0:
        scene_root_hi = ctx.get("scene_root_hi")
        gliding_root_hi = ctx.get("gliding_root_hi")
        sink_bank_hi = ctx.get("sink_bank_hi") or []
        root_spec_hi = ctx.get("root_spectral_hi")
        pt5_hi = ctx.get("parent_tail5_hi")

        sr_p2 = resize_video_latent(scene_root_hi, target_h, target_w) if scene_root_hi is not None else None
        gl_p2 = resize_video_latent(gliding_root_hi, target_h, target_w) if gliding_root_hi is not None else None
        sinks_p2 = resize_sink_bank(sink_bank_hi, (target_h, target_w))
        if root_spec_hi is not None and parent_hw != (target_h, target_w) and sr_p2 is not None:
            spec_p2 = extract_root_spectral_baseline(sr_p2)
        else:
            spec_p2 = root_spec_hi
        pt5_p2 = resize_video_latent(pt5_hi, target_h, target_w) if pt5_hi is not None else None
        p2_audio_mask = audio_mask if audio_mask is not None else torch.ones((1, 1, 1, 1), device=v2.device, dtype=torch.float32)

        cfg_p2 = cfg
        if pass1_ended_clean:
            cfg_p2 = copy.copy(cfg)
            cfg_p2.ref_lighting_balance = 1.0
            cfg_p2.dit_feature_guard = 0.0

        out_model, out_cond, out_latent, v2, video_mask = attach_native_av_continuation_wrappers(
            model=out_model,
            out_cond=out_cond,
            masked_latent=out_latent,
            out_v=v2,
            out_a=a2,
            video_mask=video_mask,
            audio_mask=p2_audio_mask,
            target_latent=out_latent,
            cfg=cfg_p2,
            prefix_steps=p_steps,
            prefix_frames=int(ctx.get("prefix_frames", 0) or 0),
            curr_global_origin=int(ctx.get("curr_global_origin", 0) or 0),
            global_audio_start_tick=int(ctx.get("global_audio_start_tick", 0) or 0),
            prefix_audio_ticks=int(ctx.get("audio_steps", 0) or 0),
            audio_rope_shift=float(ctx.get("audio_rope_shift", 0.0) or 0.0),
            sink_bank=sinks_p2,
            root_spectral=spec_p2,
            scene_root=sr_p2,
            gliding_root=gl_p2,
            rolling_promoted=bool(ctx.get("rolling_promoted", False)),
            verified_same_rolled=bool(ctx.get("verified_same_rolled", False)),
            one_take_scene_match=bool(ctx.get("one_take_scene_match", True)),
            one_take_same_framing=bool(ctx.get("one_take_same_framing", True)),
            one_take_framing=ctx.get("one_take_framing"),
            th_root_audio=(None if lock_all_audio else ctx.get("th_root_audio")),
            parent_tail5=pt5_p2,
            sink_bank_persist=sink_bank_hi if sink_bank_hi else sinks_p2,
            root_spectral_persist=root_spec_hi if root_spec_hi else spec_p2,
            allow_refresh_v2=(not pass1_ended_clean),
            log_prefix="[Pass2]",
            hooks=hooks,
        )
        if sr_p2 is None and pass1_ended_clean and p_steps >= 2:
            out_model = attach_pass2_exposure_preserve_wrapper(
                out_model,
                v2[:, :, :p_steps],
                prefix_steps=p_steps,
                strength=DEFAULT_PASS2_PHOTO_STRENGTH,
                ramp_steps=4,
                ref_phases=tuple(t % 5 for t in range(p_steps)),
            )
    elif pass1_ended_clean and (is_upscaling or pass2_model is not None):
        out_model = attach_pass2_exposure_preserve_wrapper(
            out_model,
            v1,
            prefix_steps=0,
            strength=DEFAULT_PASS2_PHOTO_STRENGTH,
            ramp_steps=4,
        )

    logger.info(
        "[Second Pass] %dx%d -> %dx%d | prefix=%d steps | audio=%s | pass1_clean=%s | upscaler=%s | model=%s",
        src_w * 16,
        src_h * 16,
        target_w * 16,
        target_h * 16,
        p_steps,
        "locked" if lock_all_audio else ("continue" if a2 is not None else "none"),
        pass1_ended_clean,
        "model" if (is_upscaling and upscale_model is not None) else ("bilinear" if is_upscaling else "none"),
        "pass2_model" if pass2_model is not None else "shared",
    )
    return (out_model, out_cond, out_latent)
