"""Multi-window AV latent concatenation and single-pass continuous chunked VAE decode.

Keeps chained MiniMax H3 windows in latent space (aligned to the 5-token 1,4,4,4,4
video phase and 40 Hz audio grid) and decodes the combined timeline in one continuous
pass, avoiding per-clip VAE boundary seams, luminance gain matching, and waveform
crossfade workarounds.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import logging
import torch
import torch.nn.functional as F

try:
    from ..engine.h3_grid import (
        FRAME_PER_TOKEN,
        latent_steps_to_pixel_frames,
        pixel_frames_to_latent_steps,
    )
    from ..engine.clip_bin_manager import get_merge_parents, is_ancestor_clip, list_projects, load_clip_asset, load_project_index
    from .native_masked_av import latent_boundaries
    from .seam_protector import _standardize_image_tensor, _standardize_audio_dict, fit_audio_length
    from .audio_sync import align_audio_waveform_to_windows
    from .loop_seam import blend_loop_audio, repair_loop_video
    from .loop_ring_refine import refine_closed_loop_ring_seam
except (ImportError, ValueError):
    from engine.h3_grid import (
        FRAME_PER_TOKEN,
        latent_steps_to_pixel_frames,
        pixel_frames_to_latent_steps,
    )
    from engine.clip_bin_manager import get_merge_parents, is_ancestor_clip, list_projects, load_clip_asset, load_project_index
    from pipeline.native_masked_av import latent_boundaries
    from pipeline.seam_protector import _standardize_image_tensor, _standardize_audio_dict, fit_audio_length
    from pipeline.audio_sync import align_audio_waveform_to_windows
    from pipeline.loop_seam import blend_loop_audio, repair_loop_video
    from pipeline.loop_ring_refine import refine_closed_loop_ring_seam

logger = logging.getLogger("minimax_prefix_stream")

FPS = 24.0
AUDIO_HZ = 40.0
DEFAULT_AUDIO_CHUNK_CORE_TICKS = 256   # 6.4s at 40 Hz (matches tela audio_vae.cpp)
DEFAULT_AUDIO_CHUNK_HALO_TICKS = 32    # 0.8s overlap-discard halo on each side
DEFAULT_AUDIO_LATENT_CROSSFADE_TICKS = 4  # 0.1s adaptive cosine seam blend when overlap audio differs


def _extract_av_tensors(latent: Any) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Extracts (video_5d, audio_4d, meta_dict) from a ComfyUI LATENT dict or tensor."""
    if latent is None:
        return None, None, {}
    if isinstance(latent, torch.Tensor):
        if latent.ndim == 5:
            return latent, None, {}
        if latent.ndim == 4:
            return None, latent, {}
        raise ValueError(f"Unsupported bare latent tensor shape: {tuple(latent.shape)}")
    if not isinstance(latent, dict):
        raise TypeError(f"Expected LATENT dict or Tensor, got {type(latent).__name__}")

    meta = {k: v for k, v in latent.items() if k not in ("samples", "noise_mask")}
    samples = latent.get("samples")
    if samples is None:
        return None, None, meta

    if hasattr(samples, "unbind") and not isinstance(samples, torch.Tensor):
        parts = list(samples.unbind())
    elif isinstance(samples, (list, tuple)):
        parts = list(samples)
    elif isinstance(samples, torch.Tensor):
        parts = [samples]
    else:
        raise TypeError(f"Unsupported latent samples container: {type(samples).__name__}")

    video: Optional[torch.Tensor] = None
    audio: Optional[torch.Tensor] = None
    for part in parts:
        if not isinstance(part, torch.Tensor):
            continue
        if part.ndim == 5 and video is None:
            video = part
        elif part.ndim == 4 and audio is None:
            audio = part
    return video, audio, meta


def detect_latent_overlap_steps(
    prev_video: torch.Tensor,
    curr_video: torch.Tensor,
    prev_total_steps: int,
    curr_start_step: int = 0,
    max_l1_threshold: float = 0.05,
) -> Optional[Tuple[int, float]]:
    """Auto-detects the exact H3 overlap steps (5k+2) between two consecutive video latents.

    Matches prev_video[:, :, -k:] against curr_video[:, :, :k] over all phase-valid
    canonical H3 overlap lengths (2, 7, 12, 17, ... -> 5, 22, 39, 56, ... frames).
    Handles mixed-overlap lineages (e.g. 22f then 5f) even on legacy clips without metadata.
    """
    prev_t = int(prev_video.shape[2])
    curr_t = int(curr_video.shape[2])
    expected_phase = prev_total_steps % 5
    best_k: Optional[int] = None
    best_l1 = float("inf")

    for k in range(2, min(prev_t + 1, curr_t), 5):
        if (curr_start_step + k) % 5 != expected_phase:
            continue
        a = prev_video[:, :, -k:].float()
        b = curr_video[:, :, :k].to(device=a.device, dtype=torch.float32)
        if float(a.abs().mean().item()) < 1e-4 and float(b.abs().mean().item()) < 1e-4:
            continue
        l1 = float((a - b).abs().mean().item())
        if l1 < best_l1:
            best_l1 = l1
            best_k = k

    if best_k is not None and best_l1 <= max_l1_threshold:
        return best_k, best_l1
    return None


def _resolve_overlap_steps(
    clip_meta: Dict[str, Any],
    default_overlap_frames: int,
    video_t: int,
    prev_video: Optional[torch.Tensor] = None,
    curr_video: Optional[torch.Tensor] = None,
    prev_total_steps: int = 0,
    curr_start_step: int = 0,
    auto_detect: bool = True,
) -> Tuple[int, int, Optional[float]]:
    """Returns (overlap_video_steps, overlap_pixel_frames, detected_l1) for a continuation window."""
    # 1. Explicit positive metadata wins when phase-aligned (Safe Native / soft-mask / shot cuts
    #    regenerate the prefix latent, which routinely exceeds L1 auto-detection thresholds).
    raw_prefix = clip_meta.get("minimax_prefix_frames")
    if raw_prefix is not None:
        overlap_frames = int(raw_prefix)
        if overlap_frames == 0 and clip_meta.get("bridge_rejoin"):
            return 0, 0, None
        if overlap_frames > 0:
            overlap_steps = pixel_frames_to_latent_steps(overlap_frames)
            if overlap_steps >= video_t:
                raise ValueError(
                    f"Overlap ({overlap_steps} latent steps / {overlap_frames} frames) consumes "
                    f"the entire continuation window ({video_t} latent steps)"
                )
            if prev_total_steps <= 0 or ((curr_start_step + overlap_steps) % 5 == (prev_total_steps % 5)):
                actual_frames = latent_steps_to_pixel_frames(overlap_steps)
                return overlap_steps, actual_frames, None

    # 2. Legacy / metadata-free fallback: auto-detect exact overlap from latent similarity.
    if auto_detect and prev_video is not None and curr_video is not None:
        detected = detect_latent_overlap_steps(
            prev_video, curr_video, prev_total_steps=prev_total_steps, curr_start_step=curr_start_step
        )
        if detected is not None:
            k, l1 = detected
            return k, latent_steps_to_pixel_frames(k), l1

    # 3. Final fallback: explicit metadata (even if phase-mismatched so caller raises clearly) or default.
    if raw_prefix is not None:
        overlap_frames = int(raw_prefix)
    else:
        overlap_frames = int(default_overlap_frames)

    if overlap_frames <= 0:
        return 0, 0, None
    overlap_steps = pixel_frames_to_latent_steps(overlap_frames)
    if overlap_steps >= video_t:
        raise ValueError(
            f"Overlap ({overlap_steps} latent steps / {overlap_frames} frames) consumes "
            f"the entire continuation window ({video_t} latent steps)"
        )
    actual_frames = latent_steps_to_pixel_frames(overlap_steps)
    return overlap_steps, actual_frames, None


def stitch_latent_chain(
    latents: Sequence[Dict[str, Any]],
    default_overlap_frames: int = 0,
    audio_latent_crossfade_ticks: int = DEFAULT_AUDIO_LATENT_CROSSFADE_TICKS,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """Concatenates multiple chained MiniMax H3 AV windows in latent space.

    Each continuation window after index 0 strips its overlapping prefix on the
    5-token (1,4,4,4,4) video phase boundary and 40 Hz audio tick grid, producing
    a single continuous (video_latent, audio_latent) pair ready for single-pass
    chunked VAE decoding.
    """
    valid_items = [item for item in latents if item is not None]
    if not valid_items:
        raise ValueError("stitch_latent_chain requires at least one non-empty latent window")

    video_parts: List[torch.Tensor] = []
    audio_parts: List[torch.Tensor] = []
    total_video_steps = 0
    total_video_frames = 0
    total_audio_ticks = 0
    prev_raw_v_steps = 0
    prev_overlap_v_steps = 0
    prev_raw_a_ticks = 0
    prev_overlap_a_ticks = 0
    prev_global_origin_frame = 0
    prev_global_audio_start_tick: Optional[int] = None
    window_summaries: List[Dict[str, int]] = []
    ref_v_shape = None
    ref_a_shape = None

    for idx, item in enumerate(valid_items):
        v, a, meta = _extract_av_tensors(item)
        if v is None:
            raise ValueError(f"Window #{idx} is missing a 5D video latent tensor")

        if idx > 0:
            raw_parent_end = meta.get("parent_end_steps")
            if raw_parent_end is not None and int(raw_parent_end) > 0:
                target_end_steps = int(raw_parent_end)
                if target_end_steps <= prev_overlap_v_steps:
                    raise ValueError(
                        f"Window #{idx} parent_end_steps ({target_end_steps}) must exceed "
                        f"parent's overlap prefix ({prev_overlap_v_steps})"
                    )
                if target_end_steps < prev_raw_v_steps and video_parts:
                    trim_v = prev_raw_v_steps - target_end_steps
                    if trim_v >= int(video_parts[-1].shape[2]):
                        raise ValueError(
                            f"Window #{idx} parent truncation ({trim_v} steps) consumes previous kept video"
                        )
                    video_parts[-1] = video_parts[-1][:, :, :-trim_v]
                    total_video_steps -= trim_v
                    total_video_frames = latent_steps_to_pixel_frames(total_video_steps)
                    prior_frames = sum(w.get("kept_video_frames", 0) for w in window_summaries[:-1])
                    window_summaries[-1]["kept_video_steps"] = int(video_parts[-1].shape[2])
                    window_summaries[-1]["kept_video_frames"] = max(0, total_video_frames - prior_frames)
                    window_summaries[-1]["parent_truncated_to_steps"] = target_end_steps
                    if audio_parts and prev_raw_a_ticks > 0:
                        raw_parent_frames = meta.get("parent_end_frames")
                        target_end_frames = (
                            int(raw_parent_frames)
                            if raw_parent_frames is not None and int(raw_parent_frames) > 0
                            else latent_steps_to_pixel_frames(target_end_steps)
                        )
                        if prev_global_audio_start_tick is not None:
                            target_a_ticks = max(
                                1,
                                int(round((prev_global_origin_frame + target_end_frames) * AUDIO_HZ / FPS))
                                - prev_global_audio_start_tick,
                            )
                        else:
                            target_a_ticks = int(round(target_end_frames * AUDIO_HZ / FPS))
                        keep_prev_a = max(1, target_a_ticks - prev_overlap_a_ticks)
                        if keep_prev_a < int(audio_parts[-1].shape[-1]):
                            trim_a = int(audio_parts[-1].shape[-1]) - keep_prev_a
                            audio_parts[-1] = audio_parts[-1][..., :keep_prev_a]
                            total_audio_ticks -= trim_a
                            window_summaries[-1]["kept_audio_ticks"] = keep_prev_a

        if ref_v_shape is None:
            ref_v_shape = (v.shape[0], v.shape[1], v.shape[3], v.shape[4])
        else:
            cur_shape = (v.shape[0], v.shape[1], v.shape[3], v.shape[4])
            if cur_shape != ref_v_shape:
                raise ValueError(
                    f"Window #{idx} video latent geometry {cur_shape} does not match "
                    f"previous window geometry {ref_v_shape}"
                )

        start_step = int(meta.get("minimax_video_start_step", 0))
        if idx == 0:
            if start_step % 5 != 0:
                raise ValueError(
                    f"Initial window must start on 5-token phase 0, got start_step={start_step}"
                )
            v_slice = v
            overlap_steps = 0
            overlap_frames = 0
            detected_l1 = None
        else:
            overlap_steps, overlap_frames, detected_l1 = _resolve_overlap_steps(
                meta,
                default_overlap_frames=default_overlap_frames,
                video_t=int(v.shape[2]),
                prev_video=video_parts[-1] if video_parts else None,
                curr_video=v,
                prev_total_steps=total_video_steps,
                curr_start_step=start_step,
                auto_detect=not meta.get("bridge_rejoin"),
            )
            effective_phase = (start_step + overlap_steps) % 5
            expected_phase = total_video_steps % 5
            if effective_phase != expected_phase:
                raise ValueError(
                    f"Window #{idx} 5-token phase mismatch: previous chain ends at phase "
                    f"{expected_phase} (steps={total_video_steps}), but continuation starts at "
                    f"phase {effective_phase} (start_step={start_step}, overlap_steps={overlap_steps}). "
                    f"Check overlap_frames (canonical H3 overlaps are 5, 22, 39, 56, ...)."
                )
            v_slice = v[:, :, overlap_steps:]

        v_slice = v_slice.to(device=video_parts[0].device, dtype=video_parts[0].dtype) if video_parts else v_slice
        video_parts.append(v_slice)
        kept_v_steps = int(v_slice.shape[2])
        total_video_steps += kept_v_steps
        new_total_frames = latent_steps_to_pixel_frames(total_video_steps)
        kept_v_frames = max(0, new_total_frames - total_video_frames)
        total_video_frames = new_total_frames

        kept_a_ticks = 0
        audio_overlap_ticks = 0
        if a is not None:
            if ref_a_shape is None:
                ref_a_shape = (a.shape[0], a.shape[1], a.shape[2])
            else:
                cur_a_shape = (a.shape[0], a.shape[1], a.shape[2])
                if cur_a_shape != ref_a_shape:
                    raise ValueError(
                        f"Window #{idx} audio latent geometry {cur_a_shape} does not match "
                        f"previous window geometry {ref_a_shape}"
                    )

            if idx == 0 or not audio_parts:
                a_slice = a
            else:
                raw_pref_a = meta.get("minimax_prefix_audio_ticks")
                if not meta.get("bridge_rejoin") and raw_pref_a is not None and 0 < int(raw_pref_a) < int(a.shape[-1]):
                    audio_overlap_ticks = int(raw_pref_a)
                else:
                    audio_overlap_ticks = int(round(overlap_frames * AUDIO_HZ / FPS)) if overlap_frames > 0 else 0
                if audio_overlap_ticks >= int(a.shape[-1]):
                    raise ValueError(
                        f"Window #{idx} audio overlap ({audio_overlap_ticks} ticks) consumes "
                        f"entire audio latent ({a.shape[-1]} ticks)"
                    )
                xfade = min(
                    0 if meta.get("bridge_rejoin") else max(0, int(audio_latent_crossfade_ticks)),
                    audio_overlap_ticks,
                    int(audio_parts[-1].shape[-1]),
                )
                if xfade > 0:
                    prev_a = audio_parts[-1]
                    prev_tail = prev_a[..., -xfade:].float()
                    curr_head = a[..., audio_overlap_ticks - xfade:audio_overlap_ticks].to(
                        device=prev_a.device, dtype=torch.float32
                    )
                    # Only blend when overlap latents diverge (Safe Native, Native Audio Guide,
                    # feathered Masked Prefix); hard-frozen identical overlaps stay bit-exact.
                    if float((prev_tail - curr_head).abs().max().item()) > 1e-5:
                        t = torch.linspace(
                            1.0 / (xfade + 1),
                            xfade / (xfade + 1),
                            xfade,
                            device=prev_a.device,
                            dtype=torch.float32,
                        )
                        alpha = (0.5 - 0.5 * torch.cos(torch.pi * t)).view(1, 1, 1, xfade)
                        blended = (prev_tail * (1.0 - alpha) + curr_head * alpha).to(prev_a.dtype)
                        audio_parts[-1] = torch.cat([prev_a[..., :-xfade], blended], dim=-1)

                a_slice = a[..., audio_overlap_ticks:]

            a_slice = a_slice.to(device=audio_parts[0].device, dtype=audio_parts[0].dtype) if audio_parts else a_slice
            audio_parts.append(a_slice)
            kept_a_ticks = int(a_slice.shape[-1])
            total_audio_ticks += kept_a_ticks

        window_summaries.append({
            "window_index": idx,
            "overlap_video_steps": overlap_steps,
            "overlap_frames": overlap_frames,
            "overlap_l1": detected_l1,
            "kept_video_steps": kept_v_steps,
            "kept_video_frames": kept_v_frames,
            "kept_audio_ticks": kept_a_ticks,
        })
        prev_raw_v_steps = int(v.shape[2])
        prev_overlap_v_steps = overlap_steps
        prev_raw_a_ticks = int(a.shape[-1]) if a is not None else 0
        prev_overlap_a_ticks = audio_overlap_ticks if a is not None else 0
        prev_global_origin_frame = int(meta.get("minimax_global_origin_frame", 0) or 0)
        raw_g_audio = meta.get("minimax_global_audio_start_tick")
        prev_global_audio_start_tick = int(raw_g_audio) if raw_g_audio is not None else None

    combined_video = torch.cat(video_parts, dim=2)
    combined_audio = torch.cat(audio_parts, dim=-1) if audio_parts else None
    total_frames = latent_steps_to_pixel_frames(total_video_steps)

    summary = {
        "window_count": len(valid_items),
        "total_video_steps": total_video_steps,
        "total_video_frames": total_frames,
        "total_audio_ticks": total_audio_ticks,
        "windows": window_summaries,
    }
    return combined_video, combined_audio, summary


def _load_lineage_entry(project_name: str, clip_id: str, index_meta: Dict[str, Any]) -> Dict[str, Any]:
    v, a, _, _, meta = load_clip_asset(project_name, clip_id)
    entry: Dict[str, Any] = {
        "samples": (v, a) if a is not None else v,
        "clip_id": clip_id,
        "link_type": str(meta.get("link_type") or index_meta.get("link_type") or "continue").strip() or "continue",
        "minimax_video_start_step": int(meta.get("minimax_video_start_step", 0)),
        "minimax_audio_start_tick": int(meta.get("minimax_audio_start_tick", 0)),
        "has_pass2": bool(meta.get("has_pass2")),
    }
    for key in (
        "minimax_prefix_frames",
        "minimax_import_tail_frames",
        "minimax_global_origin_frame",
        "minimax_global_audio_start_tick",
        "minimax_prefix_audio_ticks",
        "parent_end_steps",
        "parent_end_frames",
        "bridge_rejoin_overlap_frames",
    ):
        if meta.get(key) is not None:
            entry[key] = int(meta[key])
    return entry


def load_bridge_context(
    project_name: str, left_latent: Dict[str, Any], original_id: str, rejoin_id: str, left_id: str,
    max_right_frames: int = 39,
) -> Dict[str, Any]:
    """Use the same overlap and parent cut points as the original export route."""
    by_id = {c["clip_id"]: c for c in load_project_index(project_name).get("clips", [])}
    original, rejoin = by_id.get(original_id), by_id.get(rejoin_id)
    if (not original or not rejoin or original.get("parent_clip_id") != left_id
            or rejoin.get("parent_clip_id") != original_id
            or original.get("link_type") == "scene_cut" or rejoin.get("link_type") == "scene_cut"):
        raise ValueError("Two-sided regeneration needs a continuation with an original predecessor and successor.")

    lv, la, left = _extract_av_tensors(left_latent)
    ov, oa, old = _extract_av_tensors(_load_lineage_entry(project_name, original_id, original))
    rv, ra, right = _extract_av_tensors(_load_lineage_entry(project_name, rejoin_id, rejoin))
    if any(z is None for z in (lv, la, ov, oa, rv, ra)):
        raise ValueError("Two-sided regeneration needs archived video and audio latents on all three clips.")

    lstart = left.get("minimax_video_start_step", 0)
    ostart = old.get("minimax_video_start_step", 0)
    rstart = right.get("minimax_video_start_step", 0)
    lend = old.get("parent_end_steps", lv.shape[2])
    oend = right.get("parent_end_steps", ov.shape[2])
    if ostart % 5 or not (0 < lend <= lv.shape[2] and 0 < oend <= ov.shape[2]):
        raise ValueError("Two-sided regeneration requires valid phase-aligned archive cut points.")

    fallback = int(right.get("minimax_prefix_frames") or 0)
    prefix_steps, prefix_frames, _ = _resolve_overlap_steps(
        old, fallback, ov.shape[2], lv[:, :, :lend], ov, lstart + lend, ostart,
    )
    right_skip, right_overlap_frames, _ = _resolve_overlap_steps(
        right, prefix_frames, rv.shape[2], ov[:, :, :oend], rv, ostart + oend, rstart,
    )
    if (not 0 < prefix_steps <= lend or oend <= prefix_steps
            or (lstart + lend - prefix_steps) % 5
            or (rstart + right_skip - ostart - oend) % 5):
        raise ValueError("Two-sided regeneration requires compatible overlaps and a nonempty replacement interval.")

    left_bounds = latent_boundaries(lend, lstart)
    left_end_frames = old.get("parent_end_frames", left_bounds[-1])
    left_end_tick = (la.shape[-1] if lend == lv.shape[2]
                     else min(la.shape[-1], round(left_end_frames * AUDIO_HZ / FPS)))
    prefix_ticks = round(prefix_frames * AUDIO_HZ / FPS)
    keep_frames = latent_boundaries(oend)[-1]
    original_end_frames = right.get("parent_end_frames", keep_frames)
    keep_ticks = (oa.shape[-1] if oend == ov.shape[2]
                  else min(oa.shape[-1], round(original_end_frames * AUDIO_HZ / FPS)))
    right_skip_ticks = round(right_overlap_frames * AUDIO_HZ / FPS)
    right_bounds = latent_boundaries(rv.shape[2] - right_skip, rstart + right_skip)
    avail_right_frames = int(right_bounds[-1]) if right_bounds else 0
    right_cap = max(22, min(int(max_right_frames), max(22, avail_right_frames // 2)))
    # Lock up to ~39 frames (2+ H3 cycles) when available so a single seam cycle does not dominate.
    right_steps, right_ticks = 0, 0
    start_tick = round(keep_frames * AUDIO_HZ / FPS)
    for steps, frames in enumerate(right_bounds[1:], start=1):
        ticks = round((keep_frames + frames) * AUDIO_HZ / FPS) - start_tick
        if frames > right_cap or right_skip_ticks + ticks > ra.shape[-1]:
            break
        right_steps, right_ticks = steps, ticks
    if left_end_tick < prefix_ticks or keep_ticks <= prefix_ticks or right_steps == 0 or right_ticks <= 0:
        raise ValueError("Two-sided regeneration has insufficient archived AV context at a cut point.")

    return {
        "left_video": lv[:, :, lend - prefix_steps:lend].clone(),
        "left_audio": la[..., left_end_tick - prefix_ticks:left_end_tick].clone(),
        "right_video": rv[:, :, right_skip:right_skip + right_steps].clone(),
        "right_audio": ra[..., right_skip_ticks:right_skip_ticks + right_ticks].clone(),
        "keep_steps": oend,
        "keep_ticks": keep_ticks,
        "keep_frames": keep_frames,
        "prefix_frames": prefix_frames,
        "bridge_rejoin_overlap_frames": right_overlap_frames,
        "right_skip_steps": int(right_skip),
        "right_phase": int((rstart + right_skip) % 5),
        "left_has_pass2": bool((left_latent.get("minimax_clip_source") or {}).get("has_pass2", False)),
        "right_has_pass2": bool(right.get("has_pass2", False)),
        "left_end_steps": lend,
        "left_end_frames": left_end_frames,
        "original_clip_id": original_id,
        "rejoin_clip_id": rejoin_id,
        "left_clip_id": left_id,
        "project": project_name,
    }


def load_tail_connect_context(
    project_name: str,
    left_latent: Optional[Dict[str, Any]],
    rejoin_id: str,
    left_id: str = "",
    left_end_steps: Optional[int] = None,
    left_end_frames: Optional[int] = None,
    max_right_frames: int = 39,
) -> Dict[str, Any]:
    """Load frozen right-side head context from any archived clip for head-to-tail or tail-only generation."""
    by_id = {c["clip_id"]: c for c in load_project_index(project_name).get("clips", [])}
    rejoin = by_id.get(rejoin_id)
    if not rejoin:
        raise ValueError("Tail-context continuation target clip was not found in the project.")

    rv, ra, right = _extract_av_tensors(_load_lineage_entry(project_name, rejoin_id, rejoin))
    if rv is None or ra is None:
        raise ValueError("Tail-context continuation needs archived video and audio latents on the target clip.")

    if left_latent is not None:
        lv, la, left = _extract_av_tensors(left_latent)
        if lv is None or la is None:
            raise ValueError("Tail-context continuation needs archived video and audio latents on both clips.")
        lstart = int(left.get("minimax_video_start_step", 0))
        lend = int(left_end_steps) if (left_end_steps and 0 < int(left_end_steps) <= lv.shape[2]) else int(lv.shape[2])
        left_bounds = latent_boundaries(lend, lstart)
        resolved_left_end_frames = int(left_end_frames) if (left_end_frames and int(left_end_frames) > 0) else left_bounds[-1]
    else:
        lend = 0
        resolved_left_end_frames = 0
    rstart = int(right.get("minimax_video_start_step", 0))

    right_skip = 0
    right_overlap_frames = 0
    if rejoin.get("parent_clip_id") and rejoin.get("link_type") != "scene_cut":
        raw_pref = right.get("minimax_prefix_frames")
        if raw_pref is not None and int(raw_pref) > 0:
            steps = pixel_frames_to_latent_steps(int(raw_pref))
            if 0 < steps < rv.shape[2]:
                right_skip = steps
                right_overlap_frames = latent_steps_to_pixel_frames(steps)
        elif rejoin.get("parent_clip_id") in by_id:
            parent_meta = by_id[rejoin["parent_clip_id"]]
            pv, _, p_info = _extract_av_tensors(_load_lineage_entry(project_name, rejoin["parent_clip_id"], parent_meta))
            if pv is not None:
                pstart = int(p_info.get("minimax_video_start_step", 0))
                pend = int(right.get("parent_end_steps") or pv.shape[2])
                pend = min(pend, int(pv.shape[2]))
                rs, rof, _ = _resolve_overlap_steps(
                    right, 0, int(rv.shape[2]), pv[:, :, :pend], rv, pstart + pend, rstart,
                )
                if 0 < rs < rv.shape[2]:
                    right_skip, right_overlap_frames = rs, rof

    right_phase = (rstart + right_skip) % 5
    right_skip_ticks = round(right_overlap_frames * AUDIO_HZ / FPS)
    right_bounds = latent_boundaries(int(rv.shape[2]) - right_skip, rstart + right_skip)
    avail_right_frames = int(right_bounds[-1]) if right_bounds else 0
    right_cap = max(22, min(int(max_right_frames), max(22, avail_right_frames // 2)))
    right_steps, right_frames, right_ticks = 0, 0, 0
    for steps, frames in enumerate(right_bounds[1:], start=1):
        ticks = round(frames * AUDIO_HZ / FPS)
        if frames > right_cap or right_skip_ticks + ticks > ra.shape[-1]:
            break
        right_steps, right_frames, right_ticks = steps, frames, ticks
    if right_steps == 0 or right_ticks <= 0:
        raise ValueError("Tail-context continuation has insufficient archived AV context on the target clip.")

    return {
        "mode": "tail_connect",
        "is_loop": is_ancestor_clip(by_id, left_id, rejoin_id, same_scene=True),
        "right_video": rv[:, :, right_skip:right_skip + right_steps].clone(),
        "right_audio": ra[..., right_skip_ticks:right_skip_ticks + right_ticks].clone(),
        "right_frames": right_frames,
        "right_phase": right_phase,
        "bridge_rejoin_overlap_frames": right_overlap_frames,
        "right_skip_steps": int(right_skip),
        "left_has_pass2": bool((left_latent.get("minimax_clip_source") or {}).get("has_pass2", False)) if left_latent is not None else False,
        "right_has_pass2": bool(right.get("has_pass2", False)),
        "left_end_steps": lend,
        "left_end_frames": resolved_left_end_frames,
        "original_clip_id": None,
        "rejoin_clip_id": rejoin_id,
        "left_clip_id": left_id,
        "project": project_name,
    }


def load_clip_bin_lineage_latents(
    project_name: str,
    end_clip_id: str,
    max_depth: int = 128,
    merge_choices: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Walks parent_clip_id from end_clip_id back to root and loads ordered AV latents.

    If end_clip_id is not in project_name (or project_name is omitted), automatically
    searches all Clip Bin projects so users wiring clip_id from Picker never need to
    re-select the project on the Stitcher node.
    """
    if not end_clip_id or not str(end_clip_id).strip():
        raise ValueError("end_clip_id must be a non-empty Clip Bin identifier")

    resolved_project = (project_name or "").strip()
    by_id: Dict[str, Any] = {}
    if resolved_project:
        index = load_project_index(resolved_project)
        by_id = {c["clip_id"]: c for c in index.get("clips", [])}

    if end_clip_id not in by_id:
        for cand_proj in list_projects():
            if cand_proj == resolved_project:
                continue
            cand_idx = load_project_index(cand_proj)
            cand_map = {c["clip_id"]: c for c in cand_idx.get("clips", [])}
            if end_clip_id in cand_map:
                resolved_project = cand_proj
                by_id = cand_map
                break

    if end_clip_id not in by_id:
        raise ValueError(f"Clip '{end_clip_id}' not found in Clip Bin project '{project_name}'")

    project_name = resolved_project

    choices = merge_choices or {}
    valid_parents = get_merge_parents(by_id) if choices else {}

    chain_ids: List[str] = []
    seen = set()
    cursor: Optional[str] = end_clip_id
    while cursor:
        if cursor in seen:
            raise ValueError(f"Cycle detected in Clip Bin lineage at '{cursor}'")
        if len(chain_ids) >= max_depth:
            raise ValueError(f"Clip Bin lineage exceeded max depth ({max_depth})")
        seen.add(cursor)
        chain_ids.append(cursor)
        meta = by_id.get(cursor)
        if meta is None:
            break
        if cursor in choices:
            parent = choices[cursor]
            if parent not in valid_parents.get(cursor, ()):
                raise ValueError("The selected merge route is no longer available on this branch.")
        else:
            parent = meta.get("parent_clip_id")
        cursor = parent if parent and parent in by_id else None

    chain_ids.reverse()
    chain = [_load_lineage_entry(project_name, cid, by_id[cid]) for cid in chain_ids]
    for idx, entry in enumerate(chain):
        if entry["clip_id"] in choices:
            take = chain[idx - 1]
            entry.update(bridge_rejoin=True, minimax_prefix_frames=take["bridge_rejoin_overlap_frames"],
                         bridge_original_clip_id=by_id[entry["clip_id"]].get("parent_clip_id"),
                         link_type="continue")
    return chain


def crop_import_window(images, audio, meta, window_frames):
    """Remove encoder-only context once, in pixel and sample coordinates."""
    head = int(meta.get("minimax_prefix_frames") or 0)
    tail = int(meta["minimax_import_tail_frames"])
    end = window_frames - tail
    if not 0 <= head < end <= window_frames <= len(images):
        raise ValueError("Invalid continuous import window")
    body = images[head:end]
    if window_frames < len(images):
        body = torch.cat((body, images[window_frames:]))
    if audio is not None:
        sr = int(audio.get("sample_rate", 32000))
        wav = audio["waveform"]
        part = wav[..., round(head * sr / FPS):round(end * sr / FPS)]
        if window_frames < len(images):
            part = torch.cat((part, wav[..., round(window_frames * sr / FPS):]), dim=-1)
        audio = dict(audio, waveform=fit_audio_length(part, round(len(body) * sr / FPS)))
    return body, audio


def _decode_contiguous_scene_slice(
    scene_chain: List[Dict[str, Any]],
    scene_start_idx: int,
    allow_trailing_halo: bool,
    resolved_project: str,
    video_vae: Any,
    audio_vae: Optional[Any] = None,
    use_context_halo: bool = True,
    fallback_overlap_frames: int = 0,
    audio_latent_crossfade_ticks: int = DEFAULT_AUDIO_LATENT_CROSSFADE_TICKS,
    audio_chunk_core_ticks: int = DEFAULT_AUDIO_CHUNK_CORE_TICKS,
    audio_chunk_halo_ticks: int = DEFAULT_AUDIO_CHUNK_HALO_TICKS,
    global_audio_normalize: bool = True,
    allow_loop: bool = True,
    repair_loop_seam: bool = False,
    ring_seam_model: Optional[Any] = None,
    ring_seam_positive: Optional[Any] = None,
    ring_seam_denoise: float = 0.0,
    ring_seam_steps: int = 4,
    ring_seam_seed: int = 0,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Decode one contiguous same-scene chain `[scene_start_idx:]` with optional leading & trailing Halo."""
    effective_start_idx = scene_start_idx
    starts_at_rejoin = scene_chain[scene_start_idx].get("bridge_rejoin", False)
    if (use_context_halo or starts_at_rejoin) and effective_start_idx > 0:
        effective_start_idx -= 1
    while effective_start_idx > 0 and int(scene_chain[effective_start_idx].get("minimax_video_start_step", 0)) % 5 != 0:
        effective_start_idx -= 1

    target_chain = scene_chain[effective_start_idx:]

    effective_fallback = int(fallback_overlap_frames)
    if effective_fallback <= 0:
        for item in reversed(scene_chain):
            pf = item.get("minimax_prefix_frames")
            if pf is not None and int(pf) > 0:
                effective_fallback = int(pf)
                break

    lead_crop_frames = 0
    lead_crop_audio_ticks = 0
    if effective_start_idx > 0:
        prev_v, _, _ = _extract_av_tensors(scene_chain[effective_start_idx - 1])
        first_v, _, first_meta = _extract_av_tensors(target_chain[0])
        if prev_v is not None and first_v is not None:
            raw_p_end = first_meta.get("parent_end_steps")
            if raw_p_end is not None and 0 < int(raw_p_end) < int(prev_v.shape[2]):
                prev_v = prev_v[:, :, :int(raw_p_end)]
            ov_steps, ov_frames, _ = _resolve_overlap_steps(
                first_meta,
                default_overlap_frames=effective_fallback,
                video_t=int(first_v.shape[2]),
                prev_video=prev_v,
                curr_video=first_v,
                prev_total_steps=int(prev_v.shape[2]),
                curr_start_step=int(first_meta.get("minimax_video_start_step", 0)),
                auto_detect=True,
            )
            if ov_steps > 0:
                lead_crop_frames = ov_frames
                raw_pref_a = first_meta.get("minimax_prefix_audio_ticks")
                if raw_pref_a is not None and int(raw_pref_a) > 0:
                    lead_crop_audio_ticks = int(raw_pref_a)
                else:
                    lead_crop_audio_ticks = int(round(ov_frames * AUDIO_HZ / FPS))

    combined_v, combined_a, summary = stitch_latent_chain(
        target_chain,
        default_overlap_frames=effective_fallback,
        audio_latent_crossfade_ticks=int(audio_latent_crossfade_ticks),
    )

    if effective_start_idx < scene_start_idx:
        walked_count = scene_start_idx - effective_start_idx
        extra_steps = sum(w["kept_video_steps"] for w in summary["windows"][:walked_count])
        extra_a_ticks = sum(w["kept_audio_ticks"] for w in summary["windows"][:walked_count])
        extra_frames = latent_steps_to_pixel_frames(extra_steps)
        if lead_crop_frames > 0:
            lead_crop_frames = extra_frames
            lead_crop_audio_ticks = extra_a_ticks
        else:
            lead_crop_frames += extra_frames
            lead_crop_audio_ticks += extra_a_ticks

    target_total_video_frames = int(summary["total_video_frames"])
    target_total_audio_ticks = int(summary["total_audio_ticks"])
    decode_lead_crop_frames = lead_crop_frames
    decode_lead_crop_audio_ticks = lead_crop_audio_ticks
    decode_total_v_frames = target_total_video_frames
    decode_total_a_ticks = target_total_audio_ticks

    scene_end_clip_id = scene_chain[-1].get("clip_id", "")
    lead_halo_v_frames = 0
    lead_halo_a_ticks = 0
    tail_halo_v_steps = 0
    tail_halo_a_ticks = 0
    closed_loop = False
    ring_seam_info: Dict[str, Any] = {"applied": False}
    if use_context_halo and allow_trailing_halo and resolved_project and scene_end_clip_id:
        idx_data = load_project_index(resolved_project)
        clips_list = idx_data.get("clips", [])
        clips_by_id = {c.get("clip_id"): c for c in clips_list}
        end_clip_v, _, _ = _extract_av_tensors(scene_chain[-1])
        end_clip_raw_steps = int(end_clip_v.shape[2]) if end_clip_v is not None else 0
        children = [
            c for c in clips_list
            if c.get("parent_clip_id") == scene_end_clip_id
            and str(c.get("link_type") or "continue") != "scene_cut"
            and (
                c.get("parent_end_steps") is None
                or int(c.get("parent_end_steps") or 0) >= end_clip_raw_steps
            )
        ]
        end_meta = clips_by_id.get(scene_end_clip_id) or {}
        rejoin_id = str(end_meta.get("bridge_rejoin_clip_id") or "").strip()
        # An explicit loop target takes precedence over later continuations of the same take.
        loop_target = bool(allow_loop and rejoin_id and rejoin_id == scene_chain[scene_start_idx].get("clip_id"))
        if children and not loop_target:
            children.sort(
                key=lambda c: (int(c.get("rating", 3)), str(c.get("created_at") or c.get("clip_id", ""))),
                reverse=True,
            )
            try:
                child_v, child_a, _, _, child_meta = load_clip_asset(resolved_project, children[0]["clip_id"])
                child_parent_end = child_meta.get("parent_end_steps")
                if child_parent_end is not None and int(child_parent_end) < end_clip_raw_steps:
                    raise ValueError("Skipping mid-clip branched child as trailing Halo")
                child_start = int(child_meta.get("minimax_video_start_step", 0))
                child_ov_steps, child_ov_frames, _ = _resolve_overlap_steps(
                    child_meta,
                    default_overlap_frames=0,
                    video_t=int(child_v.shape[2]),
                    prev_video=combined_v,
                    curr_video=child_v,
                    prev_total_steps=int(combined_v.shape[2]),
                    curr_start_step=child_start,
                    auto_detect=True,
                )
                if child_ov_steps > 0 and ((child_start + child_ov_steps) % 5 == (int(combined_v.shape[2]) % 5)):
                    avail_v = int(child_v.shape[2]) - child_ov_steps
                    take_v = min(5, avail_v)
                    if take_v > 0:
                        halo_v = child_v[:, :, child_ov_steps:child_ov_steps + take_v].to(combined_v)
                        combined_v = torch.cat([combined_v, halo_v], dim=2)
                        tail_halo_v_steps = take_v
                    if combined_a is not None and child_a is not None:
                        child_ov_a = int(round(child_ov_frames * AUDIO_HZ / FPS))
                        avail_a = int(child_a.shape[-1]) - child_ov_a
                        take_a = min(int(audio_chunk_halo_ticks), avail_a)
                        if take_a > 0:
                            halo_a = child_a[..., child_ov_a:child_ov_a + take_a].to(combined_a)
                            combined_a = torch.cat([combined_a, halo_a], dim=-1)
                            tail_halo_a_ticks = take_a
            except Exception as exc:
                logger.warning("[Lineage Decode] Skipping trailing Halo from child clip: %s", exc)
        else:
            # Closed-loop / bridge-rejoin trailing (and self-loop leading) VAE Context Halo
            if rejoin_id and rejoin_id in clips_by_id:
                try:
                    rj_entry = clips_by_id[rejoin_id]
                    rj_v, rj_a, _, _, rj_meta = load_clip_asset(resolved_project, rejoin_id)
                    if (
                        rj_v is not None
                        and tuple(rj_v.shape[:2] + rj_v.shape[3:]) == tuple(combined_v.shape[:2] + combined_v.shape[3:])
                    ):
                        rj_start = int(rj_meta.get("minimax_video_start_step", 0))
                        rj_skip = 0
                        rj_ov_frames = 0
                        if rj_entry.get("parent_clip_id") and str(rj_entry.get("link_type") or "continue") != "scene_cut":
                            raw_pref = rj_meta.get("minimax_prefix_frames")
                            if raw_pref is not None and int(raw_pref) > 0:
                                steps = pixel_frames_to_latent_steps(int(raw_pref))
                                if 0 < steps < int(rj_v.shape[2]):
                                    rj_skip = steps
                                    rj_ov_frames = latent_steps_to_pixel_frames(steps)
                        if (rj_start + rj_skip) % 5 == (int(combined_v.shape[2]) % 5):
                            base_v_steps = int(combined_v.shape[2])
                            is_self_loop = (
                                loop_target
                                and base_v_steps >= 10
                                and base_v_steps % 5 == 0
                                and (rj_start + rj_skip) % 5 == 0
                                and (target_total_video_frames - lead_crop_frames) % 17 == 0
                                and (lead_crop_frames == 0 or lead_crop_frames % 17 == 0)
                                and scene_chain[scene_start_idx].get("minimax_import_tail_frames") is None
                            )
                            lead_halo_v_tensor = None
                            lead_halo_a_tensor = None
                            body_v_start = (lead_crop_frames // 17) * 5 if lead_crop_frames > 0 else 0
                            body_a_start = max(0, int(lead_crop_audio_ticks))
                            if is_self_loop and body_v_start > 0:
                                combined_v = combined_v[:, :, body_v_start:].contiguous()
                                decode_total_v_frames = max(0, decode_total_v_frames - lead_crop_frames)
                                decode_lead_crop_frames = 0
                                body_v_start = 0
                                if combined_a is not None and body_a_start > 0 and body_a_start < int(combined_a.shape[-1]):
                                    combined_a = combined_a[..., body_a_start:].contiguous()
                                    decode_total_a_ticks = max(0, decode_total_a_ticks - body_a_start)
                                    decode_lead_crop_audio_ticks = 0
                                    body_a_start = 0
                            if (
                                is_self_loop
                                and ring_seam_model is not None
                                and ring_seam_positive is not None
                                and float(ring_seam_denoise or 0.0) > 0.0
                            ):
                                combined_v, combined_a, ring_seam_info = refine_closed_loop_ring_seam(
                                    combined_v,
                                    combined_a,
                                    body_v_start=body_v_start,
                                    body_a_start=body_a_start,
                                    model=ring_seam_model,
                                    positive=ring_seam_positive,
                                    denoise=float(ring_seam_denoise),
                                    steps=int(ring_seam_steps),
                                    seed=int(ring_seam_seed),
                                )
                            pending_lead_v_frames = 0
                            if is_self_loop:
                                take_lead_v = 5
                                lead_halo_v_tensor = combined_v[:, :, -take_lead_v:].clone()
                                pending_lead_v_frames = latent_steps_to_pixel_frames(take_lead_v)
                                if combined_a is not None and rj_a is not None and int(combined_a.shape[-1]) > 0:
                                    take_lead_a = min(
                                        int(audio_chunk_halo_ticks),
                                        int(combined_a.shape[-1]),
                                        max(1, int(round(pending_lead_v_frames * AUDIO_HZ / FPS))),
                                    )
                                    lead_halo_a_tensor = combined_a[..., -take_lead_a:].clone()

                            avail_v = int(rj_v.shape[2]) - rj_skip
                            take_v = min(5, avail_v)
                            if take_v > 0:
                                if ring_seam_info.get("applied") and body_v_start + take_v <= int(combined_v.shape[2]):
                                    halo_v = combined_v[:, :, body_v_start:body_v_start + take_v].clone()
                                else:
                                    halo_v = rj_v[:, :, rj_skip:rj_skip + take_v].to(combined_v)
                                if lead_halo_v_tensor is not None:
                                    combined_v = torch.cat([lead_halo_v_tensor, combined_v, halo_v], dim=2)
                                    lead_halo_v_frames = pending_lead_v_frames
                                else:
                                    combined_v = torch.cat([combined_v, halo_v], dim=2)
                                tail_halo_v_steps = take_v
                            if combined_a is not None and rj_a is not None:
                                rj_skip_a = int(round(rj_ov_frames * AUDIO_HZ / FPS))
                                if rj_skip and rj_meta.get("minimax_prefix_audio_ticks"):
                                    rj_skip_a = int(rj_meta["minimax_prefix_audio_ticks"])
                                avail_a = int(rj_a.shape[-1]) - rj_skip_a
                                take_a = min(int(audio_chunk_halo_ticks), avail_a)
                                if take_a > 0:
                                    if ring_seam_info.get("applied") and body_a_start + take_a <= int(combined_a.shape[-1]):
                                        halo_a = combined_a[..., body_a_start:body_a_start + take_a].clone()
                                    else:
                                        halo_a = rj_a[..., rj_skip_a:rj_skip_a + take_a].to(combined_a)
                                    if lead_halo_a_tensor is not None:
                                        combined_a = torch.cat([lead_halo_a_tensor, combined_a, halo_a], dim=-1)
                                        lead_halo_a_ticks = int(lead_halo_a_tensor.shape[-1])
                                    else:
                                        combined_a = torch.cat([combined_a, halo_a], dim=-1)
                                    tail_halo_a_ticks = take_a
                                elif lead_halo_a_tensor is not None:
                                    combined_a = torch.cat([lead_halo_a_tensor, combined_a], dim=-1)
                                    lead_halo_a_ticks = int(lead_halo_a_tensor.shape[-1])
                            closed_loop = bool(is_self_loop and tail_halo_v_steps)
                            logger.info(
                                "[Lineage Decode] Applied %s Halo from bridge_rejoin '%s' (lead=%df, tail=%d steps).",
                                "closed-loop" if is_self_loop else "bridge-rejoin",
                                rejoin_id,
                                lead_halo_v_frames,
                                tail_halo_v_steps,
                            )
                except Exception as exc:
                    logger.warning("[Lineage Decode] Skipping bridge-rejoin Halo: %s", exc)

    images = decode_video_continuous(video_vae, combined_v)
    keep_frames = max(0, decode_total_v_frames - decode_lead_crop_frames)
    v_start = lead_halo_v_frames + decode_lead_crop_frames
    images = images[v_start:v_start + keep_frames]

    audio_out: Optional[Dict[str, Any]] = None
    if audio_vae is not None and combined_a is not None:
        audio_out = decode_audio_chunked(
            audio_vae,
            combined_a,
            core_ticks=int(audio_chunk_core_ticks),
            halo_ticks=int(audio_chunk_halo_ticks),
            global_normalize=bool(global_audio_normalize),
        )
        wav = audio_out["waveform"]
        total_decoded_ticks = lead_halo_a_ticks + decode_total_a_ticks + tail_halo_a_ticks
        if total_decoded_ticks > 0:
            spt = wav.shape[-1] / float(total_decoded_ticks)
            a_start = int(round((lead_halo_a_ticks + decode_lead_crop_audio_ticks) * spt))
            a_keep = int(round(max(0, decode_total_a_ticks - decode_lead_crop_audio_ticks) * spt))
            sr = int(audio_out.get("sample_rate", 32000))
            if repair_loop_seam and closed_loop and lead_halo_a_ticks and tail_halo_a_ticks:
                cropped = blend_loop_audio(wav, a_start, a_start + a_keep, sr)
            else:
                cropped = wav[..., a_start:a_start + a_keep]
            exact_samples = int(round(int(images.shape[0]) / FPS * sr))
            win_v_frames: List[int] = []
            win_a_ticks: List[int] = []
            rem_skip_v = lead_crop_frames
            rem_skip_a = lead_crop_audio_ticks
            for w in summary.get("windows", []):
                wf = int(w.get("kept_video_frames", 0))
                wa = int(w.get("kept_audio_ticks", 0))
                if rem_skip_v >= wf:
                    rem_skip_v -= wf
                    rem_skip_a = max(0, rem_skip_a - wa)
                    continue
                take_f = wf - rem_skip_v
                take_a = max(0, wa - rem_skip_a)
                rem_skip_v = 0
                rem_skip_a = 0
                if take_f > 0 or take_a > 0:
                    win_v_frames.append(take_f)
                    win_a_ticks.append(take_a)
            cum_f = 0
            cum_a = 0
            max_drift_ticks = 0.0
            for wf, wa in zip(win_v_frames, win_a_ticks):
                cum_f += wf
                cum_a += wa
                max_drift_ticks = max(max_drift_ticks, abs(float(cum_a) - float(cum_f) * AUDIO_HZ / FPS))
            if (
                (max_drift_ticks > 0.6 or (closed_loop and cropped.shape[-1] != exact_samples))
                and exact_samples > 0
                and cropped.shape[-1] > 1
                and sum(win_v_frames) == int(images.shape[0])
                and sum(win_a_ticks) > 0
            ):
                cropped = align_audio_waveform_to_windows(
                    cropped, win_v_frames, win_a_ticks, sample_rate=sr, fps=FPS
                )
                logger.info(
                    "[Lineage Decode] Applied piecewise audio-sync alignment "
                    "(max_drift=%.2f ticks / %.1fms -> <1ms).",
                    max_drift_ticks,
                    max_drift_ticks * 1000.0 / AUDIO_HZ,
                )
            elif exact_samples > 0 and abs(cropped.shape[-1] - exact_samples) <= int(sr * 0.25):
                cropped = fit_audio_length(cropped, exact_samples)
            audio_out["waveform"] = cropped

    first = scene_chain[0]
    loop_repaired = repair_loop_seam and closed_loop and repair_loop_video(images)
    if scene_start_idx == 0 and first.get("minimax_import_tail_frames") is not None:
        full = latent_steps_to_pixel_frames(_extract_av_tensors(first)[0].shape[2])
        kept = int(summary["windows"][0]["kept_video_frames"])
        tail = max(0, first["minimax_import_tail_frames"] - (full - kept))
        images, audio_out = crop_import_window(images, audio_out, dict(first, minimax_import_tail_frames=tail), kept)
        lead_crop_frames = int(first.get("minimax_prefix_frames") or 0)
    report_info = dict(summary)
    report_info.update({
        "project_name": resolved_project,
        "start_clip_id": scene_chain[scene_start_idx].get("clip_id", ""),
        "end_clip_id": scene_end_clip_id,
        "window_count": len(scene_chain) - scene_start_idx,
        "continuous_import": first.get("minimax_import_tail_frames") is not None,
        "lead_crop_frames": lead_crop_frames,
        "lead_halo_video_frames": lead_halo_v_frames,
        "tail_halo_video_steps": tail_halo_v_steps,
        "tail_halo_audio_ticks": tail_halo_a_ticks,
        "closed_loop": closed_loop,
        "loop_video_repaired": loop_repaired,
        "ring_seam_refined": bool(ring_seam_info.get("applied")),
        "ring_seam_info": ring_seam_info,
        "output_frames": int(images.shape[0]),
    })
    return images, audio_out, report_info


def _hard_cut_join_scenes(
    decoded_scenes: List[Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]],
    resolved_project: str,
    start_clip_id: str,
    end_clip_id: str,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Join independently decoded scenes in pixel & waveform space on scene-cut boundaries."""
    ref_img = decoded_scenes[0][0]
    ref_h, ref_w = int(ref_img.shape[1]), int(ref_img.shape[2])
    img_parts: List[torch.Tensor] = []
    for s_img, _, _ in decoded_scenes:
        if int(s_img.shape[1]) != ref_h or int(s_img.shape[2]) != ref_w:
            s_nchw = s_img.permute(0, 3, 1, 2)
            s_nchw = F.interpolate(s_nchw, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
            s_img = s_nchw.permute(0, 2, 3, 1)
        img_parts.append(s_img.to(device=ref_img.device, dtype=ref_img.dtype))
    combined_images = torch.cat(img_parts, dim=0)

    first_audio = next((a for _, a, _ in decoded_scenes if a is not None and "waveform" in a), None)
    combined_audio: Optional[Dict[str, Any]] = None
    if first_audio is not None:
        sr = int(first_audio.get("sample_rate", 32000))
        ref_wf = first_audio["waveform"]
        channels = int(ref_wf.shape[1]) if ref_wf.ndim == 3 else 2
        declick = max(0, int(round(sr * 0.002)))  # 2ms anti-pop boundary micro-fade
        wav_parts: List[torch.Tensor] = []
        elapsed = 0
        continuous = any(rep.get("continuous_import") for _, _, rep in decoded_scenes)
        for idx_s, (s_img, s_aud, _) in enumerate(decoded_scenes):
            target_samples = max(1, int(round(int(s_img.shape[0]) / FPS * sr)))
            if continuous:
                target_samples = round((elapsed + len(s_img)) * sr / FPS) - round(elapsed * sr / FPS)
            elapsed += len(s_img)
            if s_aud is not None and "waveform" in s_aud:
                w = s_aud["waveform"].to(device=ref_wf.device, dtype=torch.float32)
                if w.ndim == 2:
                    w = w.unsqueeze(0)
                if int(w.shape[1]) != channels:
                    w = w[:, :1].expand(-1, channels, -1) if int(w.shape[1]) == 1 else w[:, :channels]
                w = fit_audio_length(w, target_samples)
            else:
                w = torch.zeros((1, channels, target_samples), device=ref_wf.device, dtype=torch.float32)

            if declick > 1 and int(w.shape[-1]) > 2 * declick:
                if idx_s > 0:
                    ramp_in = torch.linspace(0.0, 1.0, declick, device=w.device, dtype=w.dtype).view(1, 1, -1)
                    w = w.clone()
                    w[..., :declick] = w[..., :declick] * ramp_in
                if idx_s < len(decoded_scenes) - 1:
                    ramp_out = torch.linspace(1.0, 0.0, declick, device=w.device, dtype=w.dtype).view(1, 1, -1)
                    w = w.clone()
                    w[..., -declick:] = w[..., -declick:] * ramp_out
            wav_parts.append(w)

        combined_audio = {
            "waveform": torch.cat(wav_parts, dim=-1).to(dtype=ref_wf.dtype),
            "sample_rate": sr,
        }

    total_windows = sum(int(rep.get("window_count", 0)) for _, _, rep in decoded_scenes)
    first_rep = decoded_scenes[0][2]
    last_rep = decoded_scenes[-1][2]
    report_info = {
        "project_name": resolved_project,
        "start_clip_id": start_clip_id,
        "end_clip_id": end_clip_id,
        "window_count": total_windows,
        "scene_count": len(decoded_scenes),
        "scene_cut_count": len(decoded_scenes) - 1,
        "lead_crop_frames": int(first_rep.get("lead_crop_frames", 0)),
        "tail_halo_video_steps": int(last_rep.get("tail_halo_video_steps", 0)),
        "tail_halo_audio_ticks": int(last_rep.get("tail_halo_audio_ticks", 0)),
        "output_frames": int(combined_images.shape[0]),
        "scenes": [rep for _, _, rep in decoded_scenes],
    }
    return combined_images, combined_audio, report_info


def decode_clip_bin_lineage_range(
    project_name: str,
    end_clip_id: str,
    video_vae: Any,
    audio_vae: Optional[Any] = None,
    start_clip_id: str = "",
    use_context_halo: bool = True,
    fallback_overlap_frames: int = 0,
    audio_latent_crossfade_ticks: int = DEFAULT_AUDIO_LATENT_CROSSFADE_TICKS,
    audio_chunk_core_ticks: int = DEFAULT_AUDIO_CHUNK_CORE_TICKS,
    audio_chunk_halo_ticks: int = DEFAULT_AUDIO_CHUNK_HALO_TICKS,
    global_audio_normalize: bool = True,
    replacement_clip_id: str = "",
    merge_clip_id: str = "",
    merge_choices: Optional[Dict[str, str]] = None,
    repair_loop_seam: bool = False,
    ring_seam_model: Optional[Any] = None,
    ring_seam_positive: Optional[Any] = None,
    ring_seam_denoise: float = 0.0,
    ring_seam_steps: int = 4,
    ring_seam_seed: int = 0,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Stitches and continuously decodes a full lineage, sub-range, or single clip.

    Same-scene clips stitch in latent space and decode continuously; `scene_cut` boundaries
    split into independent scene chains so each scene decodes cleanly without VAE ghosting,
    then join via clean hard cuts in pixel & waveform space. A two-sided take rejoins
    its original successor in the same continuous latent chain.
    """
    choices = dict(merge_choices or {})
    if merge_clip_id:
        choices.setdefault(merge_clip_id, replacement_clip_id)
    full_chain = load_clip_bin_lineage_latents(project_name, end_clip_id, merge_choices=choices)
    if not full_chain:
        raise ValueError(f"Empty lineage for clip '{end_clip_id}'")
    if merge_clip_id and not any(entry["clip_id"] == merge_clip_id for entry in full_chain):
        raise ValueError("The selected merge route is no longer available on this branch.")

    resolved_project = (project_name or "").strip()
    if not resolved_project or end_clip_id not in {
        c["clip_id"] for c in load_project_index(resolved_project).get("clips", [])
    }:
        for cand_proj in list_projects():
            cand_ids = {c["clip_id"] for c in load_project_index(cand_proj).get("clips", [])}
            if end_clip_id in cand_ids:
                resolved_project = cand_proj
                break

    start_id = (start_clip_id or "").strip()
    if start_id and not any(entry["clip_id"] == start_id for entry in full_chain):
        for entry in full_chain:
            if entry.get("bridge_original_clip_id") == start_id:
                start_id = choices[entry["clip_id"]]
                break

    start_idx = 0
    if start_id:
        matches = [i for i, item in enumerate(full_chain) if item.get("clip_id") == start_id]
        if matches:
            start_idx = matches[0]
        else:
            logger.warning(
                "[Lineage Decode] start_clip_id '%s' is not an ancestor of '%s'; falling back to full lineage from root.",
                start_id, end_clip_id,
            )

    # Partition full_chain into same-scene contiguous spans [lo, hi) split at link_type == "scene_cut"
    scene_bounds: List[Tuple[int, int]] = []
    cur_lo = 0
    for idx in range(1, len(full_chain)):
        if str(full_chain[idx].get("link_type") or "continue") == "scene_cut":
            scene_bounds.append((cur_lo, idx))
            cur_lo = idx
    scene_bounds.append((cur_lo, len(full_chain)))

    active_scenes: List[Tuple[List[Dict[str, Any]], int, bool]] = []
    for s_idx, (s_lo, s_hi) in enumerate(scene_bounds):
        if s_hi <= start_idx:
            continue
        local_start = max(0, start_idx - s_lo)
        is_last_scene = (s_idx == len(scene_bounds) - 1)
        active_scenes.append((full_chain[s_lo:s_hi], local_start, is_last_scene))

    decoded_scenes: List[Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]] = []
    for scene_chain, local_start, allow_tail in active_scenes:
        decoded_scenes.append(
            _decode_contiguous_scene_slice(
                scene_chain=scene_chain,
                scene_start_idx=local_start,
                allow_trailing_halo=allow_tail,
                allow_loop=len(active_scenes) == 1,
                repair_loop_seam=repair_loop_seam,
                resolved_project=resolved_project,
                video_vae=video_vae,
                audio_vae=audio_vae,
                use_context_halo=use_context_halo,
                fallback_overlap_frames=fallback_overlap_frames,
                audio_latent_crossfade_ticks=audio_latent_crossfade_ticks,
                audio_chunk_core_ticks=audio_chunk_core_ticks,
                audio_chunk_halo_ticks=audio_chunk_halo_ticks,
                global_audio_normalize=global_audio_normalize,
                ring_seam_model=ring_seam_model if allow_tail else None,
                ring_seam_positive=ring_seam_positive if allow_tail else None,
                ring_seam_denoise=ring_seam_denoise if allow_tail else 0.0,
                ring_seam_steps=ring_seam_steps,
                ring_seam_seed=ring_seam_seed,
            )
        )

    if len(decoded_scenes) == 1:
        img, aud, rep = decoded_scenes[0]
        rep.setdefault("scene_count", 1)
        rep.setdefault("scene_cut_count", 0)
        return img, aud, rep

    return _hard_cut_join_scenes(
        decoded_scenes,
        resolved_project=resolved_project,
        start_clip_id=full_chain[start_idx].get("clip_id", ""),
        end_clip_id=end_clip_id,
    )


def decode_video_continuous(video_vae: Any, video_latent: torch.Tensor) -> torch.Tensor:
    """Decodes a multi-window video latent in a single continuous pass.

    ComfyUI's standard MiniMaxH3VideoVAE internally streams temporal chunks
    (decode_temporal) to CPU so only one chunk sits in VRAM at a time.
    """
    first_stage = getattr(video_vae, "first_stage_model", None)
    if getattr(first_stage, "noncausal", False):
        logger.warning(
            "[Latent Chain Decode] Non-causal (Sol) H3 video decoder detected: "
            "it decodes all %d latent steps at once without temporal chunking.",
            int(video_latent.shape[2]),
        )
    images = video_vae.decode(video_latent)
    return _standardize_image_tensor(images)


def measure_loop_join(video_vae, video, boundary, *, check_tail_snap: bool = False):
    """Decode the H3 groups spanning a join and measure temporal, snap, hold, and color discontinuity."""
    # Start at phase zero and retain one preceding group for the decoder blend.
    group = boundary - boundary % 5
    pre_steps = 10 if check_tail_snap else 5
    start = max(0, group - pre_steps)
    stop = min(video.shape[2], group + 7)
    frames = decode_video_continuous(video_vae, video[:, :, start:stop].contiguous())
    cut = latent_steps_to_pixel_frames(boundary - start)
    if cut < 2 or len(frames) < cut + 2:
        raise ValueError("Loop comparison requires at least two frames on each side of both joins.")
    lo = max(0, cut - (12 if check_tail_snap else 5))
    hi = min(len(frames), cut + 5)
    window = frames[lo:hi, ..., :3].float()
    center = cut - lo - 1
    change = window.diff(dim=0)
    jump = change[center]
    predicted = (change[center - 1] + change[center + 1]) * 0.5
    error = jump - predicted
    # Penalize flashes, abrupt trajectory changes, isolated held frames, color steps, and tail snaps.
    speed = change.abs().mean(dim=(1, 2, 3))
    neighbors = torch.cat((speed[:center], speed[center + 1:]))
    med_speed = float(neighbors.median().item()) if neighbors.numel() > 0 else float(speed[center].item())
    mismatch = abs(float(speed[center].item()) - med_speed)
    hold_pen = max(0.0, 0.60 * med_speed - float(speed[center].item()))
    tail_snap = 0.0
    if check_tail_snap and center >= 2:
        tail_seg = speed[max(0, center - 10):center]
        if tail_seg.numel() > 0:
            tail_snap = max(0.0, float(tail_seg.max().item()) - 1.5 * med_speed)
    flash = error.mean(dim=(0, 1)).abs().mean()
    color_jump = (window[center + 1].mean(dim=(0, 1)) - window[center].mean(dim=(0, 1))).abs().max()
    score = error.abs().mean() + 0.5 * mismatch + 0.5 * flash + 0.6 * hold_pen + 0.4 * tail_snap + 0.4 * color_jump
    return {
        "score": float(score),
        "rgb": float(speed[center]),
        "snap": float(tail_snap),
        "color": float(color_jump),
        "hold": float(hold_pen),
    }


def _latent_audio_seam_diff(audio: torch.Tensor, tick: int) -> float:
    if audio is None or not (1 <= int(tick) < int(audio.shape[-1]) - 1):
        return 0.0
    t = int(tick)
    seam = float((audio[..., t] - audio[..., t - 1]).abs().mean().item())
    lo = max(1, t - 6)
    hi = min(int(audio.shape[-1]) - 1, t + 6)
    ref = float((audio[..., lo:hi] - audio[..., lo - 1:hi - 1]).abs().mean().item())
    return max(0.0, seam - ref)


def select_loop_take(video_vae, candidates):
    """Choose one complete sampled AV take before trimming or saving any window."""
    reference = None
    best_score = float("inf")
    selected = None
    reports = []
    for name, latent in candidates:
        if latent is None:
            continue
        video, audio, meta = _extract_av_tensors(latent)
        bridge = meta.get("minimax_bridge") or {}
        keep = int(bridge.get("keep_steps", 0))
        lead = pixel_frames_to_latent_steps(int(bridge.get("prefix_frames", 0)))
        if (not bridge.get("is_loop") or video is None or audio is None
                or not 0 < lead < keep < video.shape[2]
                or not 0 < int(bridge.get("keep_ticks", 0)) < audio.shape[-1]):
            raise ValueError(f"{name} requires the full sampled loop latent before trimming.")
        route = tuple(bridge.get(key) for key in (
            "project", "left_clip_id", "left_end_steps", "rejoin_clip_id", "right_skip_steps",
            "prefix_frames", "keep_steps", "keep_ticks",
        ))
        signature = (route, video.shape, audio.shape)
        if reference is None:
            reference = signature
        elif signature != reference:
            raise ValueError("Loop candidates must use the same clips, cut, length and resolution.")
        entry_m = measure_loop_join(video_vae, video, lead, check_tail_snap=False)
        wrap_m = measure_loop_join(video_vae, video, keep, check_tail_snap=True)
        entry_s, wrap_s = entry_m["score"], wrap_m["score"]
        lead_ticks = int(round(int(bridge.get("prefix_frames", 0)) * AUDIO_HZ / FPS))
        keep_ticks = int(bridge.get("keep_ticks", 0))
        aud_err = max(_latent_audio_seam_diff(audio, lead_ticks), _latent_audio_seam_diff(audio, keep_ticks))
        # Favour a smooth return (incl. tail snap, hold, color, and audio seam) without sacrificing entry.
        score = max(entry_s, wrap_s) + 0.25 * entry_s + 0.5 * wrap_s + 0.05 * aud_err
        reports.append(
            f"{name} score={score:.5f} entry_rgb={entry_m['rgb']:.5f} wrap_rgb={wrap_m['rgb']:.5f} "
            f"snap={wrap_m['snap']:.5f} color={wrap_m['color']:.5f} aud={aud_err:.5f}"
        )
        if score < best_score:
            selected = name, latent
            best_score = score
    if selected is None:
        raise ValueError("No loop take has finite seam measurements.")
    name, latent = selected
    return latent, f"Selected {name}\n" + "\n".join(reports)


def _normalize_decoded_audio_chunk(decoded: Any, expected_ticks: int) -> Tuple[torch.Tensor, Optional[int]]:
    """Normalizes a single vae.decode(audio_chunk) return to [B, C, L]."""
    sample_rate = None
    if isinstance(decoded, dict) and "waveform" in decoded:
        sample_rate = decoded.get("sample_rate")
        wav = decoded["waveform"]
    elif isinstance(decoded, torch.Tensor):
        wav = decoded
    else:
        std_dict = _standardize_audio_dict(decoded)
        if std_dict is None or "waveform" not in std_dict:
            raise RuntimeError(f"Unsupported audio VAE decode output type: {type(decoded).__name__}")
        return std_dict["waveform"], std_dict.get("sample_rate")

    if wav.ndim == 2:
        wav = wav.unsqueeze(0)
    elif wav.ndim != 3:
        raise RuntimeError(f"Unexpected audio VAE decode tensor shape: {tuple(wav.shape)}")

    # ComfyUI VAE.decode returns [B, samples, channels] (e.g. [1, 32000, 2]),
    # whereas direct MiniMaxH3AudioVAE.decode returns [B, channels, samples] ([1, 2, 32000]).
    if wav.shape[-1] <= 8 and wav.shape[1] > wav.shape[-1]:
        wav = wav.movedim(-1, 1)
    elif expected_ticks > 0 and wav.shape[-1] < expected_ticks and wav.shape[1] >= expected_ticks:
        wav = wav.movedim(-1, 1)

    return wav, sample_rate


def decode_audio_chunked(
    audio_vae: Any,
    audio_latent: torch.Tensor,
    core_ticks: int = DEFAULT_AUDIO_CHUNK_CORE_TICKS,
    halo_ticks: int = DEFAULT_AUDIO_CHUNK_HALO_TICKS,
    sample_rate: Optional[int] = None,
    global_normalize: bool = True,
) -> Dict[str, Any]:
    """Decodes a multi-window H3 audio latent with overlap-discard temporal chunking.

    Uses core_ticks=256 (6.4s) + halo_ticks=32 (0.8s each side), matching
    sfumato-ai/tela's BigVGAN chunked decoder, then applies a single global
    normalization across the full waveform to avoid per-clip loudness jumps.
    """
    if audio_latent.ndim != 4:
        raise ValueError(f"Expected 4D audio latent [B, C, S, T], got {tuple(audio_latent.shape)}")

    total_ticks = int(audio_latent.shape[-1])
    if total_ticks <= 0:
        raise ValueError("Cannot decode an empty audio latent (T=0)")

    core = max(1, int(core_ticks))
    halo = max(0, int(halo_ticks))
    max_single = core + 2 * halo

    detected_sr = sample_rate
    if total_ticks <= max_single:
        raw = audio_vae.decode(audio_latent)
        waveform, sr_out = _normalize_decoded_audio_chunk(raw, total_ticks)
        if detected_sr is None:
            detected_sr = sr_out
    else:
        pieces: List[torch.Tensor] = []
        for s0 in range(0, total_ticks, core):
            s1 = min(s0 + core, total_ticks)
            lo = max(0, s0 - halo)
            hi = min(total_ticks, s1 + halo)
            chunk_ticks = hi - lo

            raw_chunk = audio_vae.decode(audio_latent[..., lo:hi])
            chunk_wav, sr_out = _normalize_decoded_audio_chunk(raw_chunk, chunk_ticks)
            if detected_sr is None and sr_out is not None:
                detected_sr = sr_out

            samples_per_tick = chunk_wav.shape[-1] / float(chunk_ticks)
            crop_start = int(round((s0 - lo) * samples_per_tick))
            crop_end = int(round((s1 - lo) * samples_per_tick))
            piece = chunk_wav[..., crop_start:crop_end].cpu()
            # Apply a 2ms (64-sample @ 32kHz) raised-cosine micro-crossfade inside the
            # already-decoded left halo overlap so chunk boundaries are strictly C1-smooth
            # without altering total length or phase alignment.
            if pieces and halo > 0 and crop_start > 1:
                xf = min(64, crop_start, int(pieces[-1].shape[-1]))
                if xf >= 4:
                    prev_tail = pieces[-1][..., -xf:].float()
                    curr_pre = chunk_wav[..., crop_start - xf : crop_start].cpu().float()
                    t_xf = torch.linspace(1.0 / (xf + 1), xf / (xf + 1), xf, dtype=torch.float32)
                    w_xf = (0.5 - 0.5 * torch.cos(torch.pi * t_xf)).view(1, 1, xf)
                    blended = (prev_tail * (1.0 - w_xf) + curr_pre * w_xf).to(pieces[-1].dtype)
                    pieces[-1] = torch.cat([pieces[-1][..., :-xf], blended], dim=-1)
            pieces.append(piece)

        waveform = torch.cat(pieces, dim=-1)

    if detected_sr is None:
        detected_sr = getattr(
            audio_vae,
            "audio_sample_rate_output",
            getattr(audio_vae, "audio_sample_rate", 32000),
        )
    if global_normalize:
        try:
            from .audio_stabilizer import stabilize_audio_waveform
        except (ImportError, ValueError):
            from pipeline.audio_stabilizer import stabilize_audio_waveform
        waveform = stabilize_audio_waveform(
            waveform,
            sample_rate=int(detected_sr),
            anti_clip=True,
            ceiling=0.95,
            prevent_runaway=True,
            tame_high_freq=True,
            highpass_rumble=True,
            suppress_pause_hiss=True,
            level_long_chain=True,
        )
    return {"waveform": waveform, "sample_rate": int(detected_sr)}



def decode_single_clip_with_context(
    video_vae: Any,
    curr_latent: Dict[str, Any],
    audio_vae: Optional[Any] = None,
    prev_latent: Optional[Dict[str, Any]] = None,
    fallback_overlap_frames: int = 0,
    audio_chunk_core_ticks: int = DEFAULT_AUDIO_CHUNK_CORE_TICKS,
    audio_chunk_halo_ticks: int = DEFAULT_AUDIO_CHUNK_HALO_TICKS,
    global_audio_normalize: bool = True,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Decodes a newly sampled single clip together with the full previous clip when available.

    Merges [prev_latent + curr_body] in latent space (auto-detecting exact overlap),
    runs one continuous chunked Video + Audio VAE decode pass so opening frames and
    audio share full temporal/normalization context with the previous clip, then
    precisely crops out only the new clip body.
    """
    curr_v, curr_a, curr_meta = _extract_av_tensors(curr_latent)
    if curr_v is None:
        raise ValueError("decode_single_clip_with_context requires a 5D video latent in curr_latent")

    if curr_meta.get("minimax_import_tail_frames") is not None:
        images = decode_video_continuous(video_vae, curr_v)
        sound = None
        if audio_vae is not None and curr_a is not None:
            sound = decode_audio_chunked(audio_vae, curr_a, core_ticks=int(audio_chunk_core_ticks),
                                         halo_ticks=int(audio_chunk_halo_ticks),
                                         sample_rate=curr_meta.get("sample_rate"),
                                         global_normalize=bool(global_audio_normalize))
        images, sound = crop_import_window(images, sound, curr_meta, latent_steps_to_pixel_frames(curr_v.shape[2]))
        return images, sound, dict(used_prev_context=False, lead_crop_frames=curr_meta.get("minimax_prefix_frames", 0),
                                   output_frames=len(images), decoded_video_steps=int(curr_v.shape[2]))
    bridge = curr_meta.get("minimax_bridge")
    if bridge:
        if (curr_v.shape[2] <= bridge["keep_steps"] or curr_a is None
                or curr_a.shape[-1] <= bridge["keep_ticks"]):
            raise ValueError("Two-sided preview requires the full sampled window including right-side context.")
        tail_crop_frames = latent_steps_to_pixel_frames(curr_v.shape[2]) - bridge["keep_frames"]
        tail_crop_ticks = curr_a.shape[-1] - bridge["keep_ticks"]
        curr_latent = dict(curr_latent, parent_end_steps=bridge["left_end_steps"],
                           parent_end_frames=bridge["left_end_frames"])
    else:
        tail_crop_frames = tail_crop_ticks = 0

    used_prev_context = False
    lead_crop_frames = 0
    lead_crop_audio_ticks = 0
    combined_v = curr_v
    combined_a = curr_a
    total_video_frames = latent_steps_to_pixel_frames(int(curr_v.shape[2]))
    total_audio_ticks = int(curr_a.shape[-1]) if curr_a is not None else 0

    if prev_latent is not None:
        prev_v, _, prev_meta = _extract_av_tensors(prev_latent)
        if prev_v is not None:
            try:
                prev_start = int(prev_meta.get("minimax_video_start_step", 0))
                if prev_start % 5 != 0:
                    raise ValueError(f"prev_latent start_step={prev_start} is not phase-0 aligned")
                combined_v, combined_a, summary = stitch_latent_chain(
                    [prev_latent, curr_latent],
                    default_overlap_frames=int(fallback_overlap_frames),
                )
                prev_steps = int(summary["windows"][0]["kept_video_steps"])
                lead_crop_frames = latent_steps_to_pixel_frames(prev_steps)
                lead_crop_audio_ticks = int(summary["windows"][0]["kept_audio_ticks"])
                total_video_frames = int(summary["total_video_frames"])
                total_audio_ticks = int(summary["total_audio_ticks"])
                used_prev_context = True
            except Exception as exc:
                logger.warning(
                    "[Context AV Decode] Could not merge prev_latent (%s); decoding curr_latent alone.",
                    exc,
                )

    if not used_prev_context:
        prefix_frames = int(curr_meta.get("minimax_prefix_frames", 0) or 0)
        if prefix_frames > 0 and prefix_frames < total_video_frames:
            lead_crop_frames = prefix_frames
            raw_pref_a = curr_meta.get("minimax_prefix_audio_ticks")
            if raw_pref_a is not None and 0 < int(raw_pref_a) < total_audio_ticks:
                lead_crop_audio_ticks = int(raw_pref_a)
            else:
                lead_crop_audio_ticks = int(round(prefix_frames * AUDIO_HZ / FPS))

    images = decode_video_continuous(video_vae, combined_v)
    keep_frames = max(0, total_video_frames - lead_crop_frames - tail_crop_frames)
    images = images[lead_crop_frames:lead_crop_frames + keep_frames]

    audio_out: Optional[Dict[str, Any]] = None
    if audio_vae is not None and combined_a is not None:
        audio_out = decode_audio_chunked(
            audio_vae,
            combined_a,
            core_ticks=int(audio_chunk_core_ticks),
            halo_ticks=int(audio_chunk_halo_ticks),
            sample_rate=curr_meta.get("sample_rate"),
            global_normalize=bool(global_audio_normalize),
        )
        wav = audio_out["waveform"]
        if total_audio_ticks > 0:
            spt = wav.shape[-1] / float(total_audio_ticks)
            a_start = int(round(lead_crop_audio_ticks * spt))
            a_keep = int(round(max(0, total_audio_ticks - lead_crop_audio_ticks - tail_crop_ticks) * spt))
            cropped = wav[..., a_start:a_start + a_keep]
            sr = int(audio_out.get("sample_rate", 32000))
            exact_samples = int(round(int(images.shape[0]) / FPS * sr))
            if exact_samples > 0 and abs(cropped.shape[-1] - exact_samples) <= int(sr * 0.25):
                cropped = fit_audio_length(cropped, exact_samples)
            audio_out["waveform"] = cropped

    info = {
        "used_prev_context": used_prev_context,
        "lead_crop_frames": lead_crop_frames,
        "output_frames": int(images.shape[0]),
        "decoded_video_steps": int(combined_v.shape[2]),
    }
    return images, audio_out, info
