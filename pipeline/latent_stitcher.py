"""Multi-window AV latent concatenation and single-pass continuous chunked VAE decode.

Keeps chained MiniMax H3 windows in latent space (aligned to the 5-token 1,4,4,4,4
video phase and 40 Hz audio grid) and decodes the combined timeline in one continuous
pass, avoiding per-clip VAE boundary seams, luminance gain matching, and waveform
crossfade workarounds.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import logging
import torch

try:
    from ..engine.h3_grid import (
        FRAME_PER_TOKEN,
        latent_steps_to_pixel_frames,
        pixel_frames_to_latent_steps,
    )
    from ..engine.clip_bin_manager import list_projects, load_clip_asset, load_project_index
    from .seam_protector import _standardize_image_tensor, _standardize_audio_dict, fit_audio_length
except (ImportError, ValueError):
    from engine.h3_grid import (
        FRAME_PER_TOKEN,
        latent_steps_to_pixel_frames,
        pixel_frames_to_latent_steps,
    )
    from engine.clip_bin_manager import list_projects, load_clip_asset, load_project_index
    from pipeline.seam_protector import _standardize_image_tensor, _standardize_audio_dict, fit_audio_length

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
    total_audio_ticks = 0
    window_summaries: List[Dict[str, int]] = []
    ref_v_shape = None
    ref_a_shape = None

    for idx, item in enumerate(valid_items):
        v, a, meta = _extract_av_tensors(item)
        if v is None:
            raise ValueError(f"Window #{idx} is missing a 5D video latent tensor")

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
                auto_detect=True,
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

        kept_a_ticks = 0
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
                audio_overlap_ticks = int(round(overlap_frames * AUDIO_HZ / FPS)) if overlap_frames > 0 else 0
                if audio_overlap_ticks >= int(a.shape[-1]):
                    raise ValueError(
                        f"Window #{idx} audio overlap ({audio_overlap_ticks} ticks) consumes "
                        f"entire audio latent ({a.shape[-1]} ticks)"
                    )
                xfade = min(
                    max(0, int(audio_latent_crossfade_ticks)),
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
            "kept_audio_ticks": kept_a_ticks,
        })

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


def load_clip_bin_lineage_latents(
    project_name: str,
    end_clip_id: str,
    max_depth: int = 128,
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
        parent = meta.get("parent_clip_id")
        cursor = parent if parent and parent in by_id else None

    chain_ids.reverse()
    loaded: List[Dict[str, Any]] = []
    for cid in chain_ids:
        v, a, _, _, meta = load_clip_asset(project_name, cid)
        entry: Dict[str, Any] = {
            "samples": (v, a) if a is not None else v,
            "clip_id": cid,
            "minimax_video_start_step": int(meta.get("minimax_video_start_step", 0)),
            "minimax_audio_start_tick": int(meta.get("minimax_audio_start_tick", 0)),
        }
        if meta.get("minimax_prefix_frames") is not None:
            entry["minimax_prefix_frames"] = int(meta["minimax_prefix_frames"])
        loaded.append(entry)
    return loaded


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
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Stitches and continuously decodes a full lineage, sub-range, or single clip.

    When use_context_halo is True:
    - Sub-range / single continuation clips keep their leading overlap prefix during
      VAE decode and crop it afterwards so opening frames keep full temporal context.
    - If a child clip exists after end_clip_id in the project, borrows up to 5 video
      latent steps (1 H3 5-token cycle) and 32 audio ticks as a trailing Halo during
      decode and crops them afterwards to eliminate tail padding / BigVGAN boundary artifacts.
    """
    full_chain = load_clip_bin_lineage_latents(project_name, end_clip_id)
    if not full_chain:
        raise ValueError(f"Empty lineage for clip '{end_clip_id}'")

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

    # When use_context_halo is True and we start mid-chain, bring along the FULL previous clip
    # (and walk further back if needed for phase-0 alignment) so both Video VAE and Audio VAE
    # (including global audio normalization and noncausal decoders) see full preceding context.
    effective_start_idx = start_idx
    if use_context_halo and effective_start_idx > 0:
        effective_start_idx -= 1
    while effective_start_idx > 0 and int(full_chain[effective_start_idx].get("minimax_video_start_step", 0)) % 5 != 0:
        effective_start_idx -= 1

    target_chain = full_chain[effective_start_idx:]

    effective_fallback = int(fallback_overlap_frames)
    if effective_fallback <= 0:
        # Backward compatibility for mixed legacy + new lineages (e.g. older Safe Native clips
        # with minimax_prefix_frames=None followed by newer clips that record it): borrow the
        # latest explicit overlap from the same lineage as a last-resort fallback if L1 auto-detect fails.
        for item in reversed(full_chain):
            pf = item.get("minimax_prefix_frames")
            if pf is not None and int(pf) > 0:
                effective_fallback = int(pf)
                break

    lead_crop_frames = 0
    lead_crop_audio_ticks = 0
    if effective_start_idx > 0:
        prev_v, _, _ = _extract_av_tensors(full_chain[effective_start_idx - 1])
        first_v, _, first_meta = _extract_av_tensors(target_chain[0])
        if prev_v is not None and first_v is not None:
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
                lead_crop_audio_ticks = int(round(ov_frames * AUDIO_HZ / FPS))

    combined_v, combined_a, summary = stitch_latent_chain(
        target_chain,
        default_overlap_frames=effective_fallback,
        audio_latent_crossfade_ticks=int(audio_latent_crossfade_ticks),
    )

    # Crop all preceding context clips that were prepended before start_idx
    if effective_start_idx < start_idx:
        walked_count = start_idx - effective_start_idx
        extra_steps = sum(w["kept_video_steps"] for w in summary["windows"][:walked_count])
        extra_a_ticks = sum(w["kept_audio_ticks"] for w in summary["windows"][:walked_count])
        # First window starts on phase 0; total frames covered by the first extra_steps steps
        extra_frames = latent_steps_to_pixel_frames(extra_steps)
        if lead_crop_frames > 0:
            # lead_crop_frames was already part of target_chain[0]; total frames of walked clips is extra_frames
            lead_crop_frames = extra_frames
            lead_crop_audio_ticks = extra_a_ticks
        else:
            lead_crop_frames += extra_frames
            lead_crop_audio_ticks += extra_a_ticks

    target_total_video_frames = int(summary["total_video_frames"])
    target_total_audio_ticks = int(summary["total_audio_ticks"])

    tail_halo_v_steps = 0
    tail_halo_a_ticks = 0
    if use_context_halo and resolved_project:
        idx_data = load_project_index(resolved_project)
        children = [
            c for c in idx_data.get("clips", [])
            if c.get("parent_clip_id") == end_clip_id
        ]
        if children:
            # Prefer highest-rated, then newest child as trailing Halo (avoid borrowing from 1-star rejects)
            children.sort(
                key=lambda c: (int(c.get("rating", 3)), str(c.get("created_at") or c.get("clip_id", ""))),
                reverse=True,
            )
            try:
                child_v, child_a, _, _, child_meta = load_clip_asset(resolved_project, children[0]["clip_id"])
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

    images = decode_video_continuous(video_vae, combined_v)
    keep_frames = max(0, target_total_video_frames - lead_crop_frames)
    images = images[lead_crop_frames:lead_crop_frames + keep_frames]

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
        total_decoded_ticks = target_total_audio_ticks + tail_halo_a_ticks
        if total_decoded_ticks > 0:
            spt = wav.shape[-1] / float(total_decoded_ticks)
            a_start = int(round(lead_crop_audio_ticks * spt))
            a_keep = int(round(max(0, target_total_audio_ticks - lead_crop_audio_ticks) * spt))
            cropped = wav[..., a_start:a_start + a_keep]
            # Lock final audio sample count to exact video duration (prevents multi-clip 40Hz/24fps drift)
            sr = int(audio_out.get("sample_rate", 32000))
            exact_samples = int(round(int(images.shape[0]) / FPS * sr))
            if exact_samples > 0 and abs(cropped.shape[-1] - exact_samples) <= int(sr * 0.25):
                cropped = fit_audio_length(cropped, exact_samples)
            audio_out["waveform"] = cropped

    report_info = dict(summary)
    report_info.update({
        "project_name": resolved_project,
        "start_clip_id": target_chain[0].get("clip_id", ""),
        "end_clip_id": end_clip_id,
        "lead_crop_frames": lead_crop_frames,
        "tail_halo_video_steps": tail_halo_v_steps,
        "tail_halo_audio_ticks": tail_halo_a_ticks,
        "output_frames": int(images.shape[0]),
    })
    return images, audio_out, report_info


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
            pieces.append(chunk_wav[..., crop_start:crop_end].cpu())

        waveform = torch.cat(pieces, dim=-1)

    if global_normalize:
        std = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
        waveform = waveform / std.clamp_min(1.0)

    if detected_sr is None:
        detected_sr = getattr(
            audio_vae,
            "audio_sample_rate_output",
            getattr(audio_vae, "audio_sample_rate", 32000),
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
            lead_crop_audio_ticks = int(round(prefix_frames * AUDIO_HZ / FPS))

    images = decode_video_continuous(video_vae, combined_v)
    keep_frames = max(0, total_video_frames - lead_crop_frames)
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
            a_keep = int(round(max(0, total_audio_ticks - lead_crop_audio_ticks) * spt))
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
