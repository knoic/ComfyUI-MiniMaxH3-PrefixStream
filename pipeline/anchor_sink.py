"""Global-RoPE sparse root anchors (Attention Sink) and asymmetric tail noise augmentation.

Mitigates multi-segment autoregressive drift in MiniMax H3 continuation without
increasing VRAM to single-pass long-video levels:

1. Sparse Root Anchors + Global RoPE:
   Keeps 1-3 clean latent frames from Segment 1 (never overwritten by later
   segments) as frozen cond tokens at their original RoPE time coordinates
   (t = cursor + 0, ...), while shifting the current window's target video/audio
   and local guides forward along the RoPE time axis to their true elapsed
   position (clamped inside H3's native 362-frame trained RoPE span).

2. Asymmetric Condition Noise Augmentation (History Noise Aug):
   Clean root anchors stay at VISUAL_COND_TIMESTEP = 0.999 (full trust for
   sharpness, skin texture, lighting, and identity), while the inherited motion
   tail fed into the DiT receives mild Flow-Matching noise augmentation at
   sigma_tail = min(tail_noise_aug, sigma_v) with a matching per-row timestep
   t_tail = 1 - sigma_tail. Because the outer KSamplerX0Inpaint denoise_mask
   stays 0 on the prefix, the saved/stitched prefix latent remains bit-exact.
"""

import copy
import math
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple
import logging
import torch
import torch.nn.functional as F

try:
    from ..engine.h3_grid import FRAME_PER_TOKEN
    from .long_video_director import _pad_keyframe_spatial
except (ImportError, ValueError):
    from engine.h3_grid import FRAME_PER_TOKEN
    from pipeline.long_video_director import _pad_keyframe_spatial

logger = logging.getLogger("minimax_prefix_stream")

FRAME_RESCALE = 5.0 / 3.0
MAX_NATIVE_ROPE_FRAMES = 362
MIN_ANCHOR_TO_WINDOW_GAP_FRAMES = 17
LIGHTING_BLOCK_INDICES = (31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 47)
DEFAULT_KEYSTONE_BALANCE = 2.5
DEFAULT_KEYSTONE_TAIL_AUG = 0.08
DEFAULT_LATE_LOCK_RATIO = 0.5
_KEYSTONE_BLEND_SLICE = 8192
_VISUAL_COND_TIMESTEP = 0.999

ANCHOR_SINK_MODES = (
    "Off (Default)",
    "Origin 1f (Global RoPE)",
    "Fixed Shot Keystone (固定机位防劣化)",
)


def is_fixed_shot_keystone_mode(mode: Any) -> bool:
    """Return True when the dedicated locked-camera Slot-0 Keystone pipeline is selected."""
    text = str(mode or "").strip().lower()
    return "fixed shot" in text or "keystone" in text


def parse_anchor_sink_count(mode: Any) -> int:
    """Map user-facing anchor_sink_mode string to external cond anchor count (0..3)."""
    text = str(mode or "").strip().lower()
    if not text or text.startswith("off") or text in ("none", "0", "disabled"):
        return 0
    if is_fixed_shot_keystone_mode(text):
        return 0
    if "3f" in text or "pyramid" in text:
        return 3
    if "2f" in text or "mid" in text:
        return 2
    if "1f" in text or "origin" in text or "global" in text or "on" == text:
        return 1
    return 0


def _latent_step_frame_starts(latent_t: int, start_step: int = 0) -> List[int]:
    """Pixel frame offset at which each latent step begins."""
    starts: List[int] = []
    acc = 0
    for k in range(int(latent_t)):
        starts.append(acc)
        acc += FRAME_PER_TOKEN[(int(start_step) + k) % 5]
    return starts


def extract_sink_anchors(
    video_latent: torch.Tensor,
    max_anchors: int = 3,
    source_start_step: int = 0,
) -> List[Dict[str, Any]]:
    """Extract up to 3 clean single-frame anchors from a root Segment 1 video latent.

    Always extracts the full 3-point bank (origin, ~1/3, ~2/3) when available so
    downstream clips can switch between 1f / 2f / 3f modes without re-reading root.
    """
    if video_latent is None or video_latent.ndim != 5 or video_latent.shape[2] <= 0:
        return []
    t = int(video_latent.shape[2])
    frame_starts = _latent_step_frame_starts(t, start_step=source_start_step)

    # Candidate step indices: always step 0 (frame 0), plus well-spaced clean interior frames
    if max_anchors <= 1 or t < 5:
        step_indices = [0]
    elif max_anchors == 2 or t < 15:
        mid = max(1, (t // 2 // 5) * 5)
        step_indices = [0] if mid >= t else [0, mid]
    else:
        s1 = max(5, ((t // 3) // 5) * 5)
        s2 = max(s1 + 5, (((2 * t) // 3) // 5) * 5)
        step_indices = [0]
        if s1 < t:
            step_indices.append(s1)
        if s2 < t and s2 not in step_indices:
            step_indices.append(s2)

    anchors: List[Dict[str, Any]] = []
    for s_idx in step_indices:
        z = video_latent[:, :, s_idx:s_idx + 1].detach().cpu().contiguous().clone()
        anchors.append({
            "frame_index": int(frame_starts[s_idx]),
            "step_index": int(s_idx),
            "latent": z,
        })
    return anchors


def select_active_sink_anchors(
    anchor_bank: Sequence[Dict[str, Any]],
    anchor_count: int,
    global_origin_frame: int,
    target_frames: int,
    max_rope_frames: int = MAX_NATIVE_ROPE_FRAMES,
) -> Tuple[List[Dict[str, Any]], int]:
    """Select active root anchors and compute effective global RoPE frame origin.

    Clamps effective_origin_frame so [0 .. effective_origin_frame + target_frames]
    never exceeds H3's native 362-frame trained RoPE span, and keeps every anchor
    strictly separated from the current window start by at least 17 frames.
    """
    if anchor_count <= 0 or not anchor_bank:
        return [], 0
    origin = max(0, int(global_origin_frame))
    if origin < MIN_ANCHOR_TO_WINDOW_GAP_FRAMES:
        return [], 0

    max_offset = max(MIN_ANCHOR_TO_WINDOW_GAP_FRAMES, int(max_rope_frames) - int(target_frames))
    effective_origin = min(origin, max_offset)
    max_anchor_frame = effective_origin - MIN_ANCHOR_TO_WINDOW_GAP_FRAMES

    # Choose subset matching requested count: 1 -> [0], 2 -> [0, last], 3 -> [0, 1, 2]
    sorted_bank = sorted(
        [a for a in anchor_bank if isinstance(a, dict) and a.get("latent") is not None],
        key=lambda a: int(a.get("frame_index", 0)),
    )
    if not sorted_bank:
        return [], 0

    if anchor_count == 1:
        picked = [sorted_bank[0]]
    elif anchor_count == 2 and len(sorted_bank) >= 3:
        picked = [sorted_bank[0], sorted_bank[1]]
    else:
        picked = sorted_bank[:anchor_count]

    active: List[Dict[str, Any]] = []
    used_frames = set()
    for item in picked:
        f_idx = max(0, int(item.get("frame_index", 0)))
        if f_idx > max_anchor_frame:
            continue
        if f_idx in used_frames:
            continue
        used_frames.add(f_idx)
        active.append({
            "frame_index": f_idx,
            "latent": _pad_keyframe_spatial(item["latent"]),
        })

    if not active:
        return [], 0
    return active, effective_origin


def inject_sink_anchor_keyframes(
    conditioning: List[Any],
    active_anchors: Sequence[Dict[str, Any]],
) -> List[Any]:
    """Prepend clean root sink anchors into minimax_keyframes with _minimax_sink_anchor tag."""
    if not conditioning or not active_anchors:
        return conditioning

    sink_kfs = [
        {
            "resolved_frame_index": int(a["frame_index"]),
            "latent": a["latent"].clone(),
            "_minimax_sink_anchor": True,
        }
        for a in active_anchors
    ]

    out = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            out.append(item)
            continue
        embedding, extra = item
        updated = dict(extra)
        existing = [
            dict(kf) for kf in (updated.get("minimax_keyframes") or [])
            if not kf.get("_minimax_sink_anchor")
        ]
        # Place sink anchors first so their segment indices in PackedLayout are deterministic.
        updated["minimax_keyframes"] = sink_kfs + existing
        out.append([embedding, updated])
    return out


def _sink_cond_segment_indices(payload: Dict[str, Any]) -> set:
    """Identify which 'cond' segment ordinals belong to root sink anchors."""
    sink_indices = set()
    cond_ord = 0
    for kf in payload.get("keyframes") or ():
        if kf.get("latent") is not None:
            if kf.get("_minimax_sink_anchor"):
                sink_indices.add(cond_ord)
            cond_ord += 1
    return sink_indices


def build_shifted_layout(layout: Any, delta_t: float, sink_cond_indices: Sequence[int]) -> Any:
    """Return a non-mutating copy of PackedLayout with target stream RoPE shifted by +delta_t.

    Root sink 'cond' segments remain at their original Segment 1 RoPE timestamps;
    target 'audio', target 'video', and local non-sink 'cond'/'cond_audio' shift
    forward by +delta_t so there is zero frame-0 collision and exact native RoPE.
    """
    if layout is None or delta_t <= 0.0:
        return layout
    sink_set = set(sink_cond_indices)
    shifted = copy.copy(layout)
    pos = layout.position_ids.clone()
    cond_ord = 0
    for a, b, kind in layout.segments:
        if kind == "cond":
            if cond_ord not in sink_set:
                pos[a:b, 0] = pos[a:b, 0] + float(delta_t)
            cond_ord += 1
        elif kind in ("cond_audio", "audio", "video"):
            pos[a:b, 0] = pos[a:b, 0] + float(delta_t)
    shifted.position_ids = pos
    return shifted


def tail_noise_aug_schedule(
    p_steps: int,
    tail_noise_aug: float,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return per-prefix-step noise levels tapering monotonically toward the seam.

    Oldest prefix frames (step 0) receive 1.8x nominal tail_noise_aug to wash out
    accumulated skin mottling and color drift, while the seam-adjacent step (step -1)
    tapers smoothly to 0.2x so motion momentum and boundary stickiness stay locked.
    Mean weight across steps equals 1.0.
    """
    n = max(1, int(p_steps))
    nom = max(0.0, float(tail_noise_aug))
    if n == 1:
        weights = torch.ones(1, device=device, dtype=dtype)
    else:
        u = torch.linspace(0.0, 1.0, steps=n, device=device, dtype=dtype)
        weights = 0.20 + 1.60 * 0.5 * (1.0 + torch.cos(torch.pi * u))
    return (weights * nom).clamp(max=0.45)


def _apply_tail_noise_augmentation(
    video_x: torch.Tensor,
    denoise_mask: Optional[torch.Tensor],
    clean_video_prefix: torch.Tensor,
    prefix_steps: int,
    sigma_v: float,
    tail_noise_aug: float,
    seed: int,
    noise_cache: Dict[Tuple[int, Tuple[int, ...]], torch.Tensor],
    skip_first: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply tapered Flow-Matching noise augmentation to protected prefix tokens only.

    When skip_first=True (Fixed Shot Keystone mode), slot 0 stays locked at 0.0
    and the tapered noise ramp runs across slots 1..prefix_steps-1.
    The outer KSamplerX0Inpaint mask remains untouched so output seams stay exact.
    """
    if (
        tail_noise_aug <= 0.0
        or prefix_steps <= 0
        or denoise_mask is None
        or sigma_v <= 1e-5
    ):
        return video_x, denoise_mask

    p_steps = min(int(prefix_steps), int(video_x.shape[2]), int(clean_video_prefix.shape[2]))
    start_step = 1 if (skip_first and p_steps > 1) else 0
    span = p_steps - start_step
    if span <= 0:
        return video_x, denoise_mask

    per_step_sigma = tail_noise_aug_schedule(
        p_steps=span,
        tail_noise_aug=float(tail_noise_aug),
        device=video_x.device,
        dtype=torch.float32,
    )
    eff_sigma_t = per_step_sigma.clamp(max=float(sigma_v)).view(1, 1, span, 1, 1)
    if float(eff_sigma_t.max().item()) <= 1e-4:
        return video_x, denoise_mask

    prefix_mask = denoise_mask[:, :, start_step:p_steps]
    # Treat both hard-frozen (0.0) and low-denoise (e.g. video_context_denoise=0.06)
    # prefix tokens as eligible targets, skipping genuinely unmasked (>0.5) regions.
    eligible_bool = prefix_mask < 0.5
    if not bool(eligible_bool.any()):
        return video_x, denoise_mask

    eff_m_t = (eff_sigma_t / float(sigma_v)).clamp(max=1.0).to(device=prefix_mask.device, dtype=prefix_mask.dtype)
    needs_aug = eligible_bool & (prefix_mask < (eff_m_t - 1e-4))
    if not bool(needs_aug.any()):
        return video_x, denoise_mask

    clean_slice = clean_video_prefix[:, :, start_step:p_steps].to(device=video_x.device, dtype=torch.float32)
    cache_key = (int(seed), tuple(clean_slice.shape))
    eps_cpu = noise_cache.get(cache_key)
    if eps_cpu is None:
        gen = torch.Generator("cpu").manual_seed(int(seed) + 1337)
        eps_cpu = torch.randn(clean_slice.shape, generator=gen, dtype=torch.float32)
        noise_cache[cache_key] = eps_cpu
    eps = eps_cpu.to(device=video_x.device, dtype=torch.float32)

    aug_prefix = ((1.0 - eff_sigma_t) * clean_slice + eff_sigma_t * eps).to(video_x.dtype)
    video_mod = video_x.clone()
    aug_v = needs_aug.to(device=video_x.device).expand_as(video_mod[:, :, start_step:p_steps])
    video_mod[:, :, start_step:p_steps] = torch.where(aug_v, aug_prefix, video_mod[:, :, start_step:p_steps])

    eff_mask = denoise_mask.clone()
    eff_mask[:, :, start_step:p_steps] = torch.where(
        needs_aug,
        torch.maximum(prefix_mask, eff_m_t.expand_as(prefix_mask)),
        prefix_mask,
    )
    return video_mod, eff_mask


def match_keystone_spatial(keystone_frame: torch.Tensor, target_video: torch.Tensor) -> torch.Tensor:
    """Match a single-step [B, C, 1, Hk, Wk] root anchor to target_video's [B, C, T, H, W] spatial size."""
    lat = keystone_frame[:, :, :1].detach().clone()
    th, tw = int(target_video.shape[3]), int(target_video.shape[4])
    kh, kw = int(lat.shape[3]), int(lat.shape[4])
    if kh >= th and kw >= tw:
        return lat[:, :, :, :th, :tw]
    pad_h = max(0, th - kh)
    pad_w = max(0, tw - kw)
    if pad_h or pad_w:
        lat = torch.cat([lat, lat[:, :, :, -1:, :].expand(-1, -1, -1, pad_h, -1)], dim=3) if pad_h else lat
        lat = torch.cat([lat, lat[:, :, :, :, -1:].expand(-1, -1, -1, -1, pad_w)], dim=4) if pad_w else lat
    return lat[:, :, :, :th, :tw]


def _split_latent_smooth_fine(t5: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split [B, C, T, H, W] latent into 3x3 spatial smooth & high-frequency residual."""
    b, c, t, h, w = t5.shape
    flat = t5.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    smooth = F.avg_pool2d(F.pad(flat, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    smooth = smooth.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return smooth, t5 - smooth


def join_match_video_latent(
    sampled_video: torch.Tensor,
    parent_tail5: Optional[torch.Tensor],
    prefix_steps: int,
    detail_strength: float = 0.85,
    stat_strength: float = 0.85,
    max_scale: float = 1.10,
) -> torch.Tensor:
    """Phase-aligned 5-step post-sample calibration on newly generated steps only.

    Eliminates per-join steps in channel brightness/color mean, contrast spread, and
    3x3 fine-detail variance (skin mottling/over-sharpening) without touching the
    protected prefix steps [:prefix_steps].
    """
    if (
        sampled_video is None
        or sampled_video.ndim != 5
        or parent_tail5 is None
        or parent_tail5.ndim != 5
        or parent_tail5.shape[2] < 5
        or sampled_video.shape[2] < prefix_steps + 5
        or prefix_steps <= 0
    ):
        return sampled_video

    with torch.no_grad():
        prev5 = parent_tail5[:, :, -5:].to(device=sampled_video.device, dtype=torch.float32)
        new_tail = sampled_video[:, :, prefix_steps:].to(dtype=torch.float32)
        curr5 = new_tail[:, :, :5]
        has_next = new_tail.shape[2] >= 10
        next5 = new_tail[:, :, 5:10] if has_next else None

        lo_s, hi_s = 1.0 / float(max_scale), float(max_scale)

        # 1. 3x3 fine-detail energy match (suppresses latent-scale skin blotching / crisp buildup)
        if detail_strength > 0.0:
            _, fine_prev = _split_latent_smooth_fine(prev5)
            _, fine_curr = _split_latent_smooth_fine(curr5)
            d_prev = torch.sqrt((fine_prev ** 2).mean(dim=(0, 2, 3, 4), keepdim=True)).clamp_min(1e-5)
            d_curr = torch.sqrt((fine_curr ** 2).mean(dim=(0, 2, 3, 4), keepdim=True)).clamp_min(1e-5)
            if next5 is not None:
                _, fine_next = _split_latent_smooth_fine(next5)
                d_next = torch.sqrt((fine_next ** 2).mean(dim=(0, 2, 3, 4), keepdim=True)).clamp_min(1e-5)
                norm_d = (d_next - d_curr).abs().clamp_min(1e-4)
            else:
                norm_d = torch.full_like(d_curr, 1e-4)
            jump_d = d_curr - d_prev
            excess_d = (jump_d.abs() - norm_d).clamp_min(0.0)
            target_d = d_curr - float(detail_strength) * torch.sign(jump_d) * excess_d
            d_scale = (target_d / d_curr).clamp(lo_s, hi_s)
            smooth_all, fine_all = _split_latent_smooth_fine(new_tail)
            new_tail = smooth_all + fine_all * d_scale
            curr5 = new_tail[:, :, :5]
            if next5 is not None:
                next5 = new_tail[:, :, 5:10]

        # 2. Per-channel spatial mean & contrast spread match
        if stat_strength > 0.0:
            mu_prev = prev5.mean(dim=(0, 2, 3, 4), keepdim=True)
            std_prev = prev5.std(dim=(0, 2, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-5)
            mu_curr = curr5.mean(dim=(0, 2, 3, 4), keepdim=True)
            std_curr = curr5.std(dim=(0, 2, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-5)
            if next5 is not None:
                mu_next = next5.mean(dim=(0, 2, 3, 4), keepdim=True)
                std_next = next5.std(dim=(0, 2, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-5)
                norm_mu = (mu_next - mu_curr).abs().clamp_min(1e-4)
                norm_std = (std_next - std_curr).abs().clamp_min(1e-4)
            else:
                norm_mu = torch.full_like(mu_curr, 1e-4)
                norm_std = torch.full_like(std_curr, 1e-4)

            jump_std = std_curr - std_prev
            excess_std = (jump_std.abs() - norm_std).clamp_min(0.0)
            target_std = std_curr - float(stat_strength) * torch.sign(jump_std) * excess_std
            s_std = (target_std / std_curr).clamp(lo_s, hi_s)

            jump_mu = mu_curr - mu_prev
            excess_mu = (jump_mu.abs() - norm_mu).clamp_min(0.0)
            delta_mu = -float(stat_strength) * torch.sign(jump_mu) * excess_mu

            new_tail = (new_tail - mu_curr) * s_std + mu_curr + delta_mu

        out = sampled_video.clone()
        out[:, :, prefix_steps:] = new_tail.to(dtype=sampled_video.dtype)
        return out


def _is_late_lock_step(
    sigma_v: float,
    transformer_options: Optional[Dict[str, Any]],
    late_lock_ratio: float = DEFAULT_LATE_LOCK_RATIO,
    fallback_sigma: float = 0.93,
) -> bool:
    """Return True once sampling enters the late refinement phase (`step >= floor(N * ratio)`)."""
    topts = transformer_options if isinstance(transformer_options, dict) else {}
    sigmas = topts.get("sample_sigmas", None)
    if sigmas is not None and torch.is_tensor(sigmas) and sigmas.numel() >= 2:
        flat = sigmas.detach().float().cpu().flatten()
        total_steps = max(1, int(flat.numel()) - 1)
        if total_steps <= 1:
            return False
        step = int(torch.argmin((flat[:total_steps] - float(sigma_v)).abs()).item())
        start_step = max(1, int(math.floor(total_steps * float(late_lock_ratio))))
        return step >= start_step
    return float(sigma_v) <= float(fallback_sigma)


def make_anchor_sink_diffusion_wrapper(
    clean_video_prefix: Optional[torch.Tensor],
    prefix_steps: int,
    effective_origin_frame: int = 0,
    tail_noise_aug: float = 0.0,
    skip_first: bool = False,
    tail_capstone_latent: Optional[torch.Tensor] = None,
    late_lock_ratio: float = DEFAULT_LATE_LOCK_RATIO,
):
    """Build a ComfyUI WrappersMP.DIFFUSION_MODEL wrapper for Global RoPE, tail noise aug & Late Lock Capstone."""
    delta_t = FRAME_RESCALE * max(0, int(effective_origin_frame))
    clean_cpu = (
        clean_video_prefix[:, :, :prefix_steps].detach().cpu().contiguous().clone()
        if (clean_video_prefix is not None and prefix_steps > 0 and tail_noise_aug > 0.0)
        else None
    )
    capstone_cpu = (
        tail_capstone_latent[:, :, :1].detach().cpu().contiguous().clone()
        if (tail_capstone_latent is not None and tail_capstone_latent.ndim == 5 and tail_capstone_latent.shape[2] >= 1)
        else None
    )
    layout_cache: Dict[Tuple[Any, ...], Any] = {}
    noise_cache: Dict[Tuple[Any, ...], torch.Tensor] = {}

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
        if delta_t > 0.0 and isinstance(minimax_payload, dict):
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
                sink_indices = tuple(sorted(_sink_cond_segment_indices(minimax_payload)))
                cache_key = (id(layout), delta_t, sink_indices)
                shifted_layout = layout_cache.get(cache_key)
                if shifted_layout is None:
                    shifted_layout = build_shifted_layout(layout, delta_t, sink_indices)
                    if len(layout_cache) > 16:
                        layout_cache.clear()
                    layout_cache[cache_key] = shifted_layout
                eff_payload = dict(minimax_payload)
                eff_payload["layout"] = shifted_layout

        eff_x = x
        eff_denoise_mask = denoise_mask
        sigma_v = float(timestep.flatten()[0].item()) / 1000.0 if (clean_cpu is not None or capstone_cpu is not None) else 0.0
        seed = int((eff_payload or {}).get("seed", 0)) if isinstance(eff_payload, dict) else 0

        if clean_cpu is not None and isinstance(x, (list, tuple)) and len(x) >= 2 and denoise_mask is not None:
            v_mod, m_mod = _apply_tail_noise_augmentation(
                video_x=x[0],
                denoise_mask=denoise_mask,
                clean_video_prefix=clean_cpu,
                prefix_steps=prefix_steps,
                sigma_v=sigma_v,
                tail_noise_aug=float(tail_noise_aug),
                seed=seed,
                noise_cache=noise_cache,
                skip_first=skip_first,
            )
            if v_mod is not x[0]:
                eff_x = [v_mod] + list(x[1:])
                eff_denoise_mask = m_mod

        capstone_orig_t = None
        if capstone_cpu is not None and isinstance(eff_x, (list, tuple)) and len(eff_x) >= 2:
            v_cur = eff_x[0]
            topts = transformer_options if isinstance(transformer_options, dict) else {}
            win = topts.get("context_window", None)
            in_final_window = (win is None) or (win.index_list[-1] == win.total_frames - 1)
            if (
                in_final_window
                and v_cur.ndim == 5
                and capstone_cpu.shape[1] == v_cur.shape[1]
                and capstone_cpu.shape[3:] == v_cur.shape[3:]
                and _is_late_lock_step(sigma_v, topts, late_lock_ratio=late_lock_ratio)
            ):
                orig_t = int(v_cur.shape[2])
                cap_clean = capstone_cpu.to(device=v_cur.device, dtype=torch.float32)
                noise_key = ("capstone", seed, tuple(cap_clean.shape))
                eps_cpu = noise_cache.get(noise_key)
                if eps_cpu is None:
                    gen = torch.Generator("cpu").manual_seed(seed + 7919)
                    eps_cpu = torch.randn(cap_clean.shape, generator=gen, dtype=torch.float32)
                    noise_cache[noise_key] = eps_cpu
                eps = eps_cpu.to(device=v_cur.device, dtype=torch.float32)
                cap_x = (_VISUAL_COND_TIMESTEP * cap_clean + (1.0 - _VISUAL_COND_TIMESTEP) * eps).to(
                    device=v_cur.device, dtype=v_cur.dtype
                ).expand(v_cur.shape[0], -1, -1, -1, -1)

                eff_x = [torch.cat([v_cur, cap_x], dim=2)] + list(eff_x[1:])
                if eff_denoise_mask is not None:
                    eff_denoise_mask = torch.cat([eff_denoise_mask, torch.zeros_like(eff_denoise_mask[:, :, :1])], dim=2)
                else:
                    base_ones = torch.ones(
                        (v_cur.shape[0], 1, orig_t, v_cur.shape[3], v_cur.shape[4]),
                        device=v_cur.device,
                        dtype=torch.float32,
                    )
                    eff_denoise_mask = torch.cat([base_ones, torch.zeros_like(base_ones[:, :, :1])], dim=2)

                if isinstance(eff_payload, dict) and eff_payload.get("layout") is not None:
                    eff_payload = dict(eff_payload)
                    base_layout = eff_payload["layout"]
                    text_len = int(context.shape[1]) if context is not None else int(getattr(base_layout, "signature", (0,))[0])
                    lat_h = ((int(v_cur.shape[3]) + 1) // 2) * 2
                    lat_w = ((int(v_cur.shape[4]) + 1) // 2) * 2
                    audio_t = int(eff_x[1].shape[-1])
                    cap_key = ("capstone_layout", id(base_layout), text_len, orig_t + 1, lat_h, lat_w, audio_t)
                    cap_layout = layout_cache.get(cap_key)
                    if cap_layout is None:
                        try:
                            import comfy.ldm.minimax.model as h3_model
                            cap_layout = h3_model.PackedLayout(
                                text_len,
                                orig_t + 1,
                                lat_h,
                                lat_w,
                                audio_t,
                                keyframes=eff_payload.get("keyframes"),
                                refs=eff_payload.get("refs"),
                            )
                            if len(layout_cache) > 16:
                                layout_cache.clear()
                            layout_cache[cap_key] = cap_layout
                        except Exception:
                            cap_layout = None
                    eff_payload["layout"] = cap_layout

                capstone_orig_t = orig_t

        res = executor(
            eff_x,
            timestep,
            context,
            transformer_options,
            minimax_payload=eff_payload,
            denoise_mask=eff_denoise_mask,
            audio_denoise_mask=audio_denoise_mask,
            **kwargs,
        )
        if capstone_orig_t is not None:
            if isinstance(res, (list, tuple)) and len(res) >= 1 and res[0].ndim == 5 and res[0].shape[2] > capstone_orig_t:
                return [res[0][:, :, :capstone_orig_t]] + list(res[1:])
            if torch.is_tensor(res) and res.ndim == 5 and res.shape[2] > capstone_orig_t:
                return res[:, :, :capstone_orig_t]
        return res

    return _wrapper


def make_keystone_outer_sample_wrapper(
    original_slot0: torch.Tensor,
    parent_tail5: Optional[torch.Tensor],
    prefix_steps: int,
):
    """Build WrappersMP.OUTER_SAMPLE wrapper: apply latent Join Match & restore slot 0."""
    orig0_cpu = original_slot0[:, :, :1].detach().cpu().contiguous().clone()
    tail5_cpu = (
        parent_tail5[:, :, -5:].detach().cpu().contiguous().clone()
        if (parent_tail5 is not None and parent_tail5.shape[2] >= 5)
        else None
    )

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
            v = parts[0]
            if v.ndim == 5 and v.shape[2] > 0:
                if tail5_cpu is not None and v.shape[2] >= prefix_steps + 5:
                    v = join_match_video_latent(v, tail5_cpu, prefix_steps=prefix_steps)
                if orig0_cpu.shape[1] == v.shape[1] and orig0_cpu.shape[3:] == v.shape[3:]:
                    v[:, :, 0:1] = orig0_cpu.to(device=v.device, dtype=v.dtype)
                parts[0] = v
                if multi:
                    import comfy.utils
                    out = comfy.utils.pack_latents(parts)[0]
                else:
                    out = parts[0]
        except Exception as exc:
            logger.warning("[Fixed Shot Keystone] OUTER_SAMPLE post-process fallback: %s", exc)
        return out

    return _outer_wrapper


def _balanced_attention_group(
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    ki: torch.Tensor,
    ci: torch.Tensor,
    balance: float,
) -> Optional[torch.Tensor]:
    """Rebalance attention strictly between keystone tokens `ki` and context tokens `ci`.

    Returns `[1, h, S, D]` on success, or None if LSE attention kernel is unavailable.
    """
    d = qb.shape[-1]
    scale = d ** -0.5
    s_len = int(kb.shape[2])
    kK, vK = kb.index_select(2, ki), vb.index_select(2, ki)
    kC, vC = kb.index_select(2, ci), vb.index_select(2, ci)

    out = oK = oC = lse = lseK = lseC = None
    if qb.is_cuda:
        try:
            out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
                qb, kb, vb, None, True, 0.0, False, scale=scale
            )[:2]
            oK, lseK = torch.ops.aten._scaled_dot_product_efficient_attention(
                qb, kK, vK, None, True, 0.0, False, scale=scale
            )[:2]
            oC, lseC = torch.ops.aten._scaled_dot_product_efficient_attention(
                qb, kC, vC, None, True, 0.0, False, scale=scale
            )[:2]
            lse = lse.float()[..., :s_len]
            lseK = lseK.float()[..., :s_len]
            lseC = lseC.float()[..., :s_len]
            pK = torch.exp(lseK - lse).unsqueeze(-1)
            pC = torch.exp(lseC - lse).unsqueeze(-1)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise
            out = None

    if out is None:
        if s_len > 2048:
            return None
        # Exact reference path for small/CPU tensors in unit tests
        scores = torch.matmul(qb.float(), kb.float().transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        pK = probs[:, :, :, ki].sum(dim=-1, keepdim=True)
        pC = probs[:, :, :, ci].sum(dim=-1, keepdim=True)
        out = torch.matmul(probs, vb.float()).to(qb.dtype)
        oK = F.scaled_dot_product_attention(qb, kK, vK, scale=scale)
        oC = F.scaled_dot_product_attention(qb, kC, vC, scale=scale)

    sh = pK + pC
    denom = float(balance) * pK + pC
    new_pK = torch.where(denom > 1e-12, sh * (float(balance) * pK) / denom.clamp_min(1e-12), pK)
    delta = new_pK - pK
    for t0 in range(0, s_len, _KEYSTONE_BLEND_SLICE):
        sl = slice(t0, min(s_len, t0 + _KEYSTONE_BLEND_SLICE))
        o_sl = out[:, :, sl].float() + delta[:, :, sl] * (oK[:, :, sl].float() - oC[:, :, sl].float())
        out[:, :, sl] = o_sl.to(out.dtype)
    return out


def _make_lighting_attn_forward(prev_fn: Any, prefix_steps: int, balance: float):
    """Create a drop-in attention.forward wrapper boosting slot 0 on H3 lighting blocks."""
    lse_disabled = {"flag": False}

    def forward(self_attn, x, rope_freqs=None, transformer_options={}):
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        if not topts.get("minimax_h3_keystone_active", False) or abs(float(balance) - 1.0) < 1e-6:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        layout = topts.get("minimax_h3_layout")
        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        latent_t = int(layout.signature[1])
        if latent_t <= prefix_steps or prefix_steps < 2:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        video_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if video_seg is None:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        va, vb, _ = video_seg
        frame_tokens = (vb - va) // latent_t
        if frame_tokens <= 0 or va + prefix_steps * frame_tokens > vb or lse_disabled["flag"]:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        if isinstance(x, list):
            x = x.pop()
        s_len = int(x.shape[0])
        device, dtype = x.device, x.dtype

        qkv = self_attn.qkv_proj(x)
        del x
        q, k, v = qkv.split(self_attn.heads * self_attn.head_dim, dim=-1)
        v = v.view(s_len, self_attn.heads, self_attn.head_dim)
        if rope_freqs is not None:
            import comfy.model_management as mm
            import comfy.quant_ops
            q = q.view(1, s_len, self_attn.heads, self_attn.head_dim)
            k = k.view(1, s_len, self_attn.heads, self_attn.head_dim)
            qw = mm.cast_to(self_attn.q_norm.weight, device=device)
            kw = mm.cast_to(self_attn.k_norm.weight, device=device)
            rot = rope_freqs.shape[-3] * 2
            if mm.in_training:
                q, k = comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self_attn.q_norm.eps, rot_dim=rot)
            else:
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self_attn.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = self_attn.q_norm(q.view(s_len, self_attn.heads, self_attn.head_dim))
            k = self_attn.k_norm(k.view(s_len, self_attn.heads, self_attn.head_dim))

        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        ki = torch.arange(va, va + frame_tokens, device=device, dtype=torch.long)
        ci = torch.arange(va + frame_tokens, va + prefix_steps * frame_tokens, device=device, dtype=torch.long)
        n_chunks = max(1, min(int(topts.get("minimax_head_chunks", 4) or 4), self_attn.heads))
        sizes = [self_attn.heads // n_chunks + (1 if i < self_attn.heads % n_chunks else 0) for i in range(n_chunks)]

        out = torch.empty((s_len, self_attn.heads * self_attn.head_dim), dtype=dtype, device=device)
        hs = 0
        for sz in sizes:
            he = hs + sz
            o_g = _balanced_attention_group(q[:, hs:he], k[:, hs:he], v[:, hs:he], ki, ci, balance)
            if o_g is None:
                lse_disabled["flag"] = True
                from comfy.ldm.modules.attention import optimized_attention
                o_g = optimized_attention(q[:, hs:he], k[:, hs:he], v[:, hs:he], sz, mask=None, skip_reshape=True, transformer_options=topts)
                out[:, hs * self_attn.head_dim:he * self_attn.head_dim] = o_g.squeeze(0)
            else:
                for t0 in range(0, s_len, _KEYSTONE_BLEND_SLICE):
                    t1 = min(s_len, t0 + _KEYSTONE_BLEND_SLICE)
                    out[t0:t1, hs * self_attn.head_dim:he * self_attn.head_dim] = (
                        o_g[0, :, t0:t1].transpose(0, 1).reshape(t1 - t0, sz * self_attn.head_dim)
                    )
            del o_g
            hs = he
        del q, k, v, qkv
        return self_attn.out_proj(out)

    forward._minimax_h3_lighting_attn = True
    forward._minimax_prev_forward = prev_fn
    return forward


def attach_anchor_sink_wrapper(
    model_patcher: Any,
    clean_video_prefix: Optional[torch.Tensor],
    prefix_steps: int,
    effective_origin_frame: int = 0,
    tail_noise_aug: float = 0.0,
) -> Any:
    """Clone model_patcher and register the Global-RoPE / tail-noise-aug wrapper."""
    if model_patcher is None or (effective_origin_frame <= 0 and tail_noise_aug <= 0.0):
        return model_patcher

    wrapper = make_anchor_sink_diffusion_wrapper(
        clean_video_prefix=clean_video_prefix,
        prefix_steps=prefix_steps,
        effective_origin_frame=effective_origin_frame,
        tail_noise_aug=tail_noise_aug,
        skip_first=False,
    )

    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP
        dm_key = WrappersMP.DIFFUSION_MODEL
        outer_key = WrappersMP.OUTER_SAMPLE
    except ImportError:
        dm_key = "diffusion_model"
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, "minimax_h3_anchor_sink")
        cloned.remove_wrappers_with_key(outer_key, "minimax_h3_keystone_outer")
    if hasattr(cloned, "model_options") and isinstance(cloned.model_options, dict):
        cloned.model_options = dict(cloned.model_options)
        topts = dict(cloned.model_options.get("transformer_options") or {})
        topts["minimax_h3_keystone_active"] = False
        cloned.model_options["transformer_options"] = topts

    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(dm_key, "minimax_h3_anchor_sink", wrapper)
    elif hasattr(cloned, "add_wrapper"):
        cloned.add_wrapper(dm_key, wrapper)
    else:
        raise RuntimeError("ModelPatcher does not support ComfyUI DIFFUSION_MODEL wrappers")
    return cloned


def attach_fixed_shot_keystone_wrapper(
    model_patcher: Any,
    clean_video_prefix: torch.Tensor,
    original_slot0: torch.Tensor,
    parent_tail5: Optional[torch.Tensor],
    prefix_steps: int,
    tail_noise_aug: float = DEFAULT_KEYSTONE_TAIL_AUG,
    keystone_balance: float = DEFAULT_KEYSTONE_BALANCE,
    tail_capstone_latent: Optional[torch.Tensor] = None,
    late_lock_ratio: float = DEFAULT_LATE_LOCK_RATIO,
) -> Any:
    """Clone model_patcher and attach the full Fixed-Shot Keystone anti-drift bundle:

    1. DIFFUSION_MODEL wrapper applying skip-first tapered tail noise across slots 1..prefix_steps-1
       plus Late Lock Tail Capstone at the clip tail during late refinement steps.
    2. Lighting-block attention rebalancing (blocks 31-33, 36-44, 47) toward clean slot 0.
    3. OUTER_SAMPLE post-processor running 5-step phase Join Match & restoring real slot 0.
    """
    if model_patcher is None:
        return model_patcher

    cloned = model_patcher.clone() if hasattr(model_patcher, "clone") else model_patcher
    try:
        from comfy.patcher_extension import WrappersMP
        dm_key = WrappersMP.DIFFUSION_MODEL
        outer_key = WrappersMP.OUTER_SAMPLE
    except ImportError:
        dm_key = "diffusion_model"
        outer_key = "outer_sample"

    if hasattr(cloned, "remove_wrappers_with_key"):
        cloned.remove_wrappers_with_key(dm_key, "minimax_h3_anchor_sink")
        cloned.remove_wrappers_with_key(outer_key, "minimax_h3_keystone_outer")

    if (tail_noise_aug > 0.0 and prefix_steps > 1) or tail_capstone_latent is not None:
        dm_wrapper = make_anchor_sink_diffusion_wrapper(
            clean_video_prefix=clean_video_prefix,
            prefix_steps=prefix_steps,
            effective_origin_frame=0,
            tail_noise_aug=float(tail_noise_aug),
            skip_first=True,
            tail_capstone_latent=tail_capstone_latent,
            late_lock_ratio=float(late_lock_ratio),
        )
        if hasattr(cloned, "add_wrapper_with_key"):
            cloned.add_wrapper_with_key(dm_key, "minimax_h3_anchor_sink", dm_wrapper)
        elif hasattr(cloned, "add_wrapper"):
            cloned.add_wrapper(dm_key, dm_wrapper)

    outer_wrapper = make_keystone_outer_sample_wrapper(
        original_slot0=original_slot0,
        parent_tail5=parent_tail5,
        prefix_steps=prefix_steps,
    )
    if hasattr(cloned, "add_wrapper_with_key"):
        cloned.add_wrapper_with_key(outer_key, "minimax_h3_keystone_outer", outer_wrapper)
    elif hasattr(cloned, "add_wrapper"):
        cloned.add_wrapper(outer_key, outer_wrapper)

    # Patch H3 lighting/skin blocks if this is a MiniMaxH3Model patcher
    if hasattr(cloned, "get_model_object") and hasattr(cloned, "add_object_patch"):
        try:
            diff_model = cloned.get_model_object("diffusion_model")
            blocks = getattr(diff_model, "blocks", None)
            if blocks and hasattr(blocks[0], "attn") and hasattr(blocks[0].attn, "qkv_proj"):
                patched_blocks = 0
                obj_patches = getattr(cloned, "object_patches", {}) or {}
                for b_idx in LIGHTING_BLOCK_INDICES:
                    if b_idx >= len(blocks):
                        continue
                    attn = blocks[b_idx].attn
                    key_name = f"diffusion_model.blocks.{b_idx}.attn.forward"
                    prev = obj_patches.get(key_name)
                    while prev is not None and getattr(getattr(prev, "__func__", prev), "_minimax_h3_lighting_attn", False):
                        prev = getattr(getattr(prev, "__func__", prev), "_minimax_prev_forward", None)
                    if prev is None:
                        prev = types.MethodType(type(attn).forward, attn)
                    fwd = _make_lighting_attn_forward(prev, prefix_steps=prefix_steps, balance=keystone_balance)
                    cloned.add_object_patch(key_name, types.MethodType(fwd, attn))
                    patched_blocks += 1
                if patched_blocks > 0:
                    cloned.model_options = dict(getattr(cloned, "model_options", {}) or {})
                    topts = dict(cloned.model_options.get("transformer_options") or {})
                    topts["minimax_h3_keystone_active"] = True
                    cloned.model_options["transformer_options"] = topts
        except Exception as exc:
            logger.warning("[Fixed Shot Keystone] Skipping lighting-block attention patch: %s", exc)

    return cloned
