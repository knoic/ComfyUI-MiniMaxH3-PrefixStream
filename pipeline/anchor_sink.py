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
DEEP_SINK_GAP_FRAMES = 51  # 3 full H3 (1,4,4,4,4) VAE cycles = 51f (2.125s), FRAME_RESCALE * 51 == 85.0 exact
LIGHTING_BLOCK_INDICES = (31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 47)
CONTEXT_HF_DAMP_BLOCK_INDICES = (26, 29, 32, 35, 38, 41, 44, 47)
FEATURE_GUARD_BLOCK_INDICES = tuple(sorted(set(CONTEXT_HF_DAMP_BLOCK_INDICES) | set(LIGHTING_BLOCK_INDICES)))
DEFAULT_KEYSTONE_BALANCE = 2.5
DEFAULT_KEYSTONE_TAIL_AUG = 0.08
DEFAULT_LATE_LOCK_RATIO = 0.5
_KEYSTONE_BLEND_SLICE = 8192
_VISUAL_COND_TIMESTEP = 0.999
# MiniMaxH3Video 24ch channels with low RGB-mean weights primarily carry intra-16x16 fine texture.
_DETAIL_CHANNEL_MASK = torch.tensor(
    [1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
    dtype=torch.float32,
).view(1, 24, 1, 1, 1)
# MiniMaxH3Video 24ch -> 3D linear RGB projection matrix (matches comfy/latent_formats.py MiniMaxH3Video).
_H3_LATENT_RGB_FACTORS = torch.tensor([
    [-0.018555,  0.024344, -0.017536],
    [ 0.150164,  0.137244,  0.129221],
    [ 0.027367, -0.050369, -0.208606],
    [-0.000793, -0.164622, -0.323161],
    [-0.048556,  0.013970, -0.074286],
    [ 0.011740,  0.014172, -0.006906],
    [ 0.061517,  0.061212,  0.110025],
    [ 0.035321,  0.086879,  0.110059],
    [-0.017426,  0.002997,  0.035356],
    [ 0.531539,  0.548819,  0.624404],
    [-0.024968, -0.040234, -0.034302],
    [-0.032549, -0.029096, -0.017221],
    [ 0.022609,  0.020286,  0.050661],
    [-0.084001, -0.038131, -0.020805],
    [-0.018830,  0.010412,  0.061120],
    [ 0.020777,  0.011196, -0.030994],
    [-0.008390, -0.012201, -0.025687],
    [-0.013281, -0.002924,  0.006331],
    [ 0.000260,  0.001833, -0.011038],
    [ 0.105471,  0.100482,  0.132106],
    [ 0.016529,  0.015213,  0.009999],
    [-0.014015, -0.017438, -0.019134],
    [-0.033787, -0.009984, -0.019725],
    [ 0.004224,  0.017284,  0.027196],
], dtype=torch.float32)  # [24, 3]
_H3_LATENT_RGB_BIAS = torch.tensor([0.057426, -0.022078, -0.071449], dtype=torch.float32)  # [3]
# Tikhonov-regularized (lambda=0.015) minimum-norm pseudoinverse [3, 24]: shifts ONLY the 3D photometric
# subspace while leaving all 21 orthogonal geometry/texture/motion channels untouched.
_H3_RGB_RIDGE_PINV = torch.linalg.solve(
    _H3_LATENT_RGB_FACTORS.T @ _H3_LATENT_RGB_FACTORS + 0.015 * torch.eye(3, dtype=torch.float32),
    _H3_LATENT_RGB_FACTORS.T,
)  # [3, 24]

ANCHOR_SINK_MODES = (
    "Off (Default)",
    "Deep Sink (60s+ 相对锚定)",
    "Origin 1f (Global RoPE)",
    "Fixed Shot Keystone (固定机位防劣化)",
)


def is_fixed_shot_keystone_mode(mode: Any) -> bool:
    """Return True when the dedicated locked-camera Slot-0 Keystone pipeline is selected."""
    text = str(mode or "").strip().lower()
    return "fixed shot" in text or "keystone" in text


def is_deep_sink_mode(mode: Any) -> bool:
    """Return True when constant-gap relative Deep Sink (60s+) anchoring is selected."""
    text = str(mode or "").strip().lower()
    return "deep sink" in text or "relative" in text or "相对" in text


def parse_anchor_sink_count(mode: Any) -> int:
    """Map user-facing anchor_sink_mode string to external cond anchor count (0..3)."""
    text = str(mode or "").strip().lower()
    if not text or text.startswith("off") or text in ("none", "0", "disabled"):
        return 0
    if is_fixed_shot_keystone_mode(text):
        return 0
    if is_deep_sink_mode(text):
        return 1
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

    # Candidate step indices: always step 0 (frame 0), plus well-spaced clean interior/tail frames
    if max_anchors <= 1 or t < 5:
        step_indices = [0]
    elif max_anchors == 2 or t < 15:
        mid = max(1, (t // 2 // 5) * 5)
        step_indices = [0] if mid >= t else [0, mid]
    elif max_anchors == 3:
        s1 = max(5, ((t // 3) // 5) * 5)
        s2 = max(s1 + 5, (((2 * t) // 3) // 5) * 5)
        step_indices = [0]
        if s1 < t:
            step_indices.append(s1)
        if s2 < t and s2 not in step_indices:
            step_indices.append(s2)
    else:
        # 4-point multi-scale bank: origin (0), ~1/3, ~2/3, and final phase-0 clean frame
        s1 = max(5, ((t // 3) // 5) * 5)
        s2 = max(s1 + 5, (((2 * t) // 3) // 5) * 5)
        s3 = max(s2 + 5, ((t - 1) // 5) * 5)
        step_indices = [0]
        for sc in (s1, s2, s3):
            if sc < t and sc not in step_indices:
                step_indices.append(sc)

    anchors: List[Dict[str, Any]] = []
    for s_idx in step_indices:
        z = video_latent[:, :, s_idx:s_idx + 1].detach().cpu().contiguous().clone()
        anchors.append({
            "frame_index": int(frame_starts[s_idx]),
            "step_index": int(s_idx),
            "latent": z,
        })
    return anchors


def _framing_signature_rgb8(frame_lat: torch.Tensor) -> Optional[torch.Tensor]:
    """Compute an 8x8 low-frequency 3D-RGB spatial framing signature for anchor scale matching."""
    if frame_lat is None or frame_lat.ndim != 5 or frame_lat.shape[2] < 1:
        return None
    z = frame_lat[:1, :, -1].float().cpu()  # [1, C, H, W]
    if int(z.shape[1]) == 24:
        a = _H3_LATENT_RGB_FACTORS
        bias = _H3_LATENT_RGB_BIAS
        rgb = torch.einsum("bchw,cd->bdhw", z, a) + bias.view(1, 3, 1, 1)
    else:
        rgb = z
    sig = F.adaptive_avg_pool2d(rgb, (8, 8)).flatten()
    return sig


def _pick_framing_matched_anchor(
    sorted_bank: Sequence[Dict[str, Any]],
    reference_latent: Optional[torch.Tensor],
) -> Dict[str, Any]:
    """Select the clean Segment-1 anchor whose spatial framing best matches the current seam frame."""
    if len(sorted_bank) <= 1 or reference_latent is None:
        return sorted_bank[0]
    ref_sig = _framing_signature_rgb8(reference_latent)
    if ref_sig is None:
        return sorted_bank[0]
    ref_norm = ref_sig.norm().clamp_min(1e-6)
    best_item = sorted_bank[0]
    best_score = -1e9
    for item in sorted_bank:
        lat = item.get("latent")
        cand_sig = _framing_signature_rgb8(lat)
        if cand_sig is None or cand_sig.shape != ref_sig.shape:
            continue
        cos = float(torch.dot(ref_sig, cand_sig) / (ref_norm * cand_sig.norm().clamp_min(1e-6)))
        l1 = float((ref_sig - cand_sig).abs().mean())
        score = cos - 0.35 * l1
        if score > best_score:
            best_score = score
            best_item = item
    return best_item


def select_active_sink_anchors(
    anchor_bank: Sequence[Dict[str, Any]],
    anchor_count: int,
    global_origin_frame: int,
    target_frames: int,
    max_rope_frames: int = MAX_NATIVE_ROPE_FRAMES,
    relative_gap_frames: Optional[int] = None,
    reference_latent: Optional[torch.Tensor] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Select active root anchors and compute effective global RoPE frame origin.

    Clamps effective_origin_frame so [0 .. effective_origin_frame + target_frames]
    never exceeds H3's native 362-frame trained RoPE span, and keeps every anchor
    strictly separated from the current window start by at least 17 frames.
    When relative_gap_frames is set (Deep Sink mode), uses a constant sweet-spot
    RoPE gap and (when reference_latent is provided) picks the framing-matched clean
    Segment-1 anchor so close-ups receive close-up anchors without inducing jump cuts.
    """
    if anchor_count <= 0 or not anchor_bank:
        return [], 0
    origin = max(0, int(global_origin_frame))
    if origin < MIN_ANCHOR_TO_WINDOW_GAP_FRAMES:
        return [], 0

    max_offset = max(MIN_ANCHOR_TO_WINDOW_GAP_FRAMES, int(max_rope_frames) - int(target_frames))
    is_relative = relative_gap_frames is not None and int(relative_gap_frames) > 0
    if is_relative:
        desired_gap = max(MIN_ANCHOR_TO_WINDOW_GAP_FRAMES, int(relative_gap_frames))
        effective_origin = min(desired_gap, max_offset)
    else:
        effective_origin = min(origin, max_offset)
    max_anchor_frame = effective_origin - MIN_ANCHOR_TO_WINDOW_GAP_FRAMES

    # Choose subset matching requested count: 1 -> framing-matched (Deep Sink) or [0], 2 -> [0, 1], 3 -> [0, 1, 2]
    sorted_bank = sorted(
        [a for a in anchor_bank if isinstance(a, dict) and a.get("latent") is not None],
        key=lambda a: int(a.get("frame_index", 0)),
    )
    if not sorted_bank:
        return [], 0

    if anchor_count == 1:
        picked_item = _pick_framing_matched_anchor(sorted_bank, reference_latent) if is_relative else sorted_bank[0]
        if is_relative:
            return [{
                "frame_index": 0,
                "source_frame_index": int(picked_item.get("frame_index", 0)),
                "latent": _pad_keyframe_spatial(picked_item["latent"]),
            }], effective_origin
        picked = [picked_item]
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
    step_salt = int(round(float(sigma_v) * 10000.0))
    cache_key = (int(seed), step_salt, tuple(clean_slice.shape))
    eps_cpu = noise_cache.get(cache_key)
    if eps_cpu is None:
        gen = torch.Generator("cpu").manual_seed((int(seed) + 1337 + step_salt * 9973) & 0x7FFFFFFF)
        eps_cpu = torch.randn(clean_slice.shape, generator=gen, dtype=torch.float32)
        if len(noise_cache) > 32:
            noise_cache.clear()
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


def _split_latent_smooth_fine(t5: torch.Tensor, kernel_size: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split [B, C, T, H, W] latent into kxk spatial smooth & high-frequency residual."""
    b, c, t, h, w = t5.shape
    k = int(kernel_size)
    p = k // 2
    flat = t5.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    smooth = F.avg_pool2d(F.pad(flat, (p, p, p, p), mode="replicate"), kernel_size=k, stride=1)
    smooth = smooth.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return smooth, t5 - smooth


def _compute_rgb_photometric_stats(
    x5: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], float]:
    """Project 24ch H3 video latent into 3D linear RGB subspace -> (rgb_p95[3], rgb_p90[3], y_p15[1], mean_std)."""
    if x5 is None or x5.ndim != 5 or int(x5.shape[1]) != 24 or x5.numel() == 0:
        return None, None, None, 0.0
    a = _H3_LATENT_RGB_FACTORS.to(device=x5.device, dtype=torch.float32)
    bias = _H3_LATENT_RGB_BIAS.to(device=x5.device, dtype=torch.float32)
    flat = x5.float().permute(0, 2, 3, 4, 1).reshape(-1, 24)
    rgb = flat @ a + bias
    qs = torch.tensor([0.90, 0.95], device=x5.device, dtype=torch.float32)
    q_rgb = torch.quantile(rgb, qs, dim=0)
    rgb_p90, rgb_p95 = q_rgb[0], q_rgb[1]
    y = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    y_p15 = torch.quantile(y, 0.15).view(1)
    rgb_std = float(rgb.std(dim=0, unbiased=False).mean().item())
    return rgb_p95, rgb_p90, y_p15, rgb_std


def _compute_rgb_p90_and_std(x5: torch.Tensor) -> Tuple[Optional[torch.Tensor], float]:
    """Project 24ch H3 video latent into its 3D linear RGB subspace and return (p90[3], mean_std)."""
    _, rgb_p90, _, rgb_std = _compute_rgb_photometric_stats(x5)
    return rgb_p90, rgb_std


def _apply_rgb_p90_subspace_anchor(
    x_sub: torch.Tensor,
    root_p90: Optional[torch.Tensor],
    alpha: float,
    ramp_sub: Optional[torch.Tensor] = None,
    max_rgb_step: float = 0.12,
    gate_full: float = 0.22,
    gate_zero: float = 0.42,
    use_p95: bool = False,
    root_y_p15: Optional[torch.Tensor] = None,
    shadow_alpha: float = 0.35,
) -> torch.Tensor:
    """Anchor 3D photometric RGB subspace toward Segment 1's highlight (p95/p90) & one-sided shadow floor (y_p15).

    Leaves all 21 orthogonal geometry/texture/motion channels strictly untouched and gates off
    automatically on genuine scene cuts (||d_rgb|| >= gate_zero) or flat degenerate tensors.
    """
    if (
        root_p90 is None
        or alpha <= 1e-5
        or x_sub.ndim != 5
        or int(x_sub.shape[1]) != 24
        or x_sub.shape[2] == 0
    ):
        return x_sub
    curr_p95, curr_p90, curr_y_p15, rgb_std = _compute_rgb_photometric_stats(x_sub)
    curr_hi = curr_p95 if use_p95 else curr_p90
    if curr_hi is None or rgb_std < 0.10:
        return x_sub
    target_hi = root_p90.to(device=x_sub.device, dtype=torch.float32).flatten()[:3]
    d_rgb = target_hi - curr_hi
    norm_d = float(d_rgb.norm().item())
    if norm_d >= gate_zero:
        return x_sub
    gate = 1.0 if norm_d <= gate_full else max(0.0, 1.0 - (norm_d - gate_full) / max(1e-5, gate_zero - gate_full))
    eff_alpha = float(alpha) * gate
    pinv = _H3_RGB_RIDGE_PINV.to(device=x_sub.device, dtype=torch.float32)

    out = x_sub
    if norm_d >= 1e-4 and eff_alpha > 1e-5:
        d_clamped = d_rgb.clamp(-float(max_rgb_step), float(max_rgb_step)) * eff_alpha
        dz = (d_clamped @ pinv).view(1, 24, 1, 1, 1)
        out = out + (dz * ramp_sub if ramp_sub is not None else dz)

    # One-sided shadow-crush floor: lifts ONLY crushed dark regions (y < 0.25) when shadows sink below Segment 1
    if root_y_p15 is not None and curr_y_p15 is not None and shadow_alpha > 1e-4 and gate > 0.25:
        r_y15 = float(root_y_p15.flatten()[0].item())
        c_y15 = float(curr_y_p15.flatten()[0].item())
        crush = r_y15 - c_y15 - 0.04
        if crush > 0.0:
            dy = min(0.06, crush * float(shadow_alpha) * gate)
            a = _H3_LATENT_RGB_FACTORS.to(device=out.device, dtype=torch.float32)
            bias = _H3_LATENT_RGB_BIAS.to(device=out.device, dtype=torch.float32)
            rgb_map = torch.einsum("bcthw,cd->bdthw", out, a) + bias.view(1, 3, 1, 1, 1)
            y_map = 0.299 * rgb_map[:, 0:1] + 0.587 * rgb_map[:, 1:2] + 0.114 * rgb_map[:, 2:3]
            y_mid = 0.25
            w_dark = ((y_mid - y_map) / max(0.25, y_mid - c_y15)).clamp(0.0, 1.0)
            dz_gray = (torch.tensor([dy, dy, dy], device=out.device, dtype=torch.float32) @ pinv).view(1, 24, 1, 1, 1)
            delta_dark = dz_gray * w_dark
            out = out + (delta_dark * ramp_sub if ramp_sub is not None else delta_dark)
    return out


def _split_smooth_fine_and_flat_mask(x5: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split [B, C, T, H, W] into 3x3 smooth, fine residual, and flat-region mask [B, 1, T, H, W]."""
    smooth, fine = _split_latent_smooth_fine(x5, kernel_size=3)
    b, _, t, _, _ = x5.shape
    gx = F.pad(smooth[:, :, :, :, 1:] - smooth[:, :, :, :, :-1], (0, 1))
    gy = F.pad(smooth[:, :, :, 1:, :] - smooth[:, :, :, :-1, :], (0, 0, 0, 1))
    grad = torch.sqrt((gx * gx + gy * gy).mean(dim=1, keepdim=True) + 1e-8)
    g_med = grad.flatten(3).median(dim=-1).values.view(b, 1, t, 1, 1).clamp_min(1e-4)
    # Flat skin/wall areas -> ~1.0; strong structural edges (hair/leaves/text) -> ~0.25
    flat_mask = 0.25 + 0.75 * torch.exp(-0.7 * (grad / g_med))
    return smooth, fine, flat_mask


def extract_root_spectral_baseline(
    root_video_latent: torch.Tensor,
    source_start_step: int = 0,
) -> Optional[Dict[str, torch.Tensor]]:
    """Extract phase-separated (phase 0 vs phase 1..4) clean 3x3/5x5 HF, channel-std & 3D RGB p90 baselines."""
    if root_video_latent is None or root_video_latent.ndim != 5 or root_video_latent.shape[2] < 1:
        return None
    with torch.no_grad():
        x = root_video_latent.detach().float().cpu()
        t_len = int(x.shape[2])
        _, fine3, flat_mask = _split_smooth_fine_and_flat_mask(x)
        _, fine5 = _split_latent_smooth_fine(x, kernel_size=5)
        w_flat = flat_mask.clamp_min(1e-6)

        phases = torch.tensor([(int(source_start_step) + i) % 5 for i in range(t_len)], dtype=torch.long)
        p0_idx = torch.nonzero(phases == 0, as_tuple=False).flatten()
        p14_idx = torch.nonzero(phases != 0, as_tuple=False).flatten()

        def _group_stats(indices: torch.Tensor):
            if indices.numel() == 0:
                indices = torch.arange(t_len)
            f3_sub = fine3.index_select(2, indices)
            f5_sub = fine5.index_select(2, indices)
            m_sub = w_flat.index_select(2, indices)
            x_sub = x.index_select(2, indices)
            m_den = m_sub.sum(dim=(0, 2, 3, 4), keepdim=True)
            hf3_rms = torch.sqrt(((f3_sub * f3_sub) * m_sub).sum(dim=(0, 2, 3, 4), keepdim=True) / m_den).clamp_min(1e-5)
            hf5_rms = torch.sqrt(((f5_sub * f5_sub) * m_sub).sum(dim=(0, 2, 3, 4), keepdim=True) / m_den).clamp_min(1e-5)
            ch_std = x_sub.std(dim=(0, 2, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-5)
            rgb_p95, rgb_p90, y_p15, _ = _compute_rgb_photometric_stats(x_sub)
            return (
                hf3_rms.contiguous(),
                hf5_rms.contiguous(),
                ch_std.contiguous(),
                rgb_p90.contiguous() if rgb_p90 is not None else None,
                rgb_p95.contiguous() if rgb_p95 is not None else None,
                y_p15.contiguous() if y_p15 is not None else None,
            )

        hf3_p0, hf5_p0, std_p0, rgb90_p0, rgb95_p0, y15_p0 = _group_stats(p0_idx)
        hf3_p14, hf5_p14, std_p14, rgb90_p14, rgb95_p14, y15_p14 = _group_stats(p14_idx)
        out: Dict[str, torch.Tensor] = {
            "hf_rms_p0": hf3_p0,
            "hf_rms_p14": hf3_p14,
            "ch_std_p0": std_p0,
            "ch_std_p14": std_p14,
            "hf5_rms_p0": hf5_p0,
            "hf5_rms_p14": hf5_p14,
        }
        if rgb90_p0 is not None and rgb90_p14 is not None:
            out["rgb_p90_p0"] = rgb90_p0
            out["rgb_p90_p14"] = rgb90_p14
        if rgb95_p0 is not None and rgb95_p14 is not None:
            out["rgb_p95_p0"] = rgb95_p0
            out["rgb_p95_p14"] = rgb95_p14
        if y15_p0 is not None and y15_p14 is not None:
            out["y_p15_p0"] = y15_p0
            out["y_p15_p14"] = y15_p14
        return out


def _spectral_step_window_weight(
    sigma_v: float,
    transformer_options: Optional[Dict[str, Any]],
    min_sigma: float = 0.20,
    max_sigma: float = 0.90,
) -> float:
    """Smooth C1 cosine bell invariant to sigma_shift (e.g. shift_video=12); strictly 0.0 on the final step."""
    topts = transformer_options if isinstance(transformer_options, dict) else {}
    sigmas = topts.get("sample_sigmas", None)
    if sigmas is not None and torch.is_tensor(sigmas) and sigmas.numel() >= 2:
        flat = sigmas.detach().float().cpu().flatten()
        total_steps = max(1, int(flat.numel()) - 1)
        step = int(torch.argmin((flat[:total_steps] - float(sigma_v)).abs()).item())
        sigma_next = float(flat[min(step + 1, total_steps)].item())
        if step >= total_steps - 1 or sigma_next <= 1e-4:
            return 0.0
        # Shift-invariant normalized step progress p in [0.28, 1.00) -> active across steps 5..13 on 15-step schedules
        p = float(step) / float(max(1, total_steps - 1))
        p_min, p_max = 0.28, 1.00
        if p <= p_min or p >= p_max:
            return 0.0
        u = (p - p_min) / (p_max - p_min)
        return 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
    if sigma_v < min_sigma or sigma_v > max_sigma:
        return 0.0
    u = (float(sigma_v) - min_sigma) / max(1e-5, max_sigma - min_sigma)
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * u))


def clamp_x0_spectral_envelope_in_loop(
    video_x: torch.Tensor,
    video_vel: torch.Tensor,
    sigma_v: float,
    prefix_steps: int,
    root_baseline: Optional[Dict[str, torch.Tensor]],
    transformer_options: Optional[Dict[str, Any]] = None,
    overshoot_ratio: float = 1.02,
    strength: float = 0.55,
    detail_std_strength: float = 0.28,
    photometric_strength: float = 0.34,
    min_sigma: float = 0.20,
    max_sigma: float = 0.90,
    phase_offset: Optional[int] = None,
) -> torch.Tensor:
    """In-loop one-sided C1 soft-knee dual-scale (3x3 + 5x5) spectral clamp & 3D RGB highlight anchor on x0.

    Works directly with ComfyUI CONST / ModelSamplingAV (`x0 = x - sigma * v`):
    - Shift-invariant step window (works across shift_video=1..12) and skips the final step so
      the DiT finishes fine texture naturally.
    - Pulls back generated-tail 3x3 & 5x5 HF overshoot above Segment 1's phase-matched ceiling.
    - Gently anchors the 3D linear RGB highlight subspace (p90) via ridge pseudoinverse so exposure
      and white balance stay locked to Segment 1 across 60s+ dynamic camera/zoom chains.
    """
    eff_prefix = max(0, int(prefix_steps))
    if (
        root_baseline is None
        or video_x.ndim != 5
        or video_vel.ndim != 5
        or video_x.shape[2] <= eff_prefix
        or sigma_v <= 1e-4
        or strength <= 0.0
    ):
        return video_vel

    win_w = _spectral_step_window_weight(sigma_v, transformer_options, min_sigma=min_sigma, max_sigma=max_sigma)
    if win_w <= 1e-4:
        return video_vel

    eff_strength = float(strength) * win_w
    eff_std_strength = float(detail_std_strength) * float(strength) * win_w
    eff_photo_alpha = float(photometric_strength) * float(strength) * win_w
    p_off = eff_prefix if phase_offset is None else int(phase_offset)

    with torch.no_grad():
        x_gen = video_x[:, :, eff_prefix:].float()
        v_gen = video_vel[:, :, eff_prefix:].float()
        x0 = x_gen - float(sigma_v) * v_gen
        t_gen = int(x0.shape[2])

        smooth, fine, flat_mask = _split_smooth_fine_and_flat_mask(x0)

        ramp = torch.ones((1, 1, t_gen, 1, 1), device=x0.device, dtype=torch.float32)
        if eff_prefix > 0:
            if t_gen >= 1:
                ramp[:, :, 0] = 0.25
            if t_gen >= 2:
                ramp[:, :, 1] = 0.60
            if t_gen >= 3:
                ramp[:, :, 2] = 0.85

        phases = torch.tensor([(p_off + i) % 5 for i in range(t_gen)], device=x0.device)
        p0_mask = (phases == 0).view(1, 1, t_gen, 1, 1)
        p14_mask = ~p0_mask

        # 1. 3x3 fine-scale one-sided HF overshoot clamp
        fine_out = fine.clone()
        for mask_t, hf_key in ((p0_mask, "hf_rms_p0"), (p14_mask, "hf_rms_p14")):
            base_hf = root_baseline.get(hf_key)
            if base_hf is None or not bool(mask_t.any()):
                continue
            w = flat_mask * mask_t.float()
            w_den = w.sum(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-6)
            curr_rms = torch.sqrt(((fine * fine) * w).sum(dim=(0, 2, 3, 4), keepdim=True) / w_den).clamp_min(1e-5)
            cap = base_hf.to(device=x0.device, dtype=torch.float32) * float(overshoot_ratio)
            excess = (curr_rms - cap).clamp_min(0.0)
            compressed_excess = excess / (1.0 + 2.5 * eff_strength * (excess / cap.clamp_min(1e-5)))
            target_rms = cap + compressed_excess
            raw_scale = (target_rms / curr_rms).clamp(0.75, 1.0)
            spatial_scale = 1.0 - (1.0 - raw_scale) * flat_mask * ramp
            fine_out = torch.where(mask_t, fine * spatial_scale, fine_out)

        x0_fixed = smooth + fine_out

        # 2. 5x5 mid-scale blotch one-sided overshoot clamp (suppresses 32-80px skin/wall mottling)
        if ("hf5_rms_p0" in root_baseline or "hf5_rms_p14" in root_baseline) and min(x0.shape[3], x0.shape[4]) >= 5:
            smooth5, fine5 = _split_latent_smooth_fine(x0_fixed, kernel_size=5)
            fine5_out = fine5.clone()
            for mask_t, hf5_key in ((p0_mask, "hf5_rms_p0"), (p14_mask, "hf5_rms_p14")):
                base_hf5 = root_baseline.get(hf5_key)
                if base_hf5 is None or not bool(mask_t.any()):
                    continue
                w = flat_mask * mask_t.float()
                w_den = w.sum(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-6)
                curr_rms5 = torch.sqrt(((fine5 * fine5) * w).sum(dim=(0, 2, 3, 4), keepdim=True) / w_den).clamp_min(1e-5)
                cap5 = base_hf5.to(device=x0.device, dtype=torch.float32) * (float(overshoot_ratio) + 0.01)
                ex5 = (curr_rms5 - cap5).clamp_min(0.0)
                tgt5 = cap5 + ex5 / (1.0 + 2.0 * eff_strength * (ex5 / cap5.clamp_min(1e-5)))
                raw_s5 = (tgt5 / curr_rms5).clamp(0.82, 1.0)
                sp_s5 = 1.0 - (1.0 - raw_s5) * flat_mask * ramp
                fine5_out = torch.where(mask_t, fine5 * sp_s5, fine5_out)
            x0_fixed = smooth5 + fine5_out

        # 3. Mild one-sided std cap on intra-16x16 fine-detail channels (suppresses 2-8px burn)
        if eff_std_strength > 1e-4 and x0_fixed.shape[1] == 24:
            ch_mask = _DETAIL_CHANNEL_MASK.to(device=x0.device, dtype=torch.float32)
            for mask_t, std_key in ((p0_mask, "ch_std_p0"), (p14_mask, "ch_std_p14")):
                base_std = root_baseline.get(std_key)
                if base_std is None or not bool(mask_t.any()):
                    continue
                idx = torch.nonzero(mask_t.flatten(), as_tuple=False).flatten()
                sub = x0_fixed.index_select(2, idx)
                mu = sub.mean(dim=(0, 2, 3, 4), keepdim=True)
                curr_std = sub.std(dim=(0, 2, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-5)
                cap_std = base_std.to(device=x0.device, dtype=torch.float32) * (float(overshoot_ratio) + 0.03)
                ex_std = (curr_std - cap_std).clamp_min(0.0)
                tgt_std = cap_std + ex_std / (1.0 + 2.5 * eff_std_strength * (ex_std / cap_std.clamp_min(1e-5)))
                s_std = 1.0 - (1.0 - (tgt_std / curr_std).clamp(0.85, 1.0)) * ch_mask
                sub_scale = 1.0 - (1.0 - s_std) * flat_mask.index_select(2, idx) * ramp.index_select(2, idx)
                x0_fixed = x0_fixed.index_copy(2, idx, mu + (sub - mu) * sub_scale)

        # 4. In-loop 3D RGB highlight (p95/p90) & one-sided shadow-floor anchor
        if eff_photo_alpha > 1e-4 and x0_fixed.shape[1] == 24:
            for mask_t, p95_key, p90_key, y15_key in (
                (p0_mask, "rgb_p95_p0", "rgb_p90_p0", "y_p15_p0"),
                (p14_mask, "rgb_p95_p14", "rgb_p90_p14", "y_p15_p14"),
            ):
                use_p95 = p95_key in root_baseline
                base_rgb = root_baseline.get(p95_key if use_p95 else p90_key)
                if base_rgb is None or not bool(mask_t.any()):
                    continue
                idx = torch.nonzero(mask_t.flatten(), as_tuple=False).flatten()
                sub = x0_fixed.index_select(2, idx)
                sub_fixed = _apply_rgb_p90_subspace_anchor(
                    sub,
                    root_p90=base_rgb,
                    alpha=eff_photo_alpha,
                    ramp_sub=ramp.index_select(2, idx),
                    use_p95=use_p95,
                    root_y_p15=root_baseline.get(y15_key),
                    shadow_alpha=0.25 * win_w,
                )
                if sub_fixed is not sub:
                    x0_fixed = x0_fixed.index_copy(2, idx, sub_fixed)

        v_fixed = (x_gen - x0_fixed) / float(sigma_v)
        out = video_vel.clone()
        out[:, :, eff_prefix:] = v_fixed.to(video_vel.dtype)
        return out


def root_anchored_calibrate_video_latent(
    sampled_video: torch.Tensor,
    root_baseline: Optional[Dict[str, torch.Tensor]],
    prefix_steps: int,
    strength: float = 0.55,
    photometric_spring: float = 0.62,
    overshoot_ratio: float = 1.02,
) -> torch.Tensor:
    """Post-sample elastic photometric (3D RGB p90) & flat-only HF ceiling calibration on generated tail.

    Runs in OUTER_SAMPLE for all continuation modes:
    - Protected prefix [:prefix_steps] stays bit-exact.
    - Uses a 3-step seam ramp (0.25 -> 0.60 -> 0.85 -> 1.0) so frame prefix_steps joins smoothly.
    - Elastic spring toward Segment 1's rgb_p90 creates a bounded fixed point even past 60s+ (12+ clips),
      while automatically gating off on genuine scene cuts.
    - Flat-only 3x3 & 5x5 HF overshoot cap (strictly zero on edges/eyes/hair) prevents final-step crunch
      from feeding into Clip N+1's prefix.
    """
    eff_prefix = max(0, int(prefix_steps))
    s = max(0.0, min(1.0, float(strength or 0.0)))
    if (
        sampled_video is None
        or sampled_video.ndim != 5
        or root_baseline is None
        or sampled_video.shape[2] <= eff_prefix
        or s <= 1e-4
    ):
        return sampled_video

    with torch.no_grad():
        tail = sampled_video[:, :, eff_prefix:].float()
        t_gen = int(tail.shape[2])
        ramp = torch.ones((1, 1, t_gen, 1, 1), device=tail.device, dtype=torch.float32)
        if eff_prefix > 0:
            if t_gen >= 1:
                ramp[:, :, 0] = 0.25
            if t_gen >= 2:
                ramp[:, :, 1] = 0.60
            if t_gen >= 3:
                ramp[:, :, 2] = 0.85

        phases = torch.tensor([(eff_prefix + i) % 5 for i in range(t_gen)], device=tail.device)
        p0_mask = (phases == 0).view(1, 1, t_gen, 1, 1)
        p14_mask = ~p0_mask

        # 1. Flat-region-only one-sided 3x3 & 5x5 HF overshoot cap (0.0 touch on edges/eyes/hair)
        smooth3, fine3, flat_mask = _split_smooth_fine_and_flat_mask(tail)
        flat_only = ((flat_mask - 0.42) / 0.58).clamp(0.0, 1.0)
        if bool((flat_only > 1e-4).any()):
            fine3_out = fine3.clone()
            for mask_t, hf_key in ((p0_mask, "hf_rms_p0"), (p14_mask, "hf_rms_p14")):
                base_hf = root_baseline.get(hf_key)
                if base_hf is None or not bool(mask_t.any()):
                    continue
                w = flat_mask * mask_t.float()
                w_den = w.sum(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-6)
                curr_rms = torch.sqrt(((fine3 * fine3) * w).sum(dim=(0, 2, 3, 4), keepdim=True) / w_den).clamp_min(1e-5)
                cap = base_hf.to(device=tail.device, dtype=torch.float32) * float(overshoot_ratio)
                ex = (curr_rms - cap).clamp_min(0.0)
                tgt = cap + ex / (1.0 + 2.5 * s * (ex / cap.clamp_min(1e-5)))
                raw_s = (tgt / curr_rms).clamp(0.80, 1.0)
                sp_s = 1.0 - (1.0 - raw_s) * flat_only * ramp
                fine3_out = torch.where(mask_t, fine3 * sp_s, fine3_out)
            tail = smooth3 + fine3_out

            if ("hf5_rms_p0" in root_baseline or "hf5_rms_p14" in root_baseline) and min(tail.shape[3], tail.shape[4]) >= 5:
                smooth5, fine5 = _split_latent_smooth_fine(tail, kernel_size=5)
                fine5_out = fine5.clone()
                for mask_t, hf5_key in ((p0_mask, "hf5_rms_p0"), (p14_mask, "hf5_rms_p14")):
                    base_hf5 = root_baseline.get(hf5_key)
                    if base_hf5 is None or not bool(mask_t.any()):
                        continue
                    w = flat_mask * mask_t.float()
                    w_den = w.sum(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-6)
                    curr_rms5 = torch.sqrt(((fine5 * fine5) * w).sum(dim=(0, 2, 3, 4), keepdim=True) / w_den).clamp_min(1e-5)
                    cap5 = base_hf5.to(device=tail.device, dtype=torch.float32) * (float(overshoot_ratio) + 0.01)
                    ex5 = (curr_rms5 - cap5).clamp_min(0.0)
                    tgt5 = cap5 + ex5 / (1.0 + 2.0 * s * (ex5 / cap5.clamp_min(1e-5)))
                    raw_s5 = (tgt5 / curr_rms5).clamp(0.85, 1.0)
                    sp_s5 = 1.0 - (1.0 - raw_s5) * flat_only * ramp
                    fine5_out = torch.where(mask_t, fine5 * sp_s5, fine5_out)
                tail = smooth5 + fine5_out

        # 2. Elastic 3D RGB highlight (p95/p90) & one-sided shadow floor polish (bounded fixed point across 60s+)
        eff_spring = float(photometric_spring) * min(1.0, s / 0.55)
        if eff_spring > 1e-4 and tail.shape[1] == 24:
            for mask_t, p95_key, p90_key, y15_key in (
                (p0_mask, "rgb_p95_p0", "rgb_p90_p0", "y_p15_p0"),
                (p14_mask, "rgb_p95_p14", "rgb_p90_p14", "y_p15_p14"),
            ):
                use_p95 = p95_key in root_baseline
                base_rgb = root_baseline.get(p95_key if use_p95 else p90_key)
                if base_rgb is None or not bool(mask_t.any()):
                    continue
                idx = torch.nonzero(mask_t.flatten(), as_tuple=False).flatten()
                sub = tail.index_select(2, idx)
                sub_fixed = _apply_rgb_p90_subspace_anchor(
                    sub,
                    root_p90=base_rgb,
                    alpha=eff_spring,
                    ramp_sub=ramp.index_select(2, idx),
                    use_p95=use_p95,
                    root_y_p15=root_baseline.get(y15_key),
                    shadow_alpha=0.35,
                )
                if sub_fixed is not sub:
                    tail = tail.index_copy(2, idx, sub_fixed)

        out = sampled_video.clone()
        out[:, :, eff_prefix:] = tail.to(dtype=sampled_video.dtype)
        return out


def make_root_calibrated_outer_sample_wrapper(
    root_spectral_baseline: Dict[str, torch.Tensor],
    prefix_steps: int,
    spectral_clamp_strength: float = 0.55,
):
    """Build WrappersMP.OUTER_SAMPLE wrapper for general-mode root photometric & flat-HF calibration."""
    clamp_s = max(0.0, min(1.0, float(spectral_clamp_strength or 0.0)))
    baseline_cpu = {
        k: v.detach().cpu().float().contiguous().clone()
        for k, v in root_spectral_baseline.items()
        if torch.is_tensor(v)
    }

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
            if v.ndim == 5 and v.shape[2] > prefix_steps:
                parts[0] = root_anchored_calibrate_video_latent(
                    v,
                    root_baseline=baseline_cpu,
                    prefix_steps=prefix_steps,
                    strength=clamp_s,
                )
                if multi:
                    import comfy.utils
                    out = comfy.utils.pack_latents(parts)[0]
                else:
                    out = parts[0]
        except Exception as exc:
            logger.warning("[Root Calibration] OUTER_SAMPLE post-process fallback: %s", exc)
        return out

    return _outer_wrapper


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
    root_spectral_baseline: Optional[Dict[str, torch.Tensor]] = None,
    spectral_clamp_strength: float = 0.0,
):
    """Build a ComfyUI WrappersMP.DIFFUSION_MODEL wrapper for Global RoPE, tail noise aug, Late Lock Capstone & In-Loop x0 Spectral Clamp."""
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
    clamp_str = max(0.0, min(1.0, float(spectral_clamp_strength or 0.0)))
    spectral_cpu = (
        {k: v.detach().cpu().float().contiguous().clone() for k, v in root_spectral_baseline.items() if torch.is_tensor(v)}
        if (isinstance(root_spectral_baseline, dict) and clamp_str > 0.0)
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
        eff_topts = transformer_options
        sink_indices: Tuple[int, ...] = ()
        if isinstance(minimax_payload, dict):
            sink_indices = tuple(sorted(_sink_cond_segment_indices(minimax_payload)))
            if sink_indices:
                eff_topts = dict(eff_topts) if isinstance(eff_topts, dict) else {}
                eff_topts["minimax_h3_sink_cond_indices"] = sink_indices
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
        need_sigma = (clean_cpu is not None) or (capstone_cpu is not None) or (spectral_cpu is not None)
        sigma_v = float(timestep.flatten()[0].item()) / 1000.0 if need_sigma else 0.0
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
            topts = eff_topts if isinstance(eff_topts, dict) else {}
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
                eff_topts = dict(topts)
                eff_topts["minimax_h3_capstone_appended"] = True

        res = executor(
            eff_x,
            timestep,
            context,
            eff_topts,
            minimax_payload=eff_payload,
            denoise_mask=eff_denoise_mask,
            audio_denoise_mask=audio_denoise_mask,
            **kwargs,
        )
        if capstone_orig_t is not None:
            if isinstance(res, (list, tuple)) and len(res) >= 1 and res[0].ndim == 5 and res[0].shape[2] > capstone_orig_t:
                res = [res[0][:, :, :capstone_orig_t]] + list(res[1:])
            elif torch.is_tensor(res) and res.ndim == 5 and res.shape[2] > capstone_orig_t:
                res = res[:, :, :capstone_orig_t]

        if spectral_cpu is not None and clamp_str > 0.0:
            orig_v = x[0] if isinstance(x, (list, tuple)) and len(x) >= 1 else x
            topts = transformer_options if isinstance(transformer_options, dict) else {}
            win = topts.get("context_window", None)
            if win is not None and getattr(win, "index_list", None) and int(win.index_list[0]) > 0:
                eff_pref = 0
                phase_off = int(win.index_list[0])
            else:
                eff_pref = int(prefix_steps)
                phase_off = int(prefix_steps)
            if isinstance(res, (list, tuple)) and len(res) >= 1 and torch.is_tensor(res[0]) and torch.is_tensor(orig_v):
                v_clamped = clamp_x0_spectral_envelope_in_loop(
                    video_x=orig_v,
                    video_vel=res[0],
                    sigma_v=sigma_v,
                    prefix_steps=eff_pref,
                    root_baseline=spectral_cpu,
                    transformer_options=topts,
                    strength=clamp_str,
                    phase_offset=phase_off,
                )
                if v_clamped is not res[0]:
                    res = [v_clamped] + list(res[1:])
            elif torch.is_tensor(res) and torch.is_tensor(orig_v):
                res = clamp_x0_spectral_envelope_in_loop(
                    video_x=orig_v,
                    video_vel=res,
                    sigma_v=sigma_v,
                    prefix_steps=eff_pref,
                    root_baseline=spectral_cpu,
                    transformer_options=topts,
                    strength=clamp_str,
                    phase_offset=phase_off,
                )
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
    q_range: Optional[Tuple[int, int]] = None,
) -> Optional[torch.Tensor]:
    """Rebalance attention strictly between anchor tokens `ki` and context tokens `ci`.

    When `q_range=(q0, q1)` is provided, Pass 2/3 and blending run ONLY on queries `[q0:q1]`,
    leaving all other queries (text, audio, ref_img, prefix) bit-exact untouched and conserving
    total share `pK + pC` per generated video query.
    Returns `[1, h, S, D]` on success, or None if LSE attention kernel is unavailable.
    """
    d = qb.shape[-1]
    scale = d ** -0.5
    s_len = int(kb.shape[2])
    if q_range is not None:
        q0, q1 = max(0, int(q_range[0])), min(s_len, int(q_range[1]))
        if q1 <= q0:
            q0, q1 = 0, s_len
    else:
        q0, q1 = 0, s_len
    q_len = q1 - q0
    qb_sub = qb if (q0 == 0 and q1 == s_len) else qb[:, :, q0:q1]

    kK, vK = kb.index_select(2, ki), vb.index_select(2, ki)
    kC, vC = kb.index_select(2, ci), vb.index_select(2, ci)

    out = oK = oC = lse = lseK = lseC = None
    if qb.is_cuda:
        try:
            out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
                qb, kb, vb, None, True, 0.0, False, scale=scale
            )[:2]
            oK, lseK = torch.ops.aten._scaled_dot_product_efficient_attention(
                qb_sub, kK, vK, None, True, 0.0, False, scale=scale
            )[:2]
            oC, lseC = torch.ops.aten._scaled_dot_product_efficient_attention(
                qb_sub, kC, vC, None, True, 0.0, False, scale=scale
            )[:2]
            lse_sub = lse.float()[..., q0:q1]
            lseK = lseK.float()[..., :q_len]
            lseC = lseC.float()[..., :q_len]
            pK = torch.exp(lseK - lse_sub).unsqueeze(-1)
            pC = torch.exp(lseC - lse_sub).unsqueeze(-1)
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
        probs_sub = probs if (q0 == 0 and q1 == s_len) else probs[:, :, q0:q1]
        pK = probs_sub[:, :, :, ki].sum(dim=-1, keepdim=True)
        pC = probs_sub[:, :, :, ci].sum(dim=-1, keepdim=True)
        out = torch.matmul(probs, vb.float()).to(qb.dtype)
        oK = F.scaled_dot_product_attention(qb_sub, kK, vK, scale=scale)
        oC = F.scaled_dot_product_attention(qb_sub, kC, vC, scale=scale)

    sh = pK + pC
    denom = float(balance) * pK + pC
    new_pK = torch.where(denom > 1e-12, sh * (float(balance) * pK) / denom.clamp_min(1e-12), pK)
    delta = new_pK - pK
    for rel0 in range(0, q_len, _KEYSTONE_BLEND_SLICE):
        rel1 = min(q_len, rel0 + _KEYSTONE_BLEND_SLICE)
        sl_sub = slice(rel0, rel1)
        sl_out = slice(q0 + rel0, q0 + rel1)
        o_sl = out[:, :, sl_out].float() + delta[:, :, sl_sub] * (oK[:, :, sl_sub].float() - oC[:, :, sl_sub].float())
        out[:, :, sl_out] = o_sl.to(out.dtype)
    return out


def _collect_segment_indices(layout: Any, kinds: Sequence[str], device: torch.device) -> Optional[torch.Tensor]:
    """Collect token indices for the first matching segment kind(s) in layout.segments."""
    segs = getattr(layout, "segments", None) or ()
    for kind in kinds:
        chunks = [
            torch.arange(int(a), int(b), device=device, dtype=torch.long)
            for a, b, k in segs
            if k == kind and int(b) > int(a)
        ]
        if chunks:
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    return None


def _collect_ref_and_sink_indices(
    layout: Any,
    sink_cond_indices: Optional[Sequence[int]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Collect clean anchor tokens: BOTH ref_img (identity) AND root sink cond (Segment-1 lighting/studio)."""
    segs = getattr(layout, "segments", None) or ()
    chunks: List[torch.Tensor] = []
    sink_set = set(int(i) for i in (sink_cond_indices or ()))
    cond_ord = 0
    has_ref_img = False
    for a, b, k in segs:
        if k == "ref_img" and int(b) > int(a):
            chunks.append(torch.arange(int(a), int(b), device=device, dtype=torch.long))
            has_ref_img = True
        elif k == "cond" and int(b) > int(a):
            if cond_ord in sink_set:
                chunks.append(torch.arange(int(a), int(b), device=device, dtype=torch.long))
            cond_ord += 1
    if chunks:
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    if not has_ref_img:
        return _collect_segment_indices(layout, ("cond",), device=device)
    return None


def _make_lighting_attn_forward(
    prev_fn: Any,
    prefix_steps: int,
    balance: float,
    mode: str = "slot0",
    include_ref_img: bool = False,
):
    """Create a drop-in attention.forward wrapper rebalancing H3 lighting blocks (blocks 31-47).

    Modes:
    - 'slot0': Fixed Shot Keystone mode (rebalances slots 1..prefix-1 -> clean slot 0; optionally
      includes ref_img tokens in ki when include_ref_img=True).
    - 'ref_img': Moving-camera / general mode (rebalances generated video queries q_gen ONLY from
      inherited prefix tokens -> clean ref_img tokens, falling back to cond root anchors when no
      ref_img exists; leaves text/audio/prefix queries bit-exact untouched).
    """
    lse_disabled = {"flag": False}
    is_ref_mode = (mode == "ref_img")
    active_key = "minimax_h3_ref_lighting_active" if is_ref_mode else "minimax_h3_keystone_active"

    def forward(self_attn, x, rope_freqs=None, transformer_options={}):
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        if not topts.get(active_key, False) or abs(float(balance) - 1.0) < 1e-6:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        layout = topts.get("minimax_h3_layout")
        if layout is None or not hasattr(layout, "segments") or not hasattr(layout, "signature"):
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        latent_t = int(layout.signature[1])
        min_prefix = 1 if is_ref_mode else 2
        if latent_t <= prefix_steps or prefix_steps < min_prefix:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        win = topts.get("context_window", None)
        if win is not None and getattr(win, "index_list", None) and int(win.index_list[0]) > 0:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        video_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if video_seg is None:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        va, vb, _ = video_seg
        frame_tokens = (vb - va) // latent_t
        if frame_tokens <= 0 or va + prefix_steps * frame_tokens > vb or lse_disabled["flag"]:
            return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

        raw_x = x[0] if isinstance(x, list) else x
        device, dtype = raw_x.device, raw_x.dtype
        if is_ref_mode:
            ki = _collect_ref_and_sink_indices(
                layout,
                topts.get("minimax_h3_sink_cond_indices"),
                device=device,
            )
            if ki is None or ki.numel() == 0:
                return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
            ci = torch.arange(va, va + prefix_steps * frame_tokens, device=device, dtype=torch.long)
            capstone_appended = bool(topts.get("minimax_h3_capstone_appended", False))
            gen_end_step = latent_t - 1 if (capstone_appended and latent_t > prefix_steps + 1) else latent_t
            # Seam-guard step: keep the first generated step (4 frames right after seam) 100% locked
            # to the prefix's framing/motion trajectory so lighting tilt never induces a seam jump-cut.
            seam_guard = 1 if (gen_end_step > prefix_steps + 1) else 0
            q_range: Optional[Tuple[int, int]] = (
                va + (prefix_steps + seam_guard) * frame_tokens,
                va + gen_end_step * frame_tokens,
            )
            if q_range[1] <= q_range[0]:
                return prev_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        else:
            ki = torch.arange(va, va + frame_tokens, device=device, dtype=torch.long)
            if include_ref_img:
                ref_idx = _collect_segment_indices(layout, ("ref_img",), device=device)
                if ref_idx is not None and ref_idx.numel() > 0:
                    ki = torch.cat([ki, ref_idx], dim=0)
            ci = torch.arange(va + frame_tokens, va + prefix_steps * frame_tokens, device=device, dtype=torch.long)
            q_range = None

        if isinstance(x, list):
            x = x.pop()
        s_len = int(x.shape[0])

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

        n_chunks = max(1, min(int(topts.get("minimax_head_chunks", 4) or 4), self_attn.heads))
        sizes = [self_attn.heads // n_chunks + (1 if i < self_attn.heads % n_chunks else 0) for i in range(n_chunks)]

        out = torch.empty((s_len, self_attn.heads * self_attn.head_dim), dtype=dtype, device=device)
        hs = 0
        for sz in sizes:
            he = hs + sz
            o_g = _balanced_attention_group(q[:, hs:he], k[:, hs:he], v[:, hs:he], ki, ci, balance, q_range=q_range)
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


def _attach_lighting_block_attention_patches(
    cloned: Any,
    prefix_steps: int,
    balance: float,
    mode: str = "slot0",
    include_ref_img: bool = False,
) -> int:
    """Attach (or unwrap cleanly) lighting-block attention rebalancing patches on blocks 31-47."""
    if not (hasattr(cloned, "get_model_object") and hasattr(cloned, "add_object_patch")):
        return 0
    patched_blocks = 0
    try:
        diff_model = cloned.get_model_object("diffusion_model")
        blocks = getattr(diff_model, "blocks", None)
        if blocks and hasattr(blocks[0], "attn") and hasattr(blocks[0].attn, "qkv_proj"):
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
                fwd = _make_lighting_attn_forward(
                    prev,
                    prefix_steps=prefix_steps,
                    balance=float(balance),
                    mode=mode,
                    include_ref_img=include_ref_img,
                )
                cloned.add_object_patch(key_name, types.MethodType(fwd, attn))
                patched_blocks += 1
    except Exception as exc:
        logger.warning("[Lighting Attention (%s)] Skipping lighting-block attention patch: %s", mode, exc)
    return patched_blocks


def _damp_context_tokens_hf(
    h: torch.Tensor,
    layout: Any,
    prefix_steps: int,
    strength: float,
    skip_first: bool = False,
) -> None:
    """In-place gentle 3x3 spatial HF damping on inherited prefix hidden tokens inside DiT mid-late blocks.

    Preserves 100% of low-frequency motion/layout while softening stale prefix micro-spots so new
    frames synthesize clean skin/surface texture from clean anchors and the model prior.
    """
    if h is None or h.ndim != 2 or strength <= 0.0 or prefix_steps <= 0:
        return
    sig = getattr(layout, "signature", None)
    segs = getattr(layout, "segments", None)
    if not sig or len(sig) < 4 or not segs:
        return
    latent_t, lat_h, lat_w = int(sig[1]), int(sig[2]), int(sig[3])
    hp, wp = lat_h // 2, lat_w // 2
    frame_tokens = hp * wp
    if frame_tokens <= 0 or hp < 2 or wp < 2:
        return

    video_seg = next((s for s in segs if s[2] == "video"), None)
    if video_seg is None:
        return
    va, vb, _ = video_seg
    if vb - va != latent_t * frame_tokens:
        return

    start_step = 1 if (skip_first and prefix_steps > 1) else 0
    end_step = min(int(prefix_steps), latent_t)
    span = end_step - start_step
    if span <= 0:
        return

    s0 = va + start_step * frame_tokens
    s1 = va + end_step * frame_tokens
    if s1 > h.shape[0]:
        return

    with torch.no_grad():
        d_dim = int(h.shape[1])
        ctx = h[s0:s1].float().reshape(span, hp, wp, d_dim).permute(0, 3, 1, 2).contiguous()
        smooth = F.avg_pool2d(F.pad(ctx, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        fine = ctx - smooth

        # Taper from oldest prefix step (1.0x) down to seam-adjacent step (0.35x)
        if span == 1:
            taper = torch.tensor([0.5], device=h.device, dtype=torch.float32)
        else:
            u = torch.linspace(0.0, 1.0, steps=span, device=h.device, dtype=torch.float32)
            taper = 1.0 - 0.65 * u
        # Compound-safe across 8 mid-late blocks: 0.045 * s per block -> ~18% total HF damp at s=0.55
        hf_retain = (1.0 - (0.045 * float(strength)) * taper).clamp(0.85, 1.0).view(span, 1, 1, 1)
        updated = (smooth + fine * hf_retain).permute(0, 2, 3, 1).reshape(span * frame_tokens, d_dim)
        h[s0:s1].copy_(updated.to(h.dtype))


def _resolve_clean_anchor_slice(
    layout: Any,
    va: int,
    frame_tokens: int,
    skip_first: bool,
) -> Optional[Tuple[int, int]]:
    """Locate a same-framing clean anchor span for global AdaIN (Fixed Shot Keystone slot 0 only).

    Cross-framing `ref_img` (e.g. wide multi-view character sheets) have different foreground/background
    ratios and must NOT drive global feature mean/std AdaIN; use semantic `ref_lighting_balance` instead.
    """
    if skip_first and frame_tokens > 0:
        return (va, va + frame_tokens)
    return None


def _adain_lock_generated_tokens(
    h: torch.Tensor,
    layout: Any,
    prefix_steps: int,
    strength: float,
    skip_first: bool = False,
    capstone_appended: bool = False,
) -> None:
    """Gentle same-framing, one-sided anti-overshoot AdaIN on lighting blocks (Fixed Shot Keystone only)."""
    if h is None or h.ndim != 2 or strength <= 0.0 or not skip_first:
        return
    sig = getattr(layout, "signature", None)
    segs = getattr(layout, "segments", None)
    if not sig or len(sig) < 4 or not segs:
        return
    latent_t, lat_h, lat_w = int(sig[1]), int(sig[2]), int(sig[3])
    frame_tokens = (lat_h // 2) * (lat_w // 2)
    if frame_tokens <= 0:
        return

    video_seg = next((s for s in segs if s[2] == "video"), None)
    if video_seg is None:
        return
    va, vb, _ = video_seg
    if vb - va != latent_t * frame_tokens:
        return

    anchor_span = _resolve_clean_anchor_slice(layout, va, frame_tokens, skip_first=skip_first)
    if anchor_span is None:
        return
    a0, a1 = anchor_span
    gen_start_step = max(0, int(prefix_steps))
    gen_end_step = latent_t - 1 if (capstone_appended and latent_t > gen_start_step + 1) else latent_t
    gen_steps = gen_end_step - gen_start_step
    if gen_steps <= 0 or a1 > h.shape[0]:
        return
    g0 = va + gen_start_step * frame_tokens
    g1 = va + gen_end_step * frame_tokens
    if g1 > h.shape[0] or g1 <= g0:
        return

    # Compound-safe across 13 lighting blocks: 0.025 * s per block -> ~16.5% cumulative cap at s=0.55
    beta = max(0.0, min(0.06, 0.025 * float(strength)))
    if beta <= 1e-5:
        return

    with torch.no_grad():
        anc = h[a0:a1].float()
        gen = h[g0:g1].float()

        mu_a = anc.mean(dim=0, keepdim=True)
        std_a = anc.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
        mu_g = gen.mean(dim=0, keepdim=True)
        std_g = gen.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)

        # One-sided contrast cap (<= 1.0): suppresses over-burned shadows without ever amplifying contrast
        scale = (std_a / std_g).clamp(0.85, 1.0)
        target_mu = mu_g + 0.5 * (mu_a - mu_g)
        aligned = (gen - mu_g) * scale + target_mu

        if gen_start_step > 0 and gen_steps >= 1:
            ramp = torch.ones((gen_steps, 1, 1), device=h.device, dtype=torch.float32)
            ramp[0] = 0.50
            if gen_steps >= 2:
                ramp[1] = 0.85
            step_beta = (beta * ramp).expand(gen_steps, frame_tokens, 1).reshape(gen_steps * frame_tokens, 1)
            blended = gen + step_beta * (aligned - gen)
        else:
            blended = gen + beta * (aligned - gen)
        h[g0:g1].copy_(blended.to(h.dtype))


class _MinimaxFeatureGuardBlockPatch:
    """ComfyUI double_block replace patch for Context HF Damping + Lighting-Block Feature AdaIN."""

    _is_minimax_h3_feature_guard = True

    def __init__(
        self,
        block_index: int,
        prefix_steps: int,
        strength: float,
        skip_first: bool,
        previous: Any = None,
    ):
        self.block_index = int(block_index)
        self.prefix_steps = int(prefix_steps)
        self.strength = float(strength)
        self.skip_first = bool(skip_first)
        self.previous = previous
        self._do_hf_damp = self.block_index in CONTEXT_HF_DAMP_BLOCK_INDICES
        self._do_adain = self.block_index in LIGHTING_BLOCK_INDICES

    def __call__(self, args: Dict[str, Any], extra_args: Dict[str, Any]) -> Dict[str, Any]:
        topts = args.get("transformer_options") or {}
        active = bool(topts.get("minimax_h3_feature_guard_active", False)) and self.strength > 0.0
        layout = args.get("layout")

        if active and self._do_hf_damp and layout is not None and torch.is_tensor(args.get("img")):
            win = topts.get("context_window", None)
            if win is None or not getattr(win, "index_list", None) or int(win.index_list[0]) == 0:
                _damp_context_tokens_hf(
                    args["img"],
                    layout=layout,
                    prefix_steps=self.prefix_steps,
                    strength=self.strength,
                    skip_first=self.skip_first,
                )

        if self.previous is None:
            out = extra_args["original_block"](args)
        else:
            out = self.previous(args, extra_args)

        if active and self._do_adain and layout is not None and isinstance(out, dict) and torch.is_tensor(out.get("img")):
            win = topts.get("context_window", None)
            eff_pref = (
                0
                if (win is not None and getattr(win, "index_list", None) and int(win.index_list[0]) > 0)
                else self.prefix_steps
            )
            _adain_lock_generated_tokens(
                out["img"],
                layout=layout,
                prefix_steps=eff_pref,
                strength=self.strength,
                skip_first=self.skip_first,
                capstone_appended=bool(topts.get("minimax_h3_capstone_appended", False)),
            )
        return out


def _get_or_clone_dit_blocks_replace(model_patcher: Any) -> Optional[Dict[Any, Any]]:
    if not hasattr(model_patcher, "model_options") or not isinstance(model_patcher.model_options, dict):
        return None
    mo = dict(model_patcher.model_options)
    topts = dict(mo.get("transformer_options") or {})
    pr = dict(topts.get("patches_replace") or {})
    dit = dict(pr.get("dit") or {})
    pr["dit"] = dit
    topts["patches_replace"] = pr
    mo["transformer_options"] = topts
    model_patcher.model_options = mo
    return dit


def remove_dit_feature_guard_patches(model_patcher: Any) -> None:
    """Unwrap any previously attached _MinimaxFeatureGuardBlockPatch while preserving third-party patches."""
    dit = _get_or_clone_dit_blocks_replace(model_patcher)
    if dit is None:
        return
    for b_idx in FEATURE_GUARD_BLOCK_INDICES:
        key = ("double_block", b_idx)
        cur = dit.get(key)
        while cur is not None and getattr(cur, "_is_minimax_h3_feature_guard", False):
            cur = getattr(cur, "previous", None)
        if cur is None:
            dit.pop(key, None)
        else:
            dit[key] = cur
    topts = model_patcher.model_options.get("transformer_options")
    if isinstance(topts, dict):
        topts["minimax_h3_feature_guard_active"] = False


def attach_dit_feature_guard_patches(
    model_patcher: Any,
    prefix_steps: int,
    strength: float,
    skip_first: bool = False,
) -> None:
    """Attach (or clear when strength <= 0) DiT mid-late double_block feature guard patches on cloned patcher."""
    remove_dit_feature_guard_patches(model_patcher)
    s = max(0.0, min(1.0, float(strength or 0.0)))
    if s <= 0.0 or model_patcher is None:
        return
    dit = _get_or_clone_dit_blocks_replace(model_patcher)
    if dit is None:
        return
    for b_idx in FEATURE_GUARD_BLOCK_INDICES:
        key = ("double_block", b_idx)
        prev = dit.get(key)
        patch = _MinimaxFeatureGuardBlockPatch(
            block_index=b_idx,
            prefix_steps=prefix_steps,
            strength=s,
            skip_first=skip_first,
            previous=prev,
        )
        if hasattr(model_patcher, "set_model_patch_replace"):
            model_patcher.set_model_patch_replace(patch, "dit", "double_block", b_idx)
        else:
            dit[key] = patch
    topts = model_patcher.model_options.setdefault("transformer_options", {})
    topts["minimax_h3_feature_guard_active"] = True


def attach_anchor_sink_wrapper(
    model_patcher: Any,
    clean_video_prefix: Optional[torch.Tensor],
    prefix_steps: int,
    effective_origin_frame: int = 0,
    tail_noise_aug: float = 0.0,
    root_spectral_baseline: Optional[Dict[str, torch.Tensor]] = None,
    spectral_clamp_strength: float = 0.0,
    dit_feature_guard: float = 0.0,
    ref_lighting_balance: float = 1.0,
) -> Any:
    """Clone model_patcher and register Global-RoPE, tail-noise-aug, spectral clamp, DiT guard & ref_img lighting balance."""
    clamp_s = max(0.0, min(1.0, float(spectral_clamp_strength or 0.0)))
    guard_s = max(0.0, min(1.0, float(dit_feature_guard or 0.0)))
    ref_bal = max(1.0, min(2.5, float(ref_lighting_balance or 1.0)))
    need_dm_wrapper = (
        effective_origin_frame > 0
        or tail_noise_aug > 0.0
        or (clamp_s > 0.0 and root_spectral_baseline is not None)
    )
    need_ref_lighting = ref_bal > 1.0 + 1e-4
    if model_patcher is None or (not need_dm_wrapper and guard_s <= 0.0 and not need_ref_lighting):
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
        cloned.remove_wrappers_with_key(outer_key, "minimax_h3_root_calib_outer")
    if hasattr(cloned, "model_options") and isinstance(cloned.model_options, dict):
        cloned.model_options = dict(cloned.model_options)
        topts = dict(cloned.model_options.get("transformer_options") or {})
        topts["minimax_h3_keystone_active"] = False
        topts["minimax_h3_ref_lighting_active"] = False
        cloned.model_options["transformer_options"] = topts

    if need_dm_wrapper:
        wrapper = make_anchor_sink_diffusion_wrapper(
            clean_video_prefix=clean_video_prefix,
            prefix_steps=prefix_steps,
            effective_origin_frame=effective_origin_frame,
            tail_noise_aug=tail_noise_aug,
            skip_first=False,
            root_spectral_baseline=root_spectral_baseline,
            spectral_clamp_strength=clamp_s,
        )
        if hasattr(cloned, "add_wrapper_with_key"):
            cloned.add_wrapper_with_key(dm_key, "minimax_h3_anchor_sink", wrapper)
        elif hasattr(cloned, "add_wrapper"):
            cloned.add_wrapper(dm_key, wrapper)
        elif effective_origin_frame > 0 or tail_noise_aug > 0.0:
            raise RuntimeError("ModelPatcher does not support ComfyUI DIFFUSION_MODEL wrappers")
        else:
            logger.debug("[Anchor Sink] Skipping in-loop spectral clamp on non-ModelPatcher model object.")

    if clamp_s > 0.0 and isinstance(root_spectral_baseline, dict):
        outer_calib = make_root_calibrated_outer_sample_wrapper(
            root_spectral_baseline=root_spectral_baseline,
            prefix_steps=prefix_steps,
            spectral_clamp_strength=clamp_s,
        )
        if hasattr(cloned, "add_wrapper_with_key"):
            cloned.add_wrapper_with_key(outer_key, "minimax_h3_root_calib_outer", outer_calib)
        elif hasattr(cloned, "add_wrapper"):
            cloned.add_wrapper(outer_key, outer_calib)

    if need_ref_lighting:
        patched = _attach_lighting_block_attention_patches(
            cloned,
            prefix_steps=prefix_steps,
            balance=ref_bal,
            mode="ref_img",
        )
        if patched > 0 and hasattr(cloned, "model_options") and isinstance(cloned.model_options, dict):
            cloned.model_options = dict(cloned.model_options)
            topts = dict(cloned.model_options.get("transformer_options") or {})
            topts["minimax_h3_ref_lighting_active"] = True
            cloned.model_options["transformer_options"] = topts

    attach_dit_feature_guard_patches(
        cloned,
        prefix_steps=prefix_steps,
        strength=guard_s,
        skip_first=False,
    )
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
    root_spectral_baseline: Optional[Dict[str, torch.Tensor]] = None,
    spectral_clamp_strength: float = 0.0,
    dit_feature_guard: float = 0.0,
    ref_lighting_balance: float = 1.0,
) -> Any:
    """Clone model_patcher and attach the full Fixed-Shot Keystone anti-drift bundle:

    1. DIFFUSION_MODEL wrapper applying skip-first tapered tail noise across slots 1..prefix_steps-1,
       Late Lock Tail Capstone during late refinement steps, and optional in-loop x0 spectral clamping.
    2. Lighting-block attention rebalancing (blocks 31-33, 36-44, 47) toward clean slot 0 (and ref_img if enabled).
    3. Optional DiT double_block Context HF Damping + Feature AdaIN locking.
    4. OUTER_SAMPLE post-processor running 5-step phase Join Match & restoring real slot 0.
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
        cloned.remove_wrappers_with_key(outer_key, "minimax_h3_root_calib_outer")

    clamp_s = max(0.0, min(1.0, float(spectral_clamp_strength or 0.0)))
    guard_s = max(0.0, min(1.0, float(dit_feature_guard or 0.0)))
    ref_bal = max(1.0, min(2.5, float(ref_lighting_balance or 1.0)))

    if (
        (tail_noise_aug > 0.0 and prefix_steps > 1)
        or tail_capstone_latent is not None
        or (clamp_s > 0.0 and root_spectral_baseline is not None)
    ):
        dm_wrapper = make_anchor_sink_diffusion_wrapper(
            clean_video_prefix=clean_video_prefix,
            prefix_steps=prefix_steps,
            effective_origin_frame=0,
            tail_noise_aug=float(tail_noise_aug),
            skip_first=True,
            tail_capstone_latent=tail_capstone_latent,
            late_lock_ratio=float(late_lock_ratio),
            root_spectral_baseline=root_spectral_baseline,
            spectral_clamp_strength=clamp_s,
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
    patched_blocks = _attach_lighting_block_attention_patches(
        cloned,
        prefix_steps=prefix_steps,
        balance=keystone_balance,
        mode="slot0",
        include_ref_img=(ref_bal > 1.0 + 1e-4),
    )
    if patched_blocks > 0:
        cloned.model_options = dict(getattr(cloned, "model_options", {}) or {})
        topts = dict(cloned.model_options.get("transformer_options") or {})
        topts["minimax_h3_keystone_active"] = True
        topts["minimax_h3_ref_lighting_active"] = False
        cloned.model_options["transformer_options"] = topts

    attach_dit_feature_guard_patches(
        cloned,
        prefix_steps=prefix_steps,
        strength=guard_s,
        skip_first=True,
    )

    return cloned
